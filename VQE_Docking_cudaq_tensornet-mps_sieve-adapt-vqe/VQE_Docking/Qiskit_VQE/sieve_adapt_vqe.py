"""
Sieve-ADAPT-VQE: Global ADAPT ansatz + Hamiltonian-graph block optimization.

Three-phase algorithm:
  1. Global ADAPT-VQE: Grow adaptive ansatz over ALL qubits (identical to
     AdaptVQE). Produces a kernel and parameter vector.
  2. Block optimization: Partition qubits via Hamiltonian interaction graph.
     For each block, run COBYLA on params whose ops act within that block,
     holding all other params fixed (coordinate descent).
  3. Global refinement: COBYLA on all params together.

The ansatz built in Phase 1 is EXACTLY the same as AdaptVQE — the only
difference is that Phases 2-3 further refine the parameters using
graph-aware coordinate descent instead of stopping after Phase 1.
"""

from __future__ import annotations
from campaign_optimizer import optimizer_name as campaign_optimizer_name

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from typing import List, Optional, Tuple

import cudaq
import numpy as np
from campaign_optimizer import minimize, is_gradient_probe

from .subspace_vqe import SubspaceVQE
from .adapt_vqe import AdaptVQE, Op, _make_adapt_kernel


class SieveAdaptVQE(SubspaceVQE):
    """
    Sieve-ADAPT-VQE.

    Inherits Hamiltonian-aware graph partitioning from SubspaceVQE.
    Overrides run_vqe() to:
      1. Build the ADAPT ansatz globally (same as AdaptVQE).
      2. Refine parameters block-by-block on the ADAPT kernel.
      3. Apply global COBYLA refinement.
    """

    def __init__(
        self,
        hamiltonian,
        num_qubits: int,
        gradient_threshold: float = 1e-3,
        eigenvalue_threshold: float = 1e-5,
        adapt_max_steps: Optional[int] = None,
        cobyla_maxiter: int = 1000000,
        **subspace_kwargs,
    ):
        super().__init__(
            hamiltonian=hamiltonian,
            num_qubits=num_qubits,
            **subspace_kwargs,
        )
        self.gradient_threshold = float(gradient_threshold)
        self.eigenvalue_threshold = float(eigenvalue_threshold)
        self.adapt_max_steps = adapt_max_steps
        self.cobyla_maxiter = int(cobyla_maxiter)
        self.backend_hbatch = os.environ.get("VQE_BACKEND_HBATCH", "1") == "1"
        self.surplus_gpu_mode = os.environ.get(
            "VQE_SURPLUS_GPU_MODE", "hamiltonian_terms"
        ).strip().lower()
        if self.backend_hbatch and self.surplus_gpu_mode != "hamiltonian_terms":
            raise ValueError(
                "backend shared measurements require "
                "VQE_SURPLUS_GPU_MODE=hamiltonian_terms"
            )
        self._backend_hbatch_allocations: dict[int, List[int]] = {}
        self.checkpoint_manager = None

    def get_readout_blocks(self, parameters):
        """Rebuild local ADAPT kernels with the final operator/parameter alignment."""
        if self.global_refinement or not hasattr(self, "_readout_ops"):
            return None
        parameters = np.asarray(parameters, dtype=float).reshape(-1)
        if len(parameters) != len(self._readout_ops):
            raise ValueError("Readout parameters do not match the final ADAPT operators")
        blocks = getattr(self, "_block_readout_qubits", None)
        if blocks is None:  # Backward-compatible optimization-complete checkpoint.
            blocks = self._partition_hamiltonian_graph()
            self._block_readout_qubits = blocks
        owners = {q: k for k, block in enumerate(blocks) for q in block}
        for _, q0, q1 in self._readout_ops:
            if q1 is not None and owners[q0] != owners[q1]:
                return None  # Never factorize a circuit with cross-block gates.
        result = []
        for qubits in blocks:
            local = {q: i for i, q in enumerate(qubits)}
            indices = [i for i, (_, q0, _) in enumerate(self._readout_ops) if q0 in local]
            ops = [(gate, local[q0], None if q1 is None else local[q1])
                   for i in indices for gate, q0, q1 in [self._readout_ops[i]]]
            kernel, _ = _make_adapt_kernel(len(qubits), ops)
            result.append((qubits, kernel, parameters[indices]))
        return result

    def configure_checkpoint(self, manager) -> None:
        """Enable parent and per-block rolling checkpoints."""
        self.checkpoint_manager = manager
        manager.update_metadata(
            optimizer_class=type(self).__name__,
            num_qubits=self.num_qubits,
            shots=self.shots,
            adapt_max_steps=self.adapt_max_steps,
            cobyla_maxiter=self.cobyla_maxiter,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _configure_backend_hbatch_groups(
        self, blocks: List[List[int]]
    ) -> dict[int, List[int]]:
        """Give each block a primary QPU and a disjoint backend GPU group."""
        allocations = self._allocate_block_qpus(blocks)
        primary_count = max(1, min(len(blocks), self.num_gpus_detected))
        if not allocations:
            allocations = {index: [index] for index in range(primary_count)}

        groups = [allocations[index] for index in sorted(allocations)]
        flattened = [gpu for group in groups for gpu in group]
        if len(flattened) != len(set(flattened)):
            raise RuntimeError("backend shared-measurement GPU groups overlap")
        if any(group[0] != index for index, group in enumerate(groups)):
            raise RuntimeError(
                "backend GPU groups must start with dense logical-QPU primaries"
            )

        target_qpus = int(cudaq.get_target().num_qpus())
        if target_qpus < primary_count:
            raise RuntimeError(
                f"tensornet-mps-mqpu exposes {target_qpus} logical QPU(s), "
                f"but {primary_count} parallel block primaries are required; "
                "launch through ./run.sh"
            )

        os.environ["CUDAQ_MPS_HBATCH_GROUPS"] = ";".join(
            ",".join(str(gpu) for gpu in group) for group in groups
        )
        self._backend_hbatch_allocations = allocations
        print(
            "Backend GPU groups (blocks -> shared measurements): "
            + " | ".join(
                f"QPU {group[0]}=[{','.join(map(str, group))}]"
                for group in groups
            )
        )
        return allocations

    def _adapt_observe(self, kernel, params: np.ndarray) -> float:
        """Evaluate full H expectation on the ADAPT kernel."""
        self.nfev += 1
        args = params.tolist()
        kwargs = {}
        if self.shots != -1:
            kwargs["shots_count"] = self.shots
        if self.num_gpus_detected > 1:
            kwargs["execution"] = cudaq.parallel.thread
        result = cudaq.observe(kernel, self.hamiltonian, *args, **kwargs)
        if hasattr(result, "expectation_value"):
            return float(result.expectation_value)
        exp = result.expectation
        return float(exp() if callable(exp) else exp)

    def _block_param_indices(self, selected_ops: List[Op],
                              block_qubits: List[int]) -> List[int]:
        """Indices of ADAPT params whose op acts entirely within block_qubits."""
        block_set = set(block_qubits)
        return [
            i for i, (gate, q0, q1) in enumerate(selected_ops)
            if q0 in block_set and (q1 is None or q1 in block_set)
        ]

    def _cobyla_subset(
        self,
        kernel,
        params_full: np.ndarray,
        subset_idx: List[int],
        maxiter: int,
        patience: int,
        block_hamiltonian=None,
    ) -> Tuple[np.ndarray, float]:
        """
        COBYLA on a subset of params, holding the rest fixed.
        If block_hamiltonian is provided, optimise against it instead of the
        full Hamiltonian (used in block-local Phase 2 when xfrac=0).
        """
        energy_hist: List[float] = []
        params_hist: List[np.ndarray] = []
        no_improve = [0]

        def _observe(p_full: np.ndarray) -> float:
            self.nfev += 1
            args = p_full.tolist()
            ham = block_hamiltonian if block_hamiltonian is not None else self.hamiltonian
            if self.shots == -1:
                result = cudaq.observe(kernel, ham, *args)
            else:
                result = cudaq.observe(kernel, ham, *args, shots_count=self.shots)
            if hasattr(result, "expectation_value"):
                return float(result.expectation_value)
            exp = result.expectation
            return float(exp() if callable(exp) else exp)

        def cost(xk):
            p = params_full.copy()
            p[subset_idx] = xk
            e = _observe(p)
            if is_gradient_probe():
                return float(e)
            energy_hist.append(e)
            params_hist.append(np.array(xk, copy=True))
            return e

        class _ES(Exception):
            pass

        def cb(_xk):
            n = len(energy_hist)
            if n < 2:
                return
            w = min(self.window, n - 1)
            recent = energy_hist[-(w + 1):]
            best_imp = max(abs(recent[i] - recent[i - 1])
                           for i in range(1, len(recent)))
            if best_imp < self.energy_tol:
                no_improve[0] += 1
            else:
                no_improve[0] = 0
            if no_improve[0] >= patience:
                raise _ES()

        try:
            from reverse_objectives import circuit_problem
            cost.reverse_factory = lambda: circuit_problem(
                kernel, block_hamiltonian if block_hamiltonian is not None else self.hamiltonian,
                base=params_full, indices=subset_idx)
            res = minimize(cost, params_full[subset_idx], method=campaign_optimizer_name(),
                           options={"maxiter": maxiter}, callback=cb)
            x_opt = np.array(res.x, dtype=float)
            e_opt = float(res.fun)
        except _ES:
            if energy_hist:
                bi = int(np.argmin(energy_hist))
                x_opt = params_hist[bi]
                e_opt = energy_hist[bi]
            else:
                x_opt = params_full[subset_idx].copy()
                e_opt = float("inf")

        self.energy_history.extend(energy_hist)
        result = params_full.copy()
        result[subset_idx] = x_opt
        return result, e_opt

    def _cobyla_global(
        self,
        kernel,
        params: np.ndarray,
        maxiter: int,
        patience: int,
    ) -> Tuple[np.ndarray, float]:
        """COBYLA on all params."""
        energy_hist: List[float] = []
        params_hist: List[np.ndarray] = []
        no_improve = [0]

        def cost(xk):
            e = self._adapt_observe(kernel, np.array(xk, dtype=float))
            if is_gradient_probe():
                return float(e)
            energy_hist.append(e)
            params_hist.append(np.array(xk, copy=True))
            return e

        class _ES(Exception):
            pass

        def cb(_xk):
            n = len(energy_hist)
            if n < 2:
                return
            w = min(self.window, n - 1)
            recent = energy_hist[-(w + 1):]
            best_imp = max(abs(recent[i] - recent[i - 1])
                           for i in range(1, len(recent)))
            if best_imp < self.energy_tol:
                no_improve[0] += 1
            else:
                no_improve[0] = 0
            if no_improve[0] >= patience:
                raise _ES()

        try:
            cost.reverse_problem = (kernel, self.hamiltonian)
            res = minimize(cost, params, method=campaign_optimizer_name(),
                           options={"maxiter": maxiter}, callback=cb)
            x_opt = np.array(res.x, dtype=float)
            e_opt = float(res.fun)
        except _ES:
            if energy_hist:
                bi = int(np.argmin(energy_hist))
                x_opt = params_hist[bi]
                e_opt = energy_hist[bi]
            else:
                x_opt = params.copy()
                e_opt = float("inf")

        self.energy_history.extend(energy_hist)
        return x_opt, e_opt

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run_vqe(self):
        """
        Run Sieve-ADAPT-VQE with block-local ADAPT ansatze.

        Runs one independent AdaptVQE per block on the block's k-qubit
        sub-Hamiltonian and local operator pool.  When xfrac=0, the total
        energy = Σ_k ⟨ψ_k|H_k|ψ_k⟩ is exact.  A combined N-qubit kernel
        (product state ⊗_k |ψ_k⟩) is returned for downstream measurement.

        Global refinement is disabled: each block converges independently,
        making a global polish pass redundant when xfrac=0.
        """
        resume = self.checkpoint_manager.load() if self.checkpoint_manager is not None else None
        if (
            resume is not None
            and resume.get("state", {}).get("kind") == "sieve_adapt_vqe"
            and resume["state"].get("phase") == "optimization_complete"
        ):
            saved = resume["state"]
            saved_ops = [
                (str(op[0]), int(op[1]), None if op[2] is None else int(op[2]))
                for op in saved.get("selected_ops", [])
            ]
            best_params = np.asarray(resume["best_params"], dtype=float)
            self._readout_ops = saved_ops
            self._block_readout_qubits = saved.get("readout_blocks")
            kernel, _ = _make_adapt_kernel(self.num_qubits, saved_ops)
            self.energy_history = list(resume.get("energy_history", []))
            self.nfev = int(saved.get("nfev", resume.get("iteration", 0)))
            self.stage_summaries = list(saved.get("stage_summaries", []))
            energy = float(saved.get("best_energy", resume.get("energy", float("nan"))))
            print("[checkpoint] Sieve-ADAPT optimization was complete; continuing result post-processing.")
            return self.energy_history, best_params, kernel, [(energy, best_params)]

        self.energy_history = []
        self.nfev = 0
        self._block_hamiltonian_batch_trace = []

        if self.qiskit_hamiltonian is None:
            raise RuntimeError(
                "sieve-adapt-vqe block-local mode requires qiskit_hamiltonian"
            )

        from .cudaq import qiskit_sparsepauliop_to_cudaq_spin
        from .graph_mincut import extract_block_hamiltonians

        # ----------------------------------------------------------------
        # Partition + block sub-Hamiltonians
        # ----------------------------------------------------------------
        print(f"\n{'='*60}")
        print(f"Sieve-ADAPT-VQE: Block-local ADAPT ansatze")
        print(f"{'='*60}")

        blocks = self._partition_hamiltonian_graph()
        self._block_readout_qubits = [list(block) for block in blocks]
        print(f"Blocks: {blocks}")

        qiskit_sub_Hs = extract_block_hamiltonians(
            self.qiskit_hamiltonian, blocks, reindex=True
        )
        # The reference allocator uses both block width and local Pauli-term
        # count when deciding where surplus QPUs provide the most useful
        # inner-block Hamiltonian batching.
        self._block_qiskit_hamiltonians = list(qiskit_sub_Hs)
        cudaq_sub_Hs = [
            qiskit_sparsepauliop_to_cudaq_spin(H, reverse_qubit_order=True)
            for H in qiskit_sub_Hs
        ]

        if not self.backend_hbatch:
            raise RuntimeError(
                "Sieve-ADAPT inner blocks require backend shared measurements; "
                "launch through ./run.sh"
            )
        self._configure_backend_hbatch_groups(blocks)
        # Keep an empty scheduling map when blocks outnumber QPUs so the
        # dynamic primary-QPU queue below remains active.
        qpu_allocations = self._allocate_block_qpus(blocks)

        # ----------------------------------------------------------------
        # Block-local ADAPT: independent run per block
        # ----------------------------------------------------------------
        # Same policy as SIEVE-VQE: allocate one primary QPU per block first,
        # then give surplus physical GPUs to larger/term-heavier blocks. The
        # backend, rather than Python, shares each block's measurements.
        gpu_budget = {
            k: len(qpu_allocations.get(k, [])) or 1
            for k in range(len(blocks))
        }
        num_workers = max(1, min(len(blocks), self.num_gpus_detected))
        backend_batched = {i: n for i, n in gpu_budget.items() if n > 1}
        if backend_batched:
            details = ", ".join(f"block {i}({len(blocks[i])}q)x{n}GPU"
                                for i, n in sorted(backend_batched.items()))
            print(f"Running {len(blocks)} block-local ADAPT instances on "
                  f"{num_workers} primary GPU(s) + "
                  f"{self.num_gpus_detected - num_workers} backend helper GPU(s) "
                  f"[{details}]")
        else:
            print(f"Running {len(blocks)} block-local ADAPT instances on "
                  f"{num_workers} GPU(s)")

        # Establish all partition baselines before local optimization so the
        # work ledger can reconstruct a chronological full-H product energy.
        import work_trace as work
        work.register_blocks(blocks)
        if work.enabled():
            for k, block in enumerate(blocks):
                initial_kernel, _ = _make_adapt_kernel(len(block), [])
                with work.scope(partition_id=k, logical_qubits=list(block),
                                qubits=len(block), role='initialization',
                                energy_scope='local_hamiltonian'):
                    with work.Span('energy_evaluation', operation='SieveAdaptVQE.initial_block_energy',
                                   parameters=[], parameter_count=0) as event:
                        initial_energy = float(cudaq.observe(initial_kernel, cudaq_sub_Hs[k],
                                                            shots_count=self.shots).expectation())
                        event.result['energy'] = initial_energy
                    work.block_energy(k, initial_energy, parameters=[], initial=True)

        def _run_block(k: int, qpu_ids: List[int]):
            """Run one block through its primary and backend-managed GPU group."""
            adapt_k = AdaptVQE(
                hamiltonian=cudaq_sub_Hs[k],
                num_qubits=len(blocks[k]),
                gradient_threshold=self.gradient_threshold,
                eigenvalue_threshold=self.eigenvalue_threshold,
                max_iterations=self.adapt_max_steps,
                max_iter=self.cobyla_maxiter,
                energy_tol=self.energy_tol,
                patience=self.patience,
                window=self.window,
                shots=self.shots,
                seed=self.seed,
                qpu_ids=[qpu_ids[0]],
                sub_hamiltonians=None,
            )
            if self.checkpoint_manager is not None:
                adapt_k.configure_checkpoint(
                    self.checkpoint_manager.child(
                        f"block_{k:03d}",
                        {"block_index": k, "block_qubits": blocks[k]},
                    )
                )
            with work.scope(partition_id=k, logical_qubits=list(blocks[k]),
                            qubits=len(blocks[k]), independent_partition=True,
                            energy_scope='local_hamiltonian', stage_id='local'):
                _, params_k, _, _ = adapt_k.run_vqe()
            return (adapt_k, params_k), list(qpu_ids)

        # Results are collected by block index (not completion order) so the
        # op/param concatenation below stays deterministic and aligned.
        block_out: dict = {}
        block_qpu_ids: dict[int, List[int]] = {}
        available_qpus: Queue[int] | None = None
        if not qpu_allocations:
            available_qpus = Queue()
            for qpu_id in range(self.num_gpus_detected):
                available_qpus.put(qpu_id)

        def _run_scheduled_block(k: int):
            if qpu_allocations:
                assigned = qpu_allocations[k]
                return _run_block(k, assigned)
            qpu_id = available_qpus.get()
            try:
                assigned = [qpu_id]
                return _run_block(k, assigned)
            finally:
                available_qpus.put(qpu_id)

        if num_workers > 1 and len(blocks) > 1:
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                futures = {
                    executor.submit(_run_scheduled_block, k): k
                    for k in range(len(blocks))
                }
                for future in as_completed(futures):
                    k = futures[future]
                    result, assigned = future.result()
                    block_out[k] = result
                    block_qpu_ids[k] = list(assigned)
                    with self._hbatch_trace_lock:
                        self._block_hamiltonian_batch_trace.append({
                            "block": int(k),
                            "qpu_ids": [int(qpu) for qpu in assigned],
                            "parallel_mode": "backend_shared_measurements",
                            "backend_workers": max(1, len(assigned)),
                        })
                    tag = f"QPUs {assigned}" if len(assigned) > 1 else f"QPU {assigned[0]}"
                    print(f"Block {k+1}/{len(blocks)} {blocks[k]} [{tag}] done")
        else:
            for k in range(len(blocks)):
                print(f"\n{'='*60}")
                print(f"Block {k+1}/{len(blocks)}: qubits={blocks[k]}  "
                      f"({len(blocks[k])}-qubit sub-Hamiltonian)")
                print(f"{'='*60}")
                result, assigned = _run_scheduled_block(k)
                block_out[k] = result
                block_qpu_ids[k] = list(assigned)
                with self._hbatch_trace_lock:
                    self._block_hamiltonian_batch_trace.append({
                        "block": int(k),
                        "qpu_ids": [int(qpu) for qpu in assigned],
                        "parallel_mode": "backend_shared_measurements",
                        "backend_workers": max(1, len(assigned)),
                    })

        all_global_ops: List[Op] = []
        all_params: List[float] = []
        block_energies: List[float] = []
        block_traces: List[List[float]] = []

        for k in range(len(blocks)):
            block_qubits = blocks[k]
            adapt_k, params_k = block_out[k]
            selected_ops_k = list(adapt_k.selected_ops[:len(params_k)])

            # Translate local qubit indices -> global
            global_ops_k: List[Op] = [
                (gate, block_qubits[q0],
                 block_qubits[q1] if q1 is not None else None)
                for gate, q0, q1 in selected_ops_k
            ]
            all_global_ops.extend(global_ops_k)
            all_params.extend(params_k.tolist())

            block_energy = (
                min(adapt_k.energy_history)
                if adapt_k.energy_history else float("inf")
            )
            block_energies.append(block_energy)
            # Do NOT concatenate raw per-block traces into energy_history: that
            # list is written out as the run's energy trace, and one block's
            # energy is not a total.  Concatenating them made the recorded
            # minimum equal the single lowest block (1e2k: -943.37, which is
            # block 1 alone and lies BELOW the true ground state of -655.0).
            block_traces.append(list(adapt_k.energy_history))
            self.nfev += adapt_k.nfev

            print(f"Block {k+1} complete: energy={block_energy:.6f}, "
                  f"{len(selected_ops_k)} ops")

        # ----------------------------------------------------------------
        # Combine: product-state N-qubit kernel for measurement
        # ----------------------------------------------------------------
        total_energy = sum(block_energies)
        best_params = np.array(all_params, dtype=float)
        combined_kernel, _ = _make_adapt_kernel(self.num_qubits, all_global_ops)

        # Actual global checkpoint after all partitions finish. The detailed
        # chronological curve is in global_energy_timeline.jsonl; aligning
        # unrelated local evaluation indices does not represent elapsed time.
        self.energy_history = [total_energy]
        work.point('global_energy', energy=float(total_energy), energy_scope='full_hamiltonian',
                   construction='optimized_partition_sum', all_partitions_available=True)

        print(f"\n{'='*60}")
        print(f"Sieve-ADAPT-VQE (block-local) complete")
        print(f"{'='*60}")
        for k, (bq, be) in enumerate(zip(blocks, block_energies)):
            print(f"  Block {k+1} {bq}: energy={be:.6f}")
        print(f"Total energy (Σ blocks): {total_energy:.6f}")
        print(f"Total ops: {len(all_global_ops)}  |  "
              f"Total function evaluations: {self.nfev}")
        print(f"{'='*60}\n")

        # ----------------------------------------------------------------
        # Phase 2 (optional): GLOBAL adaptive refinement
        # ----------------------------------------------------------------
        # Block-local ADAPT can only ever produce a product state -- its pool is
        # confined within each block, so no operator couples two blocks.  This
        # phase resumes ADAPT on the FULL N-qubit pool, warm-started from the
        # combined block ansatz, so it keeps growing the SAME ansatz and the
        # newly available cross-block operators can add entanglement.  When
        # xfrac=0 the product state is already exact and this should find little
        # to add; when xfrac>0 it recovers the severed couplings.
        if self.global_refinement:
            n_gpus = max(1, int(self.num_gpus_detected))
            global_chunks = None
            if n_gpus > 1:
                # Hamiltonian batching: split H term-wise, one chunk per GPU.
                # Chunk expectations are additive, so this is exact -- speed only.
                from qiskit.quantum_info import SparsePauliOp
                items = self.qiskit_hamiltonian.to_list()
                nch = max(1, min(n_gpus, len(items)))
                buckets: List[list] = [[] for _ in range(nch)]
                for i, item in enumerate(items):
                    buckets[i % nch].append(item)
                parts = [b for b in buckets if b]
                if len(parts) > 1:
                    global_chunks = [
                        qiskit_sparsepauliop_to_cudaq_spin(
                            SparsePauliOp.from_list(b), reverse_qubit_order=True
                        )
                        for b in parts
                    ]

            print(f"\n{'='*60}")
            print(f"Global ADAPT refinement on all {self.num_qubits} qubits "
                  f"(warm start: {len(all_global_ops)} ops)")
            if global_chunks:
                print(f"  Hamiltonian batching across {len(global_chunks)} GPUs "
                      f"(exact -- additive chunks)")
            print(f"{'='*60}")

            adapt_g = AdaptVQE(
                hamiltonian=self.hamiltonian,
                num_qubits=self.num_qubits,
                gradient_threshold=self.gradient_threshold,
                eigenvalue_threshold=self.eigenvalue_threshold,
                max_iterations=self.adapt_max_steps,
                max_iter=self.cobyla_maxiter,
                energy_tol=self.energy_tol,
                patience=self.patience,
                window=self.window,
                shots=self.shots,
                seed=self.seed,
                qpu_ids=list(range(len(global_chunks))) if global_chunks else [0],
                sub_hamiltonians=global_chunks,
                init_ops=all_global_ops,
                init_params=best_params,
            )
            if self.checkpoint_manager is not None:
                adapt_g.configure_checkpoint(
                    self.checkpoint_manager.child(
                        "global_refinement",
                        {"refinement": "global"},
                    )
                )
            with work.scope(stage_id='global', energy_scope='full_hamiltonian', independent_partition=False):
                g_hist, g_params, g_kernel, _ = adapt_g.run_vqe()
            self.nfev += adapt_g.nfev

            if g_hist:
                g_best = min(g_hist)
                # Global refinement optimises the FULL H directly, so its energy
                # is already a total and is directly comparable to the block sum.
                running = float("inf")
                for e in g_hist:
                    running = min(running, e)
                    self.energy_history.append(running)
                if g_best < total_energy:
                    print(f"Global refinement improved: {total_energy:.6f} -> "
                          f"{g_best:.6f}")
                    total_energy = g_best
                    best_params = np.array(g_params, dtype=float)
                    all_global_ops = list(adapt_g.selected_ops[:len(g_params)])
                    combined_kernel = g_kernel
                else:
                    print(f"Global refinement did not improve "
                          f"({g_best:.6f} vs block sum {total_energy:.6f}); "
                          f"keeping block-local result")

        self.stage_summaries = [{
            "stage_index": 0,
            "phi": 0,
            "shots": self.shots,
            "reps": len(all_global_ops),
            "entanglement": "block-local",
            "skip_unentangled_qubits": False,
            "iterations": self.nfev,
            "energy_min": total_energy,
            "energy_final": total_energy,
            "adaptive_iterations": True,
        }]

        self._readout_ops = list(all_global_ops)
        top_results = [(total_energy, best_params)]
        if self.checkpoint_manager is not None:
            self.checkpoint_manager.save(
                best_params,
                energy=total_energy,
                best_params=best_params,
                iteration=self.nfev,
                energy_history=self.energy_history,
                state={
                    "kind": "sieve_adapt_vqe",
                    "phase": "optimization_complete",
                    "selected_ops": all_global_ops,
                    "readout_blocks": self._block_readout_qubits,
                    "best_energy": total_energy,
                    "nfev": self.nfev,
                    "stage_summaries": self.stage_summaries,
                },
            )
        return self.energy_history, best_params, combined_kernel, top_results
