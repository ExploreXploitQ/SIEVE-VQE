"""
ADAPT-VQE: Adaptive Derivative-Assembled Pseudo-Trotter ansatz VQE.

Grows the ansatz circuit one operator at a time by selecting at each step
the operator from a fixed pool that has the largest energy gradient.
Converges when the maximum gradient across all pool operators falls below
gradient_threshold (original stopping criterion from Grimsley et al. 2019).

Reference: Grimsley et al. (2019) "An adaptive variational algorithm for
exact molecular simulations on a quantum computer" — Nature Commun. 10, 3007.

Operator pool (full qubit pool):
  - Ry(θ) on each qubit            (single-qubit rotations)
  - Rz(θ) on each qubit
  - RZZ(θ) on ALL qubit pairs (i,j), i<j  (exp(-iθ ZZ) via CX–Rz–CX)

Initialization: Hadamard on all qubits → |+⟩^n reference state.
Inner optimizer: COBYLA (derivative-free).
Outer stopping: gradient threshold on pool gradients.
"""

from __future__ import annotations
from campaign_optimizer import optimizer_name as campaign_optimizer_name, outer_energy_tolerance as campaign_outer_energy_tolerance

import time
from typing import List, Optional, Tuple

import cudaq
import numpy as np
from campaign_optimizer import minimize, is_gradient_probe


# Type alias: (gate_name, qubit_a, qubit_b_or_None)
Op = Tuple[str, int, Optional[int]]


# ------------------------------------------------------------------
# Kernel factory
# ------------------------------------------------------------------

def _make_adapt_kernel(n_qubits: int, ops: List[Op]):
    """
    Build a CUDA-Q kernel for the current ADAPT ansatz.

    Prepends Hadamard on all qubits (|+>^n reference state), then
    applies the selected ops in order.

    ops: ordered list of (gate, q0, q1_or_None) already selected.
    Returns (kernel, n_params).

    Gates supported:
      'ry'  – Ry(theta) on q0
      'rz'  – Rz(theta) on q0
      'rzz' – exp(-i*theta*ZZ/2) on (q0,q1): CX, Rz(theta), CX
    """
    n = len(ops)
    if n == 0:
        mk = cudaq.make_kernel()
        if isinstance(mk, tuple):
            kernel = mk[0]
        else:
            kernel = mk
        qvec = kernel.qalloc(n_qubits)
        for i in range(n_qubits):
            kernel.h(qvec[i])
        return kernel, 0

    mk = cudaq.make_kernel(*([float] * n))
    if isinstance(mk, tuple):
        kernel = mk[0]
        thetas = list(mk[1:])
    else:
        kernel = mk
        thetas = [kernel.argument(i) for i in range(n)]

    qvec = kernel.qalloc(n_qubits)

    # Hadamard initialization: |+>^n
    for i in range(n_qubits):
        kernel.h(qvec[i])

    for i, (gate, q0, q1) in enumerate(ops):
        t = thetas[i]
        if gate == "ry":
            kernel.ry(t, qvec[q0])
        elif gate == "rz":
            kernel.rz(t, qvec[q0])
        elif gate == "rzz":
            # exp(-i*t*Z⊗Z/2) = CX · Rz(t) · CX
            kernel.cx(qvec[q0], qvec[q1])
            kernel.rz(t, qvec[q1])
            kernel.cx(qvec[q0], qvec[q1])

    return kernel, n


def _generator_for_op(op: Op):
    """Return the Pauli generator P for exp(-i theta P / 2)."""
    gate, q0, q1 = op
    if gate == "ry":
        return cudaq.spin.y(q0)
    if gate == "rz":
        return cudaq.spin.z(q0)
    if gate == "rzz" and q1 is not None:
        return cudaq.spin.z(q0) * cudaq.spin.z(q1)
    raise ValueError(f"unsupported ADAPT pool operator: {op}")


def _gradient_observable(hamiltonian, op: Op):
    """Build the Hermitian observable dE/dtheta = (i/2)[P, H].

    The candidate gate is exp(-i theta P / 2), so measuring this observable
    on the *current* ansatz state is exactly equivalent to its parameter-shift
    derivative at theta=0.  Crucially, no candidate-specific circuit needs to
    be built or JIT compiled.
    """
    generator = _generator_for_op(op)
    observable = 0.5j * (
        generator * hamiltonian - hamiltonian * generator
    )
    # CUDA-Q retains an explicit zero identity after cancellation.  Removing
    # it lets commuting pool operators return immediately without launching a
    # simulator or allocating measurement buffers.
    observable.trim(1.0e-12)
    return observable


# ------------------------------------------------------------------
# ADAPT-VQE class
# ------------------------------------------------------------------

class AdaptVQE:
    """
    ADAPT-VQE optimizer for CUDA-Q + tensornet-mps-mqpu backend.

    Original algorithm (Grimsley et al. 2019):
    - Start from |+>^n (Hadamard on all qubits)
    - Each step: select operator with max gradient from pool (reuse allowed)
    - Inner optimization: COBYLA (derivative-free)
    - Outer stopping: gradient threshold OR eigenvalue change threshold
    """

    def __init__(
        self,
        hamiltonian,
        num_qubits: int,
        gradient_threshold: float = 1e-3,
        eigenvalue_threshold: float = 1e-5,
        max_iterations: Optional[int] = None,
        max_iter: int = 1000000,
        energy_tol: float = 1e-4,
        patience: int = 12,
        window: int = 40,
        shots: int = -1,
        seed: int = 0,
        qpu_ids: Optional[List[int]] = None,
        sub_hamiltonians=None,
        init_ops=None,
        init_params=None,
    ):
        """
        Args:
            hamiltonian: CUDA-Q SpinOperator.
            num_qubits: Circuit width.
            gradient_threshold: Outer stopping: stop when max pool gradient < this.
            eigenvalue_threshold: Outer stopping: stop when energy change between
                consecutive ADAPT steps < this.
            max_iterations: Hard cap on ADAPT steps (None = unlimited).
            max_iter: Max COBYLA iterations per ADAPT step.
            energy_tol: Early-stop tolerance for inner COBYLA.
            patience: Early-stop patience for inner COBYLA.
            window: Early-stop window for inner COBYLA.
            shots: -1 for analytic (statevector) observe, >0 for shot-based.
            seed: RNG seed for initial parameters.
            qpu_ids: Explicit MQPU IDs assigned to this ADAPT instance. The
                first is its primary QPU; additional IDs evaluate additive
                Hamiltonian chunks concurrently.
        """
        self.hamiltonian = hamiltonian
        self.num_qubits = int(num_qubits)
        self.gradient_threshold = float(gradient_threshold)
        self.eigenvalue_threshold = campaign_outer_energy_tolerance()
        self.max_iterations = max_iterations
        self.max_iter = int(max_iter)
        self.energy_tol = float(energy_tol)
        self.patience = int(patience)
        self.window = int(window)
        self.shots = int(shots)
        self.seed = seed
        self.qpu_ids = [int(qpu_id) for qpu_id in (qpu_ids or [0])]
        if len(set(self.qpu_ids)) != len(self.qpu_ids) or min(self.qpu_ids) < 0:
            raise ValueError(f"qpu_ids must be unique non-negative IDs: {self.qpu_ids}")
        self.num_h_gpus = len(self.qpu_ids)
        # Pre-split chunks of self.hamiltonian, supplied by the caller.  They
        # must be built by splitting the QISKIT operator: iterating a cudaq
        # SpinOperator and re-adding its terms drops the coefficients.
        self.sub_hamiltonians: Optional[List] = sub_hamiltonians
        if self.sub_hamiltonians is not None and len(self.sub_hamiltonians) < 2:
            self.sub_hamiltonians = None

        # Warm start: begin from an existing ansatz instead of an empty one, so
        # ADAPT keeps GROWING that ansatz rather than rebuilding from scratch.
        self.init_ops: List[Op] = list(init_ops) if init_ops else []
        self.init_params = (
            np.array(init_params, dtype=float)
            if init_params is not None and len(init_params)
            else np.array([], dtype=float)
        )
        if len(self.init_ops) != len(self.init_params):
            raise ValueError(
                f"init_ops ({len(self.init_ops)}) and init_params "
                f"({len(self.init_params)}) must have equal length"
            )

        # Build operator pool: Ry/Rz per qubit + RZZ on ALL pairs
        self._pool: List[Op] = self._build_pool()
        # Operators proven to commute with H have an exact zero ADAPT
        # derivative for every state. Remember only that boolean fact; caching
        # full commutator observables would trade the JIT leak for another
        # potentially large resident-memory cache.
        self._commuting_pool_ops: set[Op] = set()

        # State
        self.selected_ops: List[Op] = []
        self.params: np.ndarray = np.array([], dtype=float)
        self.energy_history: List[float] = []
        self.nfev: int = 0
        self.adapt_steps: int = 0

        # Metadata (mirroring CUDAQVQE fields used by Main.py)
        self.shots_final = shots
        self.stage_plan = [{"phi": 0}]
        self.stage_offsets = [0]
        self.stage_summaries: List[dict] = []
        self.use_adaptive_iterations = True
        self.max_epochs = max_iterations or 1000000
        self.checkpoint_manager = None
        self._checkpoint_outer_state: dict = {}

    # ------------------------------------------------------------------

    def configure_checkpoint(self, manager) -> None:
        """Enable automatic rolling checkpoints for this ADAPT run."""
        self.checkpoint_manager = manager
        manager.update_metadata(
            optimizer_class=type(self).__name__,
            num_qubits=self.num_qubits,
            shots=self.shots,
            max_iterations=self.max_iterations,
            cobyla_maxiter=self.max_iter,
        )

    def _save_adapt_checkpoint(
        self,
        params: np.ndarray,
        energy: float,
        *,
        phase: str,
        energy_history=None,
    ) -> None:
        if self.checkpoint_manager is None:
            return
        state = dict(self._checkpoint_outer_state)
        state.update({
            "kind": "adapt_vqe",
            "phase": phase,
            "selected_ops": self.selected_ops,
            "nfev": self.nfev,
            "adapt_steps": self.adapt_steps,
        })
        best_params = np.asarray(state.get("best_params", []), dtype=float)
        pending_best = np.asarray(state.get("pending_best_params", []), dtype=float)
        pending_energy = float(state.get("pending_best_energy", float("inf")))
        best_energy = float(state.get("best_energy", float("inf")))
        if pending_best.size and pending_energy < best_energy:
            best_params = pending_best
        if not best_params.size:
            best_params = np.asarray(params, dtype=float)
        self.checkpoint_manager.save(
            params,
            energy=float(energy),
            best_params=best_params,
            iteration=self.nfev,
            energy_history=(self.energy_history if energy_history is None else energy_history),
            state=state,
        )

    # ------------------------------------------------------------------

    def _build_pool(self) -> List[Op]:
        """Ry/Rz on each qubit + RZZ on ALL qubit pairs (full pool)."""
        pool: List[Op] = []
        for q in range(self.num_qubits):
            pool.append(("ry", q, None))
            pool.append(("rz", q, None))
        for i in range(self.num_qubits):
            for j in range(i + 1, self.num_qubits):
                pool.append(("rzz", i, j))
        return pool

    # ------------------------------------------------------------------

    def _expectation(self, result) -> float:
        if hasattr(result, "expectation_value"):
            return float(result.expectation_value)
        if hasattr(result, "expectation"):
            exp = result.expectation
            return float(exp() if callable(exp) else exp)
        return float(result)

    def _observe_chunk(
        self,
        kernel,
        sub_H,
        params: List[float],
        qpu_id: int,
        *,
        shots_count: Optional[int] = None,
    ) -> float:
        """Evaluate one Hamiltonian chunk on an explicit MQPU worker."""
        # COBYLA returns NumPy scalars. CUDA-Q's variadic kernel API can treat
        # those as zero-dimensional ndarrays, so convert every argument to a
        # native Python float before entering the runtime.
        param_args = [
            float(value)
            for value in np.asarray(params, dtype=float).reshape(-1)
        ]
        kwargs = {"qpu_id": int(qpu_id)}
        effective_shots = self.shots if shots_count is None else shots_count
        if effective_shots != -1:
            kwargs["shots_count"] = int(effective_shots)
        return self._expectation(
            cudaq.observe_async(kernel, sub_H, *param_args, **kwargs).get()
        )

    def _observe(self, kernel, params: List[float]) -> float:
        """
        Evaluate <H> for given kernel and params.

        With multiple assigned QPUs, the Hamiltonian is split into chunks and
        launched concurrently through explicit MQPU IDs. Chunk expectations
        are additive, so the sum equals the single-GPU value.
        """
        self.nfev += 1
        param_args = [
            float(value)
            for value in np.asarray(params, dtype=float).reshape(-1)
        ]

        if self.num_h_gpus > 1 and self.sub_hamiltonians is not None:
            kwargs = {} if self.shots == -1 else {"shots_count": self.shots}
            futures = [
                cudaq.observe_async(
                    kernel, sub_H, *param_args, qpu_id=qpu_id, **kwargs
                )
                for sub_H, qpu_id in zip(self.sub_hamiltonians, self.qpu_ids)
            ]
            return sum(self._expectation(future.get()) for future in futures)

        return self._observe_chunk(
            kernel, self.hamiltonian, param_args, self.qpu_ids[0]
        )

    def _candidate_gradient(self, kernel, op: Op) -> float:
        """
        Gradient of appending `op` to the current ansatz at theta=0,
        measured as the standard ADAPT commutator (i/2)[P, H].

        This is algebraically identical to the old two-point parameter-shift
        calculation but reuses `kernel`, the current ansatz.  The old path
        created one trial kernel per candidate and caused CUDA-Q's process-wide
        JIT cache to grow without bound.  For finite-shot runs we use twice the
        configured shots because the replaced parameter-shift estimator made
        two observations per candidate.
        """
        if op in self._commuting_pool_ops:
            return 0.0

        param_args = [
            float(value)
            for value in np.asarray(self.params, dtype=float).reshape(-1)
        ]
        gradient_shots = -1 if self.shots == -1 else 2 * self.shots

        if self.num_h_gpus > 1 and self.sub_hamiltonians is not None:
            work = []
            for sub_H, qpu_id in zip(self.sub_hamiltonians, self.qpu_ids):
                observable = _gradient_observable(sub_H, op)
                if observable.term_count:
                    work.append((observable, qpu_id))
            if not work:
                self._commuting_pool_ops.add(op)
                return 0.0

            self.nfev += 1
            kwargs = (
                {} if gradient_shots == -1
                else {"shots_count": gradient_shots}
            )
            futures = [
                cudaq.observe_async(
                    kernel,
                    observable,
                    *param_args,
                    qpu_id=qpu_id,
                    **kwargs,
                )
                for observable, qpu_id in work
            ]
            return abs(sum(
                self._expectation(future.get()) for future in futures
            ))

        observable = _gradient_observable(self.hamiltonian, op)
        if not observable.term_count:
            self._commuting_pool_ops.add(op)
            return 0.0
        self.nfev += 1
        return abs(self._observe_chunk(
            kernel,
            observable,
            param_args,
            self.qpu_ids[0],
            shots_count=gradient_shots,
        ))

    # ------------------------------------------------------------------

    def _cobyla_optimize(self, kernel, x0: np.ndarray) -> Tuple[np.ndarray, float]:
        """Run COBYLA on the current ansatz with early stopping (mirrors CUDAQVQE)."""
        class EarlyStop(Exception):
            pass

        energy_log: List[float] = []
        history: List[Tuple[float, np.ndarray]] = []
        pending_params = np.asarray(
            self._checkpoint_outer_state.get("pending_best_params", []), dtype=float
        )
        pending_energy = float(
            self._checkpoint_outer_state.get("pending_best_energy", float("inf"))
        )
        if pending_params.size == x0.size and np.isfinite(pending_energy):
            history.append((pending_energy, pending_params.copy()))
        no_improve_count = [0]

        def cost(params):
            e = self._observe(kernel, params.tolist())
            if is_gradient_probe():
                return float(e)
            energy_log.append(e)
            history.append((e, params.copy()))
            best_e, best_p = min(history, key=lambda item: item[0])
            self._checkpoint_outer_state["pending_best_energy"] = float(best_e)
            self._checkpoint_outer_state["pending_best_params"] = np.asarray(best_p, dtype=float)
            self._save_adapt_checkpoint(
                np.asarray(params, dtype=float),
                e,
                phase="inner",
                energy_history=self.energy_history + energy_log,
            )
            return e

        def callback(_xk):
            n = len(energy_log)
            if n < 2:
                return
            window = min(self.window, n - 1)
            recent = energy_log[-(window + 1):]
            diffs = [abs(recent[i] - recent[i - 1]) for i in range(1, len(recent))]
            best_improve = max(diffs) if diffs else float("inf")
            if best_improve < self.energy_tol:
                no_improve_count[0] += 1
            else:
                no_improve_count[0] = 0
            if energy_log:
                self._save_adapt_checkpoint(
                    np.asarray(_xk, dtype=float),
                    energy_log[-1],
                    phase="inner",
                    energy_history=self.energy_history + energy_log,
                )
            if no_improve_count[0] >= self.patience:
                raise EarlyStop()

        cost.reverse_problem = (kernel, self.hamiltonian)
        try:
            minimize(cost, x0, method=campaign_optimizer_name(),
                     options={"maxiter": self.max_iter},
                     callback=callback)
        except EarlyStop:
            pass

        if not history:
            return x0.copy(), float("inf")

        self.energy_history.extend(energy_log)
        best_e, best_p = min(history, key=lambda t: t[0])
        return np.array(best_p, dtype=float), float(best_e)

    # ------------------------------------------------------------------

    def run_vqe(self) -> Tuple[List[float], np.ndarray, object, List]:
        """
        Run ADAPT-VQE.

        Returns:
            energy_list: All energies observed during optimization.
            best_params: Best parameter vector found.
            kernel: Final CUDA-Q ansatz kernel.
            top_results: List of (energy, params) top-6 pairs.
        """
        np.random.seed(self.seed)
        # Warm start (if given) -- ADAPT then extends this ansatz instead of
        # starting empty.  Used by Sieve-ADAPT-VQE to grow a GLOBAL ansatz on top
        # of the block-local one, which is how cross-block operators enter.
        self.selected_ops = list(self.init_ops)
        self.params = self.init_params.copy()
        self.energy_history = []
        self.nfev = 0
        self.adapt_steps = 0

        best_energy = float("inf")
        best_params = np.array([], dtype=float)
        best_ops: List[Op] = []
        top_results: List[Tuple[float, np.ndarray]] = []
        prev_energy = float("inf")
        significant_best_energy = float("inf")
        step = 0
        no_improve = 0
        phase = "outer"

        resume = self.checkpoint_manager.load() if self.checkpoint_manager is not None else None
        if resume is not None and resume.get("state", {}).get("kind") == "adapt_vqe":
            saved = resume["state"]
            self.selected_ops = [
                (str(op[0]), int(op[1]), None if op[2] is None else int(op[2]))
                for op in saved.get("selected_ops", [])
            ]
            self.params = np.asarray(resume["params"], dtype=float)
            self.energy_history = list(resume.get("energy_history", []))
            self.nfev = int(saved.get("nfev", resume.get("iteration", 0)))
            self.adapt_steps = int(saved.get("adapt_steps", 0))
            best_energy = float(saved.get("best_energy", float("inf")))
            best_params = np.asarray(saved.get("best_params", []), dtype=float)
            best_ops = [
                (str(op[0]), int(op[1]), None if op[2] is None else int(op[2]))
                for op in saved.get("best_ops", [])
            ]
            prev_energy = float(saved.get("prev_energy", float("inf")))
            significant_best_energy = float(
                saved.get("significant_best_energy", float("inf"))
            )
            step = int(saved.get("step", self.adapt_steps))
            no_improve = int(saved.get("no_improve", 0))
            phase = str(saved.get("phase", "outer"))
            self._checkpoint_outer_state = dict(saved)
            print(
                f"[checkpoint] Resuming ADAPT at step {step + 1}, phase={phase}, "
                f"{len(self.params)} parameters from "
                f"{self.checkpoint_manager.checkpoint_path}"
            )
            if phase == "optimization_complete":
                completed_ops = best_ops if best_ops else self.selected_ops
                completed_params = (
                    best_params if best_params.size else np.asarray(resume["best_params"], dtype=float)
                )
                completed_kernel, _ = _make_adapt_kernel(self.num_qubits, completed_ops)
                completed_energy = best_energy if np.isfinite(best_energy) else float(resume["energy"])
                self.stage_summaries = list(saved.get("stage_summaries", []))
                print("[checkpoint] ADAPT optimization was complete; continuing result post-processing.")
                return (
                    self.energy_history,
                    completed_params,
                    completed_kernel,
                    [(completed_energy, completed_params)],
                )

        print(f"\n{'='*60}")
        print(f"ADAPT-VQE (COBYLA inner, gradient-threshold + eigenvalue-threshold outer)")
        print(f"{'='*60}")
        print(f"Qubits: {self.num_qubits}  |  Pool size: {len(self._pool)} (reuse allowed)")
        print(f"gradient_threshold: {self.gradient_threshold:.1e}  |  "
              f"eigenvalue_threshold: {self.eigenvalue_threshold:.1e}  |  "
              f"max_iterations: {self.max_iterations}")
        print(f"Initialization: |+>^n (Hadamard on all qubits)")
        print("Pool gradients: commutator observables on one reusable ansatz kernel "
              "(bounded JIT memory)")
        if self.shots != -1:
            print(
                f"Pool-gradient shot budget: {2 * self.shots} "
                f"(same total as two {self.shots}-shot parameter shifts)"
            )

        # Keep exactly one current-ansatz kernel through the outer loop.  A new
        # kernel is necessary only after an operator is selected, not for every
        # candidate in the pool.
        kernel, n_params = _make_adapt_kernel(
            self.num_qubits, self.selected_ops
        )

        while True:
            if self.max_iterations is not None and step >= self.max_iterations:
                print(f"\nADAPT stopped: max_iterations={self.max_iterations} reached")
                break

            if phase != "inner":
                # Compute gradient for every pool operator (reuse allowed — full pool each step)
                print(f"\n--- ADAPT step {step + 1}: evaluating {len(self._pool)} candidates ---")
                gradients = [
                    self._candidate_gradient(kernel, op) for op in self._pool
                ]
                if self._commuting_pool_ops:
                    print(
                        "  Exact commutation pruning: "
                        f"{len(self._commuting_pool_ops)}/{len(self._pool)} "
                        "candidates require no circuit execution"
                    )

                max_grad = max(gradients)
                best_op_idx = int(np.argmax(gradients))
                best_op = self._pool[best_op_idx]

                print(f"  Max gradient: {max_grad:.6e}  (op: {best_op})")

                # Outer stopping 1: gradient threshold (Grimsley et al.)
                if max_grad < self.gradient_threshold:
                    print(f"\nADAPT converged: max gradient {max_grad:.2e} < "
                          f"gradient_threshold {self.gradient_threshold:.2e}")
                    break

                # Append best operator (same op can appear multiple times)
                self.selected_ops.append(best_op)

                # Extend params: new op starts at 0
                self.params = np.append(self.params, 0.0)
                phase = "inner"
                self._checkpoint_outer_state.pop("pending_best_energy", None)
                self._checkpoint_outer_state.pop("pending_best_params", None)
            else:
                best_op = self.selected_ops[-1]
                print(f"\n--- Resuming COBYLA for ADAPT step {step + 1} ---")

            # The selected operator changes the circuit once per ADAPT step.
            # During an inner-phase resume the prebuilt kernel already matches
            # selected_ops and must not be compiled a second time.
            if phase != "inner" or n_params != len(self.selected_ops):
                kernel, n_params = _make_adapt_kernel(
                    self.num_qubits, self.selected_ops
                )

            print(f"  Appended op {best_op}. Ansatz size: {len(self.selected_ops)} ops")
            print(f"  Optimising {n_params} parameters with COBYLA ...")

            self._checkpoint_outer_state.update({
                "best_energy": best_energy,
                "best_params": best_params,
                "best_ops": best_ops,
                "prev_energy": prev_energy,
                "significant_best_energy": significant_best_energy,
                "step": step,
                "no_improve": no_improve,
            })
            self.params, energy = self._cobyla_optimize(kernel, self.params)
            phase = "outer"

            print(f"  Energy after step {step + 1}: {energy:.6f}")

            # Outer stopping 2: eigenvalue threshold (Qiskit AdaptVQE criterion)
            energy_change = abs(prev_energy - energy)
            if step > 0 and energy_change < self.eigenvalue_threshold:
                print(f"\nADAPT converged: energy change {energy_change:.2e} < "
                      f"eigenvalue_threshold {self.eigenvalue_threshold:.2e}")
                if energy < best_energy:
                    best_energy = energy
                    best_params = self.params.copy()
                    best_ops = list(self.selected_ops)
                top_results.append((energy, self.params.copy()))
                self.adapt_steps += 1
                break
            prev_energy = energy

            # Preserve the lowest sampled energy for the returned result, but
            # only reset outer patience after a change larger than energy_tol.
            # This prevents tiny shot-noise lows from keeping ADAPT alive.
            if energy < best_energy:
                best_energy = energy
                best_params = self.params.copy()
                best_ops = list(self.selected_ops)

            top_results.append((energy, self.params.copy()))
            self.adapt_steps += 1
            step += 1

            self._checkpoint_outer_state = {
                "best_energy": best_energy,
                "best_params": best_params,
                "best_ops": best_ops,
                "prev_energy": prev_energy,
                "significant_best_energy": significant_best_energy,
                "step": step,
                "no_improve": no_improve,
            }
            self._save_adapt_checkpoint(
                self.params,
                energy,
                phase="outer",
            )

        print(f"\n{'='*60}")
        print(f"ADAPT-VQE Complete")
        print(f"{'='*60}")
        print(f"ADAPT steps: {self.adapt_steps}")
        print(f"Total function evaluations: {self.nfev}")
        print(f"Final ansatz size: {len(self.selected_ops)} operators")
        print(f"Best energy: {best_energy:.6f}")
        print(f"{'='*60}\n")

        # A zero-gradient reference can converge before any COBYLA solve.
        # Return its actual finite energy instead of the untouched +inf sentinel.
        if not np.isfinite(best_energy):
            best_ops = list(self.selected_ops)
            best_params = self.params.copy()
            reference_kernel, _ = _make_adapt_kernel(self.num_qubits, best_ops)
            best_energy = self._observe(reference_kernel, best_params.tolist())
            if not np.isfinite(best_energy):
                raise RuntimeError("Reference-state energy is nonfinite")
            self.energy_history.append(best_energy)
            top_results.append((best_energy, best_params.copy()))

        if best_ops:
            best_kernel, _ = _make_adapt_kernel(self.num_qubits, best_ops)
        else:
            best_ops = list(self.selected_ops)
            best_kernel, _ = _make_adapt_kernel(self.num_qubits, best_ops)
            if not best_params.size:
                best_params = np.zeros(len(best_ops))

        n_best = len(best_ops)
        top_results_filtered = [(e, p) for e, p in top_results if len(p) == n_best]
        top_results_sorted = sorted(
            top_results_filtered if top_results_filtered else [(best_energy, best_params)],
            key=lambda x: x[0],
        )[:6]

        self.stage_summaries = [{
            "stage_index": 0,
            "phi": 0,
            "shots": self.shots,
            "reps": len(self.selected_ops),
            "entanglement": "full",
            "skip_unentangled_qubits": False,
            "iterations": self.nfev,
            "energy_min": best_energy,
            "energy_final": best_energy,
            "adaptive_iterations": True,
        }]

        self._checkpoint_outer_state = {
            "best_energy": best_energy,
            "best_params": best_params,
            "best_ops": best_ops,
            "prev_energy": prev_energy,
            "significant_best_energy": significant_best_energy,
            "step": step,
            "no_improve": no_improve,
            "stage_summaries": self.stage_summaries,
        }
        self._save_adapt_checkpoint(
            best_params,
            best_energy,
            phase="optimization_complete",
        )

        return self.energy_history, best_params, best_kernel, top_results_sorted
