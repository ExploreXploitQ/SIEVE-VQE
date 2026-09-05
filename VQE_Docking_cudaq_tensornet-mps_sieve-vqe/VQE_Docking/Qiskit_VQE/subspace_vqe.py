"""
Parallel Subspace VQE with GPU-Adaptive Execution.

This module implements a parameter-efficient VQE variant that optimizes parameters
in non-overlapping blocks, with automatic GPU detection and parallel optimization.

Key features:
- Non-overlapping block optimization with alternating offset patterns
- GPU-adaptive execution: sequential (1 GPU) or parallel (2+ GPUs)
- Alternating epoch offsets for comprehensive parameter space coverage
- ThreadPoolExecutor-based work queue for multi-GPU parallelization
- Three-level early stopping: block, global refinement, and epoch
- Optional L-BFGS-B gradient optimization with parameter-shift gradients
"""

from __future__ import annotations

import os
from typing import List, Tuple, Callable
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
import numpy as np
import cudaq
from scipy.optimize import minimize

from .efficientsu2 import efficient_su2_cudaq
from .graph_mincut import min_xfrac_partition, extract_block_hamiltonians

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False


class SubspaceVQE:
    """
    Parallel Subspace VQE optimizer with GPU-adaptive execution.

    Instead of optimizing all parameters simultaneously, this optimizer:
    1. Divides parameters into non-overlapping blocks
    2. Uses alternating offset patterns across epochs for comprehensive coverage
    3. Automatically detects GPUs and chooses execution mode:
       - 1 GPU: Sequential block optimization
       - 2+ GPUs: Parallel block optimization with work queue
    4. Optional global refinement after each epoch
    5. Three-level early stopping for efficient convergence
    """

    def __init__(
        self,
        hamiltonian,
        num_qubits: int,
        shots: int = 8192,
        max_epochs: int = 3,
        window_size: int = 2,
        block_maxiter: int = 30,
        global_refinement: bool = True,
        global_maxiter: int = 10,
        reps: int = 4,
        entanglement: str = "circular",
        su2_gates: tuple = ("ry", "rz"),
        energy_tol: float = 1e-4,
        patience: int = 10,
        block_patience: int | None = None,
        global_patience: int | None = None,
        epoch_patience: int | None = None,
        window: int = 20,
        seed: int = 0,
        enable_parallel: bool = True,
        max_parallel_blocks: int | None = None,
        force_sequential: bool = False,
        use_hamiltonian_blocking: bool = False,
        min_block_size: int = 1,
        use_gradient_optimizer: bool = False,
        total_budget: int | None = None,
        _mock_num_gpus: int | None = None,
        qiskit_hamiltonian=None,
        surplus_gpu_mode: str | None = None,
    ):
        """
        Initialize Subspace VQE optimizer.

        Args:
            hamiltonian: CUDA-Q spin operator
            num_qubits: Number of qubits in the system
            shots: Number of measurement shots (-1 for statevector)
            max_epochs: Maximum number of optimization epochs
            window_size: Number of qubits per optimization block
            block_maxiter: Max iterations per block optimization
            global_refinement: Whether to do global optimization after each epoch
            global_maxiter: Max iterations for global refinement
            reps: Ansatz repetition depth
            entanglement: Entanglement pattern for ansatz
            su2_gates: SU(2) gate sequence
            energy_tol: Energy improvement threshold for early stopping
            patience: Default patience for all levels (block, global, epoch)
            block_patience: Patience for block-level early stopping (defaults to patience)
            global_patience: Patience for global refinement early stopping (defaults to patience)
            epoch_patience: Patience for epoch-level early stopping (defaults to patience)
            window: Window size for smoothing energy improvements
            seed: Random seed for reproducibility
            enable_parallel: Enable parallel block optimization (True = auto-detect GPUs)
            max_parallel_blocks: Max number of parallel workers (None = use all GPUs)
            force_sequential: Force sequential mode even with multiple GPUs (for testing)
            use_hamiltonian_blocking: Use Hamiltonian-aware graph partitioning for blocks
            min_block_size: Minimum qubit count per block (for merging small communities)
            use_gradient_optimizer: Use L-BFGS-B with parameter-shift gradients (default: False/COBYLA)
            total_budget: When set, activates Option B (function-eval fair) mode: overrides
                block_maxiter = total_budget // num_blocks, max_epochs=1, global_refinement=False
                after graph partitioning determines num_blocks. Gives the same total circuit
                evaluations as baseline's max_iter COBYLA iterations.
            _mock_num_gpus: (Testing only) Override GPU count detection
            surplus_gpu_mode: How surplus QPUs are used: ``hamiltonian_terms``
                splits Pauli terms and keeps the full shot count per term;
                ``shots`` replicates the full Hamiltonian and divides one total
                shot budget. Defaults to VQE_SURPLUS_GPU_MODE or
                ``hamiltonian_terms``.
        """
        self.hamiltonian = hamiltonian
        self.num_qubits = int(num_qubits)
        self.shots = int(shots)
        self.max_epochs = int(max_epochs)
        self.window_size = int(window_size)
        self.block_maxiter = int(block_maxiter)
        self.global_refinement = bool(global_refinement)
        self.global_maxiter = int(global_maxiter)
        self.reps = int(reps)
        self.entanglement = entanglement
        self.su2_gates = tuple(su2_gates)
        self.energy_tol = float(energy_tol)
        # Support separate patience values for different levels
        self.patience = int(patience)  # Default patience
        self.block_patience = int(block_patience) if block_patience is not None else int(patience)
        self.global_patience = int(global_patience) if global_patience is not None else int(patience)
        self.epoch_patience = int(epoch_patience) if epoch_patience is not None else int(patience)
        self.window = int(window)
        self.seed = seed

        # Parallel execution settings
        self.enable_parallel = enable_parallel
        self.max_parallel_blocks = max_parallel_blocks
        self.force_sequential = force_sequential
        self._mock_num_gpus = _mock_num_gpus
        mode = (
            surplus_gpu_mode
            if surplus_gpu_mode is not None
            else os.environ.get("VQE_SURPLUS_GPU_MODE", "hamiltonian_terms")
        )
        self.surplus_gpu_mode = str(mode).strip().lower()
        if self.surplus_gpu_mode not in {"hamiltonian_terms", "shots"}:
            raise ValueError(
                "surplus_gpu_mode must be 'hamiltonian_terms' or 'shots', "
                f"got {mode!r}"
            )
        self.backend_hbatch = (
            os.environ.get("VQE_BACKEND_HBATCH", "0") == "1"
        )
        if self.backend_hbatch:
            backend_target = os.environ.get("VQE_CUDAQ_TARGET", "").strip()
            expected_mode = (
                "shots"
                if backend_target in {
                    "tensornet-mps-mqpu-shots", "tensornet-mps-mqpu"
                }
                else "hamiltonian_terms"
            )
            if self.surplus_gpu_mode != expected_mode:
                raise ValueError(
                    f"{backend_target or 'the selected backend'} requires "
                    f"VQE_SURPLUS_GPU_MODE={expected_mode}"
                )
        self._backend_hbatch_allocations: dict[int, List[int]] = {}

        # Hamiltonian-aware blocking settings
        self.use_hamiltonian_blocking = use_hamiltonian_blocking
        self.min_block_size = min_block_size
        self._hamiltonian_blocks_cache = None
        self.qiskit_hamiltonian = qiskit_hamiltonian

        # L-BFGS-B gradient optimizer settings
        self.use_gradient_optimizer = use_gradient_optimizer

        # Option B fair-comparison budget: total circuit evaluations = baseline's max_iter.
        # When set, block_maxiter / max_epochs / global_refinement are overridden in run_vqe()
        # after num_blocks is known: block_maxiter = total_budget // num_blocks, 1 epoch, no global.
        self.total_budget = int(total_budget) if total_budget is not None else None

        # Detect execution mode (parallel or sequential)
        self.use_parallel, self.num_parallel_workers = self._detect_execution_mode()

        # Thread safety: Lock for GPU operations (cudaq.observe)
        # NOTE: Lock is ONLY needed for debugging/testing sequential mode
        # In mqpu mode, CUDA-Q handles concurrent observe() calls across QPUs
        # In mgpu mode, we use sequential execution (no parallelism)
        # Therefore, the lock is NOT needed for production use
        self._gpu_lock = threading.Lock() if not self.use_parallel else None

        # Metadata
        self.execution_mode = "parallel" if self.use_parallel else "sequential"
        self.num_gpus_detected = self._get_gpu_count()

        # Build ansatz
        self.kernel, self.param_order, self.param_bounds = efficient_su2_cudaq(
            num_qubits=self.num_qubits,
            reps=self.reps,
            su2_gates=self.su2_gates,
            entanglement=self.entanglement,
            skip_unentangled_qubits=False,
        )
        self.num_params = len(self.param_order)

        # Compute parameter indices per qubit
        self._compute_qubit_param_mapping()

        # Tracking
        self.energy_history: List[float] = []
        self.iteration_results: List[Tuple[float, np.ndarray]] = []
        self.block_energies: List[dict] = []
        self.epoch_summaries: List[dict] = []
        self.nfev = 0  # Number of function evaluations
        # Per-block record proving which explicit MQPU workers handled each
        # additive Hamiltonian evaluation.
        self._block_hamiltonian_batch_trace: List[dict] = []
        self._block_phase_trace: List[dict] = []
        self._hbatch_trace_lock = threading.Lock()
        self.scaling_metrics: dict = {}
        self.checkpoint_manager = None
        self._checkpoint_epoch = 0

    def configure_checkpoint(self, manager) -> None:
        """Enable parent and per-block rolling checkpoints."""
        self.checkpoint_manager = manager
        manager.update_metadata(
            optimizer_class=type(self).__name__,
            num_qubits=self.num_qubits,
            num_params=self.num_params,
            shots=self.shots,
            max_epochs=self.max_epochs,
            block_maxiter=self.block_maxiter,
            global_maxiter=self.global_maxiter,
            surplus_gpu_mode=self.surplus_gpu_mode,
        )

    def _get_gpu_count(self) -> int:
        """Get actual GPU count for metadata."""
        if self._mock_num_gpus is not None:
            return self._mock_num_gpus
        try:
            return cudaq.num_available_gpus()
        except AttributeError:
            return 1

    def _detect_execution_mode(self) -> Tuple[bool, int]:
        """
        Detect available GPUs and determine execution mode.

        Returns:
            (use_parallel, num_workers):
                - use_parallel=False → sequential with offset alternation
                - use_parallel=True → parallel with num_workers threads
        """
        # Get GPU count
        num_gpus = self._get_gpu_count()

        # Override with mock if provided
        if self._mock_num_gpus is not None:
            print(f"[TEST MODE] Mocking {num_gpus} GPUs")

        # Determine mode
        if self.force_sequential or not self.enable_parallel:
            return False, 1

        if num_gpus <= 1:
            return False, 1  # Sequential with offset alternation
        else:
            # Multi-GPU parallel mode
            if self.max_parallel_blocks is not None:
                num_workers = min(num_gpus, self.max_parallel_blocks)
            else:
                num_workers = num_gpus
            print(f"Parallel SubspaceVQE: {num_workers} GPUs detected")
            return True, num_workers

    def _compute_qubit_param_mapping(self):
        """
        Compute which parameters belong to which qubits.

        Creates a mapping: qubit_index → list of parameter indices
        This is used to extract/update parameters for specific qubits.
        """
        self.qubit_to_params: dict[int, List[int]] = {q: [] for q in range(self.num_qubits)}

        for param_idx, (param_name, qubit, layer, gate_idx) in enumerate(self.param_order):
            self.qubit_to_params[qubit].append(param_idx)

        # Verify coverage
        for q in range(self.num_qubits):
            if not self.qubit_to_params[q]:
                raise ValueError(f"No parameters found for qubit {q}. Check ansatz construction.")

    def _get_block_param_indices(self, qubits: List[int]) -> List[int]:
        """Get all parameter indices for a block of qubits."""
        indices = []
        for q in qubits:
            indices.extend(self.qubit_to_params[q])
        return sorted(indices)

    def _parse_hamiltonian_terms(self):
        """
        Parse CUDA-Q SpinOperator to extract Pauli terms and coefficients.

        Returns:
            List of (pauli_string, coefficient) tuples
            Example: [("XZIY", 0.5), ("ZIII", -0.3), ...]
        """
        terms = []

        # Try to extract terms from CUDA-Q SpinOperator
        # The exact API depends on CUDA-Q version, so we try multiple approaches
        try:
            # Newer CUDA-Q API: iterate over terms
            for term in self.hamiltonian:
                # term should have .to_string() and coefficient
                pauli_str = str(term).strip()

                # Extract coefficient (usually format: "coeff * PAULI")
                if '*' in pauli_str:
                    coeff_str, pauli_part = pauli_str.split('*', 1)
                    coeff_clean = coeff_str.strip().replace('(', '').replace(')', '')

                    # Handle complex numbers (e.g., "0.625+0i" or "0.5-0.0i")
                    # For Hermitian Hamiltonians, imaginary part should be ~0
                    if '+' in coeff_clean or 'i' in coeff_clean or 'j' in coeff_clean:
                        # Parse as complex, then take real part
                        coeff_clean = coeff_clean.replace('i', 'j')  # Python uses 'j' for imaginary
                        try:
                            coeff_complex = complex(coeff_clean)
                            coeff = coeff_complex.real
                        except ValueError:
                            # If complex parsing fails, try extracting just the real part
                            if '+' in coeff_clean:
                                real_part = coeff_clean.split('+')[0]
                            elif '-' in coeff_clean and coeff_clean.count('-') > 1:
                                # Handle negative real part like "-0.5-0i"
                                parts = coeff_clean.split('-')
                                real_part = '-' + parts[1] if parts[0] == '' else parts[0]
                            else:
                                real_part = coeff_clean.replace('j', '').replace('i', '')
                            coeff = float(real_part)
                    else:
                        coeff = float(coeff_clean)

                    pauli = pauli_part.strip()
                else:
                    # Might be just the Pauli string
                    coeff = 1.0
                    pauli = pauli_str

                terms.append((pauli, coeff))
        except (TypeError, AttributeError) as e:
            # Fallback: try to access internal representation
            # This is CUDA-Q version-dependent, may need adjustment
            try:
                # Some versions expose .to_string() method
                if hasattr(self.hamiltonian, 'to_string'):
                    ham_str = self.hamiltonian.to_string()
                    # Parse string representation (format varies)
                    # This is a simplified parser, may need refinement
                    print(f"Warning: Using fallback Hamiltonian parser")
                    print(f"Hamiltonian string: {ham_str[:200]}...")  # Show first 200 chars

                    # For now, return empty to avoid errors
                    # User should check if NetworkX is working properly
                    return []
            except Exception as e2:
                print(f"Warning: Could not parse Hamiltonian: {e2}")
                return []
        except Exception as e:
            print(f"Warning: Unexpected error parsing Hamiltonian term: {e}")
            print(f"Term string: {pauli_str}")
            # Continue with other terms

        return terms

    def _construct_interaction_graph(self):
        """
        Build weighted graph from Hamiltonian interaction structure.

        Graph structure:
        - Vertices: qubits (0 to num_qubits-1)
        - Edges: qubit pairs that appear in multi-qubit Pauli terms
        - Weights: sum of |coefficients| for terms involving the pair

        Returns:
            NetworkX Graph object
        """
        import re

        if not NETWORKX_AVAILABLE:
            raise ImportError(
                "NetworkX is required for Hamiltonian-aware blocking. "
                "Install with: pip install networkx"
            )

        G = nx.Graph()

        # Add all qubits as nodes
        for q in range(self.num_qubits):
            G.add_node(q)

        # Parse Hamiltonian and add edges
        terms = self._parse_hamiltonian_terms()

        if not terms:
            print("Warning: No Hamiltonian terms parsed. Using geometric blocking fallback.")
            return G

        # Regex to extract qubit indices from Pauli operators
        # Matches patterns like X0, Y1, Z12, etc. (Pauli gate followed by digits)
        pauli_qubit_pattern = re.compile(r'([XYZ])(\d+)', re.IGNORECASE)

        for pauli_str, coeff in terms:
            # Find all (Pauli, qubit_index) matches in the term string
            # Example: "X0Y1Z2" → [('X', '0'), ('Y', '1'), ('Z', '2')]
            # Example: "X0 Y1" → [('X', '0'), ('Y', '1')]
            matches = pauli_qubit_pattern.findall(pauli_str)

            # Extract qubit indices (convert string digits to int)
            active_qubits = [int(qubit_str) for (pauli_char, qubit_str) in matches]

            # Add edges for all pairs in this term
            if len(active_qubits) >= 2:
                for i in range(len(active_qubits)):
                    for j in range(i + 1, len(active_qubits)):
                        qi, qj = active_qubits[i], active_qubits[j]

                        # Only add edges for valid qubit indices
                        if qi < self.num_qubits and qj < self.num_qubits:
                            if G.has_edge(qi, qj):
                                G[qi][qj]['weight'] += abs(coeff)
                            else:
                                G.add_edge(qi, qj, weight=abs(coeff))

        # Log graph statistics for debugging
        print(f"Hamiltonian graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        if G.number_of_edges() > 0:
            total_weight = sum(G[u][v]['weight'] for u, v in G.edges())
            print(f"Total edge weight: {total_weight:.4f}")

        return G

    def _partition_hamiltonian_graph(self):
        """
        Partition qubits into blocks using residue-aligned spectral min-cut.

        Uses min_xfrac_partition (Fiedler spectral ordering + DP) to find the
        contiguous partition that minimises severed Hamiltonian terms. Falls back
        to Louvain community detection if no Qiskit Hamiltonian is available.

        Returns:
            List[List[int]]: Qubit blocks
        """
        if self.qiskit_hamiltonian is not None:
            try:
                max_leaf = max(3, self.num_qubits // 2)
                blocks = min_xfrac_partition(
                    self.qiskit_hamiltonian,
                    max_leaf=max_leaf,
                    min_leaf=2,
                )
                blocks = [sorted(b) for b in blocks]
                print(f"Residue-aligned min-cut: {len(blocks)} blocks, "
                      f"sizes={[len(b) for b in blocks]}")
                return blocks
            except Exception as e:
                print(f"Warning: min_xfrac_partition failed ({e}). Falling back to Louvain.")

        # Fallback: Louvain community detection
        if not NETWORKX_AVAILABLE:
            print("Warning: NetworkX not available. Falling back to geometric blocks.")
            return self._generate_sliding_blocks(offset=0)

        G = self._construct_interaction_graph()

        if G.number_of_edges() == 0:
            print("Warning: Hamiltonian graph has no edges. Using linear blocks.")
            return self._generate_sliding_blocks(offset=0)

        try:
            communities = nx.community.louvain_communities(G, weight='weight', seed=self.seed)
        except AttributeError:
            print("Warning: Louvain algorithm not available. Using greedy modularity.")
            try:
                communities = nx.community.greedy_modularity_communities(G, weight='weight')
            except Exception as e:
                print(f"Warning: Graph partitioning failed ({e}). Using geometric blocks.")
                return self._generate_sliding_blocks(offset=0)

        blocks = [sorted(list(comm)) for comm in communities]
        blocks = self._merge_small_blocks(blocks)
        blocks.sort(key=lambda b: b[0])
        return blocks

    def _merge_small_blocks(self, blocks: List[List[int]]) -> List[List[int]]:
        """
        Merge blocks smaller than min_block_size with neighboring blocks.

        Args:
            blocks: List of qubit blocks

        Returns:
            Merged blocks
        """
        if not blocks:
            return blocks

        # Sort by first qubit
        blocks = sorted(blocks, key=lambda b: b[0] if b else 0)

        merged = []
        current_block = blocks[0].copy()

        for i in range(1, len(blocks)):
            if len(current_block) < self.min_block_size:
                # Merge with next block
                current_block.extend(blocks[i])
                current_block = sorted(current_block)
            else:
                # Current block is large enough, save it
                merged.append(current_block)
                current_block = blocks[i].copy()

        # Don't forget the last block
        merged.append(current_block)

        return merged

    # ------------------------------------------------------------------
    # Block-local ansatz helpers
    # ------------------------------------------------------------------

    def _build_block_local_model(self, blocks: List[List[int]]) -> None:
        """Build per-block local circuits and Hamiltonians for independent optimization."""
        from .cudaq import qiskit_sparsepauliop_to_cudaq_spin
        qiskit_sub_Hs = extract_block_hamiltonians(
            self.qiskit_hamiltonian, blocks, reindex=True
        )
        np.random.seed(self.seed)
        # Keep the Qiskit form: Hamiltonian splitting for H-batching must be done
        # on SparsePauliOp (explicit label+coeff pairs).  Splitting by iterating a
        # cudaq SpinOperator and re-adding terms yields an operator whose
        # expectation is 0 -- see _split_qiskit_terms.
        self._block_qiskit_hamiltonians: list = list(qiskit_sub_Hs)
        self._block_kernels: list = []
        self._block_cudaq_hamiltonians: list = []
        self._block_param_orders: List[list] = []
        self._block_params: List[np.ndarray] = []
        # Blocks are optimized concurrently (one thread per GPU); nfev is a
        # read-modify-write counter shared across those threads.
        self._nfev_lock = threading.Lock()
        # Cache of per-block Hamiltonian splits, keyed (block_idx, num_chunks),
        # so the term-wise split is not rebuilt on every COBYLA iteration.
        self._block_sub_H_cache: dict = {}
        # Diagnostic-only record of (block_idx, block_energy).  Kept separate
        # from energy_history, which must hold TOTALS only.
        self._block_energy_trace: List[Tuple[int, float]] = []
        # Set by _global_refinement while a surplus-GPU helper pool is alive, so
        # _evaluate_energy can honour use_hamiltonian_batching without threading
        # the executor through every intermediate signature.
        self._hbatch_executor: ThreadPoolExecutor | None = None
        self._hbatch_num_gpus: int = 1
        for block_qubits, qiskit_sub_H in zip(blocks, qiskit_sub_Hs):
            n_local = len(block_qubits)
            kernel_k, param_order_k, _ = efficient_su2_cudaq(
                num_qubits=n_local,
                reps=self.reps,
                su2_gates=self.su2_gates,
                entanglement=self.entanglement,
                skip_unentangled_qubits=False,
            )
            cudaq_H_k = qiskit_sparsepauliop_to_cudaq_spin(
                qiskit_sub_H, reverse_qubit_order=True
            )
            self._block_kernels.append(kernel_k)
            self._block_cudaq_hamiltonians.append(cudaq_H_k)
            self._block_param_orders.append(param_order_k)
            self._block_params.append(
                np.random.uniform(-np.pi, np.pi, len(param_order_k))
            )
        # ---- readout circuit for the product state ----
        # The block-local optimum is a PRODUCT state across blocks, but
        # self.kernel is the global EfficientSU2 whose CX chain crosses block
        # boundaries.  Measuring self.kernel with these parameters therefore
        # samples a DIFFERENT (entangled) state than the one whose energy was
        # reported -- on 1e2k that was -207.0 reported vs +88.9 measured.
        #
        # This kernel keeps the identical rotation layers but restricts the
        # entanglers to within-block links, so it IS the optimised product
        # state.  Rotation layout is unchanged, so the same theta vector drives
        # both circuits and self.param_order still applies.
        pairs = []
        for blk in blocks:
            for i in range(len(blk) - 1):
                pairs.append((blk[i], blk[i + 1]))
        self._block_local_kernel, _bl_order, _ = efficient_su2_cudaq(
            num_qubits=self.num_qubits, reps=self.reps,
            su2_gates=self.su2_gates, entanglement=pairs,
            skip_unentangled_qubits=False,
        )
        if len(_bl_order) != self.num_params:
            raise RuntimeError(
                f"block-local readout kernel has {len(_bl_order)} params but the "
                f"global circuit has {self.num_params}; parameter layouts differ")

        print(
            f"Block-local model: {len(blocks)} circuits, "
            f"params per block: {[len(o) for o in self._block_param_orders]}"
        )

    @staticmethod
    def _split_qiskit_terms(term_list, num_chunks: int) -> list:
        """
        Round-robin split of SparsePauliOp.to_list() into num_chunks slices.

        Round-robin (not contiguous) so each chunk gets an even mix of cheap
        (few-body) and expensive (many-body) Pauli strings.  Concatenating the
        chunks reproduces the original term list exactly.

        This MUST be done on the Qiskit operator: iterating a cudaq SpinOperator
        and re-adding its terms drops the coefficients (verified -- the re-added
        operator's expectation comes back 0.0), which is the bug in the
        pre-existing _split_hamiltonian.
        """
        items = list(term_list)
        n = max(1, min(int(num_chunks), len(items)))
        buckets: list[list] = [[] for _ in range(n)]
        for i, item in enumerate(items):
            buckets[i % n].append(item)
        return [b for b in buckets if b]

    def _get_block_sub_Hs(self, k: int, num_chunks: int) -> list:
        """Cached term-split of block k's local Hamiltonian into num_chunks pieces."""
        key = (k, num_chunks)
        cached = self._block_sub_H_cache.get(key)
        if cached is None:
            from qiskit.quantum_info import SparsePauliOp

            from .cudaq import qiskit_sparsepauliop_to_cudaq_spin
            chunks = self._split_qiskit_terms(
                self._block_qiskit_hamiltonians[k].to_list(), num_chunks
            )
            cached = [
                qiskit_sparsepauliop_to_cudaq_spin(
                    SparsePauliOp.from_list(c), reverse_qubit_order=True
                )
                for c in chunks
            ]
            self._block_sub_H_cache[key] = cached
        return cached

    def _observe_block_sub_H(
        self, k: int, sub_H, params_list: list, qpu_id: int
    ) -> float:
        """Evaluate one block-Hamiltonian chunk on an explicit MQPU worker."""
        kwargs = {"qpu_id": int(qpu_id)}
        if self.shots != -1:
            kwargs["shots_count"] = self.shots
        result = cudaq.observe_async(
            self._block_kernels[k], sub_H, *params_list, **kwargs
        ).get()
        if hasattr(result, "expectation_value"):
            return float(result.expectation_value)
        exp = result.expectation
        return float(exp() if callable(exp) else exp)

    @staticmethod
    def _balanced_shot_counts(total_shots: int, num_qpus: int) -> List[int]:
        """Split one statistical shot budget into non-empty QPU shards."""
        total_shots = int(total_shots)
        num_qpus = int(num_qpus)
        if total_shots <= 0:
            raise ValueError("shot sharding requires a positive total shot count")
        if num_qpus <= 0:
            raise ValueError("shot sharding requires at least one QPU")

        num_shards = min(total_shots, num_qpus)
        base, remainder = divmod(total_shots, num_shards)
        return [base + (1 if i < remainder else 0) for i in range(num_shards)]

    def _evaluate_block_energy_local(
        self,
        k: int,
        params_k: np.ndarray,
        qpu_ids: List[int] | None = None,
    ) -> float:
        """
        Energy of block k via its local k-qubit circuit and local Hamiltonian.

        ``hamiltonian_terms`` mode splits additive Pauli terms across QPUs and
        gives every subset the full ``self.shots`` statistical budget. ``shots``
        mode sends the full Hamiltonian to every QPU, divides one total shot
        budget, and returns the shot-weighted mean.
        """
        params_list = params_k.flatten().tolist()
        qpu_ids = list(qpu_ids) if qpu_ids else [0]

        if self.backend_hbatch:
            # Blocks are already distributed across their primary logical QPUs.
            # Submit the complete Hamiltonian once to that primary; the updated
            # backend uses CUDAQ_MPS_HBATCH_GROUPS to replicate the prepared MPS
            # and divide its Pauli terms among only this block's helper GPUs.
            return self._observe_block_sub_H(
                k, self._block_cudaq_hamiltonians[k], params_list, qpu_ids[0]
            )

        if (
            len(qpu_ids) > 1
            and self.surplus_gpu_mode == "shots"
            and self.shots > 0
        ):
            shot_counts = self._balanced_shot_counts(self.shots, len(qpu_ids))
            active_qpus = qpu_ids[:len(shot_counts)]
            futures = [
                cudaq.observe_async(
                    self._block_kernels[k],
                    self._block_cudaq_hamiltonians[k],
                    *params_list,
                    qpu_id=qpu_id,
                    shots_count=shots,
                )
                for qpu_id, shots in zip(active_qpus, shot_counts)
            ]
            weighted_total = 0.0
            for future, shots in zip(futures, shot_counts):
                result = future.get()
                if hasattr(result, "expectation_value"):
                    value = float(result.expectation_value)
                else:
                    exp = result.expectation
                    value = float(exp() if callable(exp) else exp)
                weighted_total += shots * value
            return weighted_total / sum(shot_counts)

        if len(qpu_ids) > 1:
            sub_Hs = self._get_block_sub_Hs(k, len(qpu_ids))
            if len(sub_Hs) > 1:
                kwargs = {} if self.shots == -1 else {"shots_count": self.shots}
                futures = [
                    cudaq.observe_async(
                        self._block_kernels[k], sub_H, *params_list,
                        qpu_id=qpu_id, **kwargs,
                    )
                    for sub_H, qpu_id in zip(sub_Hs, qpu_ids)
                ]
                total = 0.0
                for future in futures:
                    result = future.get()
                    if hasattr(result, "expectation_value"):
                        total += float(result.expectation_value)
                    else:
                        exp = result.expectation
                        total += float(exp() if callable(exp) else exp)
                return total

        return self._observe_block_sub_H(
            k, self._block_cudaq_hamiltonians[k], params_list, qpu_ids[0]
        )

    def _optimize_block_local(
        self,
        k: int,
        qpu_ids: List[int] | None = None,
    ) -> float:
        """
        COBYLA on block k's local params with its own k-qubit circuit and Hamiltonian.
        Updates self._block_params[k] in-place.  Returns best energy found.

        Safe to call concurrently for distinct k: the only shared mutable state is
        self.nfev (lock-guarded) and self.energy_history (atomic list.append).
        """
        assigned_qpus = list(qpu_ids or [0])
        block_wall_start = time.perf_counter()
        params_init = self._block_params[k].copy()
        energy_hist: List[float] = []
        evaluation_times_s: List[float] = []
        params_hist: List[np.ndarray] = []
        no_improve = 0
        checkpoint = None
        if self.checkpoint_manager is not None:
            checkpoint = self.checkpoint_manager.child(
                f"epoch_{self._checkpoint_epoch:04d}.block_{k:03d}",
                {"epoch": self._checkpoint_epoch, "block_index": k},
            )
            saved_checkpoint = checkpoint.load()
            if (
                saved_checkpoint is not None
                and saved_checkpoint.get("state", {}).get("kind") == "subspace_block"
                and len(saved_checkpoint["params"]) == len(params_init)
            ):
                params_init = np.asarray(saved_checkpoint["params"], dtype=float)
                saved_state = saved_checkpoint["state"]
                no_improve = int(saved_state.get("no_improve", 0))
                saved_best_params = np.asarray(
                    saved_state.get("best_params", saved_checkpoint["best_params"]), dtype=float
                )
                saved_best_energy = float(
                    saved_state.get("best_energy", saved_checkpoint["energy"])
                )
                if saved_best_params.size == params_init.size and np.isfinite(saved_best_energy):
                    params_hist.append(saved_best_params)
                    energy_hist.append(saved_best_energy)
                if saved_state.get("phase") == "block_complete":
                    self._block_params[k] = saved_best_params.copy()
                    print(f"      [checkpoint] Block {k + 1} already optimized; reusing it")
                    return saved_best_energy
                print(
                    f"      [checkpoint] Warm-restarting block {k + 1} from "
                    f"{len(params_init)} parameters"
                )

        def cost(x: np.ndarray) -> float:
            # The energy call waits for the backend result. Keep optimizer,
            # callback, and checkpoint work outside this latency measurement.
            evaluation_start = time.perf_counter()
            e = self._evaluate_block_energy_local(
                k, np.array(x, dtype=float), assigned_qpus
            )
            evaluation_times_s.append(time.perf_counter() - evaluation_start)
            with self._nfev_lock:
                self.nfev += 1
            energy_hist.append(e)
            params_hist.append(np.array(x, copy=True))
            if checkpoint is not None:
                best_idx = int(np.argmin(energy_hist))
                checkpoint.save(
                    x,
                    energy=e,
                    best_params=params_hist[best_idx],
                    iteration=len(energy_hist),
                    energy_history=energy_hist,
                    state={
                        "kind": "subspace_block",
                        "phase": "optimizing",
                        "epoch": self._checkpoint_epoch,
                        "block_index": k,
                        "best_energy": energy_hist[best_idx],
                        "best_params": params_hist[best_idx],
                        "no_improve": no_improve,
                    },
                )
            return e

        def callback(_xk):
            nonlocal no_improve
            n = len(energy_hist)
            if n < 2:
                return
            w = min(self.window, n - 1)
            recent = energy_hist[-(w + 1):]
            best_imp = max(abs(recent[i] - recent[i - 1]) for i in range(1, len(recent)))
            if best_imp < self.energy_tol:
                no_improve += 1
            else:
                no_improve = 0
            if checkpoint is not None and energy_hist:
                best_idx = int(np.argmin(energy_hist))
                checkpoint.save(
                    _xk,
                    energy=energy_hist[-1],
                    best_params=params_hist[best_idx],
                    iteration=len(energy_hist),
                    energy_history=energy_hist,
                    state={
                        "kind": "subspace_block",
                        "phase": "optimizing",
                        "epoch": self._checkpoint_epoch,
                        "block_index": k,
                        "best_energy": energy_hist[best_idx],
                        "best_params": params_hist[best_idx],
                        "no_improve": no_improve,
                    },
                )
            if no_improve >= self.block_patience:
                raise SubspaceVQE.EarlyStop()

        try:
            result = minimize(
                cost, params_init, method="COBYLA",
                options={"maxiter": self.block_maxiter, "disp": False},
                callback=callback,
            )
            best_params_k = np.array(result.x, dtype=float)
            best_energy = float(result.fun)
        except SubspaceVQE.EarlyStop:
            if energy_hist:
                bi = int(np.argmin(energy_hist))
                best_params_k = params_hist[bi]
                best_energy = energy_hist[bi]
                print(f"      Early stop (COBYLA) at {len(energy_hist)} iters "
                      f"(ΔE < {self.energy_tol:.2e})")
            else:
                best_params_k = params_init
                best_energy = self._evaluate_block_energy_local(
                    k, params_init, assigned_qpus
                )

        if energy_hist:
            bi = int(np.argmin(energy_hist))
            if energy_hist[bi] < best_energy:
                best_params_k = params_hist[bi]
                best_energy = energy_hist[bi]

        self._block_params[k] = best_params_k
        if checkpoint is not None:
            checkpoint.save(
                best_params_k,
                energy=best_energy,
                best_params=best_params_k,
                iteration=len(energy_hist),
                energy_history=energy_hist,
                state={
                    "kind": "subspace_block",
                    "phase": "block_complete",
                    "epoch": self._checkpoint_epoch,
                    "block_index": k,
                    "best_energy": best_energy,
                    "best_params": best_params_k,
                    "no_improve": no_improve,
                },
            )
        term_count = len(self._block_qiskit_hamiltonians[k].to_list())
        backend_target = os.environ.get("VQE_CUDAQ_TARGET", "").strip()
        assigned_qpus = list(assigned_qpus)
        if self.backend_hbatch and backend_target in {
            "tensornet-mps-mqpu-shots", "tensornet-mps-mqpu"
        }:
            # The shots backend submits the full diagonal Hamiltonian once,
            # then divides one fixed statistical budget across every physical
            # GPU in this block's backend group.  Record that real backend
            # behavior rather than mislabelling it as Hamiltonian-term
            # partitioning.
            shot_counts = self._balanced_shot_counts(
                self.shots, len(assigned_qpus)
            ) if self.shots > 0 else []
            assigned_qpus = assigned_qpus[:len(shot_counts)]
            parallel_mode = "backend_shot_sharding"
            actual_chunks = 1
            terms_per_qpu = [term_count] * len(assigned_qpus)
        elif self.backend_hbatch:
            parallel_mode = "backend_hamiltonian_terms"
            actual_chunks = len(assigned_qpus)
            base, remainder = divmod(term_count, actual_chunks)
            terms_per_qpu = [
                base + (1 if index < remainder else 0)
                for index in range(actual_chunks)
            ]
            shot_counts = (
                [self.shots] * actual_chunks if self.shots > 0 else []
            )
        elif (
            len(assigned_qpus) > 1
            and self.surplus_gpu_mode == "shots"
            and self.shots > 0
        ):
            shot_counts = self._balanced_shot_counts(
                self.shots, len(assigned_qpus)
            )
            parallel_mode = "shot_sharding"
            actual_chunks = 1
            terms_per_qpu = [term_count] * len(shot_counts)
        elif len(assigned_qpus) > 1:
            term_chunks = self._split_qiskit_terms(
                self._block_qiskit_hamiltonians[k].to_list(),
                len(assigned_qpus),
            )
            shot_counts = (
                [self.shots] * len(term_chunks) if self.shots > 0 else []
            )
            parallel_mode = "hamiltonian_terms"
            actual_chunks = len(term_chunks)
            terms_per_qpu = [len(chunk) for chunk in term_chunks]
        else:
            shot_counts = [self.shots] if self.shots > 0 else []
            parallel_mode = "single_qpu"
            actual_chunks = 1
            terms_per_qpu = [term_count]
        block_wall_time_s = time.perf_counter() - block_wall_start
        block_iterations = len(energy_hist)
        parameter_count = len(params_init)
        cobyla_minimum_maxfun = parameter_count + 2
        effective_maxfun = max(self.block_maxiter, cobyla_minimum_maxfun)
        with self._hbatch_trace_lock:
            self._block_hamiltonian_batch_trace.append({
                "block": int(k),
                "block_qubits": [
                    int(q) for q in self._hamiltonian_blocks_cache[k]
                ],
                "block_qubit_count": int(
                    len(self._hamiltonian_blocks_cache[k])
                ),
                "qpu_ids": [int(qpu) for qpu in assigned_qpus],
                "backend_physical_workers": int(len(assigned_qpus)),
                "parallel_mode": parallel_mode,
                "hamiltonian_chunks": int(actual_chunks),
                "hamiltonian_term_count": int(term_count),
                "hamiltonian_terms_per_qpu": [
                    int(count) for count in terms_per_qpu
                ],
                "shots_per_qpu": [int(shots) for shots in shot_counts],
                "shot_budget_split": (
                    parallel_mode in {"shot_sharding", "backend_shot_sharding"}
                    and len(shot_counts) > 1
                ),
                "statistical_shots_per_term": (
                    int(self.shots) if self.shots > 0 else None
                ),
                "aggregate_qpu_shots": (
                    int(sum(shot_counts)) if shot_counts else None
                ),
                "parameter_count": int(parameter_count),
                "requested_maxfun": int(self.block_maxiter),
                "cobyla_minimum_maxfun": int(cobyla_minimum_maxfun),
                "effective_maxfun": int(effective_maxfun),
                "scipy_adjusted_maxfun": bool(
                    self.block_maxiter < cobyla_minimum_maxfun
                ),
                "energy": float(best_energy),
                "nfev": int(block_iterations),
                "iterations": int(block_iterations),
                "evaluation_times_s": evaluation_times_s,
                "energy_evaluation_count": len(evaluation_times_s),
                "energy_evaluation_total_s": float(sum(evaluation_times_s)),
                "average_energy_evaluation_time_s": (
                    float(sum(evaluation_times_s) / len(evaluation_times_s))
                    if evaluation_times_s else None
                ),
                "wall_time_s": float(block_wall_time_s),
                "seconds_per_objective_evaluation": (
                    float(block_wall_time_s / block_iterations)
                    if block_iterations else None
                ),
                "seconds_per_iteration": (
                    float(block_wall_time_s / block_iterations)
                    if block_iterations else None
                ),
            })
        # Per-block energies must NOT go into self.energy_history: that list is
        # written out as the run's energy trace, and a single block's energy is
        # not a total.  Mixing them in made the recorded minimum fall BELOW the
        # true ground state (1e2k: -711.7 recorded vs -655.0 exact).  The caller
        # appends the summed total instead.
        self._block_energy_trace.append((k, best_energy))
        return best_energy

    def _assemble_global_params_from_blocks(self, blocks: List[List[int]]) -> np.ndarray:
        """
        Map per-block local rotation params into the global EfficientSU2 param vector.
        Used to initialize global refinement from block-local optima.
        Cross-block params (not covered by any block) are randomised.
        """
        global_lookup: dict = {}
        for gp_idx, (_, gq, gl, gg) in enumerate(self.param_order):
            global_lookup[(gq, gl, gg)] = gp_idx
        np.random.seed(self.seed)
        theta_global = np.random.uniform(-np.pi, np.pi, self.num_params)
        for k, block_qubits in enumerate(blocks):
            for lp_idx, (_, lq, layer, gate_idx) in enumerate(self._block_param_orders[k]):
                gp_idx = global_lookup.get((block_qubits[lq], layer, gate_idx))
                if gp_idx is not None:
                    theta_global[gp_idx] = self._block_params[k][lp_idx]
        return theta_global

    # ------------------------------------------------------------------

    def _evaluate_energy(self, params: np.ndarray, qpu_id: int | None = None, use_hamiltonian_batching: bool = False) -> float:
        """
        Evaluate energy for given parameter vector.

        Thread-safety:
        - mqpu mode (parallel): Uses qpu_id for explicit GPU assignment (no lock)
        - mgpu/sequential mode: Lock protects sequential execution (if enabled)

        Args:
            params: Parameter vector
            qpu_id: GPU ID for mqpu mode (None for sequential/automatic)
            use_hamiltonian_batching: If True and multiple GPUs available, distribute
                Hamiltonian terms across GPUs for parallel evaluation (used in global refinement)
        """
        params_list = params.flatten().tolist()

        # Use lock only in sequential mode (mgpu or force_sequential)
        # In mqpu parallel mode, each thread uses explicit qpu_id
        if self._gpu_lock is not None:
            self._gpu_lock.acquire()

        try:
            # Three execution modes:
            # 1. Hamiltonian batching: Distribute Hamiltonian terms across GPUs (global refinement)
            # 2. Block parallelization: Assign specific block to specific GPU (block optimization)
            # 3. Sequential: Standard single-GPU execution (fallback)

            # Legacy helper-pool fallback. The active block-local path below
            # uses disjoint explicit MQPU IDs instead.
            if (use_hamiltonian_batching
                    and self._hbatch_executor is not None
                    and self._hbatch_num_gpus > 1):
                energy = self._evaluate_energy_hbatch(
                    params, self._hbatch_num_gpus, self._hbatch_executor
                )
                self.nfev += 1
                return energy

            if qpu_id is not None:
                kwargs = {"qpu_id": int(qpu_id)}
                if self.shots != -1:
                    kwargs["shots_count"] = self.shots
                obs_result = cudaq.observe_async(
                    self.kernel, self.hamiltonian, *params_list, **kwargs
                ).get()
            elif self.shots == -1:
                obs_result = cudaq.observe(self.kernel, self.hamiltonian, *params_list)
            else:
                obs_result = cudaq.observe(
                    self.kernel, self.hamiltonian, *params_list, shots_count=self.shots
                )

            # Extract energy
            if hasattr(obs_result, "expectation_value"):
                energy = float(obs_result.expectation_value)
            elif hasattr(obs_result, "expectation"):
                exp_attr = getattr(obs_result, "expectation")
                energy = float(exp_attr() if callable(exp_attr) else exp_attr)
            elif hasattr(obs_result, "energy"):
                energy = float(obs_result.energy)
            else:
                energy = float(obs_result)

            self.nfev += 1
            return energy
        finally:
            if self._gpu_lock is not None:
                self._gpu_lock.release()

    class EarlyStop(Exception):
        """Internal sentinel exception for early stopping."""

    def _compute_block_gradient(
        self,
        theta_full: np.ndarray,
        block_param_indices: List[int],
        qpu_id: int | None = None,
    ) -> np.ndarray:
        """
        Compute gradient for block parameters using parameter-shift rule.

        Only computes gradients for the parameters in the block, keeping others fixed.

        Args:
            theta_full: Full parameter vector
            block_param_indices: Indices of parameters to compute gradients for
            qpu_id: GPU ID for mqpu mode (None for sequential/automatic)

        Returns:
            gradient: Gradient vector for block parameters only
        """
        n_block_params = len(block_param_indices)
        gradient = np.zeros(n_block_params, dtype=float)
        shift = np.pi / 2

        for i, param_idx in enumerate(block_param_indices):
            # Forward shift
            params_plus = theta_full.copy()
            params_plus[param_idx] += shift
            energy_plus = self._evaluate_energy(params_plus, qpu_id=qpu_id)

            # Backward shift
            params_minus = theta_full.copy()
            params_minus[param_idx] -= shift
            energy_minus = self._evaluate_energy(params_minus, qpu_id=qpu_id)

            # Parameter-shift gradient
            gradient[i] = (energy_plus - energy_minus) / 2.0

        return gradient

    # ------------------------------------------------------------------
    # Intra-block Hamiltonian batching helpers
    # ------------------------------------------------------------------

    def _allocate_block_qpus(self, blocks: List[List[int]]) -> dict[int, List[int]]:
        """Assign disjoint MQPU workers using the reference block-first policy.

        If every block fits concurrently, each gets one primary QPU and surplus
        QPUs are distributed in balanced rounds, prioritizing larger and
        term-heavier blocks. The selected ``surplus_gpu_mode`` decides whether
        those QPUs receive Hamiltonian-term subsets or shot shards. If blocks
        outnumber QPUs, return an empty mapping so the caller uses a dynamic QPU
        queue; this avoids permanently pinning a long block behind another one.
        """
        if not blocks:
            return {}
        total_qpus = max(1, int(self.num_gpus_detected))
        if len(blocks) > total_qpus:
            return {}

        allocations = {i: [i] for i in range(len(blocks))}

        def term_count(block_index: int) -> int:
            if hasattr(self, "_block_qiskit_hamiltonians"):
                return len(self._block_qiskit_hamiltonians[block_index].to_list())
            return 0

        # Estimate each block's divisible measurement work from both circuit
        # width and Hamiltonian size. Give every block its primary first, then
        # assign each helper to a block with the fewest workers. Estimated work
        # breaks ties only, so useful worker counts stay equal (or differ by at
        # most one) instead of repeatedly favoring the largest block.
        term_counts = {
            index: max(1, term_count(index)) for index in range(len(blocks))
        }
        work = {
            index: max(1, len(blocks[index])) * term_counts[index]
            for index in range(len(blocks))
        }
        for qpu_id in range(len(blocks), total_qpus):
            eligible = [
                index for index in range(len(blocks))
                if len(allocations[index]) < term_counts[index]
            ]
            if not eligible:
                break
            fewest_workers = min(
                len(allocations[index]) for index in eligible
            )
            fairness_pool = [
                index for index in eligible
                if len(allocations[index]) == fewest_workers
            ]
            selected = max(
                fairness_pool,
                key=lambda index: (
                    work[index],
                    len(blocks[index]),
                    term_counts[index],
                    -index,
                ),
            )
            allocations[selected].append(qpu_id)
        return allocations

    def _configure_backend_hbatch_groups(
        self, blocks: List[List[int]]
    ) -> dict[int, List[int]]:
        """Publish disjoint block-first GPU groups before any block executes.

        The first GPU in each group is a CUDA-Q logical-QPU primary. Remaining
        GPUs are invisible to the Python Hamiltonian scheduler and are consumed
        only by that primary's persistent tensornet-mps-mqpu workers.
        """
        allocations = self._allocate_block_qpus(blocks)
        primary_count = max(1, min(len(blocks), self.num_gpus_detected))
        if not allocations:
            allocations = {index: [index] for index in range(primary_count)}

        groups = [allocations[index] for index in sorted(allocations)]
        flattened = [gpu for group in groups for gpu in group]
        if len(flattened) != len(set(flattened)):
            raise RuntimeError("backend Hamiltonian-batch GPU groups overlap")
        if any(group[0] != index for index, group in enumerate(groups)):
            raise RuntimeError(
                "backend Hamiltonian-batch groups must start with dense primary QPUs"
            )

        target_qpus = int(cudaq.get_target().num_qpus())
        if target_qpus < primary_count:
            raise RuntimeError(
                f"tensornet-mps-mqpu exposes {target_qpus} logical QPU(s), "
                f"but {primary_count} parallel block primaries are required; "
                "rerun setup_local_cudaq.sh and launch through VQE_Docking/run.sh"
            )

        specification = ";".join(
            ",".join(str(gpu) for gpu in group) for group in groups
        )
        os.environ["CUDAQ_MPS_HBATCH_GROUPS"] = specification
        self._backend_hbatch_allocations = allocations
        print(
            "  Hierarchical GPU groups (blocks -> backend H-batch): "
            + " | ".join(
                f"QPU {group[0]}=[{','.join(map(str, group))}]"
                for group in groups
            )
        )
        return allocations

    def _compute_gpu_assignment(self, blocks: List[List[int]]) -> dict[int, List[int]]:
        """Compatibility alias for the reference QPU allocator."""
        return self._allocate_block_qpus(blocks)

    def _compute_gpu_budget(self, blocks: List[List[int]]) -> dict:
        """Return the number of MQPU workers assigned to each block."""
        assignment = self._allocate_block_qpus(blocks)
        return {
            block_idx: len(qpu_ids)
            for block_idx, qpu_ids in assignment.items()
        }

    def _split_hamiltonian(self, num_chunks: int):
        """Coefficient-preserving CUDA-Q Hamiltonian partition."""
        chunks = max(1, min(int(num_chunks), self.hamiltonian.term_count))
        return self.hamiltonian.distribute_terms(chunks)

    def _observe_sub_H(self, sub_H, params_list: list) -> float:
        """
        Evaluate <sub_H> for the current circuit parameters.
        Called from block or helper threads — no lock, each thread owns its
        simulator instance (thread_local in the C++ backend).
        """
        if self.shots == -1:
            result = cudaq.observe(self.kernel, sub_H, *params_list)
        else:
            result = cudaq.observe(self.kernel, sub_H, *params_list,
                                   shots_count=self.shots)
        return result.expectation()

    def _evaluate_energy_hbatch(
        self, params: np.ndarray, num_h_gpus: int, helper_executor: ThreadPoolExecutor
    ) -> float:
        """Evaluate coefficient-preserving chunks on explicit MQPU workers."""
        params_list = params.flatten().tolist()
        sub_Hs = self._split_hamiltonian(num_h_gpus)
        shot_kwargs = {} if self.shots == -1 else {"shots_count": self.shots}
        futures = [
            cudaq.observe_async(
                self.kernel, sub_H, *params_list,
                qpu_id=qpu_id, **shot_kwargs,
            )
            for qpu_id, sub_H in enumerate(sub_Hs)
        ]
        total = 0.0
        for future in futures:
            result = future.get()
            if hasattr(result, "expectation_value"):
                total += float(result.expectation_value)
            else:
                exp = result.expectation
                total += float(exp() if callable(exp) else exp)
        return total

    # ------------------------------------------------------------------

    def _optimize_block(
        self,
        theta_full: np.ndarray,
        qubits: List[int],
        maxiter: int,
        qpu_id: int | None = None,
        num_h_gpus: int = 1,
        helper_executor: ThreadPoolExecutor | None = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Optimize parameters for a specific block of qubits with early stopping.

        Supports two optimization methods:
        - COBYLA (default): Derivative-free optimization
        - L-BFGS-B (use_gradient_optimizer=True): Gradient-based with parameter-shift rule

        Args:
            theta_full: Full parameter vector (all qubits)
            qubits: List of qubit indices for this block
            maxiter: Max iterations for this block
            qpu_id: GPU ID for parallel execution (None for sequential)

        Returns:
            theta_optimized: Updated full parameter vector with best parameters
            energy: Best (lowest) energy after optimization
        """
        # Get parameter indices for this block
        block_param_indices = self._get_block_param_indices(qubits)

        # Extract block parameters
        theta_block = theta_full[block_param_indices]

        # Early stopping state and parameter tracking
        block_energy_history = []
        block_params_history = []
        no_improve_count = 0

        # Cost function: only optimize block parameters, fix others
        use_hbatch = (num_h_gpus > 1 and helper_executor is not None)

        def cost_func_block(theta_b):
            theta_temp = theta_full.copy()
            theta_temp[block_param_indices] = theta_b
            if use_hbatch:
                energy = self._evaluate_energy_hbatch(theta_temp, num_h_gpus, helper_executor)
            else:
                energy = self._evaluate_energy(theta_temp, qpu_id=qpu_id)
            block_energy_history.append(energy)
            block_params_history.append(theta_b.copy())
            return energy

        # Gradient function for L-BFGS-B: compute gradients for block parameters only
        def gradient_func_block(theta_b):
            theta_temp = theta_full.copy()
            theta_temp[block_param_indices] = theta_b
            gradient = self._compute_block_gradient(theta_temp, block_param_indices, qpu_id=qpu_id)
            return gradient

        # Early stopping callback
        def callback(_xk):
            nonlocal no_improve_count
            n = len(block_energy_history)
            if n < 2:
                return

            # Check recent window of energies
            window_size = min(self.window, n - 1)
            recent = block_energy_history[-(window_size + 1):]
            diffs = [abs(recent[i] - recent[i - 1]) for i in range(1, len(recent))]
            best_recent_improve = max(diffs) if diffs else float("inf")

            # Energy convergence check
            converged = best_recent_improve < self.energy_tol

            if converged:
                no_improve_count += 1
            else:
                no_improve_count = 0

            # Stop if patience exhausted
            if no_improve_count >= self.block_patience:
                raise SubspaceVQE.EarlyStop()

        # Choose optimization method
        if self.use_gradient_optimizer:
            # L-BFGS-B with parameter-shift gradients
            # Derive tolerances from energy_tol (consistent with CUDAQVQE)
            optimizer_method = "L-BFGS-B"
            optimizer_options = {
                "maxiter": maxiter,
                "ftol": self.energy_tol,           # Function tolerance = energy_tol
                "gtol": self.energy_tol * 0.1,    # Gradient tolerance = 10% of energy_tol
                "disp": False,
            }
            jac = gradient_func_block
            # Parameter bounds for L-BFGS-B (unbounded by default)
            bounds = None
        else:
            # COBYLA (derivative-free)
            optimizer_method = "COBYLA"
            optimizer_options = {"maxiter": maxiter, "disp": False}
            jac = None
            bounds = None

        # Optimize with early stopping
        try:
            result = minimize(
                cost_func_block,
                theta_block,
                method=optimizer_method,
                jac=jac,
                bounds=bounds,
                options=optimizer_options,
                callback=callback,
            )
            theta_optimized = theta_full.copy()
            theta_optimized[block_param_indices] = result.x
            final_energy = float(result.fun)
        except SubspaceVQE.EarlyStop:
            # Early stop triggered - use best result from history
            best_idx = int(np.argmin(block_energy_history))
            best_block_params = block_params_history[best_idx]
            theta_optimized = theta_full.copy()
            theta_optimized[block_param_indices] = best_block_params
            final_energy = block_energy_history[best_idx]
            method_name = "L-BFGS-B" if self.use_gradient_optimizer else "COBYLA"
            print(f"      Early stop ({method_name}) at {len(block_energy_history)} iters (ΔE < {self.energy_tol:.2e})")

        # Ensure we return the best parameters seen during optimization
        if block_energy_history:
            best_idx = int(np.argmin(block_energy_history))
            if block_energy_history[best_idx] < final_energy:
                best_block_params = block_params_history[best_idx]
                theta_optimized = theta_full.copy()
                theta_optimized[block_param_indices] = best_block_params
                final_energy = block_energy_history[best_idx]

        return theta_optimized, final_energy

    def _parallel_block_optimization(
        self,
        theta_init: np.ndarray,
        blocks: List[List[int]],
    ) -> Tuple[np.ndarray, List[float]]:
        """
        Optimize multiple blocks in parallel using ThreadPoolExecutor.

        Uses round-robin QPU assignment to distribute work across GPUs.

        Args:
            theta_init: Starting parameter vector
            blocks: List of qubit blocks

        Returns:
            theta_final: Updated parameters
            energies: Energy after each block
        """
        num_blocks = len(blocks)
        num_workers = self.num_parallel_workers

        # Allocate GPUs: base 1 per block, extras to largest blocks for H-batching
        gpu_budget = self._compute_gpu_budget(blocks)
        total_gpus = self.num_gpus_detected
        h_batch_blocks = {i: n for i, n in gpu_budget.items() if n > 1}
        if h_batch_blocks:
            details = ", ".join(
                f"block {i}({len(blocks[i])}q)×{n}GPU" for i, n in sorted(h_batch_blocks.items())
            )
            print(f"  Parallel scan: {num_blocks} blocks on {num_workers} primary GPUs "
                  f"+ {total_gpus - num_workers} H-batch GPUs [{details}]")
        else:
            print(f"  Parallel scan: {num_blocks} blocks on {num_workers} GPUs")

        # Create one persistent ThreadPoolExecutor per block that needs H-batching.
        # Persistent (not per-iteration) so worker threads keep their GPU assignment
        # across all COBYLA iterations of this scan.
        helper_executors: dict[int, ThreadPoolExecutor] = {
            i: ThreadPoolExecutor(max_workers=n - 1)
            for i, n in gpu_budget.items() if n > 1
        }

        block_results = {}
        results_lock = threading.Lock()

        def optimize_block_worker(block_idx: int, block_qubits: List[int]):
            """Worker: optimize one block, with optional H-batch for largest blocks."""
            qpu_id = block_idx % num_workers
            num_h = gpu_budget[block_idx]
            helper_ex = helper_executors.get(block_idx)

            theta_opt, energy = self._optimize_block(
                theta_init,
                block_qubits,
                self.block_maxiter,
                qpu_id=qpu_id,
                num_h_gpus=num_h,
                helper_executor=helper_ex,
            )

            return block_idx, theta_opt, energy

        # Execute all blocks in parallel
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(optimize_block_worker, idx, block): idx
                for idx, block in enumerate(blocks)
            }

            for future in as_completed(futures):
                block_idx, theta_opt, energy = future.result()
                qpu_id = block_idx % num_workers
                num_h = gpu_budget[block_idx]
                h_tag = f"+{num_h-1}H" if num_h > 1 else ""
                with results_lock:
                    block_results[block_idx] = (theta_opt, energy)
                print(f"    Block {block_idx+1}/{num_blocks} {blocks[block_idx]} "
                      f"[GPU {qpu_id}{h_tag}]: E = {energy:.6f}")

        # Shut down helper executors (threads keep GPU assignments until shutdown)
        for ex in helper_executors.values():
            ex.shutdown(wait=True)

        # Reconstruct sequential updates (apply block updates in order)
        theta_current = theta_init.copy()
        energies = []

        for i in range(num_blocks):
            theta_opt, energy = block_results[i]
            block_param_indices = self._get_block_param_indices(blocks[i])
            theta_current[block_param_indices] = theta_opt[block_param_indices]
            energies.append(energy)
            self.energy_history.append(energy)

        return theta_current, energies

    def _generate_sliding_blocks(self, offset: int = 0) -> List[List[int]]:
        """
        Generate non-overlapping blocks with configurable offset.

        Args:
            offset: Starting position offset (0 or 1 for alternation)

        Examples:
            7 qubits, window_size=2:
            offset=0: [[0,1], [2,3], [4,5], [6]]       - non-overlapping blocks
            offset=1: [[0], [1,2], [3,4], [5,6]]      - single qubit first, then non-overlapping
        """
        blocks = []

        if offset == 0:
            # Standard non-overlapping blocks
            for start in range(0, self.num_qubits, self.window_size):
                end = min(start + self.window_size, self.num_qubits)
                block_qubits = list(range(start, end))
                blocks.append(block_qubits)
        else:
            # Offset=1: Start with single qubit [0], then window_size blocks from position 1
            if self.num_qubits > 0:
                blocks.append([0])  # First block is just qubit 0
                # Continue with window_size blocks starting from position 1
                for start in range(1, self.num_qubits, self.window_size):
                    end = min(start + self.window_size, self.num_qubits)
                    block_qubits = list(range(start, end))
                    blocks.append(block_qubits)

        return blocks

    def _sequential_block_optimization(
        self, theta_init: np.ndarray, blocks: List[List[int]]
    ) -> Tuple[np.ndarray, List[float]]:
        """
        Optimize blocks sequentially (one at a time).

        All blocks start from the same theta_init (no cumulative updates during scan).
        Updates are applied sequentially after all blocks are optimized.

        Args:
            theta_init: Starting parameter vector
            blocks: List of qubit blocks to optimize

        Returns:
            theta_optimized: Parameter vector after all block optimizations
            energies: Energy after each block optimization
        """
        block_results = []

        print(f"  Sequential scan: {len(blocks)} blocks")

        # Optimize each block from the same starting point
        for i, block_qubits in enumerate(blocks):
            theta_opt, energy = self._optimize_block(theta_init, block_qubits, self.block_maxiter)
            block_results.append((theta_opt, energy))
            print(f"    Block {i+1}/{len(blocks)} {block_qubits}: E = {energy:.6f}")

        # Reconstruct sequential updates (apply block updates in order)
        theta_current = theta_init.copy()
        energies = []

        for i, (theta_opt, energy) in enumerate(block_results):
            block_param_indices = self._get_block_param_indices(blocks[i])
            theta_current[block_param_indices] = theta_opt[block_param_indices]
            energies.append(energy)
            self.energy_history.append(energy)

        return theta_current, energies

    def _forward_scan(self, theta_init: np.ndarray, offset: int = 0) -> Tuple[np.ndarray, List[float]]:
        """
        Forward sliding window scan: optimize blocks from left to right.

        This is a convenience wrapper around _sequential_block_optimization
        that generates geometric blocks with the specified offset.

        Args:
            theta_init: Starting parameter vector
            offset: Offset for block generation (0 or 1)

        Returns:
            theta_forward: Parameter vector after forward scan
            energies: Energy after each block optimization
        """
        blocks = self._generate_sliding_blocks(offset=offset)
        return self._sequential_block_optimization(theta_init, blocks)


    def _compute_full_gradient(
        self,
        theta: np.ndarray,
        use_hamiltonian_batching: bool = False,
    ) -> np.ndarray:
        """
        Compute gradient for all parameters using parameter-shift rule.

        Args:
            theta: Full parameter vector
            use_hamiltonian_batching: Distribute Hamiltonian terms across GPUs

        Returns:
            gradient: Full gradient vector
        """
        n_params = len(theta)
        gradient = np.zeros(n_params, dtype=float)
        shift = np.pi / 2

        for i in range(n_params):
            # Forward shift
            params_plus = theta.copy()
            params_plus[i] += shift
            energy_plus = self._evaluate_energy(params_plus, use_hamiltonian_batching=use_hamiltonian_batching)

            # Backward shift
            params_minus = theta.copy()
            params_minus[i] -= shift
            energy_minus = self._evaluate_energy(params_minus, use_hamiltonian_batching=use_hamiltonian_batching)

            # Parameter-shift gradient
            gradient[i] = (energy_plus - energy_minus) / 2.0

        return gradient

    def _global_refinement(self, theta_init: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Global optimization on all parameters (short refinement with early stopping).

        Uses Hamiltonian batching to distribute Hamiltonian terms across multiple GPUs
        for accelerated energy evaluation.

        Supports two optimization methods:
        - COBYLA (default): Derivative-free optimization
        - L-BFGS-B (use_gradient_optimizer=True): Gradient-based with parameter-shift rule

        Args:
            theta_init: Starting parameters

        Returns:
            theta_refined: Best parameters found during refinement
            energy: Best (lowest) energy
        """
        method_name = "L-BFGS-B" if self.use_gradient_optimizer else "COBYLA"
        print(f"  ⚙️  Global refinement ({method_name}, maxiter={self.global_maxiter})")

        # Determine if we should use Hamiltonian batching
        # Only enable if:
        # 1. Multiple GPUs are available
        # 2. Not in forced sequential mode
        # 3. Parallel execution is enabled
        # Hamiltonian batching needs a Qiskit operator: splitting a cudaq
        # SpinOperator by iteration loses the coefficients (see
        # _split_qiskit_terms), so refuse rather than return wrong energies.
        use_batching = (
            self.num_gpus_detected > 1
            and not self.force_sequential
            and self.use_parallel
            and self.qiskit_hamiltonian is not None
        )

        if use_batching:
            # One chunk per GPU: this thread takes one, helpers take the rest.
            self._hbatch_num_gpus = self.num_gpus_detected
            self._hbatch_executor = ThreadPoolExecutor(
                max_workers=self.num_gpus_detected - 1
            )
            print(f"    Multi-GPU mode: Hamiltonian batching across "
                  f"{self.num_gpus_detected} GPUs (exact -- chunk expectations "
                  f"are additive)")
        else:
            self._hbatch_num_gpus = 1
            self._hbatch_executor = None
            if self.num_gpus_detected > 1 and self.qiskit_hamiltonian is None:
                print(f"    Single-GPU mode (batching needs qiskit_hamiltonian)")
            else:
                print(f"    Single-GPU mode")

        # Early stopping state for global refinement
        global_energy_history = []
        global_params_history = []
        global_no_improve_count = 0
        global_checkpoint = None
        if self.checkpoint_manager is not None:
            global_checkpoint = self.checkpoint_manager.child(
                f"epoch_{self._checkpoint_epoch:04d}.global_refinement",
                {"epoch": self._checkpoint_epoch, "phase_name": "global_refinement"},
            )
            saved_global = global_checkpoint.load()
            if (
                saved_global is not None
                and saved_global.get("state", {}).get("kind") == "subspace_global"
                and len(saved_global["params"]) == len(theta_init)
            ):
                saved_state = saved_global["state"]
                theta_init = np.asarray(saved_global["params"], dtype=float)
                global_no_improve_count = int(saved_state.get("no_improve", 0))
                saved_best = np.asarray(saved_global["best_params"], dtype=float)
                saved_energy = float(saved_state.get("best_energy", saved_global["energy"]))
                if saved_best.size == theta_init.size and np.isfinite(saved_energy):
                    global_params_history.append(saved_best)
                    global_energy_history.append(saved_energy)
                if saved_state.get("phase") == "global_complete":
                    self.energy_history.append(saved_energy)
                    print("    [checkpoint] Global refinement already completed; reusing it")
                    if self._hbatch_executor is not None:
                        self._hbatch_executor.shutdown(wait=True)
                        self._hbatch_executor = None
                        self._hbatch_num_gpus = 1
                    return saved_best, saved_energy
                print("    [checkpoint] Warm-restarting global refinement")

        def cost_func_global(xk):
            # Enable Hamiltonian batching for multi-GPU acceleration
            en = self._evaluate_energy(xk, use_hamiltonian_batching=use_batching)
            global_energy_history.append(en)
            global_params_history.append(np.array(xk, dtype=float))
            if global_checkpoint is not None:
                best_idx = int(np.argmin(global_energy_history))
                global_checkpoint.save(
                    xk,
                    energy=en,
                    best_params=global_params_history[best_idx],
                    iteration=len(global_energy_history),
                    energy_history=global_energy_history,
                    state={
                        "kind": "subspace_global",
                        "phase": "optimizing",
                        "epoch": self._checkpoint_epoch,
                        "best_energy": global_energy_history[best_idx],
                        "no_improve": global_no_improve_count,
                    },
                )
            return en

        def gradient_func_global(xk):
            """Compute full gradient using parameter-shift rule."""
            return self._compute_full_gradient(xk, use_hamiltonian_batching=use_batching)

        def callback_global(_xk):
            nonlocal global_no_improve_count
            n = len(global_energy_history)
            if n > self.window:
                # Check if best improvement in recent window < energy_tol
                window_size = min(self.window, n - 1)
                recent = global_energy_history[-(window_size + 1):]
                diffs = [abs(recent[i] - recent[i - 1]) for i in range(1, len(recent))]
                best_recent_improve = max(diffs) if diffs else float("inf")

                if best_recent_improve < self.energy_tol:
                    global_no_improve_count += 1
                else:
                    global_no_improve_count = 0

                if global_checkpoint is not None and global_energy_history:
                    best_idx = int(np.argmin(global_energy_history))
                    global_checkpoint.save(
                        _xk,
                        energy=global_energy_history[-1],
                        best_params=global_params_history[best_idx],
                        iteration=len(global_energy_history),
                        energy_history=global_energy_history,
                        state={
                            "kind": "subspace_global",
                            "phase": "optimizing",
                            "epoch": self._checkpoint_epoch,
                            "best_energy": global_energy_history[best_idx],
                            "no_improve": global_no_improve_count,
                        },
                    )

                if global_no_improve_count >= self.global_patience:
                    print(f"    ✓ Global refinement early stop ({method_name}, iter {n})")
                    raise SubspaceVQE.EarlyStop()

        # Choose optimization method
        if self.use_gradient_optimizer:
            # L-BFGS-B with parameter-shift gradients
            # Derive tolerances from energy_tol (consistent with CUDAQVQE)
            optimizer_method = "L-BFGS-B"
            optimizer_options = {
                "maxiter": self.global_maxiter,
                "ftol": self.energy_tol,           # Function tolerance = energy_tol
                "gtol": self.energy_tol * 0.1,    # Gradient tolerance = 10% of energy_tol
                "disp": False,
            }
            jac = gradient_func_global
            bounds = None
        else:
            # COBYLA (derivative-free)
            optimizer_method = "COBYLA"
            optimizer_options = {"maxiter": self.global_maxiter, "disp": False}
            jac = None
            bounds = None

        try:
            result = minimize(
                cost_func_global,
                theta_init,
                method=optimizer_method,
                jac=jac,
                bounds=bounds,
                options=optimizer_options,
                callback=callback_global,
            )
            theta_refined = np.array(result.x, dtype=float)
            energy = float(result.fun)
        except SubspaceVQE.EarlyStop:
            # Use best result from history
            best_idx = int(np.argmin(global_energy_history))
            theta_refined = global_params_history[best_idx]
            energy = global_energy_history[best_idx]

        # Ensure we return the best parameters seen during refinement
        if global_energy_history:
            best_idx = int(np.argmin(global_energy_history))
            if global_energy_history[best_idx] < energy:
                theta_refined = global_params_history[best_idx]
                energy = global_energy_history[best_idx]

        self.energy_history.append(energy)
        if global_checkpoint is not None:
            global_checkpoint.save(
                theta_refined,
                energy=energy,
                best_params=theta_refined,
                iteration=len(global_energy_history),
                energy_history=global_energy_history,
                state={
                    "kind": "subspace_global",
                    "phase": "global_complete",
                    "epoch": self._checkpoint_epoch,
                    "best_energy": energy,
                    "no_improve": global_no_improve_count,
                },
            )
        print(f"    Refined energy: {energy:.6f}")

        # Tear down the H-batching helper pool (threads hold their GPU
        # assignment for as long as they live).
        if self._hbatch_executor is not None:
            self._hbatch_executor.shutdown(wait=True)
            self._hbatch_executor = None
            self._hbatch_num_gpus = 1

        return theta_refined, energy

    def run_vqe(self, init_params: np.ndarray | None = None):
        """
        Run Parallel SubspaceVQE optimization with GPU-adaptive execution.

        When use_hamiltonian_blocking=True and qiskit_hamiltonian is provided,
        activates block-local ansatz mode: each block gets its own k-qubit
        EfficientSU2 circuit and sub-Hamiltonian.  Blocks are optimized
        independently (exact BCD when xfrac=0).  Global refinement (if enabled)
        assembles block params into the full circuit and polishes.

        Returns:
            energy_list: All energies observed during optimization
            best_params: Best global-circuit parameter vector (for measurement)
            kernel: CUDA-Q global ansatz kernel
            top_results: Top 6 (energy, params) pairs
        """
        np.random.seed(self.seed)
        resume = self.checkpoint_manager.load() if self.checkpoint_manager is not None else None
        resume_state = {}
        if (
            resume is not None
            and resume.get("state", {}).get("kind") == "subspace_vqe"
            and len(resume["params"]) == self.num_params
        ):
            resume_state = resume["state"]
            theta = np.asarray(resume["params"], dtype=float)
            print(
                f"[checkpoint] Resuming SubspaceVQE at epoch "
                f"{resume_state.get('next_epoch', 0) + 1} from "
                f"{self.checkpoint_manager.checkpoint_path}"
            )
        elif init_params is None:
            theta = np.random.uniform(-np.pi, np.pi, self.num_params)
        else:
            theta = np.array(init_params, dtype=float)

        self.energy_history = []
        self.iteration_results = []
        self.block_energies = []
        self.epoch_summaries = []
        self.nfev = 0
        self._block_hamiltonian_batch_trace = []
        self._block_phase_trace = []

        # ----------------------------------------------------------------
        # Build partition + block-local model before initial energy eval
        # ----------------------------------------------------------------
        _do_block_local = False
        if self.use_hamiltonian_blocking:
            if self._hamiltonian_blocks_cache is None:
                self._hamiltonian_blocks_cache = self._partition_hamiltonian_graph()
            if self.total_budget is not None:
                _nb = len(self._hamiltonian_blocks_cache)
                self.block_maxiter = max(1, self.total_budget // _nb)
                self.max_epochs = 1
                self.global_refinement = False
                print(f"[Budget mode] {self.total_budget} evals / {_nb} blocks "
                      f"→ block_maxiter={self.block_maxiter}, 1 epoch, no global refinement")
            if self.qiskit_hamiltonian is not None:
                if not hasattr(self, '_block_kernels') or self._block_kernels is None:
                    self._build_block_local_model(self._hamiltonian_blocks_cache)
                _do_block_local = True
                if self.backend_hbatch:
                    self._configure_backend_hbatch_groups(
                        self._hamiltonian_blocks_cache
                    )

        if resume_state and _do_block_local:
            saved_blocks = resume_state.get("best_block_params", [])
            if len(saved_blocks) == len(self._block_params):
                for k, saved_params in enumerate(saved_blocks):
                    saved_array = np.asarray(saved_params, dtype=float)
                    if saved_array.size == self._block_params[k].size:
                        self._block_params[k] = saved_array.copy()

        if resume_state.get("phase") == "optimization_complete":
            best_params = np.asarray(resume["best_params"], dtype=float)
            best_energy = float(resume_state.get("best_energy", resume["energy"]))
            self.energy_history = list(resume.get("energy_history", []))
            self.epoch_summaries = list(resume_state.get("epoch_summaries", []))
            self.iteration_results = [(best_energy, best_params.copy())]
            self.nfev = int(resume_state.get("nfev", resume.get("iteration", 0)))
            readout_kernel = self.kernel
            if _do_block_local and not self.global_refinement:
                readout_kernel = self._block_local_kernel
            print("[checkpoint] SubspaceVQE optimization was complete; continuing result post-processing.")
            return self.energy_history, best_params, readout_kernel, [(best_energy, best_params)]

        # Initial energy
        if resume_state:
            energy_init = float(resume_state.get("initial_energy", resume["energy"]))
            self.energy_history = list(resume.get("energy_history", []))
            self.epoch_summaries = list(resume_state.get("epoch_summaries", []))
            self.nfev = int(resume_state.get("nfev", resume.get("iteration", 0)))
        else:
            if _do_block_local:
                primary_count = max(
                    1, min(len(self._block_kernels), self.num_gpus_detected)
                )
                energy_init = sum(
                    self._evaluate_block_energy_local(
                        k,
                        self._block_params[k],
                        self._backend_hbatch_allocations.get(
                            k, [k % primary_count]
                        ) if self.backend_hbatch else None,
                    )
                    for k in range(len(self._block_kernels))
                )
            else:
                energy_init = self._evaluate_energy(theta)
            self.energy_history.append(energy_init)

        # Print header
        print(f"\n{'='*60}")
        print(f"Subspace VQE: Block-wise Optimization")
        print(f"{'='*60}")
        print(f"Execution mode: {self.execution_mode}")
        if self.use_parallel and not _do_block_local:
            print(f"Parallel workers: {self.num_parallel_workers}")
        optimizer_name = "L-BFGS-B (gradient)" if self.use_gradient_optimizer else "COBYLA (derivative-free)"
        print(f"Optimizer: {optimizer_name}")
        if self.use_hamiltonian_blocking:
            print(f"Blocking strategy: Hamiltonian-aware (graph partitioning)")
            print(f"Blocks: {self._hamiltonian_blocks_cache}")
            print(f"Number of blocks: {len(self._hamiltonian_blocks_cache)}")
            if _do_block_local:
                n_local = sum(len(o) for o in self._block_param_orders)
                print(f"Mode: block-local ansatze "
                      f"({n_local} local params, {self.num_params} global for refinement)")
            else:
                print(f"Parameters: {self.num_params}")
        else:
            print(f"Blocking strategy: Geometric (window_size={self.window_size})")
            print(f"Blocks per scan: {len(self._generate_sliding_blocks())}")
            print(f"Parameters: {self.num_params}")
        print(f"Initial energy: {energy_init:.6f}")
        print(f"{'='*60}\n")

        best_energy = float(resume_state.get("best_energy", energy_init))
        saved_best_params = np.asarray(resume.get("best_params", []), dtype=float) if resume else np.array([])
        best_params = saved_best_params.copy() if saved_best_params.size == theta.size else theta.copy()
        _best_block_params: List[np.ndarray] | None = (
            [p.copy() for p in self._block_params] if _do_block_local else None
        )
        epoch_no_improve_count = int(resume_state.get("epoch_no_improve_count", 0))
        start_epoch = int(resume_state.get("next_epoch", 0))
        if resume_state and np.isfinite(best_energy):
            self.iteration_results = [(best_energy, best_params.copy())]

        # ----------------------------------------------------------------
        # Main optimization loop
        # ----------------------------------------------------------------
        for epoch in range(start_epoch, self.max_epochs):
            self._checkpoint_epoch = epoch
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{self.max_epochs}")
            print(f"{'='*60}")

            if self.use_hamiltonian_blocking:
                blocks = self._hamiltonian_blocks_cache
                epoch_offset = None
                print(f"Hamiltonian-aware blocks: {blocks}")
            else:
                epoch_offset = epoch % 2
                blocks = self._generate_sliding_blocks(offset=epoch_offset)
                print(f"Geometric blocks (offset={epoch_offset}): {blocks}")

            # ---- Block optimization ----
            if _do_block_local:
                # Restore best block params, then optimize each block independently
                for k in range(len(blocks)):
                    self._block_params[k] = _best_block_params[k].copy()

                # Reference scheduling policy: blocks first, then use surplus
                # QPUs according to the explicit surplus_gpu_mode inside the
                # larger and term-heavier blocks.
                # When blocks outnumber QPUs, a dynamic queue assigns the next
                # free QPU instead of statically pinning multiple blocks behind
                # the same device.
                qpu_allocations = self._allocate_block_qpus(blocks)
                gpu_budget = {
                    k: len(qpu_allocations.get(k, [])) or 1
                    for k in range(len(blocks))
                }
                num_workers = max(1, min(len(blocks), self.num_gpus_detected))
                surplus_batched = {i: n for i, n in gpu_budget.items() if n > 1}
                if surplus_batched:
                    details = ", ".join(
                        f"block {i}({len(blocks[i])}q)x{n}GPU"
                        for i, n in sorted(surplus_batched.items())
                    )
                    surplus_label = (
                        "shot-shard"
                        if self.surplus_gpu_mode == "shots"
                        else "H-batch"
                    )
                    print(f"  Block-local optimization ({len(blocks)} independent "
                          f"circuits) on {num_workers} primary GPU(s) + "
                          f"{self.num_gpus_detected - num_workers} "
                          f"{surplus_label} GPU(s) "
                          f"[{details}]:")
                else:
                    print(f"  Block-local optimization ({len(blocks)} independent "
                          f"circuits) on {num_workers} GPU(s):")

                # This single wall-clock span is the elapsed time for ALL blocks
                # together. It does not double-count durations that overlap when
                # blocks run concurrently.
                block_phase_start = time.perf_counter()
                block_trace_start = len(self._block_hamiltonian_batch_trace)
                energies = [0.0] * len(blocks)
                available_qpus: Queue[int] | None = None
                if not qpu_allocations:
                    available_qpus = Queue()
                    for qpu_id in range(self.num_gpus_detected):
                        available_qpus.put(qpu_id)

                def optimize_local(k: int) -> float:
                    if qpu_allocations:
                        return self._optimize_block_local(
                            k, qpu_ids=qpu_allocations[k]
                        )
                    qpu_id = available_qpus.get()
                    try:
                        return self._optimize_block_local(k, qpu_ids=[qpu_id])
                    finally:
                        available_qpus.put(qpu_id)

                if num_workers > 1 and len(blocks) > 1:
                    with ThreadPoolExecutor(max_workers=num_workers) as executor:
                        futures = {
                            executor.submit(optimize_local, k): k
                            for k in range(len(blocks))
                        }
                        for future in as_completed(futures):
                            k = futures[future]
                            energies[k] = future.result()
                            assigned = qpu_allocations.get(k, [])
                            device_tag = (
                                f"QPUs {assigned}" if assigned else "dynamic QPU"
                            )
                            print(f"    Block {k+1}/{len(blocks)} {blocks[k]} "
                                  f"[{device_tag}]: local E = {energies[k]:.6f}")
                else:
                    for k, block_qubits in enumerate(blocks):
                        energies[k] = optimize_local(k)
                        assigned = qpu_allocations.get(k, [])
                        device_tag = (
                            f"QPUs {assigned}" if assigned else "dynamic QPU"
                        )
                        print(f"    Block {k+1}/{len(blocks)} {block_qubits} "
                              f"[{device_tag}]: local E = {energies[k]:.6f}")

                block_phase_wall_time_s = time.perf_counter() - block_phase_start
                epoch_block_records = self._block_hamiltonian_batch_trace[
                    block_trace_start:
                ]
                block_phase_iterations = sum(
                    int(record.get("iterations", record.get("nfev", 0)))
                    for record in epoch_block_records
                )
                energy_evaluation_count = sum(
                    record["energy_evaluation_count"] for record in epoch_block_records
                )
                energy_evaluation_total_s = sum(
                    record["energy_evaluation_total_s"] for record in epoch_block_records
                )
                self._block_phase_trace.append({
                    "epoch": int(epoch),
                    "gpu_count": int(self.num_gpus_detected),
                    "num_blocks": int(len(blocks)),
                    "num_primary_workers": int(num_workers),
                    "wall_time_s": float(block_phase_wall_time_s),
                    "combined_block_iterations": int(block_phase_iterations),
                    "energy_evaluation_count": int(energy_evaluation_count),
                    # Summed call durations may overlap across parallel blocks;
                    # this average is latency, not epoch wall time / throughput.
                    "energy_evaluation_total_s": float(energy_evaluation_total_s),
                    "average_energy_evaluation_time_s": (
                        float(energy_evaluation_total_s / energy_evaluation_count)
                        if energy_evaluation_count else None
                    ),
                })

                energy_current = sum(energies)
                # Record the TOTAL (sum over blocks) -- this is the only value
                # comparable to a global VQE energy.  When xfrac=0 the block
                # sub-Hamiltonians sum to H exactly, so this total is bounded
                # below by the true ground state, as a variational energy must be.
                self.energy_history.append(energy_current)
                print(f"  Total block energy: {energy_current:.6f}")
                theta_fused = self._assemble_global_params_from_blocks(blocks)

            elif not self.use_parallel:
                print(f"Sequential mode")
                theta_fused, energies = self._sequential_block_optimization(theta, blocks)
                energy_current = energies[-1]

            else:
                print(f"Parallel mode")
                theta_fused, energies = self._parallel_block_optimization(theta, blocks)
                energy_current = energies[-1]

            theta = theta_fused

            # ---- Global refinement ----
            if self.global_refinement:
                theta, energy_refined = self._global_refinement(theta)
            else:
                energy_refined = energy_current

            # Track best
            found_new_best = False
            if best_energy - energy_refined > self.energy_tol:
                best_energy = energy_refined
                best_params = theta.copy()
                found_new_best = True
                if _do_block_local:
                    _best_block_params = [p.copy() for p in self._block_params]
                print(f"  New best energy: {best_energy:.6f}")

            self.iteration_results.append((energy_refined, theta.copy()))
            theta = best_params.copy()

            epoch_summary = {
                "epoch": epoch,
                "offset": epoch_offset,
                "energy_current": energy_current,
                "energy_refined": energy_refined,
                "best_energy": best_energy,
            }
            self.epoch_summaries.append(epoch_summary)

            print(f"\n  Epoch summary:")
            print(f"    Current: {energy_current:.6f}")
            print(f"    Refined: {energy_refined:.6f}")
            print(f"    Best so far: {best_energy:.6f}")

            if found_new_best:
                epoch_no_improve_count = 0
            else:
                epoch_no_improve_count += 1
                print(f"  No improvement for {epoch_no_improve_count} consecutive epoch(s)")
            if self.checkpoint_manager is not None:
                self.checkpoint_manager.save(
                    best_params,
                    energy=best_energy,
                    best_params=best_params,
                    iteration=self.nfev,
                    energy_history=self.energy_history,
                    state={
                        "kind": "subspace_vqe",
                        "phase": "epoch_complete",
                        "next_epoch": epoch + 1,
                        "initial_energy": energy_init,
                        "best_energy": best_energy,
                        "best_block_params": _best_block_params or [],
                        "epoch_no_improve_count": epoch_no_improve_count,
                        "epoch_summaries": self.epoch_summaries,
                        "nfev": self.nfev,
                    },
                )
            if epoch_no_improve_count >= self.epoch_patience:
                print(f"\n  Epoch early stopping: no new best for "
                      f"{self.epoch_patience} consecutive epochs")
                break

        # Final summary
        if self.iteration_results:
            sorted_results = sorted(self.iteration_results, key=lambda x: x[0])
            absolute_best_energy, absolute_best_params = sorted_results[0]
            if best_energy - absolute_best_energy > self.energy_tol:
                best_energy = absolute_best_energy
                best_params = absolute_best_params

        print(f"\n{'='*60}")
        print(f"Optimization Complete")
        print(f"{'='*60}")
        print(f"Total function evaluations: {self.nfev}")
        print(f"Total epochs: {len(self.epoch_summaries)}")
        print(f"Best energy: {best_energy:.6f}")
        print(f"Initial energy: {energy_init:.6f}")
        print(f"Total improvement: {energy_init - best_energy:.6f}")
        print(f"{'='*60}\n")

        sum_individual_block_time_s = sum(
            float(record.get("wall_time_s", 0.0))
            for record in self._block_hamiltonian_batch_trace
        )
        combined_block_time_s = sum(
            float(record.get("wall_time_s", 0.0))
            for record in self._block_phase_trace
        )
        combined_block_iterations = sum(
            int(record.get("combined_block_iterations", 0))
            for record in self._block_phase_trace
        )
        seconds_per_iteration = (
            combined_block_time_s / combined_block_iterations
            if combined_block_iterations else None
        )
        self.scaling_metrics = {
            "gpu_count": int(self.num_gpus_detected),
            "combined_block_time_s": float(combined_block_time_s),
            "sum_individual_block_time_s": float(sum_individual_block_time_s),
            "combined_block_iterations": int(combined_block_iterations),
            "seconds_per_iteration": (
                float(seconds_per_iteration)
                if seconds_per_iteration is not None else None
            ),
            "iterations_per_second": (
                float(1.0 / seconds_per_iteration)
                if seconds_per_iteration is not None and seconds_per_iteration > 0.0
                else None
            ),
            "definition": "sum(block-group elapsed wall time) / sum(block objective evaluations)",
        }
        print(
            "[GPU SCALING METRIC] "
            f"GPUs={self.num_gpus_detected} | "
            f"combined block time={combined_block_time_s:.6f}s | "
            f"combined block iterations={combined_block_iterations} | "
            f"seconds/iteration={seconds_per_iteration if seconds_per_iteration is not None else 'N/A'}"
        )

        top_results = sorted(self.iteration_results, key=lambda x: x[0])[:6]
        # Hand back the circuit that actually produced best_params, so the
        # measured bitstrings describe the state whose energy we reported.
        #   global refinement ON  -> theta was optimised on the global circuit
        #   block-local, no refine -> theta is the product-state solution
        readout_kernel = self.kernel
        if _do_block_local and not self.global_refinement:
            readout_kernel = self._block_local_kernel
        if self.checkpoint_manager is not None:
            self.checkpoint_manager.save(
                best_params,
                energy=best_energy,
                best_params=best_params,
                iteration=self.nfev,
                energy_history=self.energy_history,
                state={
                    "kind": "subspace_vqe",
                    "phase": "optimization_complete",
                    "next_epoch": len(self.epoch_summaries),
                    "initial_energy": energy_init,
                    "best_energy": best_energy,
                    "best_block_params": _best_block_params or [],
                    "epoch_no_improve_count": epoch_no_improve_count,
                    "epoch_summaries": self.epoch_summaries,
                    "nfev": self.nfev,
                },
            )
        return self.energy_history, best_params, readout_kernel, top_results


__all__ = ["SubspaceVQE"]
