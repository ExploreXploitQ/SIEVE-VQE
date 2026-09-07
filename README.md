# SIEVE-VQE

SIEVE-VQE is a correctness-preserving distributed formulation of the
Variational Quantum Eigensolver (VQE) for Hamiltonians that contain exactly
independent qubit subsystems. It was developed for quantum protein-folding
Hamiltonians, but the decomposition applies to any Pauli Hamiltonian with the
same support structure.

The central idea is simple: infer separability from the Hamiltonian itself,
optimize each exact subsystem independently, and add the resulting energies.
SIEVE does not choose a requested block count, cut weak interactions, discard
crossing terms, or introduce a correction Hamiltonian.

> Paper: *Correctness-Preserving Distributed VQE via Hamiltonian Separability
> for Quantum Protein Folding*.

## Core algorithm

Let an $N$-qubit Hamiltonian be written as

$$
H = c_I I + \sum_{k=1}^{M} c_k P_k,
\qquad P_k \in \{I,X,Y,Z\}^{\otimes N}.
$$

SIEVE-VQE proceeds in five stages.

### 1. Canonicalize the Hamiltonian

Duplicate Pauli strings are combined and terms whose combined coefficient is
zero are removed. This step is essential: an algebraically cancelled term must
not create a false dependency between qubits. Identity terms are collected in
the constant offset $c_I$.

### 2. Detect exact subsystems from Pauli supports

For every remaining Pauli word, define its non-identity support

$$
S_k = \{q \mid P_k^{(q)} \neq I\}.
$$

The algorithm joins all qubits in each $S_k$ using a disjoint-set, or
union-find, structure. The resulting connected components
$C_1,\ldots,C_K$ are the maximal qubit sets coupled by the Hamiltonian.
Single-qubit terms require no union operation, and identity terms do not belong
to a component Hamiltonian.

This support scan is exact and threshold-free. For total sparse support size
$R=\sum_k |S_k|$, it requires $O(R\,\alpha(N))$ time and $O(N)$ auxiliary
space. Reading dense Pauli strings instead costs $O(MN)$.

### 3. Construct local Hamiltonians

Every non-identity term must lie completely inside one connected component.
For component $C_r$, let

$$
K_r = \{k \mid S_k \neq \varnothing,\ S_k \subseteq C_r\},
\qquad
H_r = \sum_{k\in K_r} c_k\,P_k|_{C_r}.
$$

The term sets $K_r$ are disjoint and contain every non-identity term exactly
once. Therefore

$$
H = c_I I + \sum_{r=1}^{K} H_r \otimes I_{\overline{C_r}}.
$$

This identity is the correctness certificate. A proposed decomposition is
accepted only when no Pauli term crosses between components. If the support
graph is connected, $K=1$ and SIEVE runs the original unsplit VQE.

### 4. Optimize the subsystems independently

Each component receives its own circuit, parameter vector, and classical
optimizer:

$$
|\psi_r(\theta_r)\rangle = U_r(\theta_r)|0\rangle^{\otimes |C_r|},
\qquad
E_r(\theta_r)=\langle\psi_r(\theta_r)|H_r|\psi_r(\theta_r)\rangle.
$$

The full variational state is the tensor product of the component states, and
its objective separates:

$$
E_{\mathrm{SIEVE}}(\theta_1,\ldots,\theta_K)
=c_I+\sum_{r=1}^{K}E_r(\theta_r).
$$

Consequently, parameters in one component cannot affect another component's
energy. The optimizers can advance concurrently without exchanging parameters
or gradients. The largest local optimizer handles
$\max_r |\theta_r|$ variables instead of one global parameter vector.

### 5. Schedule GPUs and reconstruct the result

SIEVE uses two levels of parallelism:

1. Assign one GPU worker to each independent subsystem first. If there are
   more subsystems than GPUs, unfinished subsystems wait in a dynamic queue.
2. After every active subsystem has a worker, assign surplus GPUs to expensive
   subsystems for Hamiltonian-term batching.

Each inner worker evaluates a disjoint subset of a subsystem Hamiltonian on a
replica of the same parameterized state. Linearity of expectation guarantees
that reducing those partial energies returns the same $E_r$. When all local
optimizations finish, their energies are added to $c_I$. Sampled subsystem
bits are restored to their original qubit positions before the protein
conformation is decoded; this is an index permutation, not circuit-cutting
reconstruction.

```mermaid
flowchart LR
    A[Canonical Pauli Hamiltonian] --> B[Scan non-identity supports]
    B --> C[Union-find connected components]
    C --> D{More than one component?}
    D -- No --> E[Run original full-system VQE]
    D -- Yes --> F[Build exact local Hamiltonians]
    F --> G[Run independent VQEs on GPU workers]
    G --> H[Use surplus GPUs for term batching]
    H --> I[Sum energies and restore bit positions]
```

## Why the decomposition is exact

The Pauli strings form an orthonormal operator basis, so a nonzero term that
acts on qubits from two blocks cannot be represented by a sum of operators
local to those blocks. A disconnected support graph is therefore both
sufficient and necessary for this tensor-sum separation in the chosen qubit
basis.

The decomposition preserves:

- every Pauli term and its original coefficient;
- the energy at every shared parameter point;
- the ground-state energy, $E_0(H)=c_I+\sum_r E_0(H_r)$;
- the complete spectrum and ground-space degeneracy; and
- finite-shot expectation values in expectation, although measurement
  grouping can change estimator variance.

Cross-component entangling gates cannot lower the exact ground-state energy.
If component ground spaces are degenerate, independent VQEs return a product
ground state; the full ground space may also contain entangled superpositions
of such product states.

## Paper-equivalent execution contract

The exact SIEVE algorithm has three non-negotiable conditions:

- canonicalize before building the support graph;
- require zero crossing Pauli terms; and
- retain every term and coefficient exactly once.

Heuristic graph cuts with nonzero crossing terms are not the paper's SIEVE
decomposition. The optional spectral/min-cut utilities in this repository are
useful for experiments, but a paper-equivalent run must verify that
`crossing_term_count(...) == 0` before optimizing independent blocks.

Tensor-network truncation and finite-shot noise are also separate from the
decomposition proof. They affect how local expectations are estimated, not
whether the Hamiltonian identity above is valid.

## Run both GPU scaling benchmarks

From the repository root:

```bash
cd VQE_Docking_cudaq_tensornet-mps_sieve-vqe
./run_all_scaling.sh
```

No arguments are required. This runs `./run.sh`, then
`./run_4jpy_block_shot_scaling.sh`.

The first now measures **10 fixed complete-protein energies** for all 55
proteins at 1,000,000 shots and 1/2/4/8 GPUs (220 cases, one run each).
Each complete energy sums all lossless partition energies. For 4jpy this
means ten calls per partition, thirty block calls total. It does not invoke
COBYLA. The original optimizer driver is `run_optimization_scaling.sh`.

The second measures each 4jpy partition separately at 1M/2M/4M/8M shots and
1/2/4/8 GPUs: 48 cases, ten fixed evaluations each, no repeated runs and no
block concurrency. The weak-scaling diagonal keeps one million shots per GPU.
Both benchmarks retain three excluded warmups, separate analytic references,
complete logs and timing records, and use new output directories.

To additionally test each block of the **other eight 97-qubit proteins**,
run `./run_97qubit_block_shot_scaling.sh` from the SIEVE-VQE directory.
This separate no-argument runner uses the identical shot/GPU matrix and ten
fixed evaluations: **384 cases**, with per-protein logs and combined timing
tables. It leaves the 4jpy runner and existing pipeline unchanged. See
[other 97-qubit block scaling](VQE_Docking_cudaq_tensornet-mps_sieve-vqe/OTHER_97Q_BLOCK_SHOT_SCALING.md).

SEQ-VQE's `run.sh` uses one million shots and ten fixed full-circuit evaluations
at 1/2/4/8 GPUs. SIEVE-ADAPT-VQE's `run.sh` uses one million shots and ten fixed
complete-protein energies at 1/2/4/8 GPUs, with a declared H+Ry operator-pool
circuit. This ADAPT profile does not perform adaptive operator selection.
All fixed-energy launchers share the engine in the SEQ-VQE project; keep the
sibling directories together. They measure energy-evaluation scaling rather
than optimization/convergence speed.

The pipeline stops on failure and saves separate logs under
`GPU_scaling_pipeline_logs/`. Earlier results are preserved. See
[fixed SIEVE timings](VQE_Docking_cudaq_tensornet-mps_sieve-vqe/EPOCH_SCALING_VALIDATION.md),
[isolated block benchmark](VQE_Docking_cudaq_tensornet-mps_sieve-vqe/BLOCK_SHOT_SCALING.md),
and [fixed ADAPT profile](VQE_Docking_cudaq_tensornet-mps_sieve-adapt-vqe/README_GPU_SCALING.md).

## Implementation map

- [Exact support components and block extraction](VQE_Docking_cudaq_tensornet-mps_sieve-vqe/VQE_Docking/Qiskit_VQE/graph_mincut.py)
- [Fixed-ansatz SIEVE-VQE execution](VQE_Docking_cudaq_tensornet-mps_sieve-vqe/VQE_Docking/Qiskit_VQE/subspace_vqe.py)
- [SIEVE-ADAPT-VQE execution](VQE_Docking_cudaq_tensornet-mps_sieve-adapt-vqe/VQE_Docking/Qiskit_VQE/sieve_adapt_vqe.py)
- [CUDA-Q GPU backend installer](setup_local_cudaq.sh)
- [Recorded GPU scaling study](VQE_Docking_cudaq_tensornet-mps_sieve-vqe/GPU_scaling_4jpy/SHOTS_SCALING_REPORT.md)
