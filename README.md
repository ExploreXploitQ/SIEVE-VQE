# SIEVE-VQE

See [IBM Quantum hardware](README_IBM.md) for direct SIEVE optimization and replay of saved GPU parameters.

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

## Implementation map

Each project folder is self-contained and runs on its own:

```
VQE_Docking_cudaq_tensornet-mps_sieve-vqe/         (same layout for _sieve-adapt-vqe)
  run.sh             launcher: proteins, shots, optimizer, ansatz, GPUs
  environment.sh     finds and verifies the accelerated CUDA-Q install
  proteins.json      55 QDockBank proteins and the Group B (Propedia 26) proteins
  VQE_Docking/       the algorithm (Main.py, Qiskit_VQE/, Protein_Folding/)
  acceleration/      execution, optimizers, gradients and records
  backend/           custom MPS backend sources and plugin rebuild script
```

- [Exact support components and block extraction](VQE_Docking_cudaq_tensornet-mps_sieve-vqe/VQE_Docking/Qiskit_VQE/graph_mincut.py)
- [Fixed-ansatz SIEVE-VQE execution](VQE_Docking_cudaq_tensornet-mps_sieve-vqe/VQE_Docking/Qiskit_VQE/subspace_vqe.py)
- [SIEVE-ADAPT-VQE execution](VQE_Docking_cudaq_tensornet-mps_sieve-adapt-vqe/VQE_Docking/Qiskit_VQE/sieve_adapt_vqe.py)
- [CUDA-Q GPU backend installer](setup_local_cudaq.sh)
- [Custom MPS backend sources](VQE_Docking_cudaq_tensornet-mps_sieve-vqe/backend/source)
- [Recorded GPU scaling study](VQE_Docking_cudaq_tensornet-mps_sieve-vqe/GPU_scaling_4jpy/SHOTS_SCALING_REPORT.md)

## Acceleration

- **Backend, `shots = -1`:** exact expectations by analytic Pauli-prefix contraction in the custom
  `tensornet-mps-mqpu-shots` plugin (`backend/source/analytic_batch.cuh`, feature
  `analytic-pauli-prefix-v1`): all Hamiltonian terms are evaluated from one prepared MPS with
  shared prefix contractions. No statevector is formed and no readout is sampled. The MPS uses a
  direct SVD with zero truncation cutoffs, and refuses to drop a resolved singular direction.
- **Backend, `shots > 0`:** the same plugin samples `shots` bitstrings from the MPS on the GPU once
  per evaluation and reuses them for every Z/I term of a diagonal Hamiltonian (protein-folding
  Hamiltonians are diagonal), instead of sampling each Pauli term separately; the final readout is
  sampled block by block.
- **Optimizers** (`--optimizer`):
  - `cobyla`: COBYLA;
  - `lbfgs`: L-BFGS-B with reverse-mode gradients through the MPS circuit (`acceleration/reverse_*.py`,
    needs CUDA-enabled PyTorch and `opt_einsum`): exact gradients for `shots = -1`; for `shots > 0`, the
    gradient of the expectation while the objective stays sampled;
  - `spsa`: SPSA, with its state checkpointed for resume.
- **Stopping:** every optimizer solve, including each SIEVE block and each ADAPT inner solve, stops
  when two consecutive objective values differ by less than `--energy-tol` (default 1) or when the
  optimizer converges on its own. ADAPT steps and SIEVE epochs use the same tolerance.
- **GPUs:** one protein per process and one process per GPU (`--gpus`); a SIEVE run schedules its
  blocks inside that process.

## Records

Each protein runs in `results/<exact|Nshots>/<optimizer>/<linear|reverse_linear|adapt>/<protein_id>/`:

| File | Content |
|---|---|
| `protocol.json` | every setting, environment variable and the backend library checksum |
| `energy_evaluations.csv`, `optimization_trace.jsonl` | every objective evaluation: parameters, energy, time |
| `optimizer_iterations.csv`, `<optimizer>_evaluations.jsonl` | optimizer steps |
| `backend_evaluations.jsonl` | each backend call with its parameters and time |
| `work_events.jsonl`, `work_summary.json`, `execution_time_log.txt` | time per phase, per block and per attempt, across resumes |
| `energy_summary.json` | totals and the stop reason of every optimizer solve |
| `optimizer_states/`, `spsa_states/` | checkpoints; an interrupted protein resumes from them |
| `Result/` | final parameters, energies, state export and (`shots > 0`) readout |
| `job_status.json`, `run.log` | `complete` or `failed` with the traceback; full output |

Set `CAMPAIGN_RECORDS_ROOT` to keep the large record files on another disk; the protein's
directory then links to them.

## Running

```bash
conda activate cudaq-env           # Python 3.11, CUDA-enabled PyTorch (setup_first.txt)
./setup_local_cudaq.sh             # builds CUDA-Q 0.14.2 and the custom plugins into ./cudaq_local (hours)
cd VQE_Docking_cudaq_tensornet-mps_sieve-vqe
python -m pip install --no-deps --target backend/python_dependencies -r backend/requirements-gradient.txt

./run.sh --dry-run                                  # list the proteins
./run.sh --proteins 1e2k,3ckz --gpus 0,1            # shots=-1, COBYLA, linear ansatz
./run.sh --shots 1000 --optimizer lbfgs             # 1000 shots, L-BFGS-B
./run.sh --optimizer spsa --entanglement reverse_linear
./run.sh --dataset Propedia26 --shots 1000          # Group B proteins
```

`environment.sh` uses `../cudaq_local` (or `CUDAQ_LOCAL`) and checks the installed plugin against
`cudaq_local/cudaq/analytic_backend_manifest.json`. `backend/build.sh` rebuilds only the
`tensornet-mps-mqpu-shots` plugin from `backend/source` against an existing CUDA-Q build.
Running `./run.sh` again skips finished proteins and resumes interrupted ones. Ctrl+C stops all
workers.
