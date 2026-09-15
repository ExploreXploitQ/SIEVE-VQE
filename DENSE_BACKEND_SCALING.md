# Statevector and density-matrix energy scaling

These are additional benchmarks for SEQ-VQE and SIEVE-VQE. The existing MPS
`run.sh`, shot sweeps, CUDA-Q installations and recorded results are unchanged.

## Run without arguments

To run all four benchmarks sequentially from the repository root:

```bash
./run_all_dense_scaling.sh
```

The order is SEQ statevector, SIEVE statevector, SEQ density matrix, then SIEVE
density matrix. The launcher stops on failure, preserves each benchmark's normal
output directory, and writes a timestamped pipeline log plus individual stage
logs under `GPU_scaling_dense_pipeline_logs/`. It takes no arguments and does
not install packages; perform the one-time density-matrix setup below first on
a new server.

In either `VQE_Docking_cudaq_tensornet-mps_seq-vqe` or
`VQE_Docking_cudaq_tensornet-mps_sieve-vqe`:

```bash
./run_statevector_scaling.sh
```

For density matrices, install the isolated dependencies once on each server
(both projects share that installation), then run:

```bash
./setup_density_matrix.sh
./run_density_matrix_scaling.sh
```

The selected Python must have the existing project dependencies, including
NumPy, SciPy and the CUDA 12/cuQuantum libraries. The launchers select an
available `cudaq-env` Python, but an activated compatible environment also works
without Conda. `VQE_PYTHON` can explicitly select Python. No sudo is needed.

`setup_density_matrix.sh` installs a compatible pinned combination of Aer GPU
0.15.1, Qiskit 1.4.5, SymEngine 0.13.0 and psutil 7.2.2 in
`GPU_scaling/dense_backend_dependencies/aer_gpu_python`. It does not downgrade
Qiskit in the existing environment. CUDA libraries are reused from that
environment. Missing library/import errors are reported before any protein run;
there is no CPU fallback. The Python dependency directory must be installed
again when moving to a server with a different Python ABI.

The statevector runner reads an existing CUDA-Q installation, preferring
`GPU_scaling/cudaq_local` if present, then the existing project/home installations.
Its native `nvidia` mqpu backend already supplies the required API, so no backend
source edits, build or copying of the CUDA-Q trees was needed.

## Fixed workload

| Setting | Statevector | Density matrix |
|---|---|---|
| Actual simulator | CUDA-Q `nvidia`, `mqpu,fp64` | Qiskit Aer GPU `density_matrix`, double |
| Shots | None; analytic `observe_async(..., shots_count=-1)` | 1,000 per nonidentity Hamiltonian term |
| GPU counts | 1, 2, 4, 8 | 1, 2, 4, 8 |
| Intra-block modes | Hamiltonian batching | Hamiltonian batching, shot sharding, hybrid |
| Evaluation bank | Ten fixed parameter vectors | Ten fixed parameter vectors |
| Warmups | Three, outside timed evaluation totals | Three, outside timed evaluation totals |
| Physical noise | None | None |
| Circuit | Linear RY/RZ EfficientSU2, four entangling layers and final rotations | Same gate/parameter order |
| Precision | Complex FP64 | Complex FP64 |

All 55 catalog entries are checked. The original full Hamiltonian is regenerated
and checked against its catalog hash. Parameter generation and partition
reconstruction reuse the recent MPS benchmark. No optimizer runs, and there are
no repeated trials beyond the ten requested fixed evaluations. The parameter
banks are reused across GPU counts, parallel modes and representations.
SEQ and SIEVE retain their respective circuits and parameter banks; they do not
represent an identical prepared quantum state merely because the protein matches.

SEQ evaluates one full circuit. SIEVE uses the exact connected components of
the current Hamiltonian: intact 7-qubit controls, two blocks for 18 qubits, and
three for the larger catalog entries. Every block receives ten timed evaluations.
Constants are included once, and the complete protein energy is the sum of
the block energies. No forced three-way split is applied to the 7-qubit cases.

## Parallel work and sampling budget

SIEVE allocates GPUs to blocks first. When there are fewer GPUs than blocks,
blocks run in waves with exclusive ownership of their assigned GPU. Remaining
GPUs within a block group execute that group's Hamiltonian/shot tasks. SEQ uses
the entire GPU group for its single circuit.

* Statevector: distribute nonidentity terms into disjoint batches and launch
  `cudaq.observe_async` on explicit mqpu QPU IDs. Add batch energies and the
  constant once. Each GPU stores its own full circuit state; this is mqpu,
  not distributed-state `mgpu` memory pooling.
* Density Hamiltonian mode: disjoint term batches, each sampled with 1,000 shots.
* Density shots mode: every worker evaluates all terms on its own shot shard.
  Shard counts sum to exactly 1,000. Reduce energies using their shot counts as
  weights, including uneven divisions such as 334/333/333 on three GPUs.
* Density hybrid mode: disjoint term batches, each with its own shot workers.
  Each term still receives exactly 1,000 samples. A three-GPU group uses two
  batches with 2+1 shot workers; a four-GPU group uses 2x2; an eight-GPU group
  uses 2x4. On one/two GPUs the hybrid mode reduces to the available shot mode.

The Hamiltonians contain I/Z terms. Density-matrix sampling shares the measured
Z-basis histogram within a term batch, and classical CPU parity reduction of
that batch is included in the timer. An Aer worker evolves the actual dense
matrix on its GPU; it does not simulate noisy statevector trajectories.

**1,000 shots per term is not always 1,000 physical samples per block.** With H
Hamiltonian batches, the density benchmark generates H x 1,000 physical samples
per block evaluation, while each term is still estimated using 1,000 samples.
Different term batches use independent random streams. Pure shot sharding uses
exactly 1,000 physical samples per block. All task/seed/shot allocations and
histograms are saved. Compare modes with these different sampling policies
explicitly stated; do not describe Hamiltonian-mode scaling as fixed-total-shot
scaling. Shot noise does not imply a gate-noise model.

## Timing definitions

The primary column is `average_energy_evaluation_time_s`:

* SEQ: sum of the ten full-circuit call durations / 10.
* SIEVE: sum of all complete local block-call durations / (10 x block count).

A block-call timer spans dispatch, all its batches/shards, waiting and final
energy aggregation. It does not average shard times or count each batch as
a new logical energy evaluation. Aer parameter binding, device simulation,
sampling, histogram reduction and worker communication are included.

Separate whole-protein fields avoid conflating local call latency with parallel
throughput:

* `whole_protein_average_energy_evaluation_time_s`: average of ten measured
  full-protein call durations, including block scheduling and aggregation.
* `whole_protein_energy_evaluation_total_s`: sum of those ten durations.
* `block_energy_evaluation_total_s`: sum of all local call durations, which can
  overlap on different GPUs and is not wall time.
* `evaluation_phase_wall_s`: wall time of the complete ten-evaluation loop,
  including progress-log writes between calls.
* `process_wall_s`: subprocess startup through exit, including preparation,
  validation references, warmup, cleanup and output writing.
* Setup and warmup times are also saved separately.

For example, with three blocks there are 30 local evaluations and ten complete
protein energies. Dividing whole-protein wall time by 30 measures throughput,
not the average local evaluation latency; that is deliberately not the primary
metric here.

## Capacity and scientific validation

Memory eligibility checks the full state required by the largest block, with
workspace headroom, against one GPU. Available memory is checked again inside
every worker. Eligible jobs that encounter allocation errors are recorded as
failures rather than successful or permanently skipped measurements.

| H100 80 GB, FP64 candidates | SEQ | SIEVE |
|---|---:|---:|
| Statevector | 9 (7/18 qubits) | 46 (through 87 total qubits; largest block 32) |
| Density matrix | 3 (7 qubits) | 20 (through 41 total qubits; largest block 14) |

These are memory estimates, not guarantees of successful execution. The local
L40S cards have less memory; the script uses actual GPU capacity at runtime.
GPU telemetry samples device memory once per second, so its recorded peak is
an observed lower bound and includes any other process using that device.

Before protein runs, an asymmetric two-qubit deterministic circuit checks bit
ordering, finite-shot sample counts, representation/device metadata and every
requested GPU. Analytic multi-GPU energies are checked against the recorded
one-GPU baseline. Density results include ten independent exact noiseless
statevector reference energies per block, calculated on the CPU outside all
timers. Reference evaluations and warmups are additional validation work, not
part of the ten timed calls. Finite-shot energies need not equal these exact
references; errors and RMSE are recorded without treating ordinary shot noise
as a failed simulation.

The experiment measures different simulator implementations. It does not isolate
only the mathematical difference between statevectors and density matrices.
It also does not demonstrate noisy-circuit performance, since no gate noise is
introduced.

## Output and resume

New output directories are named:

```text
GPU_scaling_<method>_statevector_fp64_0shots_10fixed/
GPU_scaling_<method>_density_matrix_fp64_1000shots_10fixed/
```

Each contains:

```text
identity.json                  configuration, source/binary hashes, package versions
workloads.json                 verified Hamiltonians, partitions and all ten vectors
hardware.json                  GPU UUIDs, model, capacity and CPU/thread settings
memory_eligibility.json         all protein eligibility decisions and memory bounds
preflight/                     deterministic GPU/backend check and its log
progress.log                   overall progress and per-case log paths
summary.csv                    per-protein/GPU/mode timing averages and statuses
qubit_summary.csv              means by total qubits, with included IDs and counts
evaluation_times.csv           every individual block evaluation and full-call time
status.json                    complete, failed and memory-skipped cases
cases/<protein>/<mode>/<N>gpu/  job, result, run.log, telemetry, skip/failure details
```

Density workers additionally save measurement histograms, shot/seed allocations,
simulation metadata and simulator binary hashes. Statevector workers save the
actual circuit MLIR and loaded plugin hashes. Completed cases require valid
job/result hashes and timing/aggregation checks before being resumed. Changing
configuration, code or the recorded environment requires a fresh output root;
existing measurements are not overwritten silently. Failed cases are retryable.

Optional environment controls exist for validation, but the launchers require
no command-line arguments: `VQE_DENSE_PROTEINS`, `VQE_DENSE_GPU_COUNTS`,
`VQE_DENSE_GPUS`, `VQE_DENSE_ROOT`, `VQE_DENSE_PRECISION`,
`VQE_DENSE_PARALLEL_MODES`, `VQE_DENSE_TIMEOUT_S`, and `VQE_DENSE_MODE`.
`VQE_DENSE_MODE=plan` generates an offline H100 memory plan without GPU access;
`VQE_DENSE_MODE=summary` regenerates tables from the saved statuses/results.

References: [CUDA-Q mqpu Hamiltonian batching](https://nvidia.github.io/cuda-quantum/latest/using/examples/multi_gpu_workflows.html),
[Aer density-matrix GPU support](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html).
