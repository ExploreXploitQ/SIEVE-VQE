# Single-block shot scaling for the remaining 46 proteins

Run from this project directory, with no arguments:

```bash
./run_remaining_block_shot_scaling.sh
```

This selects every non-97-qubit protein in the 55-protein catalog. Together
with `run_4jpy_block_shot_scaling.sh` (4jpy) and
`run_97qubit_block_shot_scaling.sh` (the eight other 97-qubit proteins), it
covers all 55 proteins. The default output is a separate directory:

```text
GPU_scaling_remaining_46_block_shots_linear_1000000_to_8000000_single_run/
```

## Exact partitions and experiment size

Partitions are the connected components of the full canonical Hamiltonian.
The controller rebuilds each Hamiltonian, verifies its original catalog
hash, and reconstructs it from all component Hamiltonians. No cross-block
term is dropped. The identity coefficient is assigned to block 0 once.

| Protein qubits | Proteins | Block sizes | Sampling cases |
|---:|---:|:---|---:|
| 7 | 3 | 7 | 48 |
| 18 | 6 | 9, 9 | 192 |
| 33 | 3 | 11, 11, 11 | 144 |
| 41 | 8 | 13, 14, 14 | 384 |
| 49 | 4 | 15, 17, 17 | 192 |
| 58 | 11 | 17, 20, 21 | 528 |
| 67 | 5 | 19, 24, 24 | 240 |
| 77 | 3 | 21, 28, 28 | 144 |
| 87 | 3 | 23, 32, 32 | 144 |
| **Total** | **46** | **126 blocks** | **2,016** |

Each block runs every combination of:

- **1,000,000 / 2,000,000 / 4,000,000 / 8,000,000 total shots** per evaluation.
- **1 / 2 / 4 / 8 physical GPUs**, with one logical QPU and a fixed total shot budget.
- **10 timed energy evaluations**, linear EfficientSU2, four circuit repetitions,
  RY/RZ rotations, bond cap 16, absolute and relative cutoffs 1e-12.
- **One run per configuration**, with no independent repeats. Three warmup
  evaluations per worker are excluded from the ten timed evaluations.

There are **20,160 timed sampling evaluations**. Analytic reference jobs run
separately, once for each of the 126 blocks, using the same ten parameter
vectors and three warmups. References and warmups are additional work, not
part of the sampling-case count. Parameter seeds, measurement seeds, the
CUDA-Q worker, shot sharding, timing, and result validation match the existing
4jpy benchmark. These are fixed evaluations, not optimizer iterations.

Blocks and proteins run sequentially. Only shots within the current block
are parallelized across its assigned GPUs. A 7-qubit protein stays in one
block because its Hamiltonian is connected. The six 18-qubit proteins have
two exact components; forcing three blocks would change the partition test.

## Timing and evidence

The primary metric is **evaluation-phase wall seconds / 10**. It includes
the complete observe call and expectation extraction, excluding Hamiltonian
preparation, warmup, analytic reference jobs, validation, and file I/O.

Each protein and the combined suite receive:

- `matrix_summary.tsv`: timing, fixed-shot speedup, efficiency, and energy RMSE.
- `weak_scaling_summary.tsv`: the (1 GPU, 1M shots), (2, 2M), (4, 4M), (8, 8M) diagonal.
- `trial_summary.tsv`: all ten-evaluation phase times, average times, warmup
  times, worker process times, and per-GPU shot budgets.
- `case_status.tsv`, plus suite `protein_status.tsv` and `suite_status.json`.
- Suite `energy_evaluations.tsv`: individual call times, energies, analytic
  reference energies, errors, parameter/Hamiltonian hashes, and result paths.
- Per-protein PNG/PDF plots and a report.

Each case retains `job.json`, `run.log`, `driver.json`, `worker_result.json`,
and validated `result.json`. Workloads retain every parameter vector and
Pauli term. Provenance records source/plugin hashes, environment, hardware,
GPU snapshots, and backend logs confirming shot allocation. Block indices
in records start at 0. For example:

```text
1e2k/block_0_9q/1000000shots/8gpu/repeat_0/result.json
```

Strong speedup compares the same protein, block, and shot count:
`t(1, S) / t(P, S)`. Weak efficiency is
`t(1, 1M) / t(P, P * 1M)`. Baselines never mix proteins or blocks. The matrix
enables both analyses; acceleration must be established from measured
timings. A flat weak-scaling curve alone can reflect fixed overhead. No
repeat-based confidence intervals can be estimated from one independent run.

## Environment, resume, and checks

The launcher uses the same `cudaq-env` and custom `tensornet-mps-mqpu-shots`
installation/source as the 97-qubit launchers. It requires eight matching
idle GPUs. Default masks are 7; 7,6; 7,6,5,4; and 7,6,5,4,3,2,1,0.
Keep the sibling SEQ-VQE directory containing the original protein catalog.

Rerun the same command to resume validated cases. Configuration, source,
plugin, parameter, and hardware mismatches are rejected. Failures retain
case logs and partial summaries. The controller does not start the old
full-protein Stage 1 runner or overwrite the 97-qubit output directories.

Optional environment controls (no command-line arguments required):

```bash
VQE_BLOCK_SCALING_MODE=dry-run ./run_remaining_block_shot_scaling.sh
VQE_BLOCK_SCALING_MODE=prepare ./run_remaining_block_shot_scaling.sh
VQE_BLOCK_SCALING_MODE=summary ./run_remaining_block_shot_scaling.sh
VQE_REMAINING_BLOCK_SCALING_ROOT=/path/to/new/results ./run_remaining_block_shot_scaling.sh
```

Dry-run needs only Python and creates no output. Prepare rebuilds and checks
all 46 workloads on CPU without initializing CUDA-Q or starting GPU work.
`CUDAQ_LOCAL`, `CUDAQ_CUSTOM_BACKEND`, and the eight-entry `VQE_VISIBLE_GPUS`
overrides work as in the existing launchers.

The new files are `run_remaining_block_shot_scaling.sh`,
`VQE_Docking/benchmark_remaining_block_shot_scaling.py`, and
`VQE_Docking/remaining_protein_block_catalog.json`, plus this documentation
and `VQE_Docking/test_remaining_block_shot_scaling.py`. The existing benchmark
worker is reused without modification.

## Validation performed

All 20 regression checks across `test_block_shot_scaling.py`,
`test_97qubit_block_shot_scaling.py`, and
`test_remaining_block_shot_scaling.py` passed, including reports and plots
for one-, two-, and three-block proteins, incomplete baselines, and isolated
per-protein timing exports. Shell syntax and the no-argument dry-run passed.

Actual CPU preparation checked all 46 Hamiltonian hashes, exact reconstruction
into 126 blocks, and ten parameter vectors per block. A second preparation
reused all 46 workload files with unchanged content hashes.

On local NVIDIA L40S GPU 2, all blocks of 3ckz (7q), 1e2k (18q), and 1yc4
(87q) passed six sampling cases at 1,000,000 shots and six analytic reference
cases. Each worker recorded ten timed evaluations and three excluded warmups.
All twelve complete worker logs were inspected with no errors found. Reusing
each completed job launched no additional evaluations and changed no case
files. These were single-GPU execution checks; the full 2,016-case scaling
suite and its new eight-GPU measurements have not been run.

Validation records were written outside the production output tree under
`/tmp/remaining_block_validation_6AXWP7ar/`, with GPU checks in `gpu2_smoke/`.
