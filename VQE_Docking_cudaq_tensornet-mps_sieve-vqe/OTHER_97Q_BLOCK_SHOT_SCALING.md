# Single-block shot scaling for the other 97-qubit proteins

Run from this project directory, without arguments:

```bash
./run_97qubit_block_shot_scaling.sh
```

This runs **3d7z, 4aoi, 4cig, 4clj, 4fp1, 4tmk, 5nkb, and 6udv**.
4jpy retains its separate `run_4jpy_block_shot_scaling.sh` and existing records.
The new runner does not rerun full-protein Stage 1 or modify `run_all_scaling.sh`.

Each protein is checked against the same catalog as Stage 1, including its
Hamiltonian hash. Its Hamiltonian must reconstruct exactly from three
25/36/36-qubit blocks, with zero crossing or dropped terms. Each block is
tested at **1,000,000 / 2,000,000 / 4,000,000 / 8,000,000 total shots**, using
**1 / 2 / 4 / 8 physical GPUs**. Blocks run separately: **shot parallelism
only**, one logical QPU, no concurrent block scheduling.

There are **384 sampling configurations and 3,840 timed energy evaluations**.
Each case runs once with exactly ten fixed parameter vectors, three excluded
warmups and no independent repeats. The linear EfficientSU2 circuit, seeds,
bond cap, cutoffs, GPU masks, measurement worker, timers and result validation
are shared with the unchanged 4jpy implementation. Analytic references are
computed separately: three reference processes per protein.

Default output:

```text
GPU_scaling_other_97qubit_block_shots_linear_1000000_to_8000000_single_run/
  run.log
  suite.json
  suite_status.json
  protein_status.tsv
  matrix_summary.tsv
  weak_scaling_summary.tsv
  trial_summary.tsv
  energy_evaluations.tsv
  case_status.tsv
  REPORT.md
  3d7z/
    workload.json
    experiment.json
    references/
    block_0_25q/1000000shots/1gpu/repeat_0/
      job.json
      run.log
      driver.json
      worker_result.json
      result.json
    ...
  ...
```

Each protein also receives its own summary tables and PNG/PDF scaling plots.
Raw records retain all ten energies and individual call durations, the full
ten-evaluation phase time, warmup time, whole-worker time, analytic errors,
parameter and Hamiltonian hashes, software/plugin hashes, GPU snapshots, and
native traces confirming physical GPU shot allocations. Combined tables add
protein IDs; every scaling baseline stays within the same protein and block.

The primary time remains **evaluation-phase wall seconds / 10**, including
observation and expectation extraction. `energy_evaluations.tsv` also enables
the arithmetic mean of the individual recorded calls. Strong scaling holds
total shots fixed; weak scaling uses the (1 GPU,1M), (2,2M), (4,4M), (8,8M)
diagonal. These are fixed energy evaluations, not optimizer iterations.

Rerun the same command to resume valid completed cases. The controller stops
on failure and preserves case logs and partial summaries. Changed source,
configuration, backend or hardware requires a new output directory. A run
does not guarantee monotonically improving timings; every measured case is
retained.

The environment matches the 4jpy runner: `cudaq-env`, the custom CUDA-Q shots
backend and its sources, and eight matching idle GPUs. Keep the sibling
SEQ-VQE directory containing `VQE_Docking/protein_scaling_catalog.json`.
Default GPU masks are 7; 7,6; 7,6,5,4; and 7,6,5,4,3,2,1,0.

Optional environment controls, still without command-line arguments:

```bash
VQE_BLOCK_SCALING_MODE=dry-run ./run_97qubit_block_shot_scaling.sh
VQE_BLOCK_SCALING_MODE=prepare ./run_97qubit_block_shot_scaling.sh
VQE_BLOCK_SCALING_MODE=summary ./run_97qubit_block_shot_scaling.sh
VQE_97Q_BLOCK_SCALING_ROOT=/path/to/new/results ./run_97qubit_block_shot_scaling.sh
```

Dry-run requires only Python and creates no files. Prepare validates the real
workloads on CPU without initializing CUDA-Q or launching GPU work. The
`CUDAQ_LOCAL`, `CUDAQ_CUSTOM_BACKEND`, and eight-entry `VQE_VISIBLE_GPUS`
environment overrides work as in the 4jpy runner.

## Validation

The 15 CPU regression checks in `test_block_shot_scaling.py` and
`test_97qubit_block_shot_scaling.py` passed. Real CPU preparation of all eight
proteins verified their 97-qubit Hamiltonian hashes against both the catalog
and the recorded Stage 1 workloads, exact 25/36/36 components, and ten stored
parameter vectors per block. A second preparation reused all eight cached
workloads unchanged. Validation used temporary directories and launched no
GPU workers. GPU execution of these additional proteins remains to be run.
