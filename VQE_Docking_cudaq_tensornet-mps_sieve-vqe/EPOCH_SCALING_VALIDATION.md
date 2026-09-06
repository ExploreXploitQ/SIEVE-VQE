# Fixed complete-protein energy benchmark

Run `./run.sh` without arguments. All 55 protein IDs use 1,000,000 shots at
1, 2, 4 and 8 GPUs: 220 cases, each run once.

Each case computes exactly **10 complete protein energies** at saved parameter
vectors. A protein energy is the sum of every lossless partition energy at the
matching parameter-vector index. Thus 4jpy has 10 full energies and 30 timed
block calls (10 calls on each 25/36/36-qubit partition). There is a barrier after
each complete energy; later parameter vectors do not overlap earlier ones.
Three complete warmup evaluations are excluded and recorded separately.

This path has no optimizer or convergence stopping. It retains linear
EfficientSU2, four repetitions, all Hamiltonian terms, and independent blocks
first with disjoint GPU groups for shot sharing. Parameters are identical
across GPU counts. Exact Hamiltonian connected components are used, so a
connected seven-qubit Hamiltonian remains one block.

The primary average is the sum of ten full-energy call durations divided by ten.
The ten-evaluation phase wall time and whole worker-process time are also saved.
`block_energy_evaluations.tsv` contains every underlying block's time, energy,
parameter hash and actual GPU group. Summed overlapping block times must not
replace elapsed full-protein time. Initial compilation within warmups is
excluded from primary timings but included in whole worker time.

Default output: `GPU_scaling_sieve_vqe_1000000shots_10fixed/`. Earlier result
folders are preserved. The shared engine and launcher live in the sibling
SEQ-VQE project, so keep all project directories together when copying/cloning.
The same VQE_SEQ_SCALING_MODE/ROOT/PROTEINS/GPU_COUNTS environment controls
work for these fixed-energy launchers; no arguments are required.

`run_all_scaling.sh` runs this benchmark and then the separate 4jpy isolated
block shot matrix. That second benchmark has no block concurrency.

The previous COBYLA driver is preserved as `run_optimization_scaling.sh`.
It retains the requested 30-evaluation budget and SciPy's parameter-dependent
minimum. Its historical timing and recovery notes follow; they do not describe
the new fixed-energy `run.sh`.

## Historical recovery after a jq validation error

The recovery notes below describe the earlier 1,000-shot driver and its
matching application sources. Use that historical version to regenerate
summaries for that experiment.

The previous `run.sh` could report `Range bounds must be numeric` with jq 1.8
after CUDA-Q successfully completed an epoch. The filter bound `$num_blocks`
inside an `and` expression. jq 1.8 changed binding precedence, so this bound a
boolean instead of the numeric block count. The corrected filter binds and
checks the count before evaluating the conditions.

Install the corrected `run.sh` in the same project directory as the old one.
After the current benchmark process has stopped, rebuild its summaries:

```bash
VQE_BENCHMARK_SUMMARY_ONLY=1 ./run.sh
```

Use the same `CUDAQ_LOCAL`, output root, GPU pool, and case-selection environment
variables as the original run. Summary-only mode does not launch optimization.
The next normal invocation keeps cases that pass validation.

Recovery accepts the exact previous driver SHA-256
`ebdf8432db49c3c225642279025b3d3e402ef9088dc332871ce07d61911b8cd9`
only when the other source hashes and experiment configuration still match.
Original `benchmark_config.env` files are retained. A stale `FAILED` marker is
removed only after the application exit status, completion marker, result
files, measurement records, and configuration all pass validation. An actual
application failure or a changed experiment remains rejected.

The later addition of direct energy-call timing changes `subspace_vqe.py` and
its source fingerprint. Results collected before that addition cannot gain
individual call timings through summary regeneration. The recovery above is
for replacing the validator alone while retaining the original application
sources. With the updated timing code installed, the normal driver preserves
mismatched cases in its archive before rerunning them.

CPU regression checks use a recorded 3ckz three-GPU summary:

```bash
cd VQE_Docking
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v test_epoch_scaling_validation
JQ_BINARY=/path/to/another/jq PYTHONDONTWRITEBYTECODE=1 \
  python3 -m unittest -v test_epoch_scaling_validation
```

On 2026-09-05, the failure was reproduced in a real three-GPU run with jq 1.8.1.
After the fix, six fresh cases passed: 3ckz and 1e2k, each at 1, 3, and 6 GPUs.
Only physical GPUs 2–7 were used. The six CPU regression tests also passed with
jq 1.6 and 1.8.1, including malformed records and changed-source rejection.

The requested COBYLA budget is still 30. SciPy increases it when the parameter
count requires a larger minimum: the three 3ckz blocks use 30 + 32 + 30 = 92
evaluations, and the two 1e2k blocks use 92 + 92 = 184. These effective budgets
are recorded and checked against the one-GPU baseline. These diagnostics ran
on occupied GPUs and are not a controlled scaling performance measurement.

## Legacy optimizer energy-evaluation timing

Run `./run_optimization_scaling.sh` without arguments. Each new block record in `stage_summary.json`
contains `evaluation_times_s` (one duration per optimizer energy call),
`energy_evaluation_count`, `energy_evaluation_total_s`, and
`average_energy_evaluation_time_s` (total divided by count). The timer uses
`time.perf_counter()` around the synchronous block energy call, including
parameter conversion, host submission, backend execution and waiting for the
result. It excludes optimizer work, callbacks and checkpoint writes between
calls. First-call setup within that call is included; no warmup is discarded.
The initial whole-system energy and final readout are outside these block
objective-call measurements.

The count, total and average are also exported to `block_scaling_summary.tsv`.
`epoch_scaling_summary.tsv` contains the same three fields aggregated across
all blocks: sum of call durations / sum of actual call counts. This is a
weighted average, including when SciPy gives blocks different evaluation
counts. The aggregate is also stored in `block_phase_trace` in the JSON.

The existing `seconds_per_objective_evaluation` remains block optimization
wall time / actual evaluations, including optimizer overhead. The epoch's
`wall_s_per_objective_evaluation` remains elapsed block-phase wall time / all
evaluations, a throughput measure when blocks run concurrently. Summed call
durations can overlap across blocks and must not replace the elapsed epoch
wall time used for whole-epoch scaling.

The validator checks the individual duration count, total and average, plus
their consistency with the epoch aggregate. Legacy records without direct
timing leave these new TSV columns empty; their block-wall averages are never
relabeled as directly measured call averages. Provenance checks still apply.

The timing addition passed eight CPU tests on each of jq 1.6 and 1.8.1, plus
two real 3ckz cases at one and three GPUs (physical GPU 7 and GPUs 5,6,7).
All 184 call durations, six block averages, and two weighted epoch averages
matched their JSON and TSV records. The entire controller log was checked.
The temporary diagnostic run folders were removed after validation at the
user's request. The small regression fixture remains under
`VQE_Docking/test_data/` so the validator tests can run without GPUs.
