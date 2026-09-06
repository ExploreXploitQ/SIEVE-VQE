# 4jpy block shot scaling

Run from this directory, without arguments:

    ./run_4jpy_block_shot_scaling.sh

The experiment measures all 96 configurations: three exact 4jpy blocks
(25/36/36 qubits), four total-shot counts (1000, 2000, 4000 and 8000), and eight
physical-GPU counts (1 through 8). Each block is tested separately.

Each configuration has **five fresh-process repeats**, each containing
three warm-up evaluations and **exactly 10 timed energy evaluations**.
That is 480 sampling trials and 4,800 timed sampling evaluations.
“Iteration” here means an energy evaluation: there is no COBYLA optimizer,
budget inflation, or convergence-dependent stopping.

The fixed circuit is linear EfficientSU2 with four repetitions and ry/rz
rotations. The backend is tensornet-mps-mqpu-shots, with prepared-state
copying, bond cap 16, and absolute/relative SVD cutoffs of 1e-12. These
explicit cutoffs are stricter than the custom backend's default 1e-5.
Compare this matrix internally; older circular-ansatz/epoch results have
different configurations and timing scopes.

Each block has a stored bank of 10 parameter vectors. Every shot/GPU count
and repeat uses the same bank. Parameter seeds are 0/1/2 for blocks 0/1/2;
measurement seeds are 0–4 across repeats. Configurations are shuffled
reproducibly within each repeat to reduce order bias.

The controller reconstructs the full Hamiltonian from the block terms and
requires zero crossing or dropped terms. The identity offset belongs only
to block 0. Analytic expectations for the same 10 parameter vectors are
computed once per block on one GPU, outside sampling timings. These are
energy-error references at fixed parameters, not ground-state energies.

## Metrics

The primary unit is **seconds per energy evaluation**:

    t(P,S) = evaluation_phase_wall_s / 10

The timer includes circuit execution, state replication, sampling, energy
reduction, and retrieving completed expectations. Hamiltonian preparation,
warm-ups/JIT, analytic reference work, validation, and file I/O are excluded.
Warm-up and whole-worker timings are recorded separately.

The complete 10-evaluation block time is `evaluation_phase_wall_s` in
`trial_summary.tsv`; `process_wall_s` includes worker startup, setup,
warm-ups and shutdown. For post-processing, define a sequential benchmark
epoch as 10 evaluations of each of the three partitions (30 total), reusing
the same GPU group. Sum the three `evaluation_phase_wall_s` values with
matching GPU count, shot count and repeat, only when all three are complete.
Label this **reconstructed sequential epoch compute time**. It excludes
setup and warm-ups and does not measure a concurrent SIEVE optimization
epoch. Use fixed shots for strong scaling and shots = 1000 times the GPU
count for weak scaling. Compute each repeat's sum before summarizing repeats.

- Same-shot strong speedup: t(1,S) / t(P,S).
- Strong efficiency: same-shot speedup / P.
- Weak efficiency on the S=1000P diagonal: t(1,1000) / t(P,1000P).
  The selected shot counts provide weak-scaling points at 1, 2, 4 and 8 GPUs.
  Fixed-shot strong-scaling comparisons still cover all GPU counts 1–8.
- Shot throughput: S / t(P,S). Diagonal terms share the measurement stream;
  do not multiply shot throughput by the number of Hamiltonian terms.
- Scaled-work throughput gain: P times weak efficiency. This is distinct
  from speedup against one GPU at the same total shots.

A flat weak curve alone does not prove acceleration: fixed overhead can
dominate when sampling is cheap. Use the same-shot comparisons as well.
These are **single-block shot scaling** results. The old epoch-wall /
summed-evaluations metric measured throughput across concurrent blocks.

Timing uncertainty is a Student-t 95% interval across five trial means.
Energy RMSE compares sampled and analytic expectations at matching
parameters. Finite-shot energies need not match bit-for-bit across GPUs.

## Outputs and restart

Default output directory: GPU_scaling_4jpy_block_shots_linear/.

- experiment.json: settings, source/plugin hashes, software and GPU inventory.
- workload.json: exact block maps, full Hamiltonians, parameters and hashes.
- references/: analytic expectations and reference execution logs.
- block_*/.../repeat_*/: job, 10 raw timings/energies, warm-up/process
  timings, GPU snapshots, native traces, validated result and content hash.
- matrix_summary.tsv, trial_summary.tsv, weak_scaling_summary.tsv:
  timing, uncertainty, speedup, efficiency, throughput and energy error.
- case_status.tsv, summary.json, REPORT.md: completeness and definitions.
- PNG/PDF scaling curves and a PNG timing matrix.

Rerun the same command to resume. Valid results are reused; incomplete or
corrupted trials are archived before rerunning. Changed source, settings,
backend binary or hardware require a new output directory. Partial cases
are never treated as complete scaling baselines.

The launcher prefers this repository's GPU/cudaq_local installation and
uses the cudaq-env conda environment. One logical QPU owns the entire
physical-GPU group. Multi-GPU results require native traces confirming
every device's actual shot count. Default masks keep physical GPU 7 as
the primary at every GPU count; workers use UUIDs for unambiguous binding.

Eight matching idle GPUs are required. Cases run sequentially and the
controller refuses to launch a trial while other compute processes use
the selected GPUs. Prefer an exclusive scheduler allocation: a preflight
check cannot prevent unrelated jobs from starting afterward.

Optional operational controls, still without command-line arguments:

    VQE_BLOCK_SCALING_MODE=dry-run ./run_4jpy_block_shot_scaling.sh
    VQE_BLOCK_SCALING_MODE=prepare ./run_4jpy_block_shot_scaling.sh
    VQE_BLOCK_SCALING_MODE=summary ./run_4jpy_block_shot_scaling.sh
    VQE_BLOCK_SCALING_ROOT=/path/to/results ./run_4jpy_block_shot_scaling.sh

Prepare mode validates and stores the workload on the CPU only. Dry-run
does not create results or initialize CUDA-Q. VQE_VISIBLE_GPUS can select
an eight-device pool; CUDAQ_LOCAL and CUDAQ_CUSTOM_BACKEND can select an
installation and its matching sources. Scientific settings are fixed in
the benchmark helper.


## Updating before the second benchmark starts

`run_all_scaling.sh` starts the 4jpy launcher only after `run.sh` succeeds.
While the first benchmark is still running, the 4jpy Python helper and its
shell launcher may be updated before the second stage launches. Those files
are not used or fingerprinted by the first benchmark. Leave the active
`run_all_scaling.sh`, `run.sh`, application and shared backend sources intact.
The running wrapper will read the updated 4jpy files when it starts that stage.

Do not edit benchmark sources once the 4jpy stage has started: its controller
and later worker processes must use the same settings and source hashes.
An output directory prepared under the previous 30-evaluation, eight-shot-count
configuration cannot be reused for this configuration. Preserve that directory
under a different name before starting the new run, if it exists.
