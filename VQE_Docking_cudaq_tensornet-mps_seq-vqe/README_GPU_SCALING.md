# Full-protein GPU shot scaling

Run from this directory, with no arguments:

```bash
./run.sh
```

Defaults: all 55 catalog protein IDs (50 distinct sequences), GPUs 1, 2, 4 and 8,
1,000,000 **total** shots per evaluation, linear EfficientSU2 with four repetitions,
and exactly 10 timed energy evaluations per case. That is **220 cases and 2200
timed sampled evaluations**. One full protein circuit runs at a time. One logical
QPU uses all selected physical GPUs to split shots; there is no partition,
protein or parameter-vector parallelism. For example, four GPUs receive
250,000 shots each, and eight receive 125,000 each.

The same ten saved parameter vectors are used for every GPU count for each
protein. These are fixed-work evaluations, not optimizer iterations or a
converged VQE run. Each case has three excluded warmups and one independent
run. There are also 55 separate one-GPU analytic reference workers, each
evaluating the same parameter bank for energy-error checks. Analytic references
are MPS expectations at fixed parameters, not ground-state energies.

The full compressed Hamiltonian is retained and verified against the catalog.
For example, 4jpy uses one **97-qubit** circuit. Bond cap is
`min(16, 2**(qubits//2))`; absolute and relative cutoffs are `1e-12`.
The prepared-state copy mode and backend source/plugin hashes are recorded.

## Records

Outputs go to `GPU_scaling_seq_vqe_1000000shots_10fixed/`.
The earlier `GPU_scaling_all_proteins_1000shots_linear/` results are preserved.

| File | Contents |
|---|---|
| `progress.log` | Live controller and complete worker output, including failures |
| `scaling_summary.tsv` | Each protein/GPU time, actual count, speedups, efficiency, throughput, energy error, allocation and contention flags |
| `energy_evaluations.tsv` | Every individual call's precise time, energy, analytic reference, error and parameter-vector hash |
| `qubit_scaling_summary.tsv` | Speedups grouped by circuit size; duplicate workload counts |
| `case_status.tsv` | Complete, failed, or pending/invalid status for every requested case |
| `workloads.json` | Full Hamiltonians, exact parameter vectors, dimensions, gate counts and checksums |
| `experiment.json` | Scientific settings, random execution order, source/package versions, GPU UUIDs and hardware inventory |
| `cases/<protein>/<N>gpu/` | Per-case job, raw/final result, circuit IR, full log, driver times, and GPU telemetry before/during/after execution |
| `references/<protein>/` | Analytic reference records |
| `scaling_overview.png`, `.pdf` | Speedup curves by GPU and qubit count |

Primary average time is the sum of synchronous energy-call durations divided by
10. Both total time in the calls and elapsed time of the complete ten-evaluation
phase are saved. Whole worker-process time, worker setup and warmup times are
separate. `process_seconds_per_evaluation` also saves whole worker-process time
divided by ten; it includes setup, warmups and shutdown. Logging occurs after the timed phase. There are no isolated GPU-kernel
timers; these measure full expectation calls, including state preparation,
copies, sampling and result collection.

Fixed-protein strong speedup is `time(1 GPU) / time(P GPUs)`. Every GPU setting
uses the same 1,000,000-shot budget. The qubit-size comparison does not automatically
establish weak scaling: that analysis requires a separately justified mapping
of growing computational workloads to GPU counts. No weak efficiency is
invented from arbitrary protein pairs. Within-case standard deviation measures
variation across parameter vectors, not an uncertainty interval across repeats.

## Operation and validation

The launcher finds the local custom CUDA-Q installation. It uses `cudaq-env`'s
Python if available; a compatible preconfigured Python works without conda.
`CUDAQ_LOCAL`, `CUDAQ_CUSTOM_BACKEND` and `VQE_PYTHON` can override discovery.
The original copied optimizer launcher is preserved as `run_optimization.sh`.

The default GPU pool is 0–7, with nested masks starting at GPU 7. An inherited
`VQE_VISIBLE_GPUS` or `CUDA_VISIBLE_DEVICES` is respected. A pool too small for
the requested matrix causes an error, never a silent reduction to fewer GPUs.
GPU contention is recorded and does not block execution. A contended timing is
not evidence of performance under exclusive access.

Completed results are reused only after validating job/configuration hashes,
exact evaluation counts, timing arithmetic, raw-file hashes, loaded plugin,
and native GPU/shot allocation traces. Interrupted or invalid cases are archived
before rerunning. Source, scientific settings or hardware changes require a
new output directory. A lock prevents concurrent controllers in one directory.

Optional environment controls support checking and small validation runs; none
are needed for the full experiment:

```bash
VQE_SEQ_SCALING_MODE=dry-run ./run.sh
VQE_SEQ_SCALING_MODE=prepare ./run.sh   # CPU-only full Hamiltonian preparation
VQE_SEQ_SCALING_MODE=summary ./run.sh   # Rebuild tables from recorded results
VQE_VISIBLE_GPUS=2,3 VQE_SEQ_SCALING_GPU_COUNTS=1,2 \
  VQE_SEQ_SCALING_PROTEINS=3ckz,4jpy \
  VQE_SEQ_SCALING_ROOT=/tmp/seq-validation ./run.sh
```

CPU regression checks: `python3 -m unittest discover -s VQE_Docking -p test_protein_shot_scaling.py`.

## Shared fixed-energy engine

The sibling SIEVE-VQE and SIEVE-ADAPT-VQE launchers use this project's engine
with explicit profiles. Their defaults are 55 proteins, 1/2/4/8 GPUs, one million
shots per block, and 10 complete protein energies per case. Each complete energy
sums every partition; all blocks use the same parameter index before proceeding
to the next. Their per-block records are additional to the full-protein timers.
SEQ uses full circuits at the same 1/2/4/8 GPU counts. All profiles run each setting once,
with three excluded warmups and separately stored analytic references.

SIEVE-ADAPT uses a declared fixed H+Ry operator-pool circuit, with one Ry rotation
per qubit and a product-state bond cap of one. It is not a learned ADAPT snapshot
and does not benchmark adaptive operator selection or optimizer convergence.
Keep the sibling projects together; the shared launcher and Python modules are
part of their benchmark dependencies.
