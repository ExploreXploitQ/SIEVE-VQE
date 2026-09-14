# Fixed energy scaling: settings and validation

The public launchers take no arguments. Each case runs once and computes
exactly ten timed energy evaluations at a saved parameter bank. Optimizers,
convergence tests and adaptive operator screening are outside these benchmarks.
Three warmup evaluations are recorded separately, outside the ten timed calls.
Analytic reference workers are also separate from sampling cases.

| Launcher | Workload | Shots | GPU counts | Sampling cases |
|---|---|---|---|---|
| SEQ-VQE `run.sh` | 55 full protein circuits | 1,000,000 | 1, 2, 4, 8 | 220 |
| SIEVE-VQE `run.sh` | 55 proteins, lossless partitions | 1,000,000 per block | 1, 2, 4, 8 | 220 |
| SIEVE-VQE `run_shot_scaling.sh` | 55 proteins, block-first execution | 2M, 4M, 8M per block | 1, 2, 4, 8 | 660 |
| SIEVE-ADAPT-VQE `run.sh` | 55 proteins, fixed ADAPT-pool circuits | 1,000,000 per block | 1, 2, 4, 8 | 220 |
| SIEVE-VQE `run_4jpy_block_shot_scaling.sh` | Three isolated 4jpy blocks | 1M, 2M, 4M, 8M | 1, 2, 4, 8 | 48 |

One complete partitioned protein energy sums all its block energies at the
same parameter index. For 4jpy, ten full energies require ten calls on each
25/36/36-qubit block: thirty timed block calls. Independent blocks may run
concurrently in the full-protein benchmarks. The isolated 4jpy matrix has
no block concurrency and contains 480 timed sampling evaluations.

The additional SIEVE `run_shot_scaling.sh` sweep uses the same full-protein
engine, scheduling and timing records as its 1M `run.sh`. It saves three shot
directories under `GPU_scaling_sieve_vqe_2000000_to_8000000shots_10fixed/`.
The complete sweep contains 6,600 full protein energies and 18,360 local block
calls (153 blocks × four GPU counts × three budgets × ten evaluations).
See `VQE_Docking_cudaq_tensornet-mps_sieve-vqe/FULL_PROTEIN_SHOT_SCALING.md`.

SEQ and SIEVE use linear EfficientSU2, four repetitions. The ADAPT profile
uses Hadamards followed by one Ry rotation per qubit, built with its existing
operator-pool kernel factory. This is an explicitly fixed product-state circuit,
not a learned ADAPT circuit or a measurement of adaptive optimization speed.

The full-protein records contain every energy-call duration, their sum and
average, the complete ten-evaluation phase duration, and whole worker-process
duration. `process_seconds_per_evaluation` is whole process duration divided
by ten, including setup, warmups and shutdown. Partitioned profiles additionally
export all block call timings. Overlapping block durations must not be summed
and relabeled as elapsed full-protein time.

The shared engine lives in the SEQ-VQE project. Keep the sibling projects
together. Earlier result directories are preserved; the updated benchmarks use
new output directories. The original SIEVE optimizer launcher is preserved as
`run_optimization_scaling.sh`; the original ADAPT launcher is
`run_optimization.sh`.

## Validation on 2026-09-06

All 34 CPU tests passed: 9 SEQ tests, 3 partition tests, 12 isolated-block
tests and 10 legacy epoch-validator tests. Partition tests execute the worker
control flow with a CPU CUDA-Q double, including one/two/four GPU schedules
and rejection of missing blocks, incorrect sums, counts, parameters and budgets.

CPU preparation verified all 55 full Hamiltonians against the original catalog
for both partitioned profiles. Every term is retained, partitions reconstruct
the full Hamiltonian exactly, each block has ten parameter vectors, and the
1/2/4/8 GPU assignments cover every requested device without duplicate
assignment. SIEVE's 4jpy block maps, terms and parameter vectors match the
existing isolated-block benchmark. All four no-argument launchers passed dry
runs, including the eight-GPU settings.

Six real sampling cases, plus three analytic reference workers, completed:

| Profile | Protein | GPUs tested | Timed full energies per case | Timed block calls per case |
|---|---|---|---|---|
| SEQ | 3ckz | 1, 4 | 10 | 10 |
| SIEVE | 4jpy | 1, 4 | 10 | 30 |
| Fixed ADAPT-pool | 4jpy | 1, 4 | 10 | 30 |

All sampling cases used one million shots. Only physical GPUs 4–7 were used:
GPU 7 alone for the baseline and the nested pool 7,6,5,4 for four GPUs. Native
device numbers in worker logs are relative to that visible pool. No physical
GPU 0 or 1 was used. Eight-GPU execution was not tested locally.

The complete logs, JSON results and TSV exports were checked for successful
completion, exact counts, timing arithmetic, parameter hashes, energy sums and
native shot allocations. The SEQ four-GPU trace confirmed 250,000 shots on
each device. The partitioned four-GPU traces confirmed the extra GPU sharing
one block's budget as 500,000 + 500,000 shots, with the other blocks on their
own GPUs. GPU contention was recorded, so these runs validate implementation
and are not a controlled scaling study. The full default matrices and the
updated isolated-block matrix were not run during this validation.

Local diagnostic records are outside the repository:

- `/tmp/fixed_energy_gpu_seq_20260906_v3/`
- `/tmp/fixed_energy_gpu_sieve_20260906_v3/`
- `/tmp/fixed_energy_gpu_adapt_20260906_v3/`
- `/tmp/fixed_energy_validation_sieve_20260906_v3/` (CPU preparation)
- `/tmp/fixed_energy_validation_adapt_20260906_v3/` (CPU preparation)
