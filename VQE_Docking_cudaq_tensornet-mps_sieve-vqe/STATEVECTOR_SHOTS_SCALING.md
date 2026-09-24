# SIEVE statevector scaling with 1,000 shots

Run without arguments from `GPU_scaling/SIEVE-VQE`:

```bash
./run_sieve_statevector_shots_scaling.sh
```

Alternatively, inside the SIEVE project run `./run_statevector_shots_scaling.sh`.
Use the CUDA-Q Python environment containing the native NVIDIA statevector
backend. The launcher also detects an existing `cudaq_local` installation.
`VQE_PYTHON=/path/to/python` selects another Python executable if necessary.
No density-matrix dependencies or backend compilation are required.

The benchmark covers all 55 catalog proteins, recording memory exclusions. It
uses native CUDA-Q `nvidia` FP64 statevectors, linear EfficientSU2 with four
repetitions, and 1, 2, 4, and 8 GPUs. Cases run sequentially; no optimizer or
full-width readout runs. Each case has three untimed warmups followed by ten
fixed-parameter whole-protein energy evaluations. The same ten parameter
vectors and exact Hamiltonian partitions are used at every GPU count.

## Scheduling and samples

Independent partitions receive GPUs first. If partitions outnumber GPUs, they
queue on distinct GPU workers. Surplus GPUs are distributed among partitions;
each such group samples replicas of its partition state concurrently. Each GPU
has a persistent process and an independent, recorded random seed for each
partition/evaluation/shard. Native statevector state preparation is repeated on
each replica; this cost is included, and GPU memory is not pooled.

The total is **1,000 physical samples per nonconstant partition per evaluation**,
not 1,000 per GPU. All I/Z terms use the same Z-basis samples. Three GPUs assigned
to one partition receive 334, 333, and 333 shots. Shard energies are weighted by
these counts, and the constant energy is added once. Three partitions therefore
use 3,000 samples per whole-protein evaluation at every GPU count. This is shot
parallelism inside each partition, not Hamiltonian batching. Actual counts,
seeds, assigned GPUs, and sampled bitstrings are saved for verification.

## Results and the GPU scaling figure

Results are written separately from the previous analytic statevector run:

```text
GPU_scaling_sieve_vqe_statevector_fp64_1000shots_10fixed/
```

- `whole_protein_scaling.csv`: the figure-ready metric, averaged over the same
  proteins completed at all four GPU counts; contains time, speedup, and speed
  increase percentage relative to one GPU.
- `whole_protein_scaling_cohort.json`: included/excluded proteins and timing scope.
- `summary.csv`: individual protein/GPU measurements and statuses.
- `evaluation_times.csv`: every measured partition call and whole-protein time.
- `cases/<protein>/shots/<N>gpu/result.json`: ten whole-protein times, energies,
  partition records, shot shards, and backend evidence.
- `memory_eligibility.json`: one-GPU state-storage estimate plus explicitly
  recorded workspace allowance for each partition.

For the Y axis use `mean_whole_protein_evaluation_time_s`, or
`speed_increase_percent = 100 * (T1 / TG - 1)`. The whole-protein timer includes
partition scheduling, IPC, state preparation, sampling, CPU energy reduction,
and aggregation. It excludes process startup, circuit setup, warmups, and
writing output files. Do not use `average_energy_evaluation_time_s` from the old
summary format for this figure: that field averages individual partition calls.

The H100 80-GB offline plan checks every protein, but actual device memory is
checked on the running server. An estimated fit is not a guarantee of success;
currently insufficient free memory remains a retryable failure. Large states
must fit one GPU regardless of how many replicas are used.

Completed cases resume only when workload, code, environment, and GPU identity
checks match. Failed cases retry on rerunning the launcher; one controller lock
prevents duplicate campaigns writing to the same output. Use idle GPUs for
publishable timing: contention is recorded but not removed from measurements.
No acceleration is assumed; at 1,000 shots, state replication and dispatch can
outweigh sampling gains.

An offline H100 plan (no GPU execution) is available with:

```bash
VQE_DENSE_MODE=plan ./run_sieve_statevector_shots_scaling.sh
```
