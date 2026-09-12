# Additional shot sweep validation — 2026-09-12

- `run_shot_scaling.sh` takes no arguments. Default dry-run confirms 55 protein
  IDs × three total-shot budgets (2M/4M/8M) × four GPU counts (1/2/4/8), giving
  660 cases and 6,600 timed energy evaluations. Dry-run creates no result files.
- Four new CPU integration tests passed. They exercise all twelve shot/GPU
  combinations through the actual SEQ worker control flow with a stubbed
  `cudaq.observe`, confirming ten timed calls, three excluded warmups, correct
  shot arguments, shot allocation records, energies and timing normalization.
- Tests verify the separate per-shot output directories, failure propagation,
  retained logs and rejection of an incorrect shot budget in summary mode.
- The nine existing SEQ tests and three partition-engine tests also passed.
  Both shell launchers passed `bash -n`; the source diff passed `git diff --check`.
- No new GPU experiment was launched. These CPU checks do not establish native
  2M/4M/8M runtime performance or guarantee completion on another server.
- Existing 1M result files were not modified. The default `run.sh` workload
  remains 1M shots, GPUs 1/2/4/8, ten timed evaluations per protein/GPU case.

# Historical implementation validation — 2026-09-06

- Default no-argument plan: 55 protein IDs, GPUs 1–8, 440 cases,
  1000 total shots, linear EfficientSU2, exactly 4400 timed sampled evaluations.
- CPU construction: all 55 complete Hamiltonians matched the catalog's qubit
  counts, term counts and Hamiltonian hashes. All 550 parameter vectors saved.
- Nine CPU regression tests passed, including rejection of incorrect shot
  allocations, mismatched evaluation counts/timings, changed raw logs, missing
  one-GPU baselines, and failed worker processes.
- Runtime validation on NVIDIA L40S: 3ckz (7 qubits) and 4jpy (97 qubits) each
  completed on one and two GPUs. Four cases, 40 timed sampled evaluations.
- Additional 3ckz validation completed on one, three and six GPUs. Three cases,
  30 timed sampled evaluations. Native logs confirmed 334/333/333 shots on
  three GPUs and 167/167/167/167/166/166 shots on six GPUs.
- Three analytic reference workers completed, separately from the 70 sampled
  evaluations. Each worker also performed three excluded warmups.
- All case logs were inspected for tracebacks/backend errors. Every final
  result passed the validator; timing arithmetic, TSV row counts, baseline
  ratios, metadata, raw-file hashes and non-overlapping worker intervals matched.
- Rerunning the first validation reused all six existing worker results without
  additional evaluations. Summary-only mode also regenerated its four cases.
- GPU activity records captured contention with other processes, with no
  telemetry errors. These validation timings are not publication measurements.
- Only physical GPUs 2–7 were used. GPUs 0 and 1 were not used for validation.
  The complete eight-GPU runtime matrix has not been executed by this validation.

Raw validation records on this machine are outside production outputs:

- `/tmp/seq_scaling_cpu_validation_20260906`
- `/tmp/seq_scaling_gpu_validation_20260906`
- `/tmp/seq_scaling_shards_validation_20260906`

The original optimizer launcher is preserved byte-for-byte as
`run_optimization.sh`. Original SIEVE results and the original seq-vqe project
outside `GPU_scaling/SIEVE-VQE` were not modified.
