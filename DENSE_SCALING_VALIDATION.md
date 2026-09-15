# Dense-backend implementation validation

Validated on 2026-09-15 with the local L40S GPUs. Actual GPU tests used only
devices 2–5, with group sizes 1, 2 and 4. GPUs 0 and 1 were not used. The full
eight-GPU experiment and large memory-eligible cases remain for the production
run; eight-GPU allocation was checked by CPU tests.

## Completed GPU checks

| Profile and backend | Proteins | Modes | GPU counts | Complete cases |
|---|---|---|---|---:|
| SEQ statevector | 3ckz | Hamiltonian | 1, 2 | 2 |
| SIEVE statevector | 3ckz, 1e2k, 1qin | Hamiltonian | 1, 2, 4 | 9 |
| SEQ density matrix | 3ckz | Hamiltonian, shots, hybrid | 1, 2, 4 | 9 |
| SIEVE density matrix | 1e2k, 1qin | Hamiltonian, shots, hybrid | 1, 2, 4 | 18 |

All 38 cases completed: 380 complete protein energies and 740 local energy
evaluations. The one/two/three-block cases check that ten evaluations per block
means respectively 10/20/30 local calls, and that the primary average uses that
local count. Every complete case log was read and checked for all ten evaluation
records and absence of tracebacks/errors. Job/result/log hashes, shard and block
energy aggregation, shot weights, GPU ownership and timing denominators passed.

CUDA-Q statevector results matched their one-GPU analytic baselines. For the ten
3ckz vectors, independent Qiskit statevector expectations matched CUDA-Q within
1.43e-14 absolute energy. Aer results explicitly reported `method=density_matrix`
and `device=GPU`. The deterministic asymmetric preflight passed on all requested
devices, checking little-endian Pauli/count mapping. Every density case saved its
raw histograms and exact sample allocation.

For four-GPU SEQ density measurements, physical draws per evaluation were 4,000
in Hamiltonian mode, 1,000 in shots mode and 2,000 in hybrid mode. Every term
received 1,000 samples in all three modes. The one-GPU modes produced identical
energies with the same seeds. This verifies the explicitly documented distinction
between per-term and aggregate physical shots.

Resume skipped all nine completed SEQ density cases after validating their
records. Summary regeneration and argument rejection were checked. The isolated
setup script was executed successfully; compatible Qiskit/Aer packages were
installed below `GPU_scaling/dense_backend_dependencies`, not into the existing
CUDA-Q Python environment or backend installation.

## CPU checks

Ten unit tests cover disjoint Hamiltonian batching, exact reconstruction with
noncontiguous qubits, identity counted once, fixed shots per term in every mode,
uneven 334/333/333 weighting, histogram bit order, state-memory formulas, correct
local latency versus whole-protein wall time, the three-GPU hybrid 2+1 layout,
and eight-GPU block-first allocation. Run them with:

```bash
cd VQE_Docking_cudaq_tensornet-mps_seq-vqe/VQE_Docking
python -m unittest -v test_dense_scaling
```

Both the original CUDA-Q Python environment and the isolated density Python
environment regenerated and verified all 55 Hamiltonians. SEQ/SIEVE parameter
banks and every SIEVE block matched the existing 1M-shot MPS workload records.
Offline H100 80 GB FP64 memory candidates were SEQ/SIEVE 9/46 for statevectors
and 3/20 for density matrices. Source-provenance checks include both the shared
SEQ protein-model code and the SIEVE project code.

Test records are under `/tmp/dense_statevector_seq_final`,
`/tmp/dense_statevector_sieve_final`, `/tmp/dense_density_seq_final`, and
`/tmp/dense_density_sieve_final`. The audit is `/tmp/dense_scaling_validation.json`.
These are implementation checks, not production performance results, and were
not placed in the existing experiment-result directories.
