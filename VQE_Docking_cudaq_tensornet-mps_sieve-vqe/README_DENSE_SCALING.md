# Additional statevector and density-matrix benchmarks

Run `./run_statevector_scaling.sh` for analytic CUDA-Q mqpu Hamiltonian batching.
Run `./setup_density_matrix.sh` once per server, then
`./run_density_matrix_scaling.sh` for GPU density matrices with 1,000 shots per
term and Hamiltonian, shot and hybrid parallelism. No arguments are required.

Both cover GPU counts 1, 2, 4 and 8 and check all 55 proteins for memory
eligibility. SIEVE schedules blocks first, then batches terms or shards shots
inside each GPU group. Every block receives ten timed evaluations. Primary
averages use all local block-call times and their actual count; whole-protein
elapsed times are recorded separately.

See [the full run/settings guide](../DENSE_BACKEND_SCALING.md) and
[implementation validation](../DENSE_SCALING_VALIDATION.md).
