# Additional statevector and density-matrix benchmarks

Run `./run_statevector_scaling.sh` for analytic CUDA-Q mqpu Hamiltonian batching.
Run `./setup_density_matrix.sh` once per server, then
`./run_density_matrix_scaling.sh` for GPU density matrices with 1,000 shots per
term and Hamiltonian, shot and hybrid parallelism. No arguments are required.

Both cover GPU counts 1, 2, 4 and 8 and check all 55 proteins for memory
eligibility. SEQ uses ten full-circuit evaluations. SIEVE's corresponding
launchers use ten evaluations per lossless block. They record individual times,
the average local energy-evaluation time and actual whole-protein wall time.

See [the full run/settings guide](../DENSE_BACKEND_SCALING.md) and
[implementation validation](../DENSE_SCALING_VALIDATION.md).
