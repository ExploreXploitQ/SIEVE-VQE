# Fixed ADAPT-pool energy benchmark

Run `./run.sh` without arguments. It runs all 55 protein IDs with 1,000,000
shots per partition on 1, 2, 4 and 8 GPUs: 220 cases, each run once.

Each case computes 10 complete protein energies at saved parameter vectors.
Every complete energy sums all lossless partition energies. Three warmups are
excluded and recorded separately. Each block receives ten timed calls; 4jpy
therefore has ten protein energies and thirty block calls.

The circuit is explicitly fixed: Hadamard preparation followed by one Ry
rotation on each qubit, using the existing ADAPT kernel factory and operator
pool. Bond cap is one. This is a representative fixed product-state circuit,
not an optimized/learned ADAPT result. Adaptive operator selection and gradient
screening are outside this benchmark; no optimization is performed.

Independent blocks run concurrently with disjoint GPU groups; extra GPUs
share each block's shot budget using tensornet-mps-mqpu-shots. All Hamiltonian
terms are retained, and parameters are identical across GPU counts.

Outputs: `GPU_scaling_sieve_adapt_vqe_1000000shots_10fixed/`. Records include
all ten full-energy timings, their average and phase wall time, whole-process
time, every block call, energies, analytic errors, parameters/Hamiltonian hashes,
native GPU shot allocation, and hardware telemetry. No independent repeats or
repeat-based confidence intervals are used.

The shared engine and operational environment controls are documented in
`../VQE_Docking_cudaq_tensornet-mps_seq-vqe/README_GPU_SCALING.md`.
Keep sibling projects together. The original adaptive optimizer launcher is
preserved as `run_optimization.sh`.
