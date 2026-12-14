"""Rebuild each SIEVE strategy's saved final state as Qiskit circuits and run it on IBM hardware.

Modules:
  hamiltonian  diagonal protein Hamiltonian, energies from Z moments / counts
  circuits     gate-for-gate Qiskit versions of the CUDA-Q kernels the strategies use
  strategies   one loader per strategy: saved outputs -> experiments + energy combiner
  exact        exact Z moments of a circuit (statevector or Aer MPS), no shot noise
  hardware     compile for a Heron backend and run one energy evaluation with SamplerV2
"""
