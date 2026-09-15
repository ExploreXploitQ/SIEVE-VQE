#!/usr/bin/env bash
# No arguments: lossless blocks first, then analytic mqpu Hamiltonian batching.
set -euo pipefail
export VQE_FIXED_SCALING_PROFILE=sieve-vqe VQE_DENSE_BACKEND=statevector
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../VQE_Docking_cudaq_tensornet-mps_seq-vqe/run_dense_backend.sh" "$@"
