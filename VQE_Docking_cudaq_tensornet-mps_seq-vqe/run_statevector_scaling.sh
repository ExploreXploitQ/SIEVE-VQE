#!/usr/bin/env bash
# No arguments: analytic statevector, Hamiltonian batching on mqpu, ten evaluations.
set -euo pipefail
export VQE_FIXED_SCALING_PROFILE=seq-vqe VQE_DENSE_BACKEND=statevector
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_dense_backend.sh" "$@"
