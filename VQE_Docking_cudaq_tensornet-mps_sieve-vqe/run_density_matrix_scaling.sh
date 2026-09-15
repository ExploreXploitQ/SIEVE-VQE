#!/usr/bin/env bash
# No arguments: lossless blocks first, then GPU density-matrix term/shot parallelism.
set -euo pipefail
export VQE_FIXED_SCALING_PROFILE=sieve-vqe VQE_DENSE_BACKEND=density_matrix
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../VQE_Docking_cudaq_tensornet-mps_seq-vqe/run_dense_backend.sh" "$@"
