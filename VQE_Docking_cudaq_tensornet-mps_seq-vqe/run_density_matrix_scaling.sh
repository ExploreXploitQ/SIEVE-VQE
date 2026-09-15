#!/usr/bin/env bash
# No arguments: GPU density matrices, 1000 shots per term, ten evaluations.
set -euo pipefail
export VQE_FIXED_SCALING_PROFILE=seq-vqe VQE_DENSE_BACKEND=density_matrix
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_dense_backend.sh" "$@"
