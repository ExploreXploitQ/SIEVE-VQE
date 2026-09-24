#!/usr/bin/env bash
# SIEVE partitions first; 1000 shared Z samples/partition; then shot parallelism.
set -euo pipefail
if [ "$#" -ne 0 ]; then echo "Run this launcher without arguments." >&2; exit 2; fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VQE_FIXED_SCALING_PROFILE=sieve-vqe VQE_DENSE_BACKEND=statevector
export VQE_DENSE_SHOTS=1000 VQE_DENSE_PARALLEL_MODES=shots
export VQE_DENSE_GPU_COUNTS=1,2,4,8 VQE_DENSE_PRECISION=fp64
exec "$HERE/../VQE_Docking_cudaq_tensornet-mps_seq-vqe/run_dense_backend.sh"
