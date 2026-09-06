#!/usr/bin/env bash
# No arguments: 3 exact blocks x shots (1000000,2000000,4000000,8000000)
# x GPU counts (1,2,4,8): 48 configurations, 48 trials.
# One run per configuration; exactly 10 timed evaluations, no repeats.
# Optional operational controls:
#   VQE_BLOCK_SCALING_MODE=dry-run|prepare|summary|run  (default: run)
#   VQE_BLOCK_SCALING_ROOT=/path/to/results
#   VQE_VISIBLE_GPUS=0,1,2,3,4,5,6,7
#   CUDAQ_LOCAL=/path/to/cudaq_local
set -euo pipefail
if [ "$#" -ne 0 ]; then
  echo "This script takes no arguments. See its header for operational controls." >&2
  exit 2
fi
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$PROJECT_DIR/VQE_Docking"
if [ -z "${CUDAQ_LOCAL:-}" ]; then
  for candidate in \
    "$PROJECT_DIR/../../../GPU/cudaq_local" \
    "$PROJECT_DIR/cudaq_local" \
    "$PROJECT_DIR/../cudaq_local" \
    "$PROJECT_DIR/../../cudaq_local" \
    "/workspace/cudaq_local" \
    "/home/fengy46/cudaq_local"; do
    if [ -s "$candidate/cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so" ]; then
      CUDAQ_LOCAL="$(readlink -f "$candidate")"
      break
    fi
  done
fi
if [ -z "${CUDAQ_LOCAL:-}" ] || \
   [ ! -s "$CUDAQ_LOCAL/cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so" ]; then
  echo "Cannot find the custom shots backend. Set CUDAQ_LOCAL." >&2
  exit 1
fi
CUDAQ_LOCAL="$(readlink -f "$CUDAQ_LOCAL")"
CUDAQ_CUSTOM_BACKEND="${CUDAQ_CUSTOM_BACKEND:-$(dirname "$CUDAQ_LOCAL")/custom_backend}"
export CUDAQ_LOCAL CUDAQ_CUSTOM_BACKEND
if ! command -v conda >/dev/null 2>&1; then
  echo "conda is required to activate cudaq-env." >&2
  exit 1
fi
eval "$(conda shell.bash hook)"
conda activate cudaq-env
export PATH="$CUDAQ_LOCAL/cudaq/bin:$PATH"
export PYTHONPATH="$CUDAQ_LOCAL/cudaq:$APP_DIR:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$CUDAQ_LOCAL/cudaq/lib:$CUDAQ_LOCAL/nccl/lib:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
exec python "$APP_DIR/benchmark_4jpy_block_shot_scaling.py"
