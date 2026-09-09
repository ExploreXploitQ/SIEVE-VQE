#!/usr/bin/env bash
# No arguments: the 46 non-97-qubit proteins, with exact Hamiltonian components.
# 126 blocks x 1M/2M/4M/8M shots x 1/2/4/8 GPUs = 2016 cases.
# Exactly 10 timed energy evaluations per case, 3 excluded warmups, no repeats.
# Optional: VQE_BLOCK_SCALING_MODE=dry-run|prepare|summary|run
#           VQE_REMAINING_BLOCK_SCALING_ROOT=/path/to/new/suite/results
#           VQE_VISIBLE_GPUS=0,1,2,3,4,5,6,7
#           CUDAQ_LOCAL=/path/to/cudaq_local
set -euo pipefail
if [ "$#" -ne 0 ]; then
  echo "Run ./run_remaining_block_shot_scaling.sh without arguments." >&2
  exit 2
fi
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$PROJECT_DIR/VQE_Docking"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
if [ "${VQE_BLOCK_SCALING_MODE:-run}" = "dry-run" ]; then
  exec python3 "$APP_DIR/benchmark_remaining_block_shot_scaling.py"
fi
if [ -z "${CUDAQ_LOCAL:-}" ]; then
  for candidate in \
    "$PROJECT_DIR/../../../GPU/cudaq_local" \
    "$PROJECT_DIR/cudaq_local" "$PROJECT_DIR/../cudaq_local" \
    "$PROJECT_DIR/../../cudaq_local" "/workspace/cudaq_local" "/home/fengy46/cudaq_local"; do
    if [ -s "$candidate/cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so" ]; then
      CUDAQ_LOCAL="$(readlink -f "$candidate")"
      break
    fi
  done
fi
if [ -z "${CUDAQ_LOCAL:-}" ] || [ ! -s "$CUDAQ_LOCAL/cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so" ]; then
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
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VQE_REMAINING_BLOCK_SCALING_ROOT="${VQE_REMAINING_BLOCK_SCALING_ROOT:-$PROJECT_DIR/GPU_scaling_remaining_46_block_shots_linear_1000000_to_8000000_single_run}"
mkdir -p "$VQE_REMAINING_BLOCK_SCALING_ROOT"
python "$APP_DIR/benchmark_remaining_block_shot_scaling.py" 2>&1 | tee -a "$VQE_REMAINING_BLOCK_SCALING_ROOT/run.log"
