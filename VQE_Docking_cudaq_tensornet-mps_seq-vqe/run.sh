#!/usr/bin/env bash
# No arguments: 55 proteins x GPUs 1,2,4,8; default 1000000 shots; linear reps=4;
# exactly 10 timed energy evaluations per case, without optimizer/block parallelism.
set -euo pipefail
if [ "$#" -ne 0 ]; then
  echo "Run ./run.sh without arguments." >&2
  exit 2
fi
CORE_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VQE_FIXED_SCALING_PROFILE="${VQE_FIXED_SCALING_PROFILE:-seq-vqe}"
export VQE_SEQ_SCALING_SHOTS="${VQE_SEQ_SCALING_SHOTS:-1000000}"
case "$VQE_SEQ_SCALING_SHOTS" in
  1000000|2000000|4000000|8000000) ;;
  *) echo "Shot budget must be 1000000, 2000000, 4000000 or 8000000." >&2; exit 2 ;;
esac
case "$VQE_FIXED_SCALING_PROFILE" in
  seq-vqe|sieve-vqe|sieve-adapt-vqe) ;;
  *) echo "Unknown fixed-energy benchmark profile" >&2; exit 2 ;;
esac
PROJECT_DIR="$CORE_PROJECT/../VQE_Docking_cudaq_tensornet-mps_$VQE_FIXED_SCALING_PROFILE"
PROJECT_DIR="$(cd "$PROJECT_DIR" && pwd)"
APP_DIR="$PROJECT_DIR/VQE_Docking"
BENCHMARK_HELPER="$CORE_PROJECT/VQE_Docking/benchmark_protein_shot_scaling.py"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
MODE="${VQE_SEQ_SCALING_MODE:-run}"
PYTHON_BIN="${VQE_PYTHON:-python3}"
# Dry-run requires only Python's standard library and does not touch GPUs.
if [ "$MODE" = dry-run ]; then
  exec "$PYTHON_BIN" "$BENCHMARK_HELPER"
fi
if [ "$MODE" != summary ]; then
  if [ -z "${CUDAQ_LOCAL:-}" ]; then
    for candidate in \
      "${CUDAQ_SHARED_ROOT:-$PROJECT_DIR}/cudaq_local" \
      "$PROJECT_DIR/../../../GPU/cudaq_local" \
      "$PWD/cudaq_local" "$PROJECT_DIR/cudaq_local" \
      "$PROJECT_DIR/../cudaq_local" "$PROJECT_DIR/../../cudaq_local" \
      "$PROJECT_DIR/../../../cudaq_local" /workspace/cudaq_local "$HOME/cudaq_local"; do
      if [ -s "$candidate/cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so" ]; then
        CUDAQ_LOCAL="$(readlink -f "$candidate")"
        break
      fi
    done
  fi
  if [ -z "${CUDAQ_LOCAL:-}" ] || [ ! -s "$CUDAQ_LOCAL/cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so" ]; then
    echo "Cannot locate the custom shots backend. Set CUDAQ_LOCAL to its installation root." >&2
    exit 1
  fi
  CUDAQ_LOCAL="$(readlink -f "$CUDAQ_LOCAL")"
  export CUDAQ_LOCAL
  export CUDAQ_CUSTOM_BACKEND="${CUDAQ_CUSTOM_BACKEND:-$(dirname "$CUDAQ_LOCAL")/custom_backend}"
fi
# A compatible Python is sufficient; use the existing project environment if available.
# Conda is not required in a preconfigured container.
if [ -z "${VQE_PYTHON:-}" ] && command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
  if [ -x "$CONDA_BASE/envs/cudaq-env/bin/python" ]; then
    PYTHON_BIN="$CONDA_BASE/envs/cudaq-env/bin/python"
  fi
fi
PYTHON_PREFIX="$("$PYTHON_BIN" -c 'import sys; print(sys.prefix)')"
if [ "$MODE" != summary ]; then
  export PATH="$CUDAQ_LOCAL/cudaq/bin:$PATH"
  export PYTHONPATH="$CUDAQ_LOCAL/cudaq:$APP_DIR:${PYTHONPATH:-}"
  export LD_LIBRARY_PATH="$CUDAQ_LOCAL/cudaq/lib:${NCCL_ROOT:-$CUDAQ_LOCAL/nccl}/lib:$PYTHON_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi
OUTPUT_ROOT="${VQE_SEQ_SCALING_ROOT:-$PROJECT_DIR/GPU_scaling_${VQE_FIXED_SCALING_PROFILE//-/_}_${VQE_SEQ_SCALING_SHOTS}shots_10fixed}"
mkdir -p "$OUTPUT_ROOT"
export VQE_SEQ_SCALING_ROOT="$OUTPUT_ROOT"
set +e
"$PYTHON_BIN" "$BENCHMARK_HELPER" 2>&1 | tee -a "$OUTPUT_ROOT/progress.log"
statuses=("${PIPESTATUS[@]}")
set -e
if [ "${statuses[0]}" -ne 0 ]; then
  exit "${statuses[0]}"
fi
exit "${statuses[1]}"
