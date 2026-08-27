#!/usr/bin/env bash
set -euo pipefail

# Physical GPUs used by this project. Edit this comma-separated mask here;
# RunPod GPUs are normally numbered from 0 inside the container.
VQE_VISIBLE_GPUS="${VQE_VISIBLE_GPUS:-0,1,2,3,4,5,6,7}"
export CUDA_VISIBLE_DEVICES="$VQE_VISIBLE_GPUS"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="${VQE_LOG_FILE:-$PROJECT_DIR/run.log}"
export PYTHONUNBUFFERED=1 VQE_LOG_FILE="$LOG_FILE"

# Keep one persistent project log across restarts. tee preserves live terminal
# output while recording Python, CUDA-Q, optimizer iterations, energies, and
# errors. The wrapped launcher's exit status is returned unchanged.
set +e
{
  printf '\n===== VQE run started: %s =====\n' "$(date --iso-8601=seconds)"
  printf 'Project: %s\nLog: %s\n' "$PROJECT_DIR" "$LOG_FILE"
  "$PROJECT_DIR/VQE_Docking/run.sh"
  run_status=$?
  printf '===== VQE run finished: %s (status=%d) =====\n' \
    "$(date --iso-8601=seconds)" "$run_status"
  exit "$run_status"
} 2>&1 | tee -a "$LOG_FILE"
run_status=${PIPESTATUS[0]}
set -e
exit "$run_status"
