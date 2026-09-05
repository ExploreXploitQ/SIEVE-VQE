#!/usr/bin/env bash
# No arguments: run the all-protein benchmark, then the 4jpy block/shot matrix.
set -euo pipefail

if [ "$#" -ne 0 ]; then
  echo "This script takes no arguments. Run ./run_all_scaling.sh" >&2
  exit 2
fi

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
for script in run.sh run_4jpy_block_shot_scaling.sh; do
  if [ ! -x "$script" ]; then
    echo "Missing or non-executable benchmark: $PROJECT_DIR/$script" >&2
    exit 1
  fi
done

mkdir -p "$PROJECT_DIR/GPU_scaling_pipeline_logs"
LOG_DIR="$(mktemp -d "$PROJECT_DIR/GPU_scaling_pipeline_logs/run_$(date +%Y%m%d_%H%M%S).XXXXXX")"
printf 'Pipeline logs: %s\n' "$LOG_DIR"

run_stage() {
  local script="$1" status
  printf '[%s] Starting %s\n' "$(date -Is)" "$script" | tee -a "$LOG_DIR/pipeline.log"
  if "./$script" 2>&1 | tee "$LOG_DIR/${script%.sh}.log"; then
    printf '[%s] Completed %s\n' "$(date -Is)" "$script" | tee -a "$LOG_DIR/pipeline.log"
  else
    status=$?
    printf '[%s] ERROR: %s failed (status=%s); pipeline stopped.\n' \
      "$(date -Is)" "$script" "$status" | tee -a "$LOG_DIR/pipeline.log" >&2
    return "$status"
  fi
}

run_stage run.sh
run_stage run_4jpy_block_shot_scaling.sh
printf '[%s] Both benchmarks completed.\n' "$(date -Is)" | tee -a "$LOG_DIR/pipeline.log"
