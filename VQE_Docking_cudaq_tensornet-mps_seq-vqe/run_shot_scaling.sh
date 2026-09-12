#!/usr/bin/env bash
# No arguments: all 55 proteins x 2M/4M/8M total shots x 1/2/4/8 GPUs.
# Ten fixed energy evaluations per case; one full circuit at a time.
set -euo pipefail
if [ "$#" -ne 0 ]; then
  echo "Run ./run_shot_scaling.sh without arguments." >&2
  exit 2
fi

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWEEP_ROOT="${VQE_SEQ_SHOT_SCALING_ROOT:-$PROJECT_DIR/GPU_scaling_seq_vqe_2000000_to_8000000shots_10fixed}"
MODE="${VQE_SEQ_SCALING_MODE:-run}"
case "$MODE" in
  run|dry-run|prepare|summary) ;;
  *) echo "VQE_SEQ_SCALING_MODE must be run, dry-run, prepare, or summary." >&2; exit 2 ;;
esac
export VQE_FIXED_SCALING_PROFILE=seq-vqe
export VQE_SEQ_SCALING_SWEEP_LAUNCHER="$PROJECT_DIR/run_shot_scaling.sh"

# Keep existing protein/GPU subset controls for validation; defaults remain
# all 55 IDs and 1,2,4,8 GPUs. Always give each shot budget its own result root.
# An inherited single-budget VQE_SEQ_SCALING_ROOT cannot select the old 1M root.
if [ "$MODE" = dry-run ]; then
  for shots in 2000000 4000000 8000000; do
    VQE_SEQ_SCALING_SHOTS="$shots" \
    VQE_SEQ_SCALING_ROOT="$SWEEP_ROOT/${shots}shots" "$PROJECT_DIR/run.sh"
  done
  exit 0
fi

mkdir -p "$SWEEP_ROOT"
printf '[%s] SEQ shot sweep: 2M, 4M, 8M; mode=%s; output=%s\n' \
  "$(date -Is)" "$MODE" "$SWEEP_ROOT" | tee -a "$SWEEP_ROOT/progress.log"
for shots in 2000000 4000000 8000000; do
  printf '[%s] Starting %s total shots per complete-protein evaluation\n' \
    "$(date -Is)" "$shots" | tee -a "$SWEEP_ROOT/progress.log"
  if VQE_SEQ_SCALING_SHOTS="$shots" \
     VQE_SEQ_SCALING_ROOT="$SWEEP_ROOT/${shots}shots" \
     "$PROJECT_DIR/run.sh" 2>&1 | tee -a "$SWEEP_ROOT/progress.log"; then
    printf '[%s] Finished %s shots (%s)\n' "$(date -Is)" "$shots" "$MODE" \
      | tee -a "$SWEEP_ROOT/progress.log"
  else
    status=$?
    printf '[%s] ERROR: %s-shot stage failed (status=%s); sweep stopped.\n' \
      "$(date -Is)" "$shots" "$status" | tee -a "$SWEEP_ROOT/progress.log" >&2
    exit "$status"
  fi
done
printf '[%s] All three shot budgets finished (%s).\n' "$(date -Is)" "$MODE" \
  | tee -a "$SWEEP_ROOT/progress.log"
