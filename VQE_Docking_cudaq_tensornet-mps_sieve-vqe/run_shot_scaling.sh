#!/usr/bin/env bash
# No arguments: 55 proteins x 2M/4M/8M shots per block x 1/2/4/8 GPUs.
# Ten fixed evaluations per block; independent blocks first, then shot sharding.
set -euo pipefail
if [ "$#" -ne 0 ]; then
  echo "Run ./run_shot_scaling.sh without arguments." >&2
  exit 2
fi

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SWEEP_ROOT="${VQE_SIEVE_SHOT_SCALING_ROOT:-$PROJECT_DIR/GPU_scaling_sieve_vqe_2000000_to_8000000shots_10fixed}"
MODE="${VQE_SIEVE_SCALING_MODE:-${VQE_SEQ_SCALING_MODE:-run}}"
case "$MODE" in
  run|dry-run|prepare|summary) ;;
  *) echo "VQE_SIEVE_SCALING_MODE must be run, dry-run, prepare, or summary." >&2; exit 2 ;;
esac
export VQE_FIXED_SCALING_PROFILE=sieve-vqe
export VQE_SEQ_SCALING_MODE="$MODE"
export VQE_SEQ_SCALING_SWEEP_LAUNCHER="$PROJECT_DIR/run_shot_scaling.sh"

# The shared full-protein engine lives in the SEQ sibling project. Our run.sh
# selects SIEVE's block-first profile. Keep the original subset controls for
# validation, and override any inherited single-budget output root per stage.
if [ "$MODE" = dry-run ]; then
  for shots in 2000000 4000000 8000000; do
    VQE_SEQ_SCALING_SHOTS="$shots" \
    VQE_SEQ_SCALING_ROOT="$SWEEP_ROOT/${shots}shots" "$PROJECT_DIR/run.sh"
  done
  exit 0
fi

mkdir -p "$SWEEP_ROOT"
printf '[%s] SIEVE full-protein shot sweep: 2M, 4M, 8M per block; mode=%s; output=%s\n' \
  "$(date -Is)" "$MODE" "$SWEEP_ROOT" | tee -a "$SWEEP_ROOT/progress.log"
for shots in 2000000 4000000 8000000; do
  printf '[%s] Starting %s shots per block: block parallelism first, then shot sharding\n' \
    "$(date -Is)" "$shots" | tee -a "$SWEEP_ROOT/progress.log"
  if VQE_SEQ_SCALING_SHOTS="$shots" \
     VQE_SEQ_SCALING_ROOT="$SWEEP_ROOT/${shots}shots" \
     "$PROJECT_DIR/run.sh" 2>&1 | tee -a "$SWEEP_ROOT/progress.log"; then
    printf '[%s] Finished %s shots per block (%s)\n' "$(date -Is)" "$shots" "$MODE" \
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
