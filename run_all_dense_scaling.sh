#!/usr/bin/env bash
# No arguments: run SEQ/SIEVE statevector, then SEQ/SIEVE density matrix.
set -euo pipefail

if [ "$#" -ne 0 ]; then
  echo "This script takes no arguments. Run ./run_all_dense_scaling.sh" >&2
  exit 2
fi

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGES=(
  "VQE_Docking_cudaq_tensornet-mps_seq-vqe/run_statevector_scaling.sh"
  "VQE_Docking_cudaq_tensornet-mps_sieve-vqe/run_statevector_scaling.sh"
  "VQE_Docking_cudaq_tensornet-mps_seq-vqe/run_density_matrix_scaling.sh"
  "VQE_Docking_cudaq_tensornet-mps_sieve-vqe/run_density_matrix_scaling.sh"
)

for stage in "${STAGES[@]}"; do
  if [ ! -x "$REPO_DIR/$stage" ]; then
    echo "Missing or non-executable benchmark: $REPO_DIR/$stage" >&2
    exit 1
  fi
done

mkdir -p "$REPO_DIR/GPU_scaling_dense_pipeline_logs"
LOG_DIR="$(mktemp -d "$REPO_DIR/GPU_scaling_dense_pipeline_logs/run_$(date +%Y%m%d_%H%M%S).XXXXXX")"
printf 'Pipeline logs: %s\n' "$LOG_DIR"
printf 'Density-matrix dependencies must be installed once with setup_density_matrix.sh.\n'

for index in "${!STAGES[@]}"; do
  stage="${STAGES[$index]}"
  project="${stage%/*}"
  script="${stage##*/}"
  label="${project#VQE_Docking_cudaq_tensornet-mps_}__${script%.sh}"
  printf '[%s] Starting %d/4: %s\n' "$(date -Is)" "$((index + 1))" "$stage" \
    | tee -a "$LOG_DIR/pipeline.log"
  if (cd "$REPO_DIR/$project" && exec "./$script") 2>&1 | tee "$LOG_DIR/$label.log"; then
    printf '[%s] Completed %s\n' "$(date -Is)" "$stage" | tee -a "$LOG_DIR/pipeline.log"
  else
    status=$?
    printf '[%s] ERROR: %s failed (status=%s); pipeline stopped.\n' \
      "$(date -Is)" "$stage" "$status" | tee -a "$LOG_DIR/pipeline.log" >&2
    exit "$status"
  fi
done

printf '[%s] All four dense-backend benchmarks completed.\n' "$(date -Is)" \
  | tee -a "$LOG_DIR/pipeline.log"
