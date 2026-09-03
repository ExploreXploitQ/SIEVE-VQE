#!/usr/bin/env bash
set -euo pipefail

# Reproducible all-protein, 1--8 GPU benchmark for SIEVE-VQE.
#
# Every case runs exactly one outer epoch with the same algorithmic controls.
# Cases are deliberately sequential: overlapping cases would contend for GPUs,
# CPU threads, host memory bandwidth, and the persistent CUDA-Q worker pool.
#
# Default experiment:
#   target        tensornet-mps-mqpu-shots
#   strategy      sieve_vqe_linear (only)
#   shots         1000 (fixed total statistical budget)
#   seed          0
#   epochs        1
#   block maxiter 30
#   GPUs          1,2,3,4,5,6,7,8
#   proteins      every record in VQE_Docking/ground_truth_energies.json
#
# Optional benchmark-driver controls (the scientific configuration above is
# fixed; these controls only select devices/cases, output location, or mode):
#   VQE_VISIBLE_GPUS=0,1,2,3,4,5,6,7
#   VQE_BENCHMARK_GPU_COUNTS=1,2,3,4,5,6,7,8
#   VQE_BENCHMARK_PROTEINS=3ckz,4jpy
#   VQE_BENCHMARK_ROOT=/path/to/results
#   VQE_BENCHMARK_DRY_RUN=1
#   VQE_BENCHMARK_SUMMARY_ONLY=1
#   VQE_BENCHMARK_RERUN=1
#   VQE_BENCHMARK_ALLOW_BUSY_GPUS=1  # unsafe for publishable timings

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$PROJECT_DIR/VQE_Docking"
APP_LAUNCHER="$APP_DIR/run.sh"
PROTEIN_CATALOG="$APP_DIR/ground_truth_energies.json"

readonly BENCHMARK_SCHEMA="sieve-one-epoch-v4"
readonly TARGET="tensornet-mps-mqpu-shots"
readonly BACKEND="shots"
readonly STRATEGY="sieve_vqe_linear"
readonly SHOTS="${VQE_SHOTS:-1000}"
readonly SEED="0"
readonly MAX_EPOCHS="${VQE_MAX_EPOCHS:-1}"
readonly BLOCK_MAXITER="30"
readonly SURPLUS_GPU_MODE="shots"

BENCHMARK_ROOT="${VQE_BENCHMARK_ROOT:-$PROJECT_DIR/GPU_scaling_all_proteins_one_epoch}"
SUMMARY_TSV="$BENCHMARK_ROOT/epoch_scaling_summary.tsv"
BLOCK_SUMMARY_TSV="$BENCHMARK_ROOT/block_scaling_summary.tsv"
STATUS_TSV="$BENCHMARK_ROOT/case_status.tsv"
PROGRESS_LOG="$BENCHMARK_ROOT/progress.log"
ARCHIVE_ROOT="$BENCHMARK_ROOT/archived_incomplete_or_mismatched"
HARDWARE_TSV="$BENCHMARK_ROOT/hardware_inventory.tsv"

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || die "required command is unavailable: $1"
}

is_positive_integer() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

require_command jq
require_command sha256sum
require_command tee

resolve_cudaq_install_root() {
  local candidate
  local -a candidates=()
  [ -z "${CUDAQ_LOCAL:-}" ] || candidates+=("$CUDAQ_LOCAL")
  candidates+=(
    "$PWD/cudaq_local"
    "$PROJECT_DIR/cudaq_local"
    "$PROJECT_DIR/../cudaq_local"
    "$PROJECT_DIR/../../cudaq_local"
    "$PROJECT_DIR/../../../cudaq_local"
    "$PROJECT_DIR/../../../../cudaq_local"
    "/workspace/cudaq_local"
    "/home/fengy46/cudaq_local"
  )
  for candidate in "${candidates[@]}"; do
    if [ -s "$candidate/cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so" ]; then
      readlink -f "$candidate"
      return 0
    fi
  done
  return 1
}

resolve_custom_backend_root() {
  local install_parent="$1"
  local candidate
  local -a candidates=()
  [ -z "${CUDAQ_CUSTOM_BACKEND:-}" ] || candidates+=("$CUDAQ_CUSTOM_BACKEND")
  candidates+=(
    "$install_parent/custom_backend"
    "$PWD/custom_backend"
    "$PROJECT_DIR/custom_backend"
    "$PROJECT_DIR/../../../../custom_backend"
    "/workspace/custom_backend"
    "/home/fengy46/custom_backend"
  )
  for candidate in "${candidates[@]}"; do
    if [ -s "$candidate/simulator_mps_dist.cu" ] &&
       [ -s "$candidate/sharded_mps.cuh" ]; then
      readlink -f "$candidate"
      return 0
    fi
  done
  return 1
}

resolve_setup_script() {
  local install_parent="$1"
  local candidate
  for candidate in \
    "$PROJECT_DIR/../setup_local_cudaq.sh" \
    "$PROJECT_DIR/../../../setup_local_cudaq.sh" \
    "$install_parent/setup_local_cudaq.sh" \
    "/workspace/setup_local_cudaq.sh" \
    "/home/fengy46/VQE_Docking_cudaq_tensornet-mps/setup_local_cudaq.sh"; do
    if [ -s "$candidate" ]; then
      readlink -f "$candidate"
      return 0
    fi
  done
  return 1
}

if ! CUDAQ_INSTALL_ROOT="$(resolve_cudaq_install_root)"; then
  die "could not locate cudaq_local containing the shots backend; set CUDAQ_LOCAL"
fi
CUDAQ_INSTALL_PARENT="$(dirname "$CUDAQ_INSTALL_ROOT")"
if ! CUSTOM_BACKEND_ROOT="$(resolve_custom_backend_root "$CUDAQ_INSTALL_PARENT")"; then
  die "could not locate custom_backend sources; set CUDAQ_CUSTOM_BACKEND"
fi
if ! SETUP_SCRIPT="$(resolve_setup_script "$CUDAQ_INSTALL_PARENT")"; then
  die "could not locate setup_local_cudaq.sh"
fi
BACKEND_PLUGIN="$CUDAQ_INSTALL_ROOT/cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so"
BACKEND_SOURCE="$CUSTOM_BACKEND_ROOT/simulator_mps_dist.cu"
MPS_ENGINE_SOURCE="$CUSTOM_BACKEND_ROOT/sharded_mps.cuh"
readonly CUDAQ_INSTALL_ROOT CUSTOM_BACKEND_ROOT SETUP_SCRIPT
readonly BACKEND_PLUGIN BACKEND_SOURCE MPS_ENGINE_SOURCE

[ -x "$APP_LAUNCHER" ] || die "application launcher is missing or not executable: $APP_LAUNCHER"
[ -s "$PROTEIN_CATALOG" ] || die "protein catalog is missing or empty: $PROTEIN_CATALOG"
[ -s "$BACKEND_PLUGIN" ] || die "shots backend plugin is missing or empty: $BACKEND_PLUGIN"
[ -s "$BACKEND_SOURCE" ] || die "custom backend source is missing or empty: $BACKEND_SOURCE"
[ -s "$MPS_ENGINE_SOURCE" ] || die "MPS engine source is missing or empty: $MPS_ENGINE_SOURCE"
[ -s "$SETUP_SCRIPT" ] || die "CUDA-Q setup script is missing or empty: $SETUP_SCRIPT"
is_positive_integer "$SHOTS" || die "VQE_SHOTS must be a positive integer (received '$SHOTS')"
[ "$MAX_EPOCHS" = "1" ] || die "this benchmark requires VQE_MAX_EPOCHS=1 (received '$MAX_EPOCHS')"
is_positive_integer "$BLOCK_MAXITER" || die "internal BLOCK_MAXITER must be a positive integer (received '$BLOCK_MAXITER')"

# The list is a physical-device pool, not the mask for one individual case.
# Taking suffixes makes every mask nested and keeps the same physical GPU in
# the 1-GPU baseline and all larger runs: 7; 6,7; ...; 0,...,7 by default.
GPU_POOL_RAW="${VQE_VISIBLE_GPUS:-0,1,2,3,4,5,6,7}"
GPU_POOL_RAW="${GPU_POOL_RAW//[[:space:]]/}"
IFS=',' read -r -a GPU_POOL <<< "$GPU_POOL_RAW"
[ "${#GPU_POOL[@]}" -ge 1 ] || die "VQE_VISIBLE_GPUS does not contain a GPU"

declare -A SEEN_GPU=()
for gpu_id in "${GPU_POOL[@]}"; do
  [ -n "$gpu_id" ] || die "VQE_VISIBLE_GPUS contains an empty entry"
  [ -z "${SEEN_GPU[$gpu_id]+x}" ] || die "VQE_VISIBLE_GPUS contains duplicate device '$gpu_id'"
  SEEN_GPU[$gpu_id]=1
done

GPU_COUNTS_RAW="${VQE_BENCHMARK_GPU_COUNTS:-1,2,3,4,5,6,7,8}"
GPU_COUNTS_RAW="${GPU_COUNTS_RAW//[[:space:]]/}"
IFS=',' read -r -a GPU_COUNTS <<< "$GPU_COUNTS_RAW"
[ "${#GPU_COUNTS[@]}" -ge 1 ] || die "VQE_BENCHMARK_GPU_COUNTS is empty"

declare -A SEEN_GPU_COUNT=()
MAX_REQUESTED_GPU_COUNT=0
for gpu_count in "${GPU_COUNTS[@]}"; do
  is_positive_integer "$gpu_count" || die "invalid GPU count '$gpu_count'"
  [ "$gpu_count" -le 8 ] || die "GPU count '$gpu_count' is outside the requested 1--8 range"
  [ "$gpu_count" -le "${#GPU_POOL[@]}" ] ||
    die "GPU count '$gpu_count' exceeds the ${#GPU_POOL[@]}-device VQE_VISIBLE_GPUS pool"
  [ -z "${SEEN_GPU_COUNT[$gpu_count]+x}" ] || die "duplicate GPU count '$gpu_count'"
  SEEN_GPU_COUNT[$gpu_count]=1
  if [ "$gpu_count" -gt "$MAX_REQUESTED_GPU_COUNT" ]; then
    MAX_REQUESTED_GPU_COUNT="$gpu_count"
  fi
done
readonly MAX_REQUESTED_GPU_COUNT
ACTIVE_GPU_POOL_START=$(( ${#GPU_POOL[@]} - MAX_REQUESTED_GPU_COUNT ))
ACTIVE_GPU_POOL=("${GPU_POOL[@]:ACTIVE_GPU_POOL_START:MAX_REQUESTED_GPU_COUNT}")

declare -a ALL_PROTEINS=()
declare -A PROTEIN_SEQUENCE=()
declare -A PROTEIN_RESIDUES=()
declare -A PROTEIN_QUBITS=()
declare -A PROTEIN_BLOCKS=()
declare -A PROTEIN_TERMS=()

while IFS=$'\t' read -r protein_id sequence residues qubits blocks terms; do
  [ -n "$protein_id" ] || continue
  [ -z "${PROTEIN_SEQUENCE[$protein_id]+x}" ] ||
    die "duplicate protein_id '$protein_id' in $PROTEIN_CATALOG"
  ALL_PROTEINS+=("$protein_id")
  PROTEIN_SEQUENCE[$protein_id]="$sequence"
  PROTEIN_RESIDUES[$protein_id]="$residues"
  PROTEIN_QUBITS[$protein_id]="$qubits"
  PROTEIN_BLOCKS[$protein_id]="$blocks"
  PROTEIN_TERMS[$protein_id]="$terms"
done < <(
  jq -r '
    .records[] |
    [
      .protein_id,
      .sequence,
      .residues,
      .qubits,
      (.component_sizes | map(tostring) | join("/")),
      .nonidentity_terms
    ] | @tsv
  ' "$PROTEIN_CATALOG"
)

[ "${#ALL_PROTEINS[@]}" -ge 1 ] || die "no proteins were read from $PROTEIN_CATALOG"

declare -a PROTEINS=()
if [ -n "${VQE_BENCHMARK_PROTEINS:-}" ]; then
  requested_raw="${VQE_BENCHMARK_PROTEINS//[[:space:]]/}"
  IFS=',' read -r -a requested_proteins <<< "$requested_raw"
  declare -A SEEN_PROTEIN=()
  for protein_id in "${requested_proteins[@]}"; do
    [ -n "$protein_id" ] || die "VQE_BENCHMARK_PROTEINS contains an empty entry"
    [ -n "${PROTEIN_SEQUENCE[$protein_id]+x}" ] || die "unknown protein_id '$protein_id'"
    [ -z "${SEEN_PROTEIN[$protein_id]+x}" ] || die "duplicate protein_id '$protein_id'"
    SEEN_PROTEIN[$protein_id]=1
    PROTEINS+=("$protein_id")
  done
else
  PROTEINS=("${ALL_PROTEINS[@]}")
fi

# A source fingerprint prevents an interrupted benchmark from silently mixing
# results produced by different application implementations on resume.
SOURCE_FINGERPRINT="$({
  sha256sum \
    "$APP_LAUNCHER" \
    "$APP_DIR/Main.py" \
    "$APP_DIR/Qiskit_VQE/subspace_vqe.py" \
    "$APP_DIR/Qiskit_VQE/graph_mincut.py" \
    "$SETUP_SCRIPT" \
    "$BACKEND_SOURCE" \
    "$MPS_ENGINE_SOURCE" \
    "$BACKEND_PLUGIN"
} | sha256sum | awk '{print $1}')"
readonly SOURCE_FINGERPRINT
BACKEND_PLUGIN_SHA256="$(sha256sum "$BACKEND_PLUGIN" | awk '{print $1}')"
readonly BACKEND_PLUGIN_SHA256

gpu_mask_for_count() {
  local count="$1"
  local start=$(( ${#GPU_POOL[@]} - count ))
  local selected=("${GPU_POOL[@]:start:count}")
  local IFS=,
  printf '%s\n' "${selected[*]}"
}

case_dir_for() {
  local protein_id="$1"
  local gpu_count="$2"
  printf '%s\n' "$BENCHMARK_ROOT/$BACKEND/$protein_id/${gpu_count}gpu"
}

expected_config() {
  local protein_id="$1"
  local gpu_count="$2"
  local gpu_mask="$3"
  printf '%s\n' \
    "benchmark_schema=$BENCHMARK_SCHEMA" \
    "source_fingerprint=$SOURCE_FINGERPRINT" \
    "backend_plugin=$BACKEND_PLUGIN" \
    "backend_plugin_sha256=$BACKEND_PLUGIN_SHA256" \
    "protein_id=$protein_id" \
    "sequence=${PROTEIN_SEQUENCE[$protein_id]}" \
    "qubits=${PROTEIN_QUBITS[$protein_id]}" \
    "gpu_count=$gpu_count" \
    "gpu_mask=$gpu_mask" \
    "target=$TARGET" \
    "backend=$BACKEND" \
    "strategy=$STRATEGY" \
    "ansatz=EfficientSU2" \
    "entanglement=linear" \
    "reps=4" \
    "su2_gates=ry,rz" \
    "optimizer=COBYLA" \
    "shots=$SHOTS" \
    "seed=$SEED" \
    "max_epochs=$MAX_EPOCHS" \
    "block_maxiter=$BLOCK_MAXITER" \
    "surplus_gpu_mode=$SURPLUS_GPU_MODE" \
    "force_sequential_blocks=0" \
    "backend_parallel_mode=backend_shot_sharding" \
    "backend_trace=enabled" \
    "optimizer_checkpoints=disabled" \
    "mps_bond_policy=Main.py:BOND_DIM=auto"
}

case_is_complete() {
  local protein_id="$1"
  local gpu_count="$2"
  local gpu_mask="$3"
  local case_dir stage_summary completed config_file driver_timing
  case_dir="$(case_dir_for "$protein_id" "$gpu_count")"
  stage_summary="$case_dir/results/$STRATEGY/$protein_id/stage_summary.json"
  completed="$case_dir/results/$STRATEGY/$protein_id/COMPLETED.json"
  config_file="$case_dir/benchmark_config.env"
  driver_timing="$case_dir/case_driver_timing.json"

  [ -s "$config_file" ] &&
    diff -q "$config_file" <(expected_config "$protein_id" "$gpu_count" "$gpu_mask") >/dev/null 2>&1 &&
    [ -s "$stage_summary" ] && [ -s "$completed" ] && [ -s "$driver_timing" ] &&
    jq -e '
      .application_exit_status == 0 and
      .wall_time_s > 0 and
      (.started_at | type) == "string" and
      (.finished_at | type) == "string"
    ' "$driver_timing" >/dev/null &&
    jq -e \
      --arg strategy "$STRATEGY" \
      --arg target "$TARGET" \
      --arg gpu_mask "$gpu_mask" \
      --argjson shots "$SHOTS" \
      --argjson gpu_count "$gpu_count" '
        .strategy == $strategy and
        .cudaq_target == $target and
        .gpu_count == $gpu_count and
        .final_shots == $shots and
        .max_epochs == 1 and
        .block_maxiter == 30 and
        .optimizer == "COBYLA" and
        .ansatz == "EfficientSU2" and
        .entanglement == "linear" and
        .reps == 4 and
        .su2_gates == ["ry", "rz"] and
        .seed == 0 and
        .surplus_gpu_mode == "shots" and
        .backend_hbatch == true and
        .visible_gpu_mask == $gpu_mask and
        .optimizer_checkpoints_enabled == false and
        (.epoch_summaries | length) == 1 and
        (.block_phase_trace | length) == 1 and
        .block_phase_trace[0].epoch == 0 and
        .block_phase_trace[0].gpu_count == $gpu_count and
        .block_phase_trace[0].wall_time_s > 0 and
        .block_phase_trace[0].combined_block_iterations > 0 and
        (.block_hamiltonian_batches | length) == .block_phase_trace[0].num_blocks and
        ([.block_hamiltonian_batches[].iterations] | all(. > 0)) and
        .block_phase_trace[0].combined_block_iterations ==
          ([.block_hamiltonian_batches[].iterations] | add) and
        .num_function_evaluations ==
          ([.block_hamiltonian_batches[].nfev] | add) and
        ([.block_hamiltonian_batches[] |
          select(.parallel_mode != "backend_shot_sharding")] | length) == 0 and
        ([.block_hamiltonian_batches[] |
          select(.backend_physical_workers != (.qpu_ids | length))] | length) == 0 and
        ([.block_hamiltonian_batches[] |
          select((.shots_per_qpu | add) != $shots)] | length) == 0 and
        ([.block_hamiltonian_batches[] |
          select(.aggregate_qpu_shots != $shots)] | length) == 0 and
        ([.block_hamiltonian_batches[] |
          select(.statistical_shots_per_term != $shots)] | length) == 0 and
        ([.block_hamiltonian_batches[] |
          select(.shot_budget_split != ((.shots_per_qpu | length) > 1))] | length) == 0
      ' "$stage_summary" >/dev/null &&
    jq -e \
      --arg protein "$protein_id" \
      --arg strategy "$STRATEGY" \
      --argjson shots "$SHOTS" '
        .metadata.protein_id == $protein and
        .metadata.strategy == $strategy and
        .metadata.shots == $shots
      ' "$completed" >/dev/null
}

write_summaries() {
  mkdir -p "$BENCHMARK_ROOT"
  local summary_tmp block_tmp status_tmp
  summary_tmp="$(mktemp "$BENCHMARK_ROOT/.epoch-summary.XXXXXX")"
  block_tmp="$(mktemp "$BENCHMARK_ROOT/.block-summary.XXXXXX")"
  status_tmp="$(mktemp "$BENCHMARK_ROOT/.case-status.XXXXXX")"

  printf '%s\n' $'protein_id\tsequence\tresidues\tqubits\tsieve_blocks\tnonidentity_terms\tstrategy\tentanglement\tansatz\treps\toptimizer\tshots\tseed\trequested_block_maxiter\tgpus\tgpu_mask\tepoch\tactual_epoch_wall_s\taggregate_objective_evaluations\twall_s_per_objective_evaluation\tobjective_evaluations_per_s\tspeedup_vs_1gpu\tstrong_scaling_efficiency\tnum_blocks\ttotal_strategy_s\tcase_wall_time_s\tresult_directory' > "$summary_tmp"
  printf '%s\n' $'protein_id\tsequence\tresidues\tqubits\tgpus\tgpu_mask\tepoch\tblock\tblock_qubits\tblock_qubit_count\tlogical_qpu_ids\tbackend_physical_workers\tparallel_mode\thamiltonian_term_count\thamiltonian_chunks\thamiltonian_terms_per_qpu\tshots_per_qpu\tshot_budget_split\tstatistical_shots_per_term\taggregate_qpu_shots\tobjective_evaluations\twall_time_s\tseconds_per_objective_evaluation\tenergy' > "$block_tmp"
  printf '%s\n' $'protein_id\tsequence\tqubits\tgpus\tgpu_mask\tstatus\tresult_directory' > "$status_tmp"

  local protein_id gpu_count gpu_mask case_dir stage_summary baseline_summary
  local baseline wall evaluations sec_per_eval evals_per_s speedup efficiency
  local num_blocks total_strategy case_wall status
  for protein_id in "${PROTEINS[@]}"; do
    baseline_summary="$(case_dir_for "$protein_id" 1)/results/$STRATEGY/$protein_id/stage_summary.json"
    baseline=""
    if case_is_complete "$protein_id" 1 "$(gpu_mask_for_count 1)"; then
      baseline="$(jq -r '.block_phase_trace[0].wall_time_s' "$baseline_summary")"
    fi

    for gpu_count in "${GPU_COUNTS[@]}"; do
      gpu_mask="$(gpu_mask_for_count "$gpu_count")"
      case_dir="$(case_dir_for "$protein_id" "$gpu_count")"
      stage_summary="$case_dir/results/$STRATEGY/$protein_id/stage_summary.json"

      if case_is_complete "$protein_id" "$gpu_count" "$gpu_mask"; then
        status="complete"
        wall="$(jq -r '.block_phase_trace[0].wall_time_s' "$stage_summary")"
        evaluations="$(jq -r '.block_phase_trace[0].combined_block_iterations' "$stage_summary")"
        sec_per_eval="$(awk -v t="$wall" -v n="$evaluations" 'BEGIN {printf "%.9f", t/n}')"
        evals_per_s="$(awk -v t="$wall" -v n="$evaluations" 'BEGIN {printf "%.9f", n/t}')"
        if [ -n "$baseline" ]; then
          speedup="$(awk -v b="$baseline" -v t="$wall" 'BEGIN {printf "%.6f", b/t}')"
          efficiency="$(awk -v s="$speedup" -v p="$gpu_count" 'BEGIN {printf "%.6f", s/p}')"
        else
          speedup=""
          efficiency=""
        fi
        num_blocks="$(jq -r '.block_phase_trace[0].num_blocks' "$stage_summary")"
        total_strategy="$(jq -r '.execution_time_s' "$stage_summary")"
        case_wall="$(jq -r '.wall_time_s' "$case_dir/case_driver_timing.json")"

        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\tlinear\tEfficientSU2\t4\tCOBYLA\t%s\t%s\t%s\t%s\t%s\t0\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
          "$protein_id" "${PROTEIN_SEQUENCE[$protein_id]}" \
          "${PROTEIN_RESIDUES[$protein_id]}" "${PROTEIN_QUBITS[$protein_id]}" \
          "${PROTEIN_BLOCKS[$protein_id]}" "${PROTEIN_TERMS[$protein_id]}" \
          "$STRATEGY" "$SHOTS" "$SEED" "$BLOCK_MAXITER" \
          "$gpu_count" "$gpu_mask" "$wall" "$evaluations" "$sec_per_eval" \
          "$evals_per_s" "$speedup" "$efficiency" "$num_blocks" \
          "$total_strategy" "$case_wall" "$case_dir/results" >> "$summary_tmp"

        jq -r \
          --arg protein "$protein_id" \
          --arg sequence "${PROTEIN_SEQUENCE[$protein_id]}" \
          --arg residues "${PROTEIN_RESIDUES[$protein_id]}" \
          --arg qubits "${PROTEIN_QUBITS[$protein_id]}" \
          --arg gpus "$gpu_count" \
          --arg gpu_mask "$gpu_mask" '
            .block_hamiltonian_batches[] |
            [
              $protein, $sequence, $residues, $qubits, $gpus, $gpu_mask, 0,
              .block, (.block_qubits | join(",")), .block_qubit_count,
              (.qpu_ids | join(",")), .backend_physical_workers,
              .parallel_mode, .hamiltonian_term_count, .hamiltonian_chunks,
              (.hamiltonian_terms_per_qpu | join(",")),
              (.shots_per_qpu | join(",")), .shot_budget_split,
              .statistical_shots_per_term, .aggregate_qpu_shots,
              .nfev, .wall_time_s, .seconds_per_iteration, .energy
            ] | @tsv
          ' "$stage_summary" >> "$block_tmp"
      elif [ -f "$case_dir/FAILED" ]; then
        status="failed"
      elif [ -d "$case_dir" ]; then
        status="incomplete_or_config_mismatch"
      else
        status="pending"
      fi

      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$protein_id" "${PROTEIN_SEQUENCE[$protein_id]}" \
        "${PROTEIN_QUBITS[$protein_id]}" "$gpu_count" "$gpu_mask" \
        "$status" "$case_dir/results" >> "$status_tmp"
    done
  done

  chmod 0644 "$summary_tmp" "$block_tmp" "$status_tmp"
  mv "$summary_tmp" "$SUMMARY_TSV"
  mv "$block_tmp" "$BLOCK_SUMMARY_TSV"
  mv "$status_tmp" "$STATUS_TSV"
}

archive_existing_case() {
  local protein_id="$1"
  local gpu_count="$2"
  local case_dir="$3"
  [ -d "$case_dir" ] || return 0

  local stamp archive_dir
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  archive_dir="$ARCHIVE_ROOT/$protein_id/${gpu_count}gpu-$stamp-$$"
  mkdir -p "$(dirname "$archive_dir")"
  mv "$case_dir" "$archive_dir"
  printf '>> archived prior case: %s\n' "$archive_dir" | tee -a "$PROGRESS_LOG"
}

validate_idle_gpu_pool() {
  require_command nvidia-smi
  local gpu_id busy_processes=""
  for gpu_id in "${ACTIVE_GPU_POOL[@]}"; do
    local gpu_processes
    if ! gpu_processes="$(
      nvidia-smi -i "$gpu_id" \
        --query-compute-apps=pid,process_name \
        --format=csv,noheader,nounits 2>/dev/null
    )"; then
      die "nvidia-smi could not inspect configured GPU '$gpu_id'"
    fi
    if [ -n "$gpu_processes" ]; then
      busy_processes+=$'\n'"GPU $gpu_id: $gpu_processes"
    fi
  done

  if [ -n "$busy_processes" ]; then
    if [ "${VQE_BENCHMARK_ALLOW_BUSY_GPUS:-0}" = "1" ]; then
      printf 'WARNING: selected GPUs already have compute processes; timings may be contaminated:%s\n' \
        "$busy_processes" | tee -a "$PROGRESS_LOG" >&2
    else
      die "selected GPUs are busy; wait for them to become idle before benchmarking:$busy_processes
Set VQE_BENCHMARK_ALLOW_BUSY_GPUS=1 only for a non-publishable diagnostic run."
    fi
  fi
}

record_and_validate_hardware() {
  local inventory_tmp gpu_id
  inventory_tmp="$(mktemp "$BENCHMARK_ROOT/.hardware-inventory.XXXXXX")"
  printf '%s\n' $'configured_id\tindex\tuuid\tname\tdriver_version\tmemory_total_MiB' > "$inventory_tmp"
  for gpu_id in "${ACTIVE_GPU_POOL[@]}"; do
    local row
    if ! row="$(
      nvidia-smi -i "$gpu_id" \
        --query-gpu=index,uuid,name,driver_version,memory.total \
        --format=csv,noheader,nounits 2>/dev/null
    )"; then
      rm -f "$inventory_tmp"
      die "nvidia-smi could not record configured GPU '$gpu_id'"
    fi
    printf '%s\t%s\n' "$gpu_id" "${row//, /$'\t'}" >> "$inventory_tmp"
  done

  if [ -s "$HARDWARE_TSV" ] && ! cmp -s "$HARDWARE_TSV" "$inventory_tmp"; then
    rm -f "$inventory_tmp"
    die "GPU UUID/model/driver inventory differs from the existing benchmark.
Use a new VQE_BENCHMARK_ROOT rather than mixing hardware configurations."
  fi
  chmod 0644 "$inventory_tmp"
  mv "$inventory_tmp" "$HARDWARE_TSV"
}

mkdir -p "$BENCHMARK_ROOT"

if [ "${VQE_BENCHMARK_DRY_RUN:-0}" = "1" ]; then
  printf 'Benchmark root: %s\n' "$BENCHMARK_ROOT"
  printf 'Proteins: %d; GPU counts: %s; total cases: %d\n' \
    "${#PROTEINS[@]}" "$GPU_COUNTS_RAW" "$(( ${#PROTEINS[@]} * ${#GPU_COUNTS[@]} ))"
  printf 'Fixed configuration: target=%s strategy=%s shots=%s seed=%s epochs=%s block_maxiter=%s\n' \
    "$TARGET" "$STRATEGY" "$SHOTS" "$SEED" "$MAX_EPOCHS" "$BLOCK_MAXITER"
  for protein_id in "${PROTEINS[@]}"; do
    for gpu_count in "${GPU_COUNTS[@]}"; do
      printf '%s\t%s\t%s qubits\t%s GPU(s)\t%s\n' \
        "$protein_id" "${PROTEIN_SEQUENCE[$protein_id]}" \
        "${PROTEIN_QUBITS[$protein_id]}" "$gpu_count" \
        "$(gpu_mask_for_count "$gpu_count")"
    done
  done
  exit 0
fi

if [ "${VQE_BENCHMARK_SUMMARY_ONLY:-0}" = "1" ]; then
  write_summaries
  printf '>> epoch summary: %s\n>> block summary: %s\n>> status:        %s\n' \
    "$SUMMARY_TSV" "$BLOCK_SUMMARY_TSV" "$STATUS_TSV"
  exit 0
fi

validate_idle_gpu_pool
record_and_validate_hardware
export CUDA_DEVICE_ORDER=PCI_BUS_ID

printf '\n===== all-protein GPU benchmark started: %s =====\n' "$(date --iso-8601=seconds)" | tee -a "$PROGRESS_LOG"
printf 'root=%s proteins=%d gpu_counts=%s total_cases=%d\n' \
  "$BENCHMARK_ROOT" "${#PROTEINS[@]}" "$GPU_COUNTS_RAW" \
  "$(( ${#PROTEINS[@]} * ${#GPU_COUNTS[@]} ))" | tee -a "$PROGRESS_LOG"
printf 'target=%s strategy=%s shots=%s seed=%s epochs=%s block_maxiter=%s source=%s\n' \
  "$TARGET" "$STRATEGY" "$SHOTS" "$SEED" "$MAX_EPOCHS" \
  "$BLOCK_MAXITER" "$SOURCE_FINGERPRINT" | tee -a "$PROGRESS_LOG"

declare -a FAILED_CASES=()
for protein_id in "${PROTEINS[@]}"; do
  for gpu_count in "${GPU_COUNTS[@]}"; do
    gpu_mask="$(gpu_mask_for_count "$gpu_count")"
    case_dir="$(case_dir_for "$protein_id" "$gpu_count")"

    if [ "${VQE_BENCHMARK_RERUN:-0}" != "1" ] &&
       case_is_complete "$protein_id" "$gpu_count" "$gpu_mask"; then
      printf '>> keeping complete case: protein=%s sequence=%s qubits=%s GPUs=%s mask=%s\n' \
        "$protein_id" "${PROTEIN_SEQUENCE[$protein_id]}" \
        "${PROTEIN_QUBITS[$protein_id]}" "$gpu_count" "$gpu_mask" | tee -a "$PROGRESS_LOG"
      continue
    fi

    archive_existing_case "$protein_id" "$gpu_count" "$case_dir"
    mkdir -p "$case_dir"
    expected_config "$protein_id" "$gpu_count" "$gpu_mask" > "$case_dir/benchmark_config.env"

    printf '\n===== case started: %s =====\n' "$(date --iso-8601=seconds)" | tee -a "$PROGRESS_LOG"
    printf 'protein=%s sequence=%s residues=%s qubits=%s blocks=%s terms=%s GPUs=%s mask=%s\n' \
      "$protein_id" "${PROTEIN_SEQUENCE[$protein_id]}" \
      "${PROTEIN_RESIDUES[$protein_id]}" "${PROTEIN_QUBITS[$protein_id]}" \
      "${PROTEIN_BLOCKS[$protein_id]}" "${PROTEIN_TERMS[$protein_id]}" \
      "$gpu_count" "$gpu_mask" | tee -a "$PROGRESS_LOG"

    case_started_at="$(date --iso-8601=ns)"
    case_started_ns="$(date +%s%N)"
    set +e
    CUDA_VISIBLE_DEVICES="$gpu_mask" \
    CUDAQ_LOCAL="$CUDAQ_INSTALL_ROOT" \
    CUDAQ_CUSTOM_BACKEND="$CUSTOM_BACKEND_ROOT" \
    VQE_VISIBLE_GPUS="$gpu_mask" \
    VQE_NUM_GPUS="$gpu_count" \
    VQE_CUDAQ_TARGET="$TARGET" \
    VQE_BACKEND="$BACKEND" \
    VQE_STRATEGY_FILTER="$STRATEGY" \
    VQE_PROTEIN_FILTER="$protein_id" \
    VQE_SHOTS="$SHOTS" \
    VQE_SEED="$SEED" \
    VQE_MAX_EPOCHS="$MAX_EPOCHS" \
    VQE_MAX_ITER="$BLOCK_MAXITER" \
    VQE_SURPLUS_GPU_MODE="$SURPLUS_GPU_MODE" \
    VQE_FORCE_SEQUENTIAL_BLOCKS=0 \
    VQE_DISABLE_OPTIMIZER_CHECKPOINTS=1 \
    CUDAQ_MPS_HBATCH_TRACE=1 \
    VQE_ENV_ONLY=0 \
    VQE_RESULT_ROOT="$case_dir/results" \
    VQE_EXECUTION_LOG="$case_dir/execution_time.tsv" \
    VQE_LOG_FILE="$case_dir/run.log" \
      "$APP_LAUNCHER" 2>&1 | tee "$case_dir/run.log"
    run_status=${PIPESTATUS[0]}
    set -e
    case_finished_ns="$(date +%s%N)"
    case_finished_at="$(date --iso-8601=ns)"
    case_wall="$(awk -v start="$case_started_ns" -v finish="$case_finished_ns" \
      'BEGIN {printf "%.9f", (finish-start)/1000000000}')"
    timing_tmp="$(mktemp "$case_dir/.case-driver-timing.XXXXXX")"
    jq -n \
      --arg started_at "$case_started_at" \
      --arg finished_at "$case_finished_at" \
      --argjson wall_time_s "$case_wall" \
      --argjson application_exit_status "$run_status" \
      '{
        started_at: $started_at,
        finished_at: $finished_at,
        wall_time_s: $wall_time_s,
        application_exit_status: $application_exit_status
      }' > "$timing_tmp"
    chmod 0644 "$timing_tmp"
    mv "$timing_tmp" "$case_dir/case_driver_timing.json"

    if [ "$run_status" -eq 0 ] &&
       case_is_complete "$protein_id" "$gpu_count" "$gpu_mask"; then
      rm -f "$case_dir/FAILED"
      epoch_wall="$(jq -r ".block_phase_trace[0].wall_time_s" \
        "$case_dir/results/$STRATEGY/$protein_id/stage_summary.json")"
      evaluations="$(jq -r ".block_phase_trace[0].combined_block_iterations" \
        "$case_dir/results/$STRATEGY/$protein_id/stage_summary.json")"
      printf '>> case complete: protein=%s GPUs=%s epoch_wall_s=%s objective_evaluations=%s\n' \
        "$protein_id" "$gpu_count" "$epoch_wall" "$evaluations" | tee -a "$PROGRESS_LOG"
    else
      printf 'status=%s\nfinished_at=%s\n' "$run_status" \
        "$(date --iso-8601=seconds)" > "$case_dir/FAILED"
      FAILED_CASES+=("$protein_id:${gpu_count}gpu")
      printf 'ERROR: case failed or did not produce one valid complete epoch: protein=%s GPUs=%s status=%s\n' \
        "$protein_id" "$gpu_count" "$run_status" | tee -a "$PROGRESS_LOG" >&2
    fi

    # Atomic summaries after every case make a multi-day run interruption-safe.
    write_summaries
  done
done

write_summaries
printf '===== all-protein GPU benchmark finished: %s =====\n' "$(date --iso-8601=seconds)" | tee -a "$PROGRESS_LOG"
printf '>> epoch summary: %s\n>> block summary: %s\n>> status:        %s\n' \
  "$SUMMARY_TSV" "$BLOCK_SUMMARY_TSV" "$STATUS_TSV" | tee -a "$PROGRESS_LOG"

if [ "${#FAILED_CASES[@]}" -gt 0 ]; then
  printf 'ERROR: %d case(s) failed: %s\n' \
    "${#FAILED_CASES[@]}" "${FAILED_CASES[*]}" >&2
  exit 1
fi
