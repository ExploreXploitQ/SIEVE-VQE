#!/bin/bash
# Self-contained CUDA-Q launcher for this project.
set -euo pipefail

# Honor a caller-selected physical GPU mask. If it is empty, discover every
# device exposed by the host/container below.
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

eval "$(conda shell.bash hook 2>/dev/null)"
conda activate cudaq-env

# Locate the installed custom CUDA-Q package without embedding the checkout's
# current absolute path. Supported defaults are a project/current-directory
# install, the deployment root, /workspace, and /home/fengy46. Explicit
# CUDAQ_LOCAL or CUDAQ_SHARED_ROOT always wins.
VQE_DEPLOYMENT_ROOT="$(cd "$PROJECT_DIR/../.." && pwd)"
is_corrected_cudaq_local() {
  local install_root="$1"
  local shots_plugin="$install_root/cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so"
  local hamiltonian_plugin="$install_root/cudaq/lib/libnvqir-tensornet-mps-mqpu-hamiltonian.so"
  [ -d "$install_root/cudaq/cudaq" ] &&
    [ -s "$shots_plugin" ] && [ -s "$hamiltonian_plugin" ] &&
    grep -aFq "tensornet-mps-mqpu-shots" "$shots_plugin" &&
    grep -aFq "tensornet-mps-mqpu-hamiltonian" "$hamiltonian_plugin"
}

if [ -n "${CUDAQ_LOCAL:-}" ]; then
  CUDAQ_LOCAL="$(readlink -f "$CUDAQ_LOCAL")"
elif [ -n "${CUDAQ_SHARED_ROOT:-}" ]; then
  CUDAQ_SHARED_ROOT="$(readlink -f "$CUDAQ_SHARED_ROOT")"
  CUDAQ_LOCAL="$CUDAQ_SHARED_ROOT/cudaq_local"
else
  CUDAQ_SEARCH_ROOTS=(
    "$PWD"
    "$PROJECT_DIR"
    "$VQE_DEPLOYMENT_ROOT"
    "/workspace"
    "/home/fengy46"
  )
  CUDAQ_LOCAL=""
  for search_root in "${CUDAQ_SEARCH_ROOTS[@]}"; do
    [ -d "$search_root" ] || continue
    candidate_local="$(readlink -f "$search_root")/cudaq_local"
    if is_corrected_cudaq_local "$candidate_local"; then
      CUDAQ_LOCAL="$candidate_local"
      break
    fi
  done
fi

if [ -z "$CUDAQ_LOCAL" ] || ! is_corrected_cudaq_local "$CUDAQ_LOCAL"; then
  echo "ERROR: corrected tensornet-mps-mqpu CUDA-Q installation was not found." >&2
  echo "       Checked ./cudaq_local, project/deployment roots, /workspace/cudaq_local," >&2
  echo "       and /home/fengy46/cudaq_local. Set CUDAQ_LOCAL or CUDAQ_SHARED_ROOT." >&2
  exit 1
fi

CUDAQ_SHARED_ROOT="${CUDAQ_SHARED_ROOT:-$(cd "$CUDAQ_LOCAL/.." && pwd)}"
CUDAQ_SOURCE="${CUDAQ_SOURCE:-$CUDAQ_SHARED_ROOT/cuda-quantum-src}"
CUDAQ_CUSTOM_BACKEND="${CUDAQ_CUSTOM_BACKEND:-$CUDAQ_SHARED_ROOT/custom_backend}"

NCCL_ROOT="${NCCL_ROOT:-$CUDAQ_LOCAL/nccl}"

export CUDAQ_SHARED_ROOT CUDAQ_SOURCE CUDAQ_LOCAL CUDAQ_CUSTOM_BACKEND NCCL_ROOT
export PATH="$CUDAQ_LOCAL/cudaq/bin:$PATH"
export PYTHONPATH="$CUDAQ_LOCAL/cudaq:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$CUDAQ_LOCAL/cudaq/lib:$NCCL_ROOT/lib:${CONDA_PREFIX:-/usr}/lib:${LD_LIBRARY_PATH:-}"

# Use the in-file mask above. If it is empty, discover all installed devices.
# Every selected device becomes one MQPU worker.
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: CUDA_VISIBLE_DEVICES is unset and nvidia-smi is unavailable." >&2
    exit 1
  fi
  if ! VQE_GPU_QUERY="$(nvidia-smi --query-gpu=index --format=csv,noheader,nounits)"; then
    echo "ERROR: nvidia-smi could not query GPU indices." >&2
    exit 1
  fi
  mapfile -t VQE_DETECTED_GPUS <<< "$VQE_GPU_QUERY"
  if [ "${#VQE_DETECTED_GPUS[@]}" -eq 0 ]; then
    echo "ERROR: no NVIDIA GPUs were detected." >&2
    exit 1
  fi
  for VQE_GPU_INDEX in "${VQE_DETECTED_GPUS[@]}"; do
    if ! [[ "$VQE_GPU_INDEX" =~ ^[0-9]+$ ]]; then
      echo "ERROR: nvidia-smi returned an invalid GPU index: $VQE_GPU_INDEX" >&2
      exit 1
    fi
  done
  CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${VQE_DETECTED_GPUS[*]}")"
  export CUDA_VISIBLE_DEVICES
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES//[[:space:]]/}"
export CUDA_VISIBLE_DEVICES
if [ -z "$CUDA_VISIBLE_DEVICES" ] || [[ ",$CUDA_VISIBLE_DEVICES," == *",,"* ]]; then
  echo "ERROR: CUDA_VISIBLE_DEVICES contains an empty device entry." >&2
  exit 1
fi

IFS=',' read -ra VQE_GPU_LIST <<< "$CUDA_VISIBLE_DEVICES"
VQE_GPU_COUNT="${#VQE_GPU_LIST[@]}"
if [ "$VQE_GPU_COUNT" -lt 1 ]; then
  echo "ERROR: CUDA_VISIBLE_DEVICES does not contain a usable GPU." >&2
  exit 1
fi

export VQE_NUM_GPUS="$VQE_GPU_COUNT"
export VQE_SHOTS="${VQE_SHOTS:-1000}"
export VQE_SEED="${VQE_SEED:-0}"
VQE_BACKEND="${VQE_BACKEND:-}"
VQE_CUDAQ_TARGET="${VQE_CUDAQ_TARGET:-}"
if [ -n "$VQE_CUDAQ_TARGET" ]; then
  case "$VQE_CUDAQ_TARGET" in
    tensornet-mps-mqpu-shots) VQE_BACKEND=shots ;;
    tensornet-mps-mqpu-hamiltonian) VQE_BACKEND=hamiltonian ;;
    *) echo "ERROR: VQE_CUDAQ_TARGET must be tensornet-mps-mqpu-shots or tensornet-mps-mqpu-hamiltonian." >&2; exit 1 ;;
  esac
else
  VQE_BACKEND="${VQE_BACKEND:-shots}"
  case "$VQE_BACKEND" in
    shots) VQE_CUDAQ_TARGET=tensornet-mps-mqpu-shots ;;
    hamiltonian) VQE_CUDAQ_TARGET=tensornet-mps-mqpu-hamiltonian ;;
    *) echo "ERROR: VQE_BACKEND must be shots or hamiltonian." >&2; exit 1 ;;
  esac
fi
export VQE_BACKEND VQE_CUDAQ_TARGET
export CUDAQ_MPS_NUM_GPUS=1
export VQE_BACKEND_HBATCH=1
if [ "$VQE_BACKEND" = shots ]; then
  export VQE_SURPLUS_GPU_MODE="${VQE_SURPLUS_GPU_MODE:-shots}"
  export VQE_GPU_SCHEDULE="blocks_then_backend_fixed_budget_shots"
  VQE_GPU_POLICY="independent blocks first; fixed-budget shot sharding within each block"
else
  export VQE_SURPLUS_GPU_MODE="${VQE_SURPLUS_GPU_MODE:-hamiltonian_terms}"
  export VQE_GPU_SCHEDULE="blocks_then_backend_hamiltonian_terms"
  VQE_GPU_POLICY="independent blocks first; Hamiltonian-term batching within each block"
fi
export CUDAQ_MQPU_NGPUS="$VQE_GPU_COUNT"
export CUDAQ_MPS_HBATCH_NGPUS="$VQE_GPU_COUNT"
# SubspaceVQE sets CUDAQ_MPS_HBATCH_GROUPS after the Hamiltonian graph is
# partitioned. Each group starts with a primary block GPU and contains only its
# disjoint surplus Hamiltonian-batch helpers.
unset CUDAQ_MPS_HBATCH_GROUPS

case "$VQE_BACKEND:$VQE_SURPLUS_GPU_MODE" in
  shots:shots|hamiltonian:hamiltonian_terms) ;;
  *)
    echo "ERROR: shots target requires VQE_SURPLUS_GPU_MODE=shots; Hamiltonian target requires hamiltonian_terms." >&2
    exit 1
    ;;
esac

if [ "$VQE_GPU_COUNT" -eq 1 ]; then
  VQE_EXECUTION_MODE="sequential"
else
  VQE_EXECUTION_MODE="multi-GPU accelerated"
fi

echo ">> project: $PROJECT_DIR"
echo ">> CUDA-Q build: $CUDAQ_LOCAL"
echo ">> CUDA-Q source: $CUDAQ_SOURCE"
echo ">> custom backend: $CUDAQ_CUSTOM_BACKEND"
echo ">> visible GPUs: $CUDA_VISIBLE_DEVICES ($VQE_GPU_COUNT)"
echo ">> execution mode: $VQE_EXECUTION_MODE"
echo ">> CUDA-Q target: $VQE_CUDAQ_TARGET"
echo ">> GPU policy: $VQE_GPU_POLICY"
echo ">> measurement: $VQE_SHOTS finite shots (shot noise enabled), seed=$VQE_SEED"

if [ "${VQE_ENV_ONLY:-0}" = 1 ]; then
  echo ">> VQE_ENV_ONLY=1; environment validation complete."
  exit 0
fi

cd "$SCRIPT_DIR"
python Main.py
