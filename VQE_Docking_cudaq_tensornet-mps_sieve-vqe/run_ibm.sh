#!/usr/bin/env bash
set -euo pipefail
# Enable proteins in ibm_proteins.py; ibm_config.toml holds account/run settings.
# This launcher's Sieve-VQE CLI supports linear entanglement only.
# Explicit CLI options override the configured run defaults.
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IBM_PYTHON="${VQE_IBM_PYTHON:-$PROJECT_DIR/.venv_ibm/bin/python}"
if [ ! -x "$IBM_PYTHON" ]; then
  IBM_PYTHON="${VQE_IBM_PYTHON:-python3}"
fi
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
CONFIG="${VQE_IBM_CONFIG:-$PROJECT_DIR/ibm_config.toml}"
if [[ ! -f "$CONFIG" && -z "${VQE_IBM_CONFIG:-}" ]]; then
  CONFIG="$PROJECT_DIR/ibm_config.example.toml"
fi
cd "$PROJECT_DIR/VQE_Docking"
exec "$IBM_PYTHON" -m ibm_hardware.cli --config "$CONFIG" --algorithm sieve-vqe \
  --protein-list "$PROJECT_DIR/ibm_proteins.py" "$@"
