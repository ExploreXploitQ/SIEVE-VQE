#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IBM_PYTHON="${VQE_IBM_PYTHON:-$PROJECT_DIR/.venv_ibm/bin/python}"
if [ ! -x "$IBM_PYTHON" ]; then
  IBM_PYTHON="${VQE_IBM_PYTHON:-python3}"
fi
exec "$IBM_PYTHON" -u "$PROJECT_DIR/monitor_ibm.py" "$@"
