#!/usr/bin/env bash
# Source this script before importing CUDA-Q. Does not launch work.
set -euo pipefail
ANALYTIC_MPS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ANALYTIC_MPS_ROOT
if [ -z "${ANALYTIC_MPS_PYTHON:-}" ]; then
  for candidate in "${CONDA_PREFIX:-/nonexistent}/bin/python" "$HOME/conda/envs/cudaq-env/bin/python" "$HOME/miniconda3/envs/cudaq-env/bin/python"; do
    if [ -x "$candidate" ]; then export ANALYTIC_MPS_PYTHON="$candidate"; break; fi
  done
fi
: "${ANALYTIC_MPS_PYTHON:?Activate cudaq-env or set ANALYTIC_MPS_PYTHON to its Python executable}"
# setup_local_cudaq.sh installs into the repository's cudaq_local.
if [ -z "${CUDAQ_LOCAL:-}" ]; then
  for candidate in "$ANALYTIC_MPS_ROOT/../cudaq_local" "$HOME/cudaq_local" /workspace/cudaq_local; do
    if [ -s "$candidate/cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so" ]; then
      export CUDAQ_LOCAL="$(readlink -f "$candidate")"; break
    fi
  done
fi
: "${CUDAQ_LOCAL:?Run ../setup_local_cudaq.sh or set CUDAQ_LOCAL to the installed custom CUDA-Q directory}"
if [ ! -s "$CUDAQ_LOCAL/cudaq/lib/libnvqir-tensornet-mps-mqpu-shots.so" ]; then
  echo "Missing shot-parallel backend in $CUDAQ_LOCAL" >&2; return 1
fi
ANALYTIC_MPS_CONDA_PREFIX="$(dirname "$(dirname "$ANALYTIC_MPS_PYTHON")")"
export PATH="$ANALYTIC_MPS_CONDA_PREFIX/bin:$CUDAQ_LOCAL/cudaq/bin:$PATH"
export PYTHONPATH="$ANALYTIC_MPS_ROOT/backend/python_dependencies:$ANALYTIC_MPS_ROOT/acceleration:$CUDAQ_LOCAL/cudaq:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$CUDAQ_LOCAL/cudaq/lib:$CUDAQ_LOCAL/nccl/lib:$ANALYTIC_MPS_CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1

# Prefer the verified installed backend; otherwise this folder's backend/build.sh output.
if [ -f "$CUDAQ_LOCAL/cudaq/analytic_backend_manifest.json" ]; then
  "$ANALYTIC_MPS_PYTHON" - "$CUDAQ_LOCAL/cudaq" <<'PYVERIFY'
import hashlib, json, sys
from pathlib import Path
root=Path(sys.argv[1]); manifest=json.loads((root/'analytic_backend_manifest.json').read_text())
name='libnvqir-tensornet-mps-mqpu-shots.so'
assert manifest['feature']=='analytic-pauli-prefix-v1', 'Unsupported analytic backend manifest'
assert hashlib.sha256((root/'lib'/name).read_bytes()).hexdigest()==manifest['libraries'][name], 'Analytic backend library checksum mismatch'
PYVERIFY
  ANALYTIC_MPS_BACKEND_INSTALL="$CUDAQ_LOCAL/cudaq"
else
  ANALYTIC_MPS_BACKEND_INSTALL="$ANALYTIC_MPS_ROOT/backend/backend_variants/analytic/install"
fi
if [ ! -s "$ANALYTIC_MPS_BACKEND_INSTALL/lib/libnvqir-tensornet-mps-mqpu-shots.so" ]; then
  echo "Run ../setup_local_cudaq.sh, or build: bash $ANALYTIC_MPS_ROOT/backend/build.sh" >&2
  return 1
fi
export ANALYTIC_MPS_BACKEND_INSTALL
export PYTHONPATH="$ANALYTIC_MPS_ROOT/acceleration:$ANALYTIC_MPS_BACKEND_INSTALL:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$ANALYTIC_MPS_BACKEND_INSTALL/lib:${LD_LIBRARY_PATH:-}"
