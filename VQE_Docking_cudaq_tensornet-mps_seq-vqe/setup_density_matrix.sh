#!/usr/bin/env bash
# Install Python adapters separately from the existing CUDA-Q environment.
set -euo pipefail
if [ "$#" -ne 0 ]; then echo "Run ./setup_density_matrix.sh without arguments." >&2; exit 2; fi
CORE_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCALING_ROOT="$(cd "$CORE_PROJECT/../.." && pwd)"
PYTHON_BIN="${VQE_PYTHON:-python3}"
if [ -z "${VQE_PYTHON:-}" ] && command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
  if [ -x "$CONDA_BASE/envs/cudaq-env/bin/python" ]; then PYTHON_BIN="$CONDA_BASE/envs/cudaq-env/bin/python"; fi
fi
DEST="${VQE_AER_PYTHONPATH:-$SCALING_ROOT/dense_backend_dependencies/aer_gpu_python}"
export VQE_AER_PYTHONPATH="$DEST"
"$PYTHON_BIN" -m pip install --target "$DEST" --upgrade --no-deps \
  'qiskit-aer-gpu==0.15.1' 'qiskit==1.4.5' 'symengine==0.13.0' 'psutil==7.2.2'
export PYTHONPATH="$DEST:${PYTHONPATH:-}"
LIBRARIES="$("$PYTHON_BIN" - <<'PY'
import glob, os, site, sys
paths=[sys.prefix+'/lib']
for root in [os.environ['VQE_AER_PYTHONPATH'], *site.getsitepackages()]:
    for pattern in ('nvidia/*/lib','cuquantum/lib','cutensor/lib'):
        paths.extend(sorted(glob.glob(root+'/'+pattern)))
print(':'.join(paths))
PY
)"
export LD_LIBRARY_PATH="$LIBRARIES:${LD_LIBRARY_PATH:-}"
"$PYTHON_BIN" - <<'PY'
import qiskit, qiskit_aer, numpy, scipy, psutil
print('Installed separately: Qiskit', qiskit.__version__, 'Aer GPU', qiskit_aer.__version__)
print('CUDA-Q source, installation and Python packages were not modified.')
print('The benchmark will verify actual GPU density-matrix execution before running proteins.')
PY
