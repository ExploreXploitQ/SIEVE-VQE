#!/usr/bin/env bash
# Shared implementation; use run_statevector_scaling.sh or run_density_matrix_scaling.sh.
set -euo pipefail
if [ "$#" -ne 0 ]; then
  echo "Run the launcher without arguments." >&2
  exit 2
fi
CORE_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$CORE_PROJECT")"
SCALING_ROOT="$(dirname "$REPO")"
PROFILE="${VQE_FIXED_SCALING_PROFILE:-seq-vqe}"
BACKEND="${VQE_DENSE_BACKEND:-statevector}"
PROJECT="$REPO/VQE_Docking_cudaq_tensornet-mps_$PROFILE"
export VQE_FIXED_SCALING_PROFILE="$PROFILE" VQE_DENSE_BACKEND="$BACKEND"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON_BIN="${VQE_PYTHON:-python3}"
if [ -z "${VQE_PYTHON:-}" ] && command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
  if [ -x "$CONDA_BASE/envs/cudaq-env/bin/python" ]; then
    PYTHON_BIN="$CONDA_BASE/envs/cudaq-env/bin/python"
  fi
fi
PYTHON_PREFIX="$("$PYTHON_BIN" -c 'import sys; print(sys.prefix)')"
export PYTHONPATH="$CORE_PROJECT/VQE_Docking:$PROJECT/VQE_Docking:${PYTHONPATH:-}"
if [ "$BACKEND" = statevector ] && [ "${VQE_DENSE_MODE:-run}" = run ]; then
  # Read existing installations. No source/build/install tree is modified.
  if [ -z "${CUDAQ_LOCAL:-}" ]; then
    for candidate in "$SCALING_ROOT/cudaq_local" "$REPO/cudaq_local" \
      "$PROJECT/../../../GPU/cudaq_local" "$PWD/cudaq_local" \
      "$REPO/../cudaq_local" "$HOME/cudaq_local" /workspace/cudaq_local; do
      if [ -s "$candidate/cudaq/lib/libnvqir-custatevec-fp64.so" ] || \
         [ -s "$candidate/cudaq/lib/libnvqir-cusvsim-fp64.so" ]; then
        export CUDAQ_LOCAL="$(readlink -f "$candidate")"
        break
      fi
    done
  fi
  if [ -n "${CUDAQ_LOCAL:-}" ]; then
    export PYTHONPATH="$CUDAQ_LOCAL/cudaq:$PYTHONPATH"
    export LD_LIBRARY_PATH="$CUDAQ_LOCAL/cudaq/lib:${NCCL_ROOT:-$CUDAQ_LOCAL/nccl}/lib:$PYTHON_PREFIX/lib:${LD_LIBRARY_PATH:-}"
  fi
elif [ "$BACKEND" = density_matrix ]; then
  # Optional isolated Aer installation; avoids modifying the CUDA-Q environment.
  export VQE_AER_PYTHONPATH="${VQE_AER_PYTHONPATH:-$SCALING_ROOT/dense_backend_dependencies/aer_gpu_python}"
  if [ -d "$VQE_AER_PYTHONPATH/qiskit_aer" ]; then
    export PYTHONPATH="$VQE_AER_PYTHONPATH:$PYTHONPATH"
  fi
  # Reuse CUDA libraries supplied by the selected Python environment.
  NVIDIA_LIBS="$("$PYTHON_BIN" - <<'PY'
import glob, os, site
roots = [os.environ['VQE_AER_PYTHONPATH'], *site.getsitepackages()]
print(':'.join(p for root in roots for pattern in ('nvidia/*/lib','cuquantum/lib','cutensor/lib')
               for p in sorted(glob.glob(root+'/'+pattern))))
PY
)"
  export LD_LIBRARY_PATH="$PYTHON_PREFIX/lib:$NVIDIA_LIBS:${LD_LIBRARY_PATH:-}"
fi
SHOTS="${VQE_DENSE_SHOTS:-0}"
if [ "$BACKEND" = density_matrix ]; then SHOTS=1000; fi
OUTPUT="${VQE_DENSE_ROOT:-$PROJECT/GPU_scaling_${PROFILE//-/_}_${BACKEND}_${VQE_DENSE_PRECISION:-fp64}_${SHOTS}shots_10fixed}"
mkdir -p "$OUTPUT"
export VQE_DENSE_ROOT="$OUTPUT"
"$PYTHON_BIN" "$CORE_PROJECT/VQE_Docking/benchmark_dense_scaling.py" 2>&1 | tee -a "$OUTPUT/progress.log"
