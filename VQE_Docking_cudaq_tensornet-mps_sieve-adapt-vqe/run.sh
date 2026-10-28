#!/usr/bin/env bash
# Run this strategy with the accelerated CUDA-Q tensornet-mps-mqpu-shots backend.
# Examples:
#   ./run.sh --dry-run                                   # list the proteins
#   ./run.sh --proteins 1e2k,3ckz --gpus 0,1             # shots=-1 (exact expectations), COBYLA
#   ./run.sh --shots 1000 --optimizer lbfgs              # 1000 shots, L-BFGS-B with reverse-mode gradients
#   ./run.sh --optimizer spsa --entanglement reverse_linear
# ./run.sh --help lists every option. Records go to ./results unless --output is given.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/environment.sh"
exec "$ANALYTIC_MPS_PYTHON" "$HERE/acceleration/run_proteins.py" "$@"
