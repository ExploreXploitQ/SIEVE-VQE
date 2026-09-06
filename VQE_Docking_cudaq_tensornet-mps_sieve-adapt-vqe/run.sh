#!/usr/bin/env bash
# No arguments: 55 proteins x GPUs 1,2,4,8; 1000000 shots;
# ten complete protein energy evaluations, one run per setting.
set -euo pipefail
if [ "$#" -ne 0 ]; then
  echo "Run ./run.sh without arguments." >&2
  exit 2
fi
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VQE_FIXED_SCALING_PROFILE="sieve-adapt-vqe"
exec "$PROJECT_DIR/../VQE_Docking_cudaq_tensornet-mps_seq-vqe/run.sh"
