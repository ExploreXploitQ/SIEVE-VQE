#!/usr/bin/env bash
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../VQE_Docking_cudaq_tensornet-mps_seq-vqe/setup_density_matrix.sh" "$@"
