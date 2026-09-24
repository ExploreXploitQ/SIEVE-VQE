#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$HERE/VQE_Docking_cudaq_tensornet-mps_sieve-vqe/run_statevector_shots_scaling.sh" "$@"
