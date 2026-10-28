#!/usr/bin/env bash
# Runs ../run.sh (the accelerated launcher of this project); arguments are passed on.
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run.sh" "$@"
