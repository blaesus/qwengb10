#!/usr/bin/env bash
# Run offline Python reference / golden / encoding test scripts.
set -euo pipefail
exec "${PYTHON:-python3}" "$@"
