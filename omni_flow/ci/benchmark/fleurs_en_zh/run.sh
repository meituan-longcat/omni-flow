#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${OMNI_CI_PYTHON:-python3}" "${SCRIPT_DIR}/../runner.py" \
  --dataset fleurs_en_zh "$@"
