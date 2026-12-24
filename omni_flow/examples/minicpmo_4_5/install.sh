#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${OMNI_CI_PYTHON:-python3.12}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

pip_install_with_fallback() {
  PYTHON="${PYTHON_BIN}" \
    OMNI_FLOW_PYPI_INDEX_URL="${OMNI_CI_PYPI_INDEX_URL:-${OMNI_FLOW_PYPI_INDEX_URL:-https://pypi.org/simple}}" \
    OMNI_FLOW_PYPI_TRUSTED_HOST="${OMNI_CI_PYPI_TRUSTED_HOST:-${OMNI_FLOW_PYPI_TRUSTED_HOST:-pypi.org}}" \
    OMNI_FLOW_PYPI_FALLBACK_INDEX_URL="${OMNI_CI_PYPI_FALLBACK_INDEX_URL-${OMNI_FLOW_PYPI_FALLBACK_INDEX_URL-https://pypi.org/simple}}" \
    bash "${PROJECT_ROOT}/docker/pip_install.sh" "$@"
}

# Common audio/ONNX/configuration dependencies are declared by setup.py.
# Try one index at a time. Combining internal and public indexes lets pip pick
# an unintended public package when both contain the same project name.
pip_install_with_fallback 's3tokenizer==0.3.0'
pip_install_with_fallback --no-deps 'stepaudio2-minicpmo==0.1.1'
