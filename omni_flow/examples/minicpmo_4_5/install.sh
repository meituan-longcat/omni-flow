#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${OMNI_CI_PYTHON:-python3.12}"
PIP_INDEX_ARGS=(
  -i "${OMNI_CI_PYPI_INDEX_URL:-http://pypi.sankuai.com/simple}"
  --trusted-host "${OMNI_CI_PYPI_TRUSTED_HOST:-pypi.sankuai.com}"
)
PYPI_FALLBACK_INDEX="${OMNI_CI_PYPI_FALLBACK_INDEX_URL:-https://pypi.org/simple}"

"${PYTHON_BIN}" -m pip install "${PIP_INDEX_ARGS[@]}" \
  lazy_loader soxr numba joblib librosa pooch onnx hyperpyyaml
# The internal mirror currently stops at s3tokenizer 0.1.7. Keep it as the
# primary index, but allow the pinned MiniCPM-o packages to resolve upstream.
"${PYTHON_BIN}" -m pip install "${PIP_INDEX_ARGS[@]}" \
  --extra-index-url "${PYPI_FALLBACK_INDEX}" 's3tokenizer==0.3.0'
"${PYTHON_BIN}" -m pip install "${PIP_INDEX_ARGS[@]}" \
  --extra-index-url "${PYPI_FALLBACK_INDEX}" --no-deps \
  'stepaudio2-minicpmo==0.1.1'
