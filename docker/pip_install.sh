#!/usr/bin/env bash
# Example installers use the same sequential index fallback as the main installer.
set -euo pipefail
PYTHON="${PYTHON:-python3}"
export http_proxy="${OMNI_FLOW_HTTP_PROXY:-${http_proxy:-${HTTP_PROXY:-}}}"
export https_proxy="${OMNI_FLOW_HTTPS_PROXY:-${OMNI_FLOW_HTTP_PROXY:-${https_proxy:-${HTTPS_PROXY:-}}}}"
export no_proxy="${no_proxy:-${NO_PROXY:-}}"
export no_proxy="${no_proxy//\*./.}"
primary="${OMNI_FLOW_PYPI_INDEX_URL:-https://pypi.org/simple}"
fallback="${OMNI_FLOW_PYPI_FALLBACK_INDEX_URL-https://pypi.org/simple}"
if "${PYTHON}" -m pip install -i "${primary}" \
    --trusted-host "${OMNI_FLOW_PYPI_TRUSTED_HOST:-pypi.org}" "$@"; then
    exit 0
fi
[[ -n "${fallback}" ]] || exit 1
"${PYTHON}" -m pip install -i "${fallback}" "$@"
