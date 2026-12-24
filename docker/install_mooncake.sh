#!/usr/bin/env bash
# Match SGLang's Mooncake version with the official CUDA 12 distribution.
set -euo pipefail
INSTALLER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${INSTALLER_DIR}/native_env.sh"
PYTHON="${PYTHON:-python3}"
if "${PYTHON}" -c 'from importlib.metadata import version; assert version("mooncake-transfer-engine") == "0.3.14"; from mooncake.engine import TransferEngine; TransferEngine()' >/dev/null 2>&1; then
    echo '[omni-flow] Mooncake 0.3.14 is already installed and loadable.'
    exit 0
fi
_INDEX="${OMNI_FLOW_PYPI_INDEX_URL:-https://pypi.org/simple}"
_FALLBACK="${OMNI_FLOW_PYPI_FALLBACK_INDEX_URL-https://pypi.org/simple}"
pip_with_fallback() {
    local operation="$1"
    shift
    if "${PYTHON}" -m pip "$operation" -i "${_INDEX}" --trusted-host "${OMNI_FLOW_PYPI_TRUSTED_HOST:-pypi.org}" "$@"; then return; fi
    [[ -n "${_FALLBACK}" ]] || return 1
    "${PYTHON}" -m pip "$operation" -i "${_FALLBACK}" "$@"
}
# Official 0.3.14 wheels target manylinux_2_28; no wheel retagging.
pip_with_fallback install 'mooncake-transfer-engine==0.3.14'

"${PYTHON}" -c 'from importlib.metadata import version; from mooncake.engine import TransferEngine; TransferEngine(); print("Mooncake", version("mooncake-transfer-engine"))'
