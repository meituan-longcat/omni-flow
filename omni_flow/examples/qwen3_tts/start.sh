#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"
# Isolate named CPU shared-memory files by user and example. Multiple users
# may run OmniFlow on the same host while /dev/shm itself remains shared.
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}_qwen3_tts}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"


# SGLang scheduler processes use multiprocessing spawn. Python must apply the
# Transformers 5.x shim before unpickling qwen_tts configuration classes.
SPAWN_COMPAT_DIR="${SCRIPT_DIR}/spawn_compat"
export PYTHONPATH="${SPAWN_COMPAT_DIR}:${PROJECT_ROOT}:${PYTHONPATH:-}"

# Enable faulthandler before importing the relatively large TTS dependency
# graph.  In constrained CI workers Ray's later attempt to enable it can fail
# with ENOMEM even though the handler was successfully installed at process
# startup.
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"

PYTHON_BIN="${PYTHON:-python3}"
if ! "${PYTHON_BIN}" - <<'PY'
import sys

try:
    from omni_flow.examples.qwen3_tts.compat import (
        apply_qwen_tts_transformers_compatibility_patches,
    )

    apply_qwen_tts_transformers_compatibility_patches()
    import qwen_tts

    assert hasattr(qwen_tts, "Qwen3TTSModel")
    assert hasattr(qwen_tts, "Qwen3TTSTokenizer")
except Exception as exc:
    print(
        f"Qwen3-TTS runtime preflight failed: {type(exc).__name__}: {exc}",
        file=sys.stderr,
    )
    raise SystemExit(1)
PY
then
  echo "Install the Qwen3-TTS runtime dependencies:" >&2
  echo "  bash omni_flow/examples/qwen3_tts/install.sh" >&2
  exit 1
fi

: "${OMNI_FLOW_MODEL_ROOT:?set OMNI_FLOW_MODEL_ROOT to the Qwen3-TTS checkpoint directory}"
export OMNI_FLOW_MODEL_ROOT
LOG_FILE="${LOG_FILE:-omni_flow/examples/qwen3_tts/omni_flow.log}"
export OMNI_FLOW_DAEMON_LOG_FILE="${LOG_FILE}"
RESOURCE_CONFIG="${RESOURCE_CONFIG:-omni_flow/examples/qwen3_tts/resource.yaml}"
RESOURCE_GROUP="${RESOURCE_GROUP:-qwen3_tts_group}"
echo "LOG_FILE: $(realpath -m "${LOG_FILE}")"
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config omni_flow/examples/qwen3_tts/graph.py \
  --resource-config "${RESOURCE_CONFIG}" \
  --config-path omni_flow/examples/qwen3_tts/config.yaml \
  --resource-group "${RESOURCE_GROUP}" \
  --redis-host "${REDIS_HOST:-127.0.0.1}" \
  --redis-port "${REDIS_PORT:-6379}" \
  --foreground \
  "$@" > "${LOG_FILE}" 2>&1
