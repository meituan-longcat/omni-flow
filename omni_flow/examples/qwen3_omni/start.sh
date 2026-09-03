#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"
source omni_flow/deploy/create_env.sh

: "${OMNI_FLOW_MODEL_ROOT:?set OMNI_FLOW_MODEL_ROOT to the Qwen3-Omni checkpoint directory}"
: "${OMNI_FLOW_QWEN3_OMNI_RESOURCE_GROUP:=qwen3_omni_group}"
export OMNI_FLOW_MODEL_ROOT
export OMNI_FLOW_QWEN3_OMNI_RESOURCE_GROUP
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# Qwen's websocket-turn transport constructs server VAD lazily on the first
# connection. Fail before allocating the large model so a partial Python
# environment cannot surface later as a generic browser WebSocket failure.
if ! python3 -c 'import silero_vad, onnxruntime' >/dev/null 2>&1; then
  echo "Qwen3-Omni realtime requires Silero VAD v6 and its ONNX runtime fallback." >&2
  echo "Install the declared project dependencies (recommended):" >&2
  echo "  python3 -m pip install -e ." >&2
  echo "or install only the realtime dependency:" >&2
  echo "  python3 -m pip install 'silero-vad[onnx-cpu]>=6.0.0'" >&2
  exit 2
fi

if [ -z "${OMNI_FLOW_MODEL_HIDDEN_SIZE:-}" ] || \
   [ -z "${OMNI_FLOW_DEEPSTACK_SIZE:-}" ]; then
  read -r detected_hidden detected_deepstack < <(
    python3 -c 'from transformers import AutoConfig; import os; c=AutoConfig.from_pretrained(os.environ["OMNI_FLOW_MODEL_ROOT"], trust_remote_code=True); t=c.thinker_config; n=len(getattr(t.vision_config, "deepstack_visual_indexes", [])); print(t.text_config.hidden_size, t.text_config.hidden_size*n)'
  )
  export OMNI_FLOW_MODEL_HIDDEN_SIZE="${OMNI_FLOW_MODEL_HIDDEN_SIZE:-${detected_hidden}}"
  export OMNI_FLOW_DEEPSTACK_SIZE="${OMNI_FLOW_DEEPSTACK_SIZE:-${detected_deepstack}}"
fi

: "${LOG_FILE:=${SCRIPT_DIR}/omni_flow.log}"
export OMNI_FLOW_DAEMON_LOG_FILE="${LOG_FILE}"
echo "Qwen3-Omni model: ${OMNI_FLOW_MODEL_ROOT}"
echo "Realtime API: ws://${OMNI_FLOW_ENTRY_HOST:-0.0.0.0}:${OMNI_FLOW_ENTRY_PORT:-8181}/v1/realtime"
echo "WebUI: OMNI_BACKEND_URL=http://127.0.0.1:${OMNI_FLOW_ENTRY_PORT:-8181} bash omni_flow/deploy/webui/start.sh"
echo "Log: ${LOG_FILE}"
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config "${SCRIPT_DIR}/graph.py" \
  --resource-config "${SCRIPT_DIR}/resource.yaml" \
  --config-path "${SCRIPT_DIR}/config.yaml" \
  --resource-group "${OMNI_FLOW_QWEN3_OMNI_RESOURCE_GROUP}" \
  --foreground \
  "$@" >"${LOG_FILE}" 2>&1
