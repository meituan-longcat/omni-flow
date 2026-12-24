#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"
source omni_flow/deploy/create_env.sh

: "${OMNI_FLOW_MODEL_ROOT:=/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/Qwen/Qwen3-Omni-30B-A3B-Instruct}"
: "${OMNI_FLOW_QWEN3_OMNI_RESOURCE_GROUP:=qwen3_omni_group}"
export OMNI_FLOW_MODEL_ROOT
export OMNI_FLOW_QWEN3_OMNI_RESOURCE_GROUP
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

default_config="${SCRIPT_DIR}/config.yaml"
selected_config="${QWEN3_OMNI_CONFIG_PATH:-${default_config}}"
# launch/start.sh applies repeated config options in order. Inspect a positional
# copy so preflight uses that same final value and forwarding preserves "$@".
selected_config="$(
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --config-path|-c)
        if [[ $# -lt 2 ]]; then
          echo "$1 requires a configuration path" >&2
          exit 2
        fi
        selected_config="$2"; shift 2 ;;
      --foreground|-f|--redis-bootstrap)
        shift ;;
      --stop|--status|-h|--help)
        break ;;
      *)
        # Other launch options consume a value, which may itself resemble -c.
        if [[ $# -lt 2 ]]; then break; fi
        shift 2 ;;
    esac
  done
  printf '%s' "${selected_config}"
)"
# Validate the selected native provider/assets before allocating model roles.
"${PYTHON}" -m omni_flow.deploy.realtime_media.startup \
  --config-path "${selected_config}" --role entry

if [ -z "${OMNI_FLOW_MODEL_HIDDEN_SIZE:-}" ] || \
   [ -z "${OMNI_FLOW_DEEPSTACK_SIZE:-}" ]; then
  read -r detected_hidden detected_deepstack < <(
    "${PYTHON}" -c 'from transformers import AutoConfig; import os; c=AutoConfig.from_pretrained(os.environ["OMNI_FLOW_MODEL_ROOT"], trust_remote_code=True); t=c.thinker_config; n=len(getattr(t.vision_config, "deepstack_visual_indexes", [])); print(t.text_config.hidden_size, t.text_config.hidden_size*n)'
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
  --graph-config "${QWEN3_OMNI_GRAPH_CONFIG:-${SCRIPT_DIR}/graph.py}" \
  --resource-config "${QWEN3_OMNI_RESOURCE_CONFIG:-${SCRIPT_DIR}/resource.yaml}" \
  --config-path "${selected_config}" \
  --resource-group "${OMNI_FLOW_QWEN3_OMNI_RESOURCE_GROUP}" \
  --foreground \
  "$@" >"${LOG_FILE}" 2>&1
