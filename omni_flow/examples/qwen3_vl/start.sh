#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"
source omni_flow/deploy/create_env.sh

export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_$(id -u)_qwen3_vl}"
export OMNI_FLOW_MEDIA_ROOT="${OMNI_FLOW_MEDIA_ROOT:-${OMNI_FLOW_SHM_PREFIX}/media}"
export OMNI_FLOW_VL_HTTP_PORT="${OMNI_FLOW_VL_HTTP_PORT:-8181}"
export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/Qwen/Qwen3-VL-8B-Instruct}"
export OMNI_FLOW_QWEN3_VL_MAX_RUNNING_REQUESTS="${OMNI_FLOW_QWEN3_VL_MAX_RUNNING_REQUESTS:-32}"
export OMNI_FLOW_QWEN3_VL_ENTRY_MAX_RUNNING_REQUESTS="${OMNI_FLOW_QWEN3_VL_ENTRY_MAX_RUNNING_REQUESTS:-32}"
: "${OMNI_FLOW_MODEL_ROOT:?set model path to a Qwen3-VL checkpoint}"

if [ -z "${OMNI_FLOW_MODEL_HIDDEN_SIZE:-}" ] || \
   [ -z "${OMNI_FLOW_QWEN3_VL_DEEPSTACK_SIZE:-}" ]; then
  read -r detected_hidden detected_deepstack < <(
    "${PYTHON}" -c 'from transformers import AutoConfig; import os; from omni_flow.examples.qwen3_vl.role_impl.config import decoder_hidden_and_deepstack_size; c=AutoConfig.from_pretrained(os.environ["OMNI_FLOW_MODEL_ROOT"], trust_remote_code=True); print(*decoder_hidden_and_deepstack_size(c))'
  )
  export OMNI_FLOW_MODEL_HIDDEN_SIZE="${OMNI_FLOW_MODEL_HIDDEN_SIZE:-${detected_hidden}}"
  export OMNI_FLOW_QWEN3_VL_DEEPSTACK_SIZE="${OMNI_FLOW_QWEN3_VL_DEEPSTACK_SIZE:-${detected_deepstack}}"
fi

export OMNI_FLOW_ARCHITECTURES=OmniQwen3VLSplitForConditionalGeneration

case "${_omni_flow_engine}" in
  sglang) engine_config=omni_flow/examples/qwen3_vl/config.yaml ;;
  *) echo "unsupported OMNI_FLOW_LLM_ENGINE" >&2; exit 2 ;;
esac

LOG_FILE="${LOG_FILE:-omni_flow/examples/qwen3_vl/omni_flow.log}"
export OMNI_FLOW_DAEMON_LOG_FILE="${LOG_FILE}"
echo "LOG_FILE: $(realpath -m "${LOG_FILE}")"
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config omni_flow/examples/qwen3_vl/graph.py \
  --resource-config omni_flow/examples/qwen3_vl/resource.yaml \
  --config-path "${engine_config}" \
  --resource-group qwen3_vl_group \
  --foreground \
  "$@" > "${LOG_FILE}" 2>&1
