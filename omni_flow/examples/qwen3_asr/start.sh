#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

: "${OMNI_FLOW_MODEL_ROOT:?set OMNI_FLOW_MODEL_ROOT to the Qwen3-ASR checkpoint directory}"
export OMNI_FLOW_MODEL_ROOT
export OMNI_FLOW_ARCHITECTURES=Qwen3ASRSplitForConditionalGeneration
export OMNI_FLOW_SHARED_WEIGHT=0
LOG_FILE="${LOG_FILE:-omni_flow/examples/qwen3_asr/omni_flow.log}"
export OMNI_FLOW_DAEMON_LOG_FILE="${LOG_FILE}"
echo "LOG_FILE: $(realpath -m "${LOG_FILE}")"

bash omni_flow/deploy/launch/start.sh \
  --graph-config omni_flow/examples/qwen3_asr/graph.py \
  --resource-config omni_flow/examples/qwen3_asr/resource.yaml \
  --config-path omni_flow/examples/qwen3_asr/config.yaml \
  --resource-group asr_group \
  --foreground \
  "$@" > "${LOG_FILE}" 2>&1
