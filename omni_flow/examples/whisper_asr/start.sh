#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"
export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/openai/whisper-large-v3-turbo/}"
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}_whisper_asr}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"
LOG_FILE="${LOG_FILE:-omni_flow/examples/whisper_asr/omni_flow.log}"
export OMNI_FLOW_DAEMON_LOG_FILE="${LOG_FILE}"
echo "LOG_FILE: $(realpath -m "${LOG_FILE}")"
bash omni_flow/deploy/launch/start.sh \
  --graph-config omni_flow/examples/whisper_asr/graph.py \
  --resource-config omni_flow/examples/whisper_asr/resource.yaml \
  --config-path omni_flow/examples/whisper_asr/config.yaml \
  --resource-group asr_group \
  --foreground \
  "$@" > "${LOG_FILE}" 2>&1
