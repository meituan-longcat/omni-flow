#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/fishaudio/s2-pro/}"
# /dev/shm is mounted noexec on some clusters. TorchInductor emits loadable
# Triton .so files, so keep its cache on an executable filesystem.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/omni_flow_fish_torchinductor_${USER}}"
LOG_FILE="${LOG_FILE:-omni_flow/examples/fish_speech_s2_pro/omni_flow.log}"
export OMNI_FLOW_DAEMON_LOG_FILE="${LOG_FILE}"
echo "LOG_FILE: $(realpath -m "${LOG_FILE}")"
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config omni_flow/examples/fish_speech_s2_pro/graph.py \
  --resource-config omni_flow/examples/fish_speech_s2_pro/resource.yaml \
  --config-path omni_flow/examples/fish_speech_s2_pro/config.yaml \
  --resource-group fish_speech_s2_pro_group \
  --foreground \
  "$@" > "${LOG_FILE}" 2>&1
