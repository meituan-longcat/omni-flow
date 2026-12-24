#!/usr/bin/env bash
set -euo pipefail
example_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$example_dir/../../.."
export OMNI_FLOW_LLM_ENGINE="${OMNI_FLOW_LLM_ENGINE:-sglang}"
MODEL_PROFILE="${OMNI_FLOW_LLM_PROFILE:-gemma4_e4b_it}"
case "$MODEL_PROFILE" in
  gemma4_e4b_it)
    default_root="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/mllminfer-hub/omni-flow/models/google/gemma-4-E4B-it"
    ;;
  deepseek_v2)
    default_root="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/mllminfer-hub/omni-flow/models/deepseek-ai/DeepSeek-V2-Lite-Chat"
    ;;
  qwen3_6|qwen3_6_mtp)
    default_root="/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/hldy/model/Qwen/Qwen3.6-35B-A3B/main"
    ;;
  qwen4|qwen4_mtp)
    default_root="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-efficient-llm/hewenlong02/qwen4/huggingface.co/Qwen/Qwen4-35B-A3B"
    ;;
  qwen3_4b)
    default_root="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-efficient-llm/models/Qwen/Qwen3-4B"
    ;;
  qwen3_8b)
    default_root="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-efficient-llm/models/Qwen/Qwen3-8B"
    ;;
  *)
    echo "Unsupported OMNI_FLOW_LLM_PROFILE: $MODEL_PROFILE" >&2
    exit 1
    ;;
esac
export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-$default_root}"
CONFIG_PATH="${OMNI_FLOW_CONFIG_PATH:-$example_dir/configs/${MODEL_PROFILE}.yaml}"
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config "$example_dir/graph.py" \
  --resource-config "$example_dir/resource.yaml" \
  --config-path "$CONFIG_PATH" \
  --resource-group decode_group "$@"
