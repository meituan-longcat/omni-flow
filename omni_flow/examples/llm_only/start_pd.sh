#!/usr/bin/env bash
set -euo pipefail
example_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$example_dir/../../.."
export OMNI_FLOW_LLM_ENGINE="${OMNI_FLOW_LLM_ENGINE:-sglang}"
MODEL_PROFILE="${OMNI_FLOW_LLM_PROFILE:-gemma4_e4b_it}"
RESOURCE_YAML="resource_pd.yaml"
case "$MODEL_PROFILE" in
  gemma4_e4b_it|gemma4_e4b_it_dcp2)
    default_root="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/mllminfer-hub/omni-flow/models/google/gemma-4-E4B-it"
    if [[ "$MODEL_PROFILE" == "gemma4_e4b_it_dcp2" ]]; then
      RESOURCE_YAML="resource_pd_1p2d.yaml"
    fi
    ;;
  deepseek_v2|deepseek_v2_kvp2|deepseek_v2_3tier)
    default_root="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/mllminfer-hub/omni-flow/models/deepseek-ai/DeepSeek-V2-Lite-Chat"
    if [[ "$MODEL_PROFILE" == "deepseek_v2_kvp2" ]]; then
      RESOURCE_YAML="resource_pd_1p2d.yaml"
    fi
    if [[ "$MODEL_PROFILE" == "deepseek_v2_3tier" ]]; then
      RESOURCE_YAML="resource_pd_3tier.yaml"
    fi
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
export OMNI_FLOW_GP_NAMESPACE="${OMNI_FLOW_GP_NAMESPACE:-llm_only_3tier}"
export OMNI_FLOW_SSD_TIER_PATH="${OMNI_FLOW_SSD_TIER_PATH:-/tmp/omni-flow-llm-only-ssd-tier}"
mkdir -p "$OMNI_FLOW_SSD_TIER_PATH"
RESOURCE_CONFIG="${OMNI_FLOW_RESOURCE_CONFIG:-$example_dir/${RESOURCE_YAML}}"
CONFIG_PATH="${OMNI_FLOW_CONFIG_PATH:-$example_dir/configs/${MODEL_PROFILE}_pd.yaml}"
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config "$example_dir/graph_pd.py" \
  --resource-config "$RESOURCE_CONFIG" \
  --config-path "$CONFIG_PATH" \
  --resource-group decode_group "$@"
