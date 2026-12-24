#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "$PROJECT_ROOT"
: "${LINGBOT_WORLD_V2_MODEL:?Set LINGBOT_WORLD_V2_MODEL to lingbot-world-v2-14b-causal-fast}"
export LINGBOT_WORLD_V2_MODEL
export OMNI_FLOW_MODEL_ROOT="$LINGBOT_WORLD_V2_MODEL"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export __OMNI_FLOW_REMOTE_CONTEXT_IDLE_TTL_SEC__=1800
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_lingbot_world_v2_${USER}}"
for path in config.json Wan2.1_VAE.pth models_t5_umt5-xxl-enc-bf16.pth \
  google/umt5-xxl/tokenizer.json transformers/diffusion_pytorch_model.safetensors.index.json; do
  test -f "$LINGBOT_WORLD_V2_MODEL/$path" || { echo "Missing LingBot input: $path" >&2; exit 1; }
done
source omni_flow/deploy/create_env.sh
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config "$SCRIPT_DIR/graph.py" --graph-config "$SCRIPT_DIR/graph_camera.py" \
  --resource-config "$SCRIPT_DIR/resource.yaml" \
  --config-path "$SCRIPT_DIR/config.yaml" --resource-group lingbot_world_v2_group \
  --redis-host "${REDIS_HOST:-127.0.0.1}" --redis-port "${REDIS_PORT:-6379}" --foreground "$@"

