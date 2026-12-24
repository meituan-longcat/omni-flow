#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "$PROJECT_ROOT"
: "${SOLAR_H3_BASE:?Set SOLAR_H3_BASE to SolarWM-h3-33B-base}"
: "${SOLAR_H3_STAGE2:?Set SOLAR_H3_STAGE2 to the Stage2 package}"
: "${SOLAR_H3_SILENCE:?Set SOLAR_H3_SILENCE to h3_silence_153_158_170.safetensors}"
export SOLAR_H3_BASE SOLAR_H3_STAGE2 SOLAR_H3_SILENCE
export OMNI_FLOW_MODEL_ROOT="$SOLAR_H3_BASE"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export __OMNI_FLOW_REMOTE_CONTEXT_IDLE_TTL_SEC__=1800
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_solar_h3_${USER}}"
for path in "$SOLAR_H3_BASE/transformer" "$SOLAR_H3_STAGE2/COMPLETE.json" "$SOLAR_H3_SILENCE"; do
  test -e "$path" || { echo "Missing Solar H3 input: $path" >&2; exit 1; }
done
source omni_flow/deploy/create_env.sh
exec bash omni_flow/deploy/launch/start.sh \
  --graph-config "$SCRIPT_DIR/graph.py" --graph-config "$SCRIPT_DIR/graph_camera.py" \
  --resource-config "$SCRIPT_DIR/resource.yaml" \
  --config-path "$SCRIPT_DIR/config.yaml" --resource-group solar_h3_group \
  --redis-host "${REDIS_HOST:-127.0.0.1}" --redis-port "${REDIS_PORT:-6379}" --foreground "$@"
