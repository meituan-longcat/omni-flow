#!/bin/bash
set -eu

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
MODE="image"
if [[ "${1:-}" == "--mode" ]]; then
  MODE="${2:-}"
  shift 2
fi

case "${MODE}" in
  all)
    # OmniFlow's aggregate WebUI remains available as an explicit compatibility
    # mode. One deployment can own only one backbone, so this uses the video
    # checkpoint; use the default image mode when evaluating image quality.
    DEFAULT_MODEL="Lance_3B_Video"
    DEFAULT_MAX_LATENT_FRAMES=31
    DEFAULT_WEBUI_CONFIG="${SCRIPT_DIR}/webui/model.yaml"
    GRAPH_ARGS=(
      --graph-config omni_flow/examples/lance_pipeline/graph_image.py
      --graph-config omni_flow/examples/lance_pipeline/graph_video.py
      --graph-config omni_flow/examples/lance_pipeline/graph_understand.py
    )
    ;;
  image)
    DEFAULT_MODEL="Lance_3B"
    DEFAULT_MAX_LATENT_FRAMES=1
    DEFAULT_WEBUI_CONFIG="${SCRIPT_DIR}/webui/model_image.yaml"
    GRAPH_ARGS=(
      --graph-config omni_flow/examples/lance_pipeline/graph_image.py
      --graph-config omni_flow/examples/lance_pipeline/graph_understand.py
    )
    ;;
  video)
    DEFAULT_MODEL="Lance_3B_Video"
    DEFAULT_MAX_LATENT_FRAMES=31
    DEFAULT_WEBUI_CONFIG="${SCRIPT_DIR}/webui/model_video.yaml"
    GRAPH_ARGS=(
      --graph-config omni_flow/examples/lance_pipeline/graph_image.py
      --graph-config omni_flow/examples/lance_pipeline/graph_video.py
      --graph-config omni_flow/examples/lance_pipeline/graph_understand.py
    )
    ;;
  *)
    echo "Usage: $0 [--mode image|video|all] [launcher options...]" >&2
    exit 2
    ;;
esac

cd "${PROJECT_ROOT}"
export OMNI_FLOW_LANCE_ROOT="${OMNI_FLOW_LANCE_ROOT:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models/bytedance-research/Lance}"
export OMNI_FLOW_MODEL_ROOT="${OMNI_FLOW_MODEL_ROOT:-${OMNI_FLOW_LANCE_ROOT}/${DEFAULT_MODEL}}"
export OMNI_FLOW_LANCE_VIT_PATH="${OMNI_FLOW_LANCE_VIT_PATH:-${OMNI_FLOW_LANCE_ROOT}/Qwen2.5-VL-ViT}"
export OMNI_FLOW_LANCE_VAE_PATH="${OMNI_FLOW_LANCE_VAE_PATH:-${OMNI_FLOW_LANCE_ROOT}/Wan2.2_VAE.pth}"
export OMNI_FLOW_MOT_OUTPUT_DIR="${OMNI_FLOW_MOT_OUTPUT_DIR:-${SCRIPT_DIR}/output}"
export OMNI_FLOW_LANCE_MAX_LATENT_FRAMES="${OMNI_FLOW_LANCE_MAX_LATENT_FRAMES:-${DEFAULT_MAX_LATENT_FRAMES}}"
export OMNI_FLOW_WEBUI_CONFIG="${OMNI_FLOW_WEBUI_CONFIG:-${DEFAULT_WEBUI_CONFIG}}"
export OMNI_FLOW_LANCE_RESOURCE_CONFIG="${OMNI_FLOW_LANCE_RESOURCE_CONFIG:-${SCRIPT_DIR}/resource.yaml}"
# CPU global parameters are file-backed under /dev/shm.  Keep Lance isolated
# from other users and from a concurrently running Hunyuan deployment; stale
# files have model-specific shapes and may also be owned by another account.
export OMNI_FLOW_SHM_PREFIX="${OMNI_FLOW_SHM_PREFIX:-/dev/shm/omni_flow_${USER}_lance}"
mkdir -p "${OMNI_FLOW_SHM_PREFIX}"
# A 480p/61-frame request takes slightly more than ten minutes on the
# reference two-GPU deployment.  The control-flow transport otherwise uses a
# 600-second default and can terminate the graph after diffusion has completed
# but before VAE decode returns the artifact.
export __OMNI_FLOW_SEND_TIMEOUT__="${__OMNI_FLOW_SEND_TIMEOUT__:-3600}"

if [[ ! -d "${OMNI_FLOW_MODEL_ROOT}" ]]; then
  echo "Lance model directory does not exist: ${OMNI_FLOW_MODEL_ROOT}" >&2
  exit 1
fi
[[ -f "${OMNI_FLOW_LANCE_VIT_PATH}/vit.safetensors" ]] || {
  echo "Lance VIT checkpoint is missing: ${OMNI_FLOW_LANCE_VIT_PATH}" >&2
  exit 1
}
[[ -f "${OMNI_FLOW_LANCE_VAE_PATH}" ]] || {
  echo "Lance VAE checkpoint is missing: ${OMNI_FLOW_LANCE_VAE_PATH}" >&2
  exit 1
}
[[ -f "${OMNI_FLOW_LANCE_RESOURCE_CONFIG}" ]] || {
  echo "Lance resource config is missing: ${OMNI_FLOW_LANCE_RESOURCE_CONFIG}" >&2
  exit 1
}
mkdir -p "${OMNI_FLOW_MOT_OUTPUT_DIR}"

source omni_flow/deploy/create_env.sh
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/omni_flow.log}"
echo "==== 日志文件 ===="
echo "${LOG_FILE}"

exec bash omni_flow/deploy/launch/start.sh \
  "${GRAPH_ARGS[@]}" \
  --resource-config "${OMNI_FLOW_LANCE_RESOURCE_CONFIG}" \
  --config-path omni_flow/examples/lance_pipeline/config.yaml \
  --resource-group lance_group --redis-host "${REDIS_HOST:-127.0.0.1}" --redis-port "${REDIS_PORT:-6379}" \
  --foreground "$@" > "${LOG_FILE}" 2>&1
