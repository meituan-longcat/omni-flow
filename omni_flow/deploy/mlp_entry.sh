TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

export SERVING_DOCKER_LOGS_DIR="${SERVING_DOCKER_LOGS_DIR%/}"
echo -e "\033[32m============ SERVING_DOCKER_LOGS_DIR: ${SERVING_DOCKER_LOGS_DIR} ============\033[0m"
exec > ${SERVING_DOCKER_LOGS_DIR}/rank${ARGS_NODE_RANK}_${TIMESTAMP}.log 2>&1

# ============OmniFlow 代码配置============
# 环境变量已设置时优先使用；未设置时使用空默认值，请按实际部署环境补充默认路径/commit。
IMAGE_OMNIFLOW_CODE_ROOT="${IMAGE_OMNIFLOW_CODE_ROOT:-/home/omni-flow}"
OMNIFLOW_COMMIT="${OMNIFLOW_COMMIT:-master}"
export ARGS_MODEL_REPOSITORY="${ARGS_MODEL_REPOSITORY%/}"
export OMNI_FLOW_MODEL_ROOT=$ARGS_MODEL_REPOSITORY/${OMNI_FLOW_MODEL_ROOT}

# ============克隆指定版本代码============
OMNIFLOW_CODE_ROOT="${HOME}/omni-flow"
SSH_KEY_PATH="${HOME}/id_ed25519_omniflow_private"

cd "${HOME}"
cp "${IMAGE_OMNIFLOW_CODE_ROOT}/omni_flow/deploy/ssh_public/id_ed25519" "${SSH_KEY_PATH}"
chmod 600 "${SSH_KEY_PATH}"

export GIT_SSH_COMMAND="ssh -i ${SSH_KEY_PATH} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
git clone ssh://git@git.sankuai.com/mptech-llmp/omni-flow.git "${OMNIFLOW_CODE_ROOT}"
cd "${OMNIFLOW_CODE_ROOT}"
git checkout "${OMNIFLOW_COMMIT}"
git submodule update --init sglang
git log -n 1


# ============设置路径============
export OMNIFLOW_CODE_ROOT=$(pwd)
echo -e "\033[32m============ OMNIFLOW_CODE_ROOT: ${OMNIFLOW_CODE_ROOT} ============\033[0m"

# ============运行实际的启动脚本============
sh "${OMNIFLOW_RUNTIME_SH}"
