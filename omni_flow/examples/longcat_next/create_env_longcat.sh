export BASE_PYTHON="/usr/local/bin/python3"
# venv 固定在项目根目录下的 .venv-longcat，与项目强绑定，无需用户配置任何路径。
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export USER_ENV_PATH="${_SCRIPT_DIR}/.venv-longcat"
export OMNI_FLOW_LONGCAT_ENV="${USER_ENV_PATH}"

if [ ! -f "${BASE_PYTHON}" ]; then
    echo -e "基础环境不存在: ${BASE_PYTHON}"
    exit 1
fi

create_user_env() {
    echo -e "创建用户环境: ${USER_ENV_PATH}"
    uv venv "${USER_ENV_PATH}" \
        --python "${BASE_PYTHON}" \
        --system-site-packages
    echo -e "用户环境创建成功"
}

if [ -d "${USER_ENV_PATH}" ] && [ -f "${USER_ENV_PATH}/bin/activate" ]; then
    echo -e "\033[32m[============ 用户环境已存在: ${USER_ENV_PATH} ============]\033[0m"
else
    echo -e "\033[31m[============ 用户环境不存在，开始创建... ============]\033[0m"
    create_user_env
fi

source "${USER_ENV_PATH}/bin/activate"
export PYTHON="python3"
CURRENT_PYTHON_VERSION=$(${PYTHON} --version 2>&1)
echo -e "\033[32m[============ 当前 Python 版本: ${CURRENT_PYTHON_VERSION} (longcatenv) ============]\033[0m"

# user site-packages（系统 pip install --user 的包）
unset PYTHONNOUSERSITE
_USER_SITE=$(PYTHONNOUSERSITE= ${PYTHON} -m site --user-site 2>/dev/null) || true
if [ -n "$_USER_SITE" ]; then
    export PYTHONPATH="${_USER_SITE}:${PYTHONPATH}"
fi

# venv 自身的 site-packages
export PYTHONPATH="${USER_ENV_PATH}/lib/python3.12/site-packages:${PYTHONPATH}"

# 原生多模依赖
set -e

export http_proxy=http://10.229.18.27:8412
export https_proxy=http://10.229.18.27:8412
export no_proxy="sankuai.com"
export UV_HTTP_TIMEOUT=120

uv pip install easydict
uv pip install ujson
uv pip install scipy
uv pip install diffusers==0.34.0
uv pip install fire==0.7.0
uv pip install omegaconf==2.3.0
uv pip install av==14.2.0
uv pip install imagesize==1.4.1
uv pip install CairoSVG==2.8.2
uv pip install loguru
uv pip install ffmpeg-python==0.2.0
uv pip install pyffmpeg==2.5.2.3.2
uv pip install decord==0.6.0
# uv pip install accelerate==1.10.1
uv pip install posix_ipc
uv pip install soundfile==0.13.1
uv pip install librosa==0.11.0
uv pip install opencv-python==4.13.0.92
uv pip install transformers==4.56.2

# flash_attn：whl下载
FLASH_ATTN_WHL="flash_attn-2.7.4.post1+cu128torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
if [ ! -f "${FLASH_ATTN_WHL}" ]; then
    wget https://s3plus.sankuai.com/mtcv-model/${FLASH_ATTN_WHL}
else
    echo "[install_sglang] ${FLASH_ATTN_WHL} 已存在，跳过下载"
fi
uv pip install "${FLASH_ATTN_WHL}" --no-build-isolation --no-cache-dir --no-deps
echo "[install_sglang] 安装完成"
