#!/bin/bash
# 安装 omni-flow 及其依赖

set -e

# 加载环境变量（设置 PYTHON、PYTHONPATH 等）
# source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/omni_flow/deploy/create_env.sh"

# 默认值兜底：若 source 未设置则使用 python3
PYTHON=${PYTHON:-python3}
_PROJ_ROOT=${_PROJ_ROOT:-"$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"}

export http_proxy=http://10.229.18.27:8412
export https_proxy=http://10.229.18.27:8412
export HTTP_PROXY=http://10.229.18.27:8412
export HTTPS_PROXY=http://10.229.18.27:8412

# 安装项目及 setup.py install_requires 中的所有依赖（内网 pypi）
${PYTHON} -m pip install -e "${_PROJ_ROOT}" # -i http://pypi.sankuai.com/simple --trusted-host pypi.sankuai.com

# 以下包内网 pypi 没有，走外网 proxy 安装
# ${PYTHON} -m pip install "ray>=2.0.0"
# ${PYTHON} -m pip install cache_dit

pip install redis-server
# 强制安装指定版本的 sglang-kernel（临时版本固定）
pip3 install sglang-kernel==0.4.1 --force-reinstall # -i http://pypi.sankuai.com/simple --trusted-host pypi.sankuai.com
