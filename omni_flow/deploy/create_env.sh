# source /home/paddle/bin/activate

# 确定与 pip 一致的 Python 解释器：pip 用哪个 python 安装的包，就用哪个运行
# pip 的 sys.executable 就是它自己对应的 Python
export PYTHON=python3
CURRENT_PYTHON_VERSION=$(${PYTHON} --version 2>&1)
echo -e "\033[32m[============ 当前 Python 版本: ${CURRENT_PYTHON_VERSION} (${PYTHON}) ============]\033[0m"
_PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
echo ${_PROJ_ROOT}
# 将与 pip 对应的 Python 的 user site-packages 加入 PYTHONPATH
unset PYTHONNOUSERSITE
_USER_SITE=$(PYTHONNOUSERSITE= ${PYTHON} -m site --user-site 2>/dev/null) || true
echo "[ENV] user-site: ${_USER_SITE:-<empty>}"
if [ -n "$_USER_SITE" ]; then
    export PYTHONPATH="${_USER_SITE}:${PYTHONPATH}"
fi
# 本地 sglang/python 放在最前面，优先于系统安装版本
export PYTHONPATH="${_PROJ_ROOT}/sglang/python:${PYTHONPATH}"
echo "[ENV] PYTHON=${PYTHON}, PYTHONPATH: ${PYTHONPATH}"
# sglang

# export http_proxy=http://10.229.18.27:8412 export https_proxy=http://10.229.18.27:8412 export HTTP_PROXY=http://10.229.18.27:8412 export HTTPS_PROXY=http://10.229.18.27:8412


export PYTHONIOENCODING=utf-8
# export LD_LIBRARY_PATH=/home/paddle/lib/python3.11/site-packages/nvidia/cublas/lib:/home/paddle/lib/python3.11/site-packages/nvidia/cusolver/lib:$LD_LIBRARY_PATH

# 安装项目依赖（依赖列表统一在 setup.py install_requires 中维护）
# ${PYTHON} -m pip install -e "${_PROJ_ROOT}" -i http://pypi.sankuai.com/simple --trusted-host pypi.sankuai.com

export LD_PRELOAD=/usr/local/cuda-12.8/nsight-compute-2025.1.0/host/linux-desktop-glibc_2_11_3-x64/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}