# source /home/paddle/bin/activate

# 固定 Python 解释器的绝对路径，避免后续脚本或 Ray 环境改变 PATH 后，
# 同一个 `python3` 被解析为不同 Python 版本，进而加载到 ABI 不兼容的二进制包。
_PYTHON_BIN="${OMNI_FLOW_PYTHON_BIN:-$(type -P python3)}"
if [[ -z "${_PYTHON_BIN}" ]]; then
    echo "错误: PATH 中未找到 python3" >&2
    return 1 2>/dev/null || exit 1
fi
if [[ ! -x "${_PYTHON_BIN}" ]]; then
    echo "错误: Python 解释器不可执行: ${_PYTHON_BIN}" >&2
    return 1 2>/dev/null || exit 1
fi
if [[ -n "${OMNI_FLOW_PYTHON_BIN:-}" ]]; then
    # Preserve the virtualenv entry path. Resolving its symlink to the base
    # interpreter discards pyvenv.cfg discovery and therefore site-packages.
    export PYTHON="${_PYTHON_BIN}"
else
    export PYTHON="$(readlink -f "${_PYTHON_BIN}")"
fi
CURRENT_PYTHON_VERSION=$("${PYTHON}" --version 2>&1)
echo -e "\033[32m[============ 当前 Python 版本: ${CURRENT_PYTHON_VERSION} (${PYTHON}) ============]\033[0m"
_PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
echo ${_PROJ_ROOT}
# Reference checkouts may exist beside OmniFlow while doing migration work,
# but production model workers must not resolve imports from them implicitly.
# Remove the two historically injected paths even when a parent shell already
# carried them.  The registered sglang submodule remains the local runtime.
_OMNI_FLOW_BASE_PYTHONPATH=":${PYTHONPATH:-}:"
for _OMNI_FLOW_REFERENCE_PATH in \
    "${_PROJ_ROOT}/fluentllm/python" \
    "${_PROJ_ROOT}/megatron-mlp"; do
    _OMNI_FLOW_BASE_PYTHONPATH="${_OMNI_FLOW_BASE_PYTHONPATH//:${_OMNI_FLOW_REFERENCE_PATH}:/:}"
done
_OMNI_FLOW_BASE_PYTHONPATH="${_OMNI_FLOW_BASE_PYTHONPATH#:}"
_OMNI_FLOW_BASE_PYTHONPATH="${_OMNI_FLOW_BASE_PYTHONPATH%:}"
export PYTHONPATH="${_OMNI_FLOW_BASE_PYTHONPATH}"
# 将与 pip 对应的 Python 的 user site-packages 加入 PYTHONPATH
unset PYTHONNOUSERSITE
_USER_SITE=$(PYTHONNOUSERSITE= ${PYTHON} -m site --user-site 2>/dev/null) || true
echo "[ENV] user-site: ${_USER_SITE:-<empty>}"
if [ -n "$_USER_SITE" ]; then
    export PYTHONPATH="${_USER_SITE}:${PYTHONPATH:-}"
fi
# 项目 submodule 放在最前面，优先于 Python 环境中安装的同名包。
# 第三方参考 checkout 不属于默认运行闭包；旧模型确有需要时必须显式
# OMNI_FLOW_ENABLE_MEGATRON_MLP=1，且该选择会进入 CI 的有效环境指纹。
export PYTHONPATH="${_PROJ_ROOT}/sglang/python:${PYTHONPATH:-}"
if [[ "${OMNI_FLOW_ENABLE_MEGATRON_MLP:-0}" == "1" ]]; then
    if [[ ! -d "${_PROJ_ROOT}/megatron-mlp" ]]; then
        echo "错误: OMNI_FLOW_ENABLE_MEGATRON_MLP=1 但 checkout 不存在" >&2
        return 1 2>/dev/null || exit 1
    fi
    export PYTHONPATH="${_PROJ_ROOT}/megatron-mlp:${PYTHONPATH:-}"
fi
echo "[ENV] PYTHON=${PYTHON}, PYTHONPATH: ${PYTHONPATH}"
# sglang

export PYTHONIOENCODING=utf-8
# export LD_LIBRARY_PATH=/home/paddle/lib/python3.11/site-packages/nvidia/cublas/lib:/home/paddle/lib/python3.11/site-packages/nvidia/cusolver/lib:$LD_LIBRARY_PATH

# 安装项目依赖（依赖列表统一在 setup.py install_requires 中维护）
# ${PYTHON} -m pip install -e "${_PROJ_ROOT}" -i http://pypi.sankuai.com/simple --trusted-host pypi.sankuai.com


# export LD_PRELOAD=/usr/local/cuda-12.8/nsight-compute-2025.1.0/host/linux-desktop-glibc_2_11_3-x64/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}
_PRELOAD_LIB="/usr/local/cuda-12.8/nsight-compute-2025.1.0/host/linux-desktop-glibc_2_11_3-x64/libstdc++.so.6"
if [ -f "${_PRELOAD_LIB}" ]; then
  export LD_PRELOAD="${_PRELOAD_LIB}${LD_PRELOAD:+:${LD_PRELOAD}}"
else
  # NPU 场景下通常不需要 CUDA preload，避免污染 Ray worker 启动
  unset LD_PRELOAD
fi
