# Select the active default interpreter or the explicit startup override.
# CPython identity inherited from another engine must not change its prefix.
unset PYTHONHOME PYTHONEXECUTABLE __PYVENV_LAUNCHER__

# Shared Redis installation produced by docker/install_redis.sh.
_OMNI_FLOW_REDIS_HOME="${OMNI_FLOW_REDIS_HOME:-/opt/omni-flow/redis}"
if [[ -x "${_OMNI_FLOW_REDIS_HOME}/usr/bin/redis-server" ]]; then
    export PATH="${_OMNI_FLOW_REDIS_HOME}/usr/bin:${PATH}"
    export LD_LIBRARY_PATH="${_OMNI_FLOW_REDIS_HOME}/usr/lib/x86_64-linux-gnu:${_OMNI_FLOW_REDIS_HOME}/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    export LUA_CPATH="${_OMNI_FLOW_REDIS_HOME}/usr/lib/x86_64-linux-gnu/lua/5.1/?.so;${_OMNI_FLOW_REDIS_HOME}/usr/lib/aarch64-linux-gnu/lua/5.1/?.so;;"
fi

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
# Freeze the selected entry path without resolving virtualenv symlinks. This
# preserves the default active environment as well as an explicit override.
export PYTHON="${_PYTHON_BIN}"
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
# Preserve an explicitly isolated interpreter. Injecting user-site through
# PYTHONPATH would bypass Python's own PYTHONNOUSERSITE protection and can
# replace an exact virtualenv's torch/kernel dependencies with unrelated ones.
# -S avoids executing sitecustomize merely to query this path; Python parses
# PYTHONNOUSERSITE itself, including the explicit numeric false value "0".
_USER_SITE=$("${PYTHON}" -S -c 'import site, sys; print("" if sys.flags.no_user_site else site.getusersitepackages())' 2>/dev/null) || true
echo "[ENV] user-site: ${_USER_SITE:-<empty>}"
if [ -n "$_USER_SITE" ]; then
    export PYTHONPATH="${_USER_SITE}:${PYTHONPATH:-}"
fi
# 当前 checkout 与项目 submodule 放在最前面，确保直接运行脚本时也解析到本仓库的共享 Data Flow 客户端。
# 第三方参考 checkout 不属于默认运行闭包；旧模型确有需要时必须显式
# OMNI_FLOW_ENABLE_MEGATRON_MLP=1，且该选择会进入 CI 的有效环境指纹。
source "${_PROJ_ROOT}/omni_flow/deploy/llm_runtime_paths.sh" || { return 1 2>/dev/null || exit 1; }
for _extra_py_path in "${_OMNI_FLOW_RUNTIME_PY_PATHS[@]}"; do
    export PYTHONPATH="${_extra_py_path}:${PYTHONPATH:-}"
done
export PYTHONPATH="${_PROJ_ROOT}:${PYTHONPATH:-}"
if [[ -n "${OMNI_FLOW_V2_NATIVE_PYTHONPATH:-}" ]]; then
    if [[ ! -d "${OMNI_FLOW_V2_NATIVE_PYTHONPATH}" ]]; then
        echo "错误: OMNI_FLOW_V2_NATIVE_PYTHONPATH 目录不存在: ${OMNI_FLOW_V2_NATIVE_PYTHONPATH}" >&2
        return 1 2>/dev/null || exit 1
    fi
    export PYTHONPATH="${OMNI_FLOW_V2_NATIVE_PYTHONPATH}:${PYTHONPATH}"
fi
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
# ${PYTHON} -m pip install -e "${_PROJ_ROOT}" -i https://pypi.org/simple


# Match native library selection used by the installer (including CUDA 12.9).
source "${_PROJ_ROOT}/docker/native_env.sh"
