#!/bin/bash
# 安装 omni-flow 及其依赖

set -e

# 加载环境变量（设置 PYTHON、PYTHONPATH 等）
# source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/omni_flow/deploy/create_env.sh"

# 默认值兜底：若 source 未设置则使用 python3
PYTHON=${PYTHON:-python3}
_PROJ_ROOT=${_PROJ_ROOT:-"$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"}

export http_proxy=http://10.217.148.40:8080
export https_proxy=http://10.217.148.40:8080
export HTTP_PROXY=http://10.217.148.40:8080
export HTTPS_PROXY=http://10.217.148.40:8080

# 项目目录位于网络/分布式文件系统（DolphinFS）挂载路径下，该文件系统不支持
# 对目录执行 utime 系统调用；同时项目目录可能属于其他用户、当前用户没有写
# 权限。这两点都会导致 `pip install -e .` 在生成 `omni_flow.egg-info` 时报错，
# 例如：
#   error: Cannot update time stamp of directory 'omni_flow.egg-info'
#   Permission denied: '.../omni-flow4/setup.cfg'
# 这里不在项目目录内创建/修改任何文件，而是通过 distutils/setuptools 支持的
# DIST_EXTRA_CONFIG 环境变量，指向一个位于本地磁盘、按用户名+PID 隔离的
# 配置文件，把 egg-info 元数据重定向到本地临时目录，从而彻底避开网络文件
# 系统限制以及项目目录写权限问题。
# 所有安装步骤产生的本地临时文件/目录都注册到这里，脚本退出时统一清理。
_TMP_PATHS=()
cleanup_tmp_paths() {
    local path
    for path in "${_TMP_PATHS[@]}"; do
        rm -rf "${path}"
    done
}
trap cleanup_tmp_paths EXIT

_EGG_BASE="/tmp/omni_flow_build-$(id -un)-$$"
_DIST_EXTRA_CONFIG="/tmp/omni_flow_egg_info-$(id -un)-$$.cfg"
mkdir -p "${_EGG_BASE}"
cat > "${_DIST_EXTRA_CONFIG}" <<EOF
[egg_info]
egg_base = ${_EGG_BASE}
EOF
export DIST_EXTRA_CONFIG="${_DIST_EXTRA_CONFIG}"
_TMP_PATHS+=("${_EGG_BASE}" "${_DIST_EXTRA_CONFIG}")

# 安装项目及 setup.py install_requires 中的所有依赖（内网 pypi）。Rust 扩展
# 必须在此步骤之后单独构建，避免 pip 的隔离式 editable 元数据阶段执行 maturin。
${PYTHON} -m pip install -e "${_PROJ_ROOT}"  -i http://pypi.sankuai.com/simple --trusted-host pypi.sankuai.com

# 以下包内网 pypi 没有，走外网 proxy 安装
${PYTHON} -m pip install "ray>=2.0.0"
${PYTHON} -m pip install cache_dit

# Rust IPC ZMQ client/server is installed by default. Set
# OMNI_FLOW_BUILD_RUST_ZMQ=0 only when a Python-only installation is required.
# If Cargo is absent, bootstrap rustup using the official non-interactive
# installer, then source its environment in this shell before invoking maturin.
if [[ "${OMNI_FLOW_BUILD_RUST_ZMQ:-1}" == "1" ]]; then
    if ! command -v cargo >/dev/null 2>&1; then
        echo "[omni-flow] Cargo not found; installing Rust toolchain via rustup..."
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
        # rustup only updates shell startup files. Source it now so the current
        # non-interactive install process can immediately find cargo/rustc.
        . "$HOME/.cargo/env"
    fi
    command -v cargo >/dev/null 2>&1 || {
        echo "cargo is unavailable after Rust toolchain installation" >&2
        exit 1
    }
    cargo --version
    ${PYTHON} -m pip install "maturin>=1.0,<2.0"
    # `maturin develop` requires an active virtualenv/conda env (it refuses to
    # run against the bare system interpreter used here, which is installed
    # with `pip install --user`). Use `maturin build` + `pip install` instead,
    # which works the same way regardless of virtualenv/conda/system Python.
    _RUST_ZMQ_DIR="${_PROJ_ROOT}/omni_flow/rust/omni-flow-zmq"
    _RUST_ZMQ_WHEEL_DIR="$(mktemp -d "/tmp/omni_flow_zmq_wheel-$(id -un)-XXXXXX")"
    _TMP_PATHS+=("${_RUST_ZMQ_WHEEL_DIR}")
    ${PYTHON} -m maturin build --release \
        --manifest-path "${_RUST_ZMQ_DIR}/Cargo.toml" \
        --out "${_RUST_ZMQ_WHEEL_DIR}"
    ${PYTHON} -m pip install --force-reinstall "${_RUST_ZMQ_WHEEL_DIR}"/*.whl
fi

pip install redis-server -i http://pypi.sankuai.com/simple --trusted-host pypi.sankuai.com
# 强制安装指定版本的 sglang-kernel（临时版本固定）
${PYTHON} -m pip install sglang-kernel==0.4.1 flashinfer_cubin==0.6.7.post3 flashinfer_python==0.6.7.post3 --force-reinstall -i http://pypi.sankuai.com/simple --trusted-host pypi.sankuai.com
