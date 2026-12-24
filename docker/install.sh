#!/bin/bash
# 安装 omni-flow 及其依赖

set -eo pipefail

# 加载环境变量（设置 PYTHON、PYTHONPATH 等）
# source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/omni_flow/deploy/create_env.sh"

# 默认值兜底：若 source 未设置则使用 python3
PYTHON=${PYTHON:-python3}
_PROJ_ROOT=${_PROJ_ROOT:-"$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"}

_INSTALL_ALL_EXAMPLES="${OMNI_FLOW_INSTALL_ALL_EXAMPLES:-1}"
_LIST_EXAMPLES=0
usage() {
    cat <<'USAGE'
Usage: bash docker/install.sh [--no-examples] [--list-examples]

  --no-examples   Skip example dependencies (all examples install by default).
  --list-examples  List discovered example installers without installing anything.
  -h, --help      Show this help.

OMNI_FLOW_INSTALL_ALL_EXAMPLES=0 also disables example installation.
Example installers share the selected Python environment. An incompatible or
failed installer stops the command with the example name; no success is reported.
USAGE
}
for arg in "$@"; do
    case "$arg" in
        --no-examples) _INSTALL_ALL_EXAMPLES=0 ;;
        --list-examples) _LIST_EXAMPLES=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[omni-flow] Unknown argument: $arg" >&2; usage >&2; exit 2 ;;
    esac
done
[[ "${_INSTALL_ALL_EXAMPLES}" == 0 || "${_INSTALL_ALL_EXAMPLES}" == 1 ]] || {
    echo "[omni-flow] OMNI_FLOW_INSTALL_ALL_EXAMPLES must be 0 or 1" >&2
    exit 2
}
_EXAMPLE_INSTALLERS=()
for script in "${_PROJ_ROOT}"/omni_flow/examples/*/install.sh; do
    [[ -f "$script" ]] && _EXAMPLE_INSTALLERS+=("$script")
done
if [[ "${_LIST_EXAMPLES}" == 1 ]]; then
    for script in "${_EXAMPLE_INSTALLERS[@]}"; do
        printf '%s\n' "${script#"${_PROJ_ROOT}/"}"
    done
    exit 0
fi
# Keep the interpreter stable when each example runs from its own directory.
PYTHON="$(command -v "${PYTHON}")"
export PYTHON

if [[ -n "${OMNI_FLOW_HTTP_PROXY:-}" ]]; then
    export http_proxy="${OMNI_FLOW_HTTP_PROXY}"
    export https_proxy="${OMNI_FLOW_HTTPS_PROXY:-${OMNI_FLOW_HTTP_PROXY}}"
    export HTTP_PROXY="${http_proxy}"
    export HTTPS_PROXY="${https_proxy}"
fi
# Some container environments define empty lowercase proxies, which override
# working uppercase values in Rust's HTTP client.
export http_proxy="${http_proxy:-${HTTP_PROXY:-}}"
export https_proxy="${https_proxy:-${HTTPS_PROXY:-}}"
# Requests/Cargo expect domain suffixes instead of shell wildcard domains.
export no_proxy="${no_proxy:-${NO_PROXY:-}}"
export no_proxy="${no_proxy//\*./.}"

_PIP_INDEX_URL="${OMNI_FLOW_PYPI_INDEX_URL:-https://pypi.org/simple}"
_PIP_TRUSTED_HOST="${OMNI_FLOW_PYPI_TRUSTED_HOST:-}"
_PIP_FALLBACK_INDEX_URL="${OMNI_FLOW_PYPI_FALLBACK_INDEX_URL-https://pypi.org/simple}"
_PIP_INDEX_ARGS=(-i "${_PIP_INDEX_URL}")
[[ -n "${_PIP_TRUSTED_HOST}" ]] \
    && _PIP_INDEX_ARGS+=(--trusted-host "${_PIP_TRUSTED_HOST}")
pip_install() {
    if "${PYTHON}" -m pip install "${_PIP_INDEX_ARGS[@]}" "$@"; then
        return 0
    fi
    if [[ -z "${_PIP_FALLBACK_INDEX_URL}" ]]; then
        echo "[omni-flow] pip install failed; configure OMNI_FLOW_PYPI_INDEX_URL / OMNI_FLOW_HTTP_PROXY as needed." >&2
        return 1
    fi
    echo "[omni-flow] primary index failed; retrying only against ${_PIP_FALLBACK_INDEX_URL}" >&2
    "${PYTHON}" -m pip install -i "${_PIP_FALLBACK_INDEX_URL}" "$@"
}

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
. "${_PROJ_ROOT}/docker/build_env.sh"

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
source "${_PROJ_ROOT}/docker/native_env.sh"
PYTHON="${PYTHON}" bash "${_PROJ_ROOT}/docker/install_mooncake.sh"
pip_install -e "${_PROJ_ROOT}"
# Install the public Triton gRPC client explicitly.
"${PYTHON}" -m pip install --no-cache-dir "tritonclient[grpc]"
# Ray and cache_dit are already declared by setup.py.

# pip metadata does not encode TorchAudio's compiled CUDA version. Repair a
# mismatched preinstalled wheel using the selected Torch CUDA channel.
if ! "${PYTHON}" -c 'import torchaudio' >/dev/null 2>&1; then
    _TORCH_VERSION="$("${PYTHON}" -c 'import torch; print(torch.__version__.split("+")[0])')"
    _TORCH_CHANNEL="$("${PYTHON}" -c 'import torch; print("cu" + torch.version.cuda.replace(".", "") if torch.version.cuda else "cpu")')"
    echo "[omni-flow] Repairing TorchAudio for Torch ${_TORCH_VERSION} (${_TORCH_CHANNEL})"
    "${PYTHON}" -m pip install --force-reinstall --no-deps \
        --index-url "${OMNI_FLOW_TORCH_INDEX_URL:-https://download.pytorch.org/whl/${_TORCH_CHANNEL}}" \
        "torchaudio==${_TORCH_VERSION}+${_TORCH_CHANNEL}"
    "${PYTHON}" -c 'import torchaudio'
fi

# The control-flow Rust runtime is required.
# If Cargo is absent, bootstrap rustup using the official non-interactive
# installer, then source its environment in this shell before invoking maturin.
{
    if [[ -f "${HOME}/.cargo/env" ]]; then
        . "${HOME}/.cargo/env"
    fi
    if ! command -v cargo >/dev/null 2>&1; then
        echo "[omni-flow] Cargo not found; installing Rust toolchain via rustup..."
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
        # rustup only updates shell startup files. Source it now so the current
        # non-interactive install process can immediately find cargo/rustc.
        . "$HOME/.cargo/env"
    fi
    command -v cargo >/dev/null 2>&1 || {
        echo "cargo is unavailable after Rust toolchain installation" >&2
        exit 1
    }
    . "${_PROJ_ROOT}/docker/rust_build_env.sh"
    cargo --version
    pip_install "maturin>=1.7,<2.0"
    # `maturin develop` requires an active virtualenv/conda env (it refuses to
    # run against the bare system interpreter used here, which is installed
    # with `pip install --user`). Use `maturin build` + `pip install` instead,
    # which works the same way regardless of virtualenv/conda/system Python.
    _CONTROL_FLOW_WHEEL_DIR="$(mktemp -d "/tmp/omni_flow_control_wheel-$(id -un)-XXXXXX")"
    _TMP_PATHS+=("${_CONTROL_FLOW_WHEEL_DIR}")
    _CONTROL_FLOW_MANIFEST="${_PROJ_ROOT}/omni_flow/control_flow/Cargo.toml"
    if [[ "${_INSTALL_ALL_EXAMPLES}" == 1 ]]; then
        _CONTROL_FLOW_MANIFEST="${_PROJ_ROOT}/omni_flow/examples/native_bundle/Cargo.toml"
    fi
    PYTHON="${PYTHON}" bash "${_PROJ_ROOT}/docker/rust_build.sh" maturin --locked --interpreter "${PYTHON}" \
        --manifest-path "${_CONTROL_FLOW_MANIFEST}" \
        --out "${_CONTROL_FLOW_WHEEL_DIR}"
    pip_install --force-reinstall --no-deps "${_CONTROL_FLOW_WHEEL_DIR}"/*.whl

    _PREPROCESS_DIR="${_PROJ_ROOT}/omni_flow/compute_flow/entry/preprocess/native"
    _PREPROCESS_WHEEL_DIR="$(mktemp -d "/tmp/omni_flow_preprocess_wheel-$(id -un)-XXXXXX")"
    _TMP_PATHS+=("${_PREPROCESS_WHEEL_DIR}")
    CARGO_TARGET_DIR="${OMNI_FLOW_PREPROCESS_TARGET_DIR:-${CARGO_TARGET_DIR:-}}" \
    PYTHON="${PYTHON}" bash "${_PROJ_ROOT}/docker/rust_build.sh" maturin --locked --interpreter "${PYTHON}" \
        --manifest-path "${_PREPROCESS_DIR}/Cargo.toml" \
        --out "${_PREPROCESS_WHEEL_DIR}"
    pip_install --force-reinstall "${_PREPROCESS_WHEEL_DIR}"/*.whl
    "${PYTHON}" -c 'import omni_flow_preprocess_rust'

    # Data Flow uses the Rust MM and client extension.
    _DATA_FLOW_V2_DIR="${_PROJ_ROOT}/omni_flow/utils/native_sdk"
    _DATA_FLOW_V2_WHEEL_DIR="$(mktemp -d "/tmp/omni_flow_data_flow_v2_wheel-$(id -un)-XXXXXX")"
    _TMP_PATHS+=("${_DATA_FLOW_V2_WHEEL_DIR}")
    CARGO_TARGET_DIR="${OMNI_FLOW_DATA_FLOW_V2_TARGET_DIR:-${CARGO_TARGET_DIR:-}}" \
    PYTHON="${PYTHON}" bash "${_PROJ_ROOT}/docker/rust_build.sh" maturin --locked --interpreter "${PYTHON}" \
        --manifest-path "${_DATA_FLOW_V2_DIR}/Cargo.toml" \
        --out "${_DATA_FLOW_V2_WHEEL_DIR}"
    pip_install --force-reinstall "${_DATA_FLOW_V2_WHEEL_DIR}"/*.whl
    "${PYTHON}" -c 'import omni_flow_data_flow_v2_native'

    # Client bindings are independent of the MM/Compute SDK's Python ABI.
    _CLIENT_WHEEL_DIR="$(mktemp -d "/tmp/omni_flow_client_wheel-$(id -un)-XXXXXX")"
    _TMP_PATHS+=("${_CLIENT_WHEEL_DIR}")
    CARGO_TARGET_DIR="${OMNI_FLOW_CLIENT_TARGET_DIR:-${CARGO_TARGET_DIR:-}}" \
    PYTHON="${PYTHON}" bash "${_PROJ_ROOT}/docker/rust_build.sh" maturin --locked --interpreter "${PYTHON}" \
        --manifest-path "${_PROJ_ROOT}/omni_flow/utils/client/bindings/Cargo.toml" \
        --out "${_CLIENT_WHEEL_DIR}"
    pip_install --force-reinstall --no-deps "${_CLIENT_WHEEL_DIR}"/*.whl
    "${PYTHON}" - <<'PY_NATIVE_CLIENT'
import omni_flow_client_native as native
for name in ("NativeCompletionPort", "NativeHttpPool", "NativeHttpExchange", "NativeWebSocket"):
    if not hasattr(native, name):
        raise SystemExit(f"Installed native client is missing {name}; rebuild the client bindings")
for name in ("NativeHttpExchange", "NativeWebSocket"):
    if not hasattr(getattr(native, name), "call_async"):
        raise SystemExit(f"Installed {name} does not provide the native client ABI")
PY_NATIVE_CLIENT
    # These binaries link the same client crate as the just-installed bindings.
    # Keep them in this interpreter's scripts directory, including --no-examples.
    PYTHON="${PYTHON}" bash "${_PROJ_ROOT}/docker/install_client_binaries.sh"
    _CLIENT_SCRIPTS_DIR="$("${PYTHON}" -c 'import sysconfig; print(sysconfig.get_path("scripts"))')"
    export PATH="${_CLIENT_SCRIPTS_DIR}:${PATH}"

    # The client and MM observation protocol are released together. Installing
    # only the extension can leave an older daemon without its readiness socket.
    _DATA_FLOW_V2_TARGET="${OMNI_FLOW_DATA_FLOW_V2_TARGET_DIR:-${CARGO_TARGET_DIR:-}}"
    case "${OMNI_FLOW_RUST_BUILD_MODE:-release}" in
        release) _DAEMON_PROFILE=daemon-release ;;
        fast) _DAEMON_PROFILE=daemon-fast ;;
        dev|debug) _DAEMON_PROFILE=debug ;;
        *) echo "Installer expects release, fast or dev build mode" >&2; exit 2 ;;
    esac
    OMNI_FLOW_RUST_BUILD_MODE="${_DAEMON_PROFILE}" CARGO_TARGET_DIR="${_DATA_FLOW_V2_TARGET}" bash "${_PROJ_ROOT}/docker/rust_build.sh" cargo --locked \
        --manifest-path "${_PROJ_ROOT}/omni_flow/data_flow/Cargo.toml" \
        --bins
    _DATA_FLOW_V2_BIN_DIR="${OMNI_FLOW_NATIVE_BIN_DIR:-${HOME}/.local/bin}"
    mkdir -p "${_DATA_FLOW_V2_BIN_DIR}"
    for _DATA_FLOW_V2_BINARY in omni-data-flow-v2 omni-data-flow-v2-client omni-data-flow-v2-transfer-probe; do
        install -m 755 "${_DATA_FLOW_V2_TARGET}/${_DAEMON_PROFILE}/${_DATA_FLOW_V2_BINARY}" \
            "${_DATA_FLOW_V2_BIN_DIR}/${_DATA_FLOW_V2_BINARY}"
    done
    export PATH="${_DATA_FLOW_V2_BIN_DIR}:${PATH}"


}


bash "${_PROJ_ROOT}/docker/install_redis.sh"

if [[ "${_INSTALL_ALL_EXAMPLES}" == 1 ]]; then
    for script in "${_EXAMPLE_INSTALLERS[@]}"; do
        example_dir="$(dirname "$script")"
        example_name="$(basename "$example_dir")"
        echo "[omni-flow] Installing example: ${example_name}"
        # Invoke Bash outside a conditional so set -e in child scripts remains
        # effective. Capture its status to report the failing example clearly.
        set +e
        (
            cd "$example_dir" || exit 1
            export OMNI_CI_PYTHON="${PYTHON}" OMNI_FLOW_PYTHON_BIN="${PYTHON}"
            bash "$script"
        )
        example_status=$?
        set -e
        if [[ "$example_status" != 0 ]]; then
            echo "[omni-flow] Example ${example_name} failed (exit ${example_status}): ${script}" >&2
            exit "$example_status"
        fi
    done
    echo "[omni-flow] Installed ${#_EXAMPLE_INSTALLERS[@]} example dependency sets."
fi

"${PYTHON}" "${_PROJ_ROOT}/docker/check_dependencies.py"
"${PYTHON}" "${_PROJ_ROOT}/docker/verify_env.py"
