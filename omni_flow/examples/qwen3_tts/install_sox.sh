#!/usr/bin/env bash
# Install the SoX command required by audio examples, including rootless apt use.
# This installer is owned by the Qwen3-TTS example.

set -euo pipefail

SOX_HOME="${OMNI_FLOW_SOX_HOME:-${HOME}/.local/omni-flow/sox}"
if [[ -x "${SOX_HOME}/usr/bin/sox" ]]; then
    export PATH="${SOX_HOME}/usr/bin:${PATH}"
    export LD_LIBRARY_PATH="${SOX_HOME}/usr/lib/x86_64-linux-gnu:${SOX_HOME}/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

if command -v sox >/dev/null 2>&1 && sox --version >/dev/null 2>&1; then
    echo "[omni-flow] SoX is already installed: $(command -v sox)"
    exit 0
fi

INSTALL_PREFIX=()
if [[ "$(id -u)" -eq 0 ]]; then
    INSTALL_PREFIX=()
elif command -v sudo >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1; then
    INSTALL_PREFIX=(sudo -n)
fi

if [[ "$(id -u)" -eq 0 || ${#INSTALL_PREFIX[@]} -gt 0 ]]; then
    if command -v apt-get >/dev/null 2>&1; then
        "${INSTALL_PREFIX[@]}" apt-get update
        DEBIAN_FRONTEND=noninteractive "${INSTALL_PREFIX[@]}" apt-get install -y \
            --no-install-recommends sox libsox-fmt-base
    elif command -v dnf >/dev/null 2>&1; then
        "${INSTALL_PREFIX[@]}" dnf install -y sox
    elif command -v yum >/dev/null 2>&1; then
        "${INSTALL_PREFIX[@]}" yum install -y sox
    elif command -v apk >/dev/null 2>&1; then
        "${INSTALL_PREFIX[@]}" apk add --no-cache sox
    fi
elif command -v brew >/dev/null 2>&1; then
    brew install sox
fi

if command -v sox >/dev/null 2>&1 && sox --version >/dev/null 2>&1; then
    echo "[omni-flow] SoX system installation completed."
    exit 0
fi

if ! command -v apt >/dev/null 2>&1 || ! command -v dpkg-deb >/dev/null 2>&1; then
    echo "[omni-flow] ERROR: SoX is unavailable and no supported installer was found." >&2
    exit 1
fi

DOWNLOAD_DIR="$(mktemp -d /tmp/omni-flow-sox-install-XXXXXX)"
cleanup() {
    rm -rf -- "${DOWNLOAD_DIR}"
}
trap cleanup EXIT

mapfile -t ALL_PACKAGES < <(
    apt-cache depends --recurse --no-recommends --no-suggests \
        --no-conflicts --no-breaks --no-replaces --no-enhances \
        sox libsox-fmt-base libsox3 2>/dev/null \
        | sed -n '/^[^ |<]/p' \
        | awk '!seen[$0]++'
)
DOWNLOAD_PACKAGES=()
for package in "${ALL_PACKAGES[@]}"; do
    if ! dpkg-query -W -f='${Status}' "${package}" 2>/dev/null \
        | grep -q '^install ok installed$'; then
        DOWNLOAD_PACKAGES+=("${package}")
    fi
done

echo "[omni-flow] Installing SoX without root into ${SOX_HOME}"
mkdir -p "${SOX_HOME}"
(
    cd "${DOWNLOAD_DIR}"
    apt download "${DOWNLOAD_PACKAGES[@]}"
    for package_file in ./*.deb; do
        dpkg-deb -x "${package_file}" "${SOX_HOME}"
    done
)

export PATH="${SOX_HOME}/usr/bin:${PATH}"
export LD_LIBRARY_PATH="${SOX_HOME}/usr/lib/x86_64-linux-gnu:${SOX_HOME}/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
sox --version
