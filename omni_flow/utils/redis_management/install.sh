#!/usr/bin/env bash
# Build and install the pinned Redis release without using system packages.
# The default /opt path is intentionally independent of the build user's HOME so
# an image built as root can be used by a non-root runtime user.

set -euo pipefail

# Install into a shared image path by default so non-root runtime users can use Redis.
# Override OMNI_FLOW_REDIS_HOME for a different image or local installation root.
REDIS_HOME="${OMNI_FLOW_REDIS_HOME:-/opt/omni-flow/redis}"
. "$(dirname "${BASH_SOURCE[0]}")/version.sh"
REDIS_BIN_DIR="${REDIS_HOME}/usr/bin"
REDIS_SERVER="${REDIS_BIN_DIR}/redis-server"
REDIS_CLI="${REDIS_BIN_DIR}/redis-cli"

redis_version() {
    "${REDIS_SERVER}" --version 2>/dev/null \
        | sed -n 's/.*v=\([0-9][0-9.]*\).*/\1/p'
}

redis_is_compatible() {
    [[ -x "${REDIS_SERVER}" && -x "${REDIS_CLI}" ]] || return 1
    [[ "$(redis_version)" == "${REDIS_VERSION}" ]]
}

export PATH="${REDIS_BIN_DIR}:${PATH}"
export LD_LIBRARY_PATH="${REDIS_HOME}/usr/lib/x86_64-linux-gnu:${REDIS_HOME}/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LUA_CPATH="${REDIS_HOME}/usr/lib/x86_64-linux-gnu/lua/5.1/?.so;${REDIS_HOME}/usr/lib/aarch64-linux-gnu/lua/5.1/?.so;;"

if redis_is_compatible; then
    echo "[omni-flow] Redis ${REDIS_VERSION} is already installed: ${REDIS_SERVER}"
    "${REDIS_SERVER}" --version
    exit 0
fi

for tool in curl tar make gcc sha256sum; do
    command -v "${tool}" >/dev/null 2>&1 || {
        echo "[omni-flow] ERROR: Redis ${REDIS_VERSION} build requires ${tool}" >&2
        exit 1
    }
done

BUILD_DIR="$(mktemp -d /tmp/omni-flow-redis-build-XXXXXX)"
cleanup() {
    rm -rf -- "${BUILD_DIR}"
}
trap cleanup EXIT

echo "[omni-flow] Building Redis ${REDIS_VERSION} into ${REDIS_HOME}"
curl --fail --location --retry 3 \
    "https://download.redis.io/releases/redis-${REDIS_VERSION}.tar.gz" \
    --output "${BUILD_DIR}/redis.tar.gz"
printf '%s  %s\n' "$REDIS_SHA256" "${BUILD_DIR}/redis.tar.gz" | sha256sum --check --strict -
tar -xzf "${BUILD_DIR}/redis.tar.gz" -C "${BUILD_DIR}"
mkdir -p "${REDIS_HOME}"
. "${OMNI_FLOW_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}/docker/build_env.sh"
make -C "${BUILD_DIR}/redis-${REDIS_VERSION}" -j "${OMNI_FLOW_BUILD_JOBS}" \
    CC="${CC:-gcc} --sysroot=/" MALLOC=libc BUILD_TLS=no OPT=-O2 PREFIX="${REDIS_HOME}/usr" install

redis_is_compatible || {
    echo "[omni-flow] ERROR: Redis build did not produce ${REDIS_VERSION}." >&2
    "${REDIS_SERVER}" --version 2>&1 || true
    exit 1
}
echo "[omni-flow] Redis shared installation completed: ${REDIS_SERVER}"
"${REDIS_SERVER}" --version
