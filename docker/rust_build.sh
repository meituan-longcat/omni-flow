#!/usr/bin/env bash
# Shared build policy for the native workspace; no package installation.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
frontend=${1:-}
[[ $# -gt 0 ]] && shift
operation=build
if [[ "$frontend" == cargo && "${1:-}" =~ ^(build|test|check|clippy)$ ]]; then
    operation=$1; shift
fi
case "$frontend" in cargo|maturin) ;; *) echo 'Usage: rust_build.sh {cargo [build|test|check|clippy]|maturin} [arguments]' >&2; exit 2 ;; esac
mode=${OMNI_FLOW_RUST_BUILD_MODE:-release}
# Preserve Cargo's unoptimized/assertion-enabled default for tests and checks.
if [[ "$operation" != build ]]; then mode=${OMNI_FLOW_RUST_BUILD_MODE:-dev}; fi
case "$mode" in
    dev|debug) profile=() ;;
    release) profile=(--release) ;;
    fast|daemon-release|daemon-fast) profile=(--profile "$mode") ;;
    *) echo 'OMNI_FLOW_RUST_BUILD_MODE must be dev, release, fast, daemon-release or daemon-fast' >&2; exit 2 ;;
esac
. "$root/docker/rust_build_env.sh"
echo "[rust-build] mode=$mode jobs=$CARGO_BUILD_JOBS target=$CARGO_TARGET_DIR" >&2
case "$frontend" in
    cargo) exec cargo "$operation" "${profile[@]}" --timings "$@" ;;
    # Native deployment wheels use the host's shared tcmalloc. Repairing each
    # wheel into a private bundled allocator would split allocator ownership.
    maturin) exec "${PYTHON:-python3}" -m maturin build "${profile[@]}" --timings \
        --compatibility linux --auditwheel skip "$@" ;;
esac
