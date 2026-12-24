#!/usr/bin/env bash
# Install only the shared-client command frontends into the selected Python env.
# Client bindings are installed and checked by docker/install.sh before this step.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON=${PYTHON:-python3}
. "$root/docker/rust_build_env.sh"
mode=${OMNI_FLOW_RUST_BUILD_MODE:-release}
case "$mode" in
    release) profile=release ;;
    fast) profile=fast ;;
    dev|debug) profile=debug ;;
    *) echo 'Client installation expects release, fast or dev build mode' >&2; exit 2 ;;
esac
export CARGO_TARGET_DIR="${OMNI_FLOW_CLIENT_TARGET_DIR:-$CARGO_TARGET_DIR}"
mkdir -p "$CARGO_TARGET_DIR"
export CARGO_TARGET_DIR="$(cd "$CARGO_TARGET_DIR" && pwd -P)"
PYTHON="$PYTHON" bash "$root/docker/rust_build.sh" cargo --locked \
    --manifest-path "$root/Cargo.toml" -p omni-benchmark-client -p omni-framework-benchmark --bins "$@"
scripts_dir="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("scripts"))')"
mkdir -p "$scripts_dir"
for binary in omni-benchmark-client omni-framework-benchmark; do
    install -m 755 "$CARGO_TARGET_DIR/$profile/$binary" "$scripts_dir/$binary"
done
printf '[omni-flow] installed shared native clients: %s\n' "$scripts_dir"
