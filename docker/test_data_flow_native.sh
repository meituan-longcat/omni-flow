#!/usr/bin/env bash
# Build and test the matching native client/MM pair from this checkout.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export OMNI_FLOW_RUST_BUILD_MODE=${OMNI_FLOW_RUST_BUILD_MODE:-dev}
case "$OMNI_FLOW_RUST_BUILD_MODE" in
    dev|debug) profile=debug ;;
    fast|release) profile=$OMNI_FLOW_RUST_BUILD_MODE ;;
    *) echo 'Native tests require dev, debug, fast or release mode' >&2; exit 2 ;;
esac
export PYTHON=${PYTHON:-python3}
export PYO3_PYTHON="$PYTHON"
. "$root/docker/rust_build_env.sh"
bash "$root/docker/rust_build.sh" cargo --locked --manifest-path "$root/Cargo.toml" \
    -p omni-flow-python-sdk --lib
bash "$root/docker/rust_build.sh" cargo --locked --manifest-path "$root/Cargo.toml" \
    -p omni-flow-data-flow-v2 --bin omni-data-flow-v2
binding=$(mktemp -d "${TMPDIR:-/tmp}/omni-native-test-binding.XXXXXX")
trap 'rm -rf -- "$binding"' EXIT
ln -s "$CARGO_TARGET_DIR/$profile/libomni_flow_data_flow_v2_native.so" \
    "$binding/omni_flow_data_flow_v2_native.so"
export OMNI_FLOW_V2_DAEMON="$CARGO_TARGET_DIR/$profile/omni-data-flow-v2"
export PYTHONPATH="$binding:$root:$root/sglang/python${PYTHONPATH:+:$PYTHONPATH}"
cd "$root"
if [[ $# == 0 ]]; then
    set -- -q omni_flow/data_flow/tests/native_python/test_native_planned_publication.py
fi
"$PYTHON" -m pytest "$@"
