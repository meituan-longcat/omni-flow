#!/usr/bin/env bash
# Domain-oriented native build, with one Cargo job budget and no installation.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
group=${1:-all}
[[ $# -gt 0 ]] && shift
case "$group" in
    all|control|data|compute|sdk|client|examples) ;;
    *) echo 'Usage: build_native.sh [all|control|data|compute|sdk|client|examples] [--offline]' >&2; exit 2 ;;
esac
mode=${OMNI_FLOW_RUST_BUILD_MODE:-release}
case "$mode" in
    release) daemon_mode=daemon-release ;;
    fast) daemon_mode=daemon-fast ;;
    dev|debug) daemon_mode=dev ;;
    *) echo 'Choose release, fast or dev for a domain build' >&2; exit 2 ;;
esac
. "$root/docker/rust_build_env.sh"
out=${OMNI_FLOW_NATIVE_WHEEL_DIR:-$CARGO_TARGET_DIR/wheels/$mode}
wheel() {
    bash "$root/docker/rust_build.sh" maturin --locked --manifest-path "$root/$1/Cargo.toml" --out "$out" "${@:2}"
}
wheel_if_present() {
    if [[ -f "$root/$1/Cargo.toml" ]]; then
        wheel "$@"
    fi
}
# Exactly one owner for control_flow._native is built: the framework-only
# wheel, or the application composition. Both publish the same distribution.
if [[ "$group" == control ]]; then
    wheel omni_flow/control_flow "$@"
fi
if [[ "$group" == all || "$group" == examples ]]; then
    wheel omni_flow/examples/native_bundle "$@"
fi
if [[ "$group" == all || "$group" == compute ]]; then
    if [[ "$group" == compute ]]; then
        bash "$root/docker/rust_build.sh" cargo --locked --manifest-path "$root/Cargo.toml" \
            -p omni-flow-compute-entry -p omni-flow-compute-entry-realtime \
            -p omni-flow-compute-entry-graph -p omni-flow-diffusion-v2 -p omni-flow-llm-engine --lib "$@"
    fi
    wheel omni_flow/compute_flow/entry/preprocess/native "$@"
fi
if [[ "$group" == all || "$group" == sdk ]]; then
    sdk_features=()
    case "${OMNI_FLOW_BUILD_TORCH_COLLECTIVE:-0}" in
        0) ;;
        1)
            # Explicit capability: bind the installed Torch ABI once at build.
            export OMNI_FLOW_TORCH_PREFIX="${OMNI_FLOW_TORCH_PREFIX:-$("${PYTHON:-python3}" -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')}"
            sdk_features=(--features omni-native-runtime/torch-collective)
            ;;
        *) echo 'OMNI_FLOW_BUILD_TORCH_COLLECTIVE must be 0 or 1' >&2; exit 2 ;;
    esac
    wheel omni_flow/utils/native_sdk "${sdk_features[@]}" "$@"
fi
if [[ "$group" == all || "$group" == client ]]; then
    wheel omni_flow/utils/client/bindings "$@"
    bash "$root/docker/rust_build.sh" cargo --locked --manifest-path "$root/Cargo.toml" \
        -p omni-benchmark-client -p omni-framework-benchmark --bins "$@"
fi
if [[ "$group" == all || "$group" == data ]]; then
    OMNI_FLOW_RUST_BUILD_MODE=$daemon_mode bash "$root/docker/rust_build.sh" cargo --locked \
        --manifest-path "$root/omni_flow/data_flow/Cargo.toml" --bins "$@"
fi
if [[ "$group" == all || "$group" == examples ]]; then
    wheel_if_present omni_flow/examples/personaplex/native --features python "$@"
    wheel_if_present omni_flow/examples/hunyuan_image3_pipeline/native --features python "$@"
    wheel_if_present omni_flow/examples/qwen3_omni/native --features python "$@"
    wheel_if_present omni_flow/examples/minicpmo_4_5/native --features python "$@"
    wheel_if_present omni_flow/examples/smolvla/native --features python "$@"
    wheel_if_present omni_flow/examples/openvla/native --features python "$@"
    wheel_if_present omni_flow/examples/qwen3_vl/native --features python "$@"
    wheel_if_present omni_flow/examples/bagel_pipeline/native --features python "$@"
    wheel_if_present omni_flow/examples/lance_pipeline/native --features python "$@"
    wheel_if_present omni_flow/examples/longcat_next/native --features python "$@"
    wheel_if_present omni_flow/examples/whisper_asr/native --features python "$@"
fi
printf '[native-build] completed group=%s mode=%s target=%s wheels=%s\n' "$group" "$mode" "$CARGO_TARGET_DIR" "$out"
