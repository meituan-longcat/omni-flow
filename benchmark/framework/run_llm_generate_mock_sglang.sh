#!/usr/bin/env bash
# Benchmark real llm.generate native lifecycle (mocking only SGLang GPU forward).
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
if (( $# < 1 )); then
    echo "Usage: $0 MODEL_CONFIG_DIR [extra args for bench_llm_generate_mock_sglang.py]" >&2
    exit 2
fi
model_dir=$1
shift

target_root="${CARGO_TARGET_DIR:-$repo/target}"
release_root="$target_root/${CARGO_BUILD_TARGET:+$CARGO_BUILD_TARGET/}release"
native_dir="${OMNI_FLOW_BENCH_NATIVE_DIR:-$(mktemp -d /tmp/omni-flow-llm-gen-bench-XXXXXX)}"
mkdir -p "$native_dir/omni_flow/control_flow"
cp "$release_root/libomni_flow_examples_bundle.so" "$native_dir/omni_flow/control_flow/_native.so"
cp "$release_root/libomni_flow_data_flow_v2_native.so" "$native_dir/omni_flow_data_flow_v2_native.so"
cp "$release_root/omni-data-flow-v2" "$native_dir/omni-data-flow-v2"

export OMNI_FLOW_V2_NATIVE_PYTHONPATH="$native_dir"
export OMNI_FLOW_NATIVE_LIBRARY="$native_dir/omni_flow_data_flow_v2_native.so"
export OMNI_FLOW_V2_DAEMON="$native_dir/omni-data-flow-v2"
export PYTHONPATH="$native_dir:$repo:${PYTHONPATH:-}"

exec "${PYTHON:-python3}" "$repo/benchmark/framework/bench_llm_generate_mock_sglang.py" \
    --model "$model_dir" "$@"
