#!/usr/bin/env bash
# Retains run_empty.sh separately. Activate the supported Python/Rust env first.
set -euo pipefail
benchmark_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
benchmark_model=$1; benchmark_output=$2; shift 2
mkdir -p "$benchmark_output"
benchmark_output=$(cd "$benchmark_output" && pwd -P)
[[ ! -e "$benchmark_output/run" ]] || { echo "Output run already exists" >&2; exit 2; }
cd "$benchmark_repo"
source docker/rust_build_env.sh
export OMNI_FLOW_RUST_BUILD_MODE=release
export PYO3_PYTHON=${PYO3_PYTHON:-${PYTHON:-python3}}
bash docker/rust_build.sh cargo --locked -p omni-flow-examples-bundle -p omni-framework-benchmark \
    -p omni-flow-data-flow-v2 -p omni-flow-python-sdk \
    --features python,benchmark \
    > "$benchmark_output/build.log" 2>&1
benchmark_binary_root="$CARGO_TARGET_DIR/${CARGO_BUILD_TARGET:+$CARGO_BUILD_TARGET/}release"
mkdir -p "$benchmark_output/native/omni_flow/control_flow"
cp "$benchmark_binary_root/libomni_flow_examples_bundle.so" "$benchmark_output/native/omni_flow/control_flow/_native.so"
cp "$benchmark_binary_root/libomni_flow_data_flow_v2_native.so" "$benchmark_output/native/omni_flow_data_flow_v2_native.so"
cp "$benchmark_binary_root/omni-data-flow-v2" "$benchmark_output/native/omni-data-flow-v2"
cp "$benchmark_binary_root/omni-framework-benchmark" "$benchmark_output/omni-framework-benchmark"
export OMNI_FLOW_SOURCE_DIR="$benchmark_repo"
export OMNI_FLOW_V2_NATIVE_PYTHONPATH="$benchmark_output/native"
export OMNI_FLOW_NATIVE_LIBRARY="$OMNI_FLOW_V2_NATIVE_PYTHONPATH/omni_flow_data_flow_v2_native.so"
export OMNI_FLOW_V2_DAEMON="$benchmark_output/native/omni-data-flow-v2"
export PYTHONPATH="$benchmark_repo:$benchmark_output/native:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${PYTHON:-python3}" -m benchmark.control_flow.benchmark \
    --fixed-parser --rust-interfaces --kv-model "$benchmark_model" \
    --rust-client "$benchmark_output/omni-framework-benchmark" \
    --stream-items 256 --stream-start 1 --decode-delay-ms 10 --concurrency 128 --warmup 128 --requests 512 --repeats 3 \
    --timeout 120 --output "$benchmark_output/run" "$@"
"${PYTHON:-python3}" "$benchmark_repo/benchmark/framework/analyze.py" "$benchmark_output/run"
