#!/usr/bin/env bash
# Activate a supported OmniFlow Python/Rust environment before running.
set -euo pipefail
benchmark_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
benchmark_output=${1:-"$benchmark_repo/artifacts/framework-empty-$(date +%Y%m%d-%H%M%S)"}
if [[ $# -gt 0 ]]; then shift; fi
mkdir -p "$benchmark_output"
benchmark_output=$(cd "$benchmark_output" && pwd -P)
if [[ -e "$benchmark_output/run" ]]; then
    echo "Refusing to overwrite $benchmark_output/run" >&2
    exit 2
fi
cd "$benchmark_repo"
source docker/rust_build_env.sh
export OMNI_FLOW_RUST_BUILD_MODE=release
export PYO3_PYTHON=${PYO3_PYTHON:-${PYTHON:-python3}}
bash docker/rust_build.sh cargo --locked -p omni-flow-examples-bundle -p omni-framework-benchmark \
    --features python,benchmark > "$benchmark_output/build.log" 2>&1
benchmark_binary_root="$CARGO_TARGET_DIR/${CARGO_BUILD_TARGET:+$CARGO_BUILD_TARGET/}release"
mkdir -p "$benchmark_output/native/omni_flow/control_flow"
cp "$benchmark_binary_root/libomni_flow_examples_bundle.so" "$benchmark_output/native/omni_flow/control_flow/_native.so"
cp "$benchmark_binary_root/omni-framework-benchmark" "$benchmark_output/omni-framework-benchmark"
export OMNI_FLOW_SOURCE_DIR="$benchmark_repo"
export PYTHONPATH="$benchmark_repo:$benchmark_output/native:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${PYTHON:-python3}" - "$benchmark_output/native/omni_flow/control_flow/_native.so" <<'PYVERIFY'
import sys
from pathlib import Path
from omni_flow.control_flow import native
assert Path(native().__file__).resolve() == Path(sys.argv[1]).resolve(), native().__file__
PYVERIFY
"${PYTHON:-python3}" -m benchmark.control_flow.benchmark \
    --control-only --fixed-parser --rust-interfaces \
    --rust-client "$benchmark_output/omni-framework-benchmark" \
    --stream-items 256 --stream-start 1 --decode-delay-ms 10 --concurrency 128 --warmup 128 --requests 512 --repeats 3 \
    --timeout 120 --output "$benchmark_output/run" "$@"

"${PYTHON:-python3}" "$benchmark_repo/benchmark/framework/analyze.py" "$benchmark_output/run"
