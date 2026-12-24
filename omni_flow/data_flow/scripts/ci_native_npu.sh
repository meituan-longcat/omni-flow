#!/usr/bin/env bash
# Native Ascend NPU device pool, 3-tier offload/upload, KV layout conversion,
# and cancellation fence gate (NPU counterpart to ci_native_device.sh).
set -euo pipefail
artifact_dir=${1:?Usage: ci_native_npu.sh NEW_ABSOLUTE_ARTIFACT_DIRECTORY [--stress [SECONDS]]}
shift || true
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stress)
            if [[ $# -ge 2 && "$2" =~ ^[0-9]+$ ]]; then
                export OMNI_FLOW_NPU_STRESS_SECONDS="$2"
                shift 2
            else
                export OMNI_FLOW_NPU_STRESS_SECONDS="${OMNI_FLOW_NPU_STRESS_SECONDS:-60}"
                shift
            fi
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done
: "${OMNI_FLOW_V2_NPU_DEVICE:=0}"
[[ "$OMNI_FLOW_V2_NPU_DEVICE" =~ ^[0-9]+$ ]] || { echo "Invalid NPU ordinal" >&2; exit 2; }
if [[ -n "${OMNI_FLOW_V2_NPU_SECOND_DEVICE:-}" ]]; then
    [[ "$OMNI_FLOW_V2_NPU_SECOND_DEVICE" =~ ^[0-9]+$ && "$OMNI_FLOW_V2_NPU_SECOND_DEVICE" != "$OMNI_FLOW_V2_NPU_DEVICE" ]] || {
        echo "Two-device gate requires a distinct second NPU ordinal" >&2; exit 2;
    }
fi
[[ "$artifact_dir" == /* && ! -e "$artifact_dir" ]] || { echo "Artifact directory must be absolute and new" >&2; exit 2; }
mkdir -m 700 "$artifact_dir"
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
gate_complete=0
record_exit() {
    result=$?
    if [[ "$result" == 0 && "$gate_complete" != 1 ]]; then result=1; fi
    printf '%s\n' "$result" > "$artifact_dir/exit-code.txt"
    exit "$result"
}
trap record_exit EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
repo_dir=$(cd -- "$script_dir/../../.." && pwd)
python_bin=${OMNI_CI_PYTHON:-${PYTHON:-python3}}

printf 'npu_device=%s\nsecond_npu_device=%s\nascend_rt_visible_devices=%s\n' \
    "$OMNI_FLOW_V2_NPU_DEVICE" \
    "${OMNI_FLOW_V2_NPU_SECOND_DEVICE:-auto}" \
    "${ASCEND_RT_VISIBLE_DEVICES:-all}" > "$artifact_dir/device.txt"
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info > "$artifact_dir/npus.txt" 2>&1 || true
fi

capture_sources() {
    if command -v rg >/dev/null 2>&1; then
        rg --files "$script_dir/.." "$repo_dir/omni_flow/utils/native_runtime" -g '*.rs' -g '*.py' -g '*.toml' -g '*.sh' | sort | xargs -d '\n' sha256sum
    else
        find "$script_dir/.." "$repo_dir/omni_flow/utils/native_runtime" -type f \( -name '*.rs' -o -name '*.py' -o -name '*.toml' -o -name '*.sh' \) | sort | xargs -d '\n' sha256sum
    fi
}
capture_sources > "$artifact_dir/source-sha256.txt"

if [[ "${OMNI_FLOW_V2_SKIP_CARGO:-0}" != "1" ]] && command -v cargo >/dev/null 2>&1; then
    test_threads=${OMNI_FLOW_V2_TEST_THREADS:-4}
    cargo test --offline --locked --manifest-path "$script_dir/../Cargo.toml" \
        -p omni-flow-data-flow-v2 --lib npu -- --test-threads="$test_threads" \
        2>&1 | tee "$artifact_dir/cargo-npu.log"
fi

export OMNI_FLOW_V2_NPU_DEVICE
"$python_bin" "$repo_dir/omni_flow/deploy/launch/tests/test_config_v2.py" \
    2>&1 | tee "$artifact_dir/config-v2.log"
if [[ "${OMNI_FLOW_NPU_STRESS_SECONDS:-0}" -gt 0 ]]; then
    export OMNI_FLOW_NPU_STRESS_REPORT="$artifact_dir/stress-report.json"
fi
"$python_bin" -m pytest -v -o "cache_dir=$artifact_dir/pytest_cache" \
    "$repo_dir/omni_flow/data_flow/tests/native_python/test_native_npu_device.py" \
    "$repo_dir/omni_flow/data_flow/tests/native_python/test_native_npu_distributed_stress.py" \
    "$repo_dir/omni_flow/data_flow/tests/python/test_deployment.py" \
    2>&1 | tee "$artifact_dir/pytest-npu.log"

if [[ "${OMNI_FLOW_CI_TIERED_SOAK:-0}" == "1" ]]; then
    "$python_bin" -m pytest -v -o "cache_dir=$artifact_dir/pytest_cache_soak" \
        "$repo_dir/omni_flow/data_flow/tests/native_python/test_native_distributed_tiered_layerwise_soak.py" \
        "$repo_dir/omni_flow/data_flow/tests/native_python/test_native_low_capacity_and_timeout_chaos.py" \
        2>&1 | tee "$artifact_dir/pytest-tiered-soak.log"
fi

capture_sources > "$artifact_dir/source-final-sha256.txt"
read -r source_before_sha _ < <(sha256sum "$artifact_dir/source-sha256.txt")
read -r source_after_sha _ < <(sha256sum "$artifact_dir/source-final-sha256.txt")
if [[ "$source_before_sha" != "$source_after_sha" ]]; then
    echo "Source inventory changed during NPU device gate" >&2; exit 1
fi
gate_complete=1
printf 'complete\n' > "$artifact_dir/completed.txt"
