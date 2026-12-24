#!/usr/bin/env bash
set -euo pipefail

artifact_dir=""
backend=""
soak=0
stress_seconds=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --artifact-dir)
            artifact_dir="$2"; shift 2 ;;
        --backend)
            backend="$2"; shift 2 ;;
        --soak)
            soak=1; shift ;;
        --stress-seconds)
            stress_seconds="$2"; shift 2 ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "$artifact_dir" || -z "$backend" ]]; then
    echo "Usage: run_ci.sh device --backend <npu|cuda> --artifact-dir <ABSOLUTE_PATH> [--soak] [--stress-seconds N]" >&2
    exit 2
fi
if [[ ! "$stress_seconds" =~ ^[0-9]+$ ]]; then
    echo "--stress-seconds must be a non-negative integer" >&2
    exit 2
fi

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)

if [[ "$stress_seconds" -gt 0 ]]; then
    soak=1
    export OMNI_FLOW_NPU_STRESS_SECONDS="$stress_seconds"
    export OMNI_FLOW_SOAK_SECONDS="$stress_seconds"
    export OMNI_FLOW_CHAOS_DURATION_S="$stress_seconds"
    export OMNI_FLOW_SOAK_REPORT="$artifact_dir/tiered-soak-report.json"
fi
export OMNI_FLOW_CI_TIERED_SOAK="$soak"

case "$backend" in
    npu)
        gate_args=("$artifact_dir")
        exec bash "$repo_dir/omni_flow/data_flow/scripts/ci_native_npu.sh" "${gate_args[@]}"
        ;;
    cuda)
        exec bash "$repo_dir/omni_flow/data_flow/scripts/ci_native_device.sh" "$artifact_dir"
        ;;
    *)
        echo "Unsupported backend: $backend (expected npu or cuda)" >&2
        exit 2
        ;;
esac
