#!/usr/bin/env bash
# Native CUDA/IPC/rank + Redis joint publication gate, NOT model/GPUDirect CI.
set -euo pipefail
artifact_dir=${1:?Usage: ci_native_device.sh NEW_ABSOLUTE_ARTIFACT_DIRECTORY}
: "${OMNI_FLOW_V2_CUDA_DEVICE:?Explicitly select the CUDA-visible device ordinal}"
[[ "$OMNI_FLOW_V2_CUDA_DEVICE" =~ ^[0-9]+$ ]] || { echo "Invalid CUDA ordinal" >&2; exit 2; }
if [[ -n "${OMNI_FLOW_V2_CUDA_SECOND_DEVICE:-}" ]]; then
    [[ "$OMNI_FLOW_V2_CUDA_SECOND_DEVICE" =~ ^[0-9]+$ && "$OMNI_FLOW_V2_CUDA_SECOND_DEVICE" != "$OMNI_FLOW_V2_CUDA_DEVICE" ]] || {
        echo "Two-device gate requires a distinct second CUDA ordinal" >&2; exit 2;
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
# Bound independent CUDA daemon fixtures; per-case request/rank concurrency is
# unchanged. Do not overlap this gate with another hardware gate on the device.
test_threads=${OMNI_FLOW_V2_TEST_THREADS:-4}
[[ "$test_threads" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid test thread count" >&2; exit 2; }
printf 'test_threads=%s\n' "$test_threads" > "$artifact_dir/test-threads.txt"
printf 'cuda_device=%s\nvisible_devices=%s\n' "$OMNI_FLOW_V2_CUDA_DEVICE" "${CUDA_VISIBLE_DEVICES:-all}" > "$artifact_dir/device.txt"
nvidia-smi --query-gpu=index,uuid,driver_version,memory.used --format=csv > "$artifact_dir/gpus.txt"
sha256sum "$repo_dir/Cargo.toml" "$repo_dir/Cargo.lock" "$repo_dir"/docker/*build*.sh > "$artifact_dir/build-inputs-sha256.txt"
sha256sum "$repo_dir/Cargo.lock" > "$artifact_dir/input-sha256.txt"
capture_sources() {
    rg --files "$script_dir/.." "$repo_dir/omni_flow/utils/native_runtime" -g '*.rs' -g '*.lua' -g '*.toml' -g '*.lock' -g '*.sh' | sort -u | xargs -d '\n' sha256sum
}
capture_sources > "$artifact_dir/source-sha256.txt"
if [[ "${OMNI_FLOW_V2_SKIP_CARGO:-0}" != "1" ]]; then
    . "$repo_dir/docker/rust_build_env.sh"
    rustc --version > "$artifact_dir/rustc.txt"
    cargo test --timings --offline --locked --manifest-path "$script_dir/../Cargo.toml" -p omni-flow-data-flow-v2 \
        --features native-device-tests --all-targets -- --test-threads="$test_threads" 2>&1 | tee "$artifact_dir/tests.log"
    if [[ -n "${OMNI_FLOW_V2_CUDA_SECOND_DEVICE:-}" ]]; then
        printf 'second_cuda_device=%s\n' "$OMNI_FLOW_V2_CUDA_SECOND_DEVICE" >> "$artifact_dir/device.txt"
        cargo test --timings --offline --locked --manifest-path "$script_dir/../Cargo.toml" \
            --features native-device-tests --test native_device \
            real_two_device_copy_topologies_and_concurrent_sentinels \
            -- --exact --ignored --test-threads=1 2>&1 | tee "$artifact_dir/two-device.log"
        rg -q '^test real_two_device_copy_topologies_and_concurrent_sentinels \.\.\. ok$' "$artifact_dir/two-device.log"
    else
        printf 'not requested: second CUDA device not configured\n' > "$artifact_dir/two-device-not-run.txt"
    fi
    rg -q '^test real_device_host_ssd_and_same_device_batch_routes_preserve_all_bytes \.\.\. ok$' "$artifact_dir/tests.log"
    rg -q '^test memory::pool::producer_tests::native_joint::real_two_process_ranks_staging_and_joint_manifest \.\.\. ok$' "$artifact_dir/tests.log"
    rg -q '^test memory::pool::producer_tests::native_joint::real_two_process_rank_exit_quarantines_instead_of_publishing \.\.\. ok$' "$artifact_dir/tests.log"
    rg -q '^test memory::pool::producer_tests::native_joint::automatic::mm_watcher_commits_after_all_ranks_and_does_not_block_alloc \.\.\. ok$' "$artifact_dir/tests.log"
    rg -q '^test memory::pool::producer_tests::native_joint::automatic::mm_cancel_then_producer_exit_preserves_unknown_completion \.\.\. ok$' "$artifact_dir/tests.log"
    rg -q '^test daemon_device_pool_uses_real_cuda_and_existing_transfer_rpc \.\.\. ok$' "$artifact_dir/tests.log"
    for case in real_rank_fan_in_replay_and_staging cancel_drains_actual_events_and_reuses_slots owner_eof_drains_actual_events_and_reuses_slots cancel_before_attach_reuses_slots rank_exit_quarantines; do
        rg -q "^test native_producer::daemon_producer_${case} \.\.\. ok$" "$artifact_dir/tests.log"
    done
    sha256sum -c "$artifact_dir/source-sha256.txt" > "$artifact_dir/source-verified.txt"
    for case in overlapping_grants_complete_and_reimport cancel_one_request_preserves_other_mapping abandoned_grant_does_not_unmap_live_request; do
        rg -q "^test native_producer::shared_mapping::same_process_${case} \.\.\. ok$" "$artifact_dir/tests.log"
    done
    for case in writer_shared_pool_and_exact_bytes cancel_drains_before_source_reuse owner_eof_drains_before_source_reuse abandon_quarantines_without_breaking_writer; do
        rg -q "^test native_producer::reader::reader_${case} \.\.\. ok$" "$artifact_dir/tests.log"
    done
    for case in waits_native_and_orders_versions rejects_mismatched_history_kv_ids cancel_never_publishes producer_exit_never_publishes prefill_rejects_tail pd_prefill_accepts_final_tail history_publishes_without_waiting_for_kv; do
        rg -q "^test native_producer::joint_route::daemon_joint_${case} \.\.\. ok$" "$artifact_dir/tests.log"
    done
else
    printf 'skipped: OMNI_FLOW_V2_SKIP_CARGO=1\n' > "$artifact_dir/cargo-skipped.txt"
fi
capture_sources > "$artifact_dir/source-final-sha256.txt"
read -r source_before_sha _ < <(sha256sum "$artifact_dir/source-sha256.txt")
read -r source_after_sha _ < <(sha256sum "$artifact_dir/source-final-sha256.txt")
if [[ "$source_before_sha" != "$source_after_sha" ]]; then
    echo "Source inventory changed during device gate" >&2; exit 1
fi
sha256sum -c "$artifact_dir/build-inputs-sha256.txt" > "$artifact_dir/build-inputs-verified.txt"
if [[ "${OMNI_FLOW_CI_TIERED_SOAK:-0}" == "1" ]]; then
    python_bin=${OMNI_FLOW_V2_PYTHON:-${OMNI_CI_PYTHON:-python3}}
    "$python_bin" -m pytest -v -o "cache_dir=$artifact_dir/pytest_cache_soak" \
        "$repo_dir/omni_flow/data_flow/tests/native_python/test_native_distributed_tiered_layerwise_soak.py" \
        "$repo_dir/omni_flow/data_flow/tests/native_python/test_native_low_capacity_and_timeout_chaos.py" \
        2>&1 | tee "$artifact_dir/pytest-tiered-soak.log"
fi
gate_complete=1
printf 'complete\n' > "$artifact_dir/completed.txt"
