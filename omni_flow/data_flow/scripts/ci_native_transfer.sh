#!/usr/bin/env bash
# Native correctness gate only; does not assert model cutover or performance.
set -euo pipefail
artifact_dir=${1:?Usage: ci_native_transfer.sh NEW_ABSOLUTE_ARTIFACT_DIRECTORY}
: "${OMNI_FLOW_V2_TRANSFER_LIBRARY:?Set the standalone Mooncake v0.3.14 shared library}"
: "${OMNI_FLOW_V2_TRANSFER_PROTOCOL:?Explicitly select rdma or tcp for this gate}"
case "$OMNI_FLOW_V2_TRANSFER_PROTOCOL" in tcp|rdma) ;; *) echo "Protocol must be tcp or rdma" >&2; exit 2 ;; esac
native_features=native-transfer-tests
case "${OMNI_FLOW_V2_NATIVE_DEVICE_TESTS:-0}" in
    0) ;;
    1)
        : "${OMNI_FLOW_V2_CUDA_DEVICE:?Explicit CUDA device required for the combined gate}"
        [[ "$OMNI_FLOW_V2_CUDA_DEVICE" =~ ^[0-9]+$ ]] || { echo "Invalid CUDA ordinal" >&2; exit 2; }
        native_features+=,native-device-tests ;;
    *) echo "OMNI_FLOW_V2_NATIVE_DEVICE_TESTS must be 0 or 1" >&2; exit 2 ;;
esac
if [[ "$OMNI_FLOW_V2_TRANSFER_PROTOCOL" == rdma ]]; then
    : "${OMNI_FLOW_V2_TRANSFER_HOST:?RDMA requires an explicit local data IP}"
    [[ ! -v MC_FORCE_TCP ]] || { echo "RDMA conflicts with MC_FORCE_TCP" >&2; exit 2; }
fi
[[ "$artifact_dir" == /* && ! -e "$artifact_dir" ]] || { echo "Artifact directory must be absolute and new" >&2; exit 2; }
[[ "$OMNI_FLOW_V2_TRANSFER_LIBRARY" == /* && -f "$OMNI_FLOW_V2_TRANSFER_LIBRARY" ]] || exit 2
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
export OMNI_FLOW_V2_TRANSFER_PROTOCOL
repo_dir=$(cd -- "$script_dir/../../.." && pwd)
. "$repo_dir/docker/rust_build_env.sh"
# Limit independent daemon startup pressure, not concurrency inside each test.
test_threads=${OMNI_FLOW_V2_TEST_THREADS:-4}
[[ "$test_threads" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid test thread count" >&2; exit 2; }
printf 'test_threads=%s\n' "$test_threads" > "$artifact_dir/test-threads.txt"
sha256sum "$OMNI_FLOW_V2_TRANSFER_LIBRARY" "$repo_dir/Cargo.lock" > "$artifact_dir/input-sha256.txt"
rg --files "$script_dir/.." "$repo_dir/omni_flow/utils/native_runtime" "$repo_dir/omni_flow/utils/native_runtime" -g '*.rs' -g '*.lua' -g '*.toml' -g '*.sh' -g '*.patch' -g '*.json' -g '*.c' -g '*.cpp' -g '*.h' \
    | sort | xargs -d '\n' sha256sum > "$artifact_dir/source-sha256.txt"
sha256sum "$repo_dir/Cargo.toml" "$repo_dir/Cargo.lock" "$repo_dir"/docker/*build*.sh > "$artifact_dir/build-inputs-sha256.txt"
rustc --version > "$artifact_dir/rustc.txt"
ldd "$OMNI_FLOW_V2_TRANSFER_LIBRARY" > "$artifact_dir/native-dependencies.txt"
nm -D "$OMNI_FLOW_V2_TRANSFER_LIBRARY" > "$artifact_dir/native-symbols.txt"
if rg 'libpython|not found' "$artifact_dir/native-dependencies.txt" || rg ' U (_?Py[A-Za-z_]|PyExc_)' "$artifact_dir/native-symbols.txt"; then
    echo "Native SDK has missing or Python dependencies" >&2; exit 1
fi
for symbol in createTransferEngine registerLocalMemory submitTransfer getTransferStatus omniFlowCompletionABI omniFlowTransportABI omniFlowSliceCounts; do
    rg -q " T $symbol$" "$artifact_dir/native-symbols.txt"
done
printf 'protocol=%s\nhost=%s\n' "$OMNI_FLOW_V2_TRANSFER_PROTOCOL" "${OMNI_FLOW_V2_TRANSFER_HOST:-127.0.0.1}" > "$artifact_dir/transport.txt"
printf 'gid_index=%s\npci_relaxed_ordering=%s\n' "${MC_GID_INDEX:-auto}" "${MC_IB_PCI_RELAXED_ORDERING:-auto}" >> "$artifact_dir/transport.txt"
printf 'features=%s\ncuda_device=%s\nvisible_devices=%s\n' "$native_features" "${OMNI_FLOW_V2_CUDA_DEVICE:-disabled}" "${CUDA_VISIBLE_DEVICES:-all}" >> "$artifact_dir/transport.txt"
cargo test --timings --offline --locked --manifest-path "$script_dir/../Cargo.toml" \
    -p omni-flow-data-flow-v2 --features "$native_features" --all-targets --release -- --test-threads="$test_threads" 2>&1 | tee "$artifact_dir/tests.log"
case "$OMNI_FLOW_V2_TRANSFER_PROTOCOL" in
    rdma) rg -q 'installTransport, type=rdma' "$artifact_dir/tests.log" ;;
    tcp) rg -q 'TcpTransport: listen on port' "$artifact_dir/tests.log" ;;
esac
if rg -q 'detected slice leak' "$artifact_dir/tests.log"; then
    echo "Native slice accounting regression" >&2; exit 1
fi
if [[ "${OMNI_FLOW_V2_NATIVE_DEVICE_TESTS:-0}" == 1 ]]; then
    for case in overlapping_grants_complete_and_reimport cancel_one_request_preserves_other_mapping abandoned_grant_does_not_unmap_live_request; do
        rg -q "^test native_producer::shared_mapping::same_process_${case} \.\.\. ok$" "$artifact_dir/tests.log"
    done
    for case in real_rank_fan_in_replay_and_staging cancel_drains_actual_events_and_reuses_slots owner_eof_drains_actual_events_and_reuses_slots cancel_before_attach_reuses_slots rank_exit_quarantines; do
        rg -q "^test native_producer::daemon_producer_${case} \.\.\. ok$" "$artifact_dir/tests.log"
    done
    for case in writer_shared_pool_and_exact_bytes cancel_drains_before_source_reuse owner_eof_drains_before_source_reuse abandon_quarantines_without_breaking_writer; do
        rg -q "^test native_producer::reader::reader_${case} \.\.\. ok$" "$artifact_dir/tests.log"
    done
    for case in waits_native_and_orders_versions rejects_mismatched_history_kv_ids cancel_never_publishes producer_exit_never_publishes prefill_rejects_tail pd_prefill_accepts_final_tail history_publishes_without_waiting_for_kv; do
        rg -q "^test native_producer::joint_route::daemon_joint_${case} \.\.\. ok$" "$artifact_dir/tests.log"
    done
    rg -q '^test memory::pool::producer_tests::native_joint::real_two_process_ranks_staging_and_joint_manifest \.\.\. ok$' "$artifact_dir/tests.log"
    rg -q '^test memory::pool::producer_tests::native_joint::automatic::mm_watcher_commits_after_all_ranks_and_does_not_block_alloc \.\.\. ok$' "$artifact_dir/tests.log"
fi
sha256sum -c "$artifact_dir/input-sha256.txt" > "$artifact_dir/input-verified.txt"
sha256sum -c "$artifact_dir/source-sha256.txt" > "$artifact_dir/source-verified.txt"
sha256sum -c "$artifact_dir/build-inputs-sha256.txt" > "$artifact_dir/build-inputs-verified.txt"
gate_complete=1
printf 'complete\n' > "$artifact_dir/completed.txt"
