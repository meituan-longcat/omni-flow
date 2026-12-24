#!/usr/bin/env bash
# Real native provider gates. This does not replace model/accuracy CI.
set -euo pipefail
artifact_dir=${1:?Usage: ci_native_sdk.sh NEW_ABSOLUTE_ARTIFACT_DIRECTORY [cpu|cuda|full]}
mode=${2:-cpu}
[[ "$artifact_dir" == /* && ! -e "$artifact_dir" ]] || { echo "Artifact directory must be absolute and new" >&2; exit 2; }
case "$mode" in cpu|cuda|full) ;; *) echo "Expected cpu, cuda or full" >&2; exit 2 ;; esac
if [[ "$mode" == full ]]; then
  : "${OMNI_FLOW_V2_TRANSFER_LIBRARY:?Full gate requires an explicit TransferEngine library}"
  [[ -r "$OMNI_FLOW_V2_TRANSFER_LIBRARY" ]] || { echo "TransferEngine library is not readable" >&2; exit 2; }
fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/../../.." && pwd)
python_bin=${OMNI_FLOW_V2_PYTHON:-python3}
profile=${OMNI_FLOW_V2_BUILD_PROFILE:-release}
case "$profile" in
  debug) build_flags=(); daemon_profile=debug; daemon_flags=() ;;
  release|fast) build_flags=(--profile "$profile"); daemon_profile=daemon-$profile; daemon_flags=(--profile "$daemon_profile") ;;
  *) echo "Expected debug, release or fast profile" >&2; exit 2 ;;
esac
mkdir -m 700 "$artifact_dir"
gate_complete=0
record_exit() {
  result=$?
  # A terminated pipeline can leave $?=0. Only the final verification proves
  # the aggregate gate completed; an EXIT trap alone is not a success receipt.
  if [[ "$result" == 0 && "$gate_complete" != 1 ]]; then result=1; fi
  printf '%s\n' "$result" > "$artifact_dir/exit-code.txt"
  exit "$result"
}
trap record_exit EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$artifact_dir/target}
[[ "$CARGO_TARGET_DIR" == /* ]] || { echo "CARGO_TARGET_DIR must be absolute" >&2; exit 2; }
. "$repo_dir/docker/rust_build_env.sh"
cd "$repo_dir"
printf 'mode=%s\nprofile=%s\n' "$mode" "$profile" > "$artifact_dir/mode.txt"
sha256sum "$repo_dir/Cargo.toml" "$repo_dir/Cargo.lock" "$repo_dir"/docker/*build*.sh > "$artifact_dir/build-inputs-sha256.txt"
rustc --version > "$artifact_dir/rustc.txt"
"$python_bin" --version > "$artifact_dir/python.txt"
capture_sources() {
  # Include framework hooks and shared adapters imported by native gates.
  # Re-enumerate at the end as well: checking old hashes alone misses newly
  # added source/tests while another lane is working in the same checkout.
  rg --files omni_flow sglang/python omni_flow/utils/native_runtime \
    -g '*.rs' -g '*.lua' -g '*.toml' -g '*.lock' -g '*.py' -g '*.sh' \
    | sort | xargs -d '\n' sha256sum
}
capture_sources > "$artifact_dir/source-sha256.txt"
cargo test --offline --locked --manifest-path "$repo_dir/Cargo.toml" \
  -p omni-flow-llm-engine --lib 2>&1 | tee "$artifact_dir/llm-engine-tests.log"
cargo test --offline --locked --manifest-path "$repo_dir/Cargo.toml" \
  -p omni-flow-data-flow-v2 --test service_process compute_sessions \
  2>&1 | tee "$artifact_dir/compute-session-tests.log"
cargo build --offline --locked --manifest-path "$script_dir/../Cargo.toml" \
  --bin omni-data-flow-v2 "${daemon_flags[@]}" --timings 2>&1 | tee "$artifact_dir/daemon-build.log"
cargo build --offline --locked --manifest-path "$repo_dir/omni_flow/utils/native_sdk/Cargo.toml" \
  "${build_flags[@]}" --timings 2>&1 | tee "$artifact_dir/native-build.log"
# Copy, not symlink: another lane's build must not replace a loaded extension.
cp "$CARGO_TARGET_DIR/$daemon_profile/omni-data-flow-v2" "$artifact_dir/omni-data-flow-v2"
cp "$CARGO_TARGET_DIR/$profile/libomni_flow_data_flow_v2_native.so" "$artifact_dir/omni_flow_data_flow_v2_native.so"
sha256sum "$artifact_dir/omni-data-flow-v2" "$artifact_dir/omni_flow_data_flow_v2_native.so" > "$artifact_dir/binary-sha256.txt"
export PYTHONPATH="$artifact_dir:$repo_dir:$repo_dir/sglang/python${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_FLOW_V2_TEST_DAEMON="$artifact_dir/omni-data-flow-v2"
export OMNI_FLOW_V2_DAEMON="$artifact_dir/omni-data-flow-v2"
suites=(client model grants kv_sequence page_forward resources handoff media diffusion)
if [[ "$mode" == full ]]; then suites+=(preload); fi
for suite in "${suites[@]}"; do
  args=(--library "$artifact_dir/omni_flow_data_flow_v2_native.so" --daemon "$artifact_dir/omni-data-flow-v2")
  case "$suite" in
    client|model|grants|page_forward|resources|diffusion)
      if [[ "$mode" != cpu ]]; then args+=(--cuda); fi ;;
  esac
  if [[ "$mode" == full && ( "$suite" == resources || "$suite" == media ) ]]; then args+=(--tcp); fi
  "$python_bin" "$script_dir/../tests/native_python/test_native_${suite}.py" "${args[@]}" \
    2>&1 | tee "$artifact_dir/$suite.log"
  if rg -q 'SDK.*detected slice leak|detected slice leak' "$artifact_dir/$suite.log"; then
    echo "TransferEngine slice leak in $suite" >&2; exit 1
  fi
done
"$python_bin" -m pytest -q \
  "$script_dir/../tests/python" \
  "$script_dir/../tests/test_request_inputs.py" \
  "$script_dir/../tests/test_tmp_known_output.py" \
  2>&1 | tee "$artifact_dir/python-adapters.log"
# Framework callers are part of migration acceptance too. Native-only success
# must not hide obsolete imports or drift in LLM/CFG/diffusion contracts.
compute_suites=(
  omni_flow/compute_flow/llm/backends/tests/test_generation_emission.py
  omni_flow/compute_flow/llm/backends/tests/test_terminal_output_fields.py
  omni_flow/compute_flow/llm/backends/tests/mm/test_publication_checks.py
  omni_flow/compute_flow/llm/backends/tests/test_request_cache_forward_errors.py
  omni_flow/compute_flow/llm/backends/tests/test_request_cache_schedule_buffers.py
  omni_flow/compute_flow/llm/backends/tests/test_request_cache_direct_inputs.py
  omni_flow/compute_flow/llm/backends/tests/test_kv_bookkeeper_io_lock.py
  omni_flow/compute_flow/llm/backends/tests/test_kv_bookkeeper_residual_batch.py
  omni_flow/compute_flow/diffusion
)
"$python_bin" -m pytest -q "${compute_suites[@]}" 2>&1 | tee "$artifact_dir/compute-adapters.log"
sha256sum -c "$artifact_dir/source-sha256.txt" > "$artifact_dir/source-verified.txt"
capture_sources > "$artifact_dir/source-final-sha256.txt"
read -r source_before_sha _ < <(sha256sum "$artifact_dir/source-sha256.txt")
read -r source_after_sha _ < <(sha256sum "$artifact_dir/source-final-sha256.txt")
if [[ "$source_before_sha" != "$source_after_sha" ]]; then
  echo "Source inventory changed during the gate; results are not a frozen-source acceptance" >&2
  exit 1
fi
sha256sum -c "$artifact_dir/binary-sha256.txt" > "$artifact_dir/binary-verified.txt"
sha256sum -c "$artifact_dir/build-inputs-sha256.txt" > "$artifact_dir/build-inputs-verified.txt"
gate_complete=1
printf 'complete\n' > "$artifact_dir/completed.txt"
