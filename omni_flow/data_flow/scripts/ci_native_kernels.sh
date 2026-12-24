#!/usr/bin/env bash
# Direct V2 Python ABI gate, not a sequence-provider/model acceptance gate.
set -euo pipefail
artifact_dir=${1:?Usage: ci_native_kernels.sh NEW_ABSOLUTE_ARTIFACT_DIRECTORY}
[[ "$artifact_dir" == /* && ! -e "$artifact_dir" ]] || { echo "Artifact directory must be absolute and new" >&2; exit 2; }
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/../../.." && pwd)
mkdir -m 700 "$artifact_dir"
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
sha256sum "$repo_dir/Cargo.toml" "$repo_dir/Cargo.lock" "$repo_dir"/docker/*build*.sh > "$artifact_dir/build-inputs-sha256.txt"
python_bin=${OMNI_FLOW_V2_PYTHON:-python3}
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$artifact_dir/target}
[[ "$CARGO_TARGET_DIR" == /* ]] || { echo "CARGO_TARGET_DIR must be absolute" >&2; exit 2; }
. "$repo_dir/docker/rust_build_env.sh"
rg --files "$script_dir/.." "$repo_dir/omni_flow/utils/native_sdk" "$repo_dir/omni_flow/compute_flow/encoder/native" "$repo_dir/omni_flow/compute_flow/diffusion/native" "$repo_dir/omni_flow/compute_flow/llm/native/bindings" "$repo_dir/omni_flow/compute_flow/llm/backends/sglang/native" "$repo_dir/omni_flow/utils/native_runtime" -g '*.rs' -g '*.toml' -g '*.lock' -g '*.py' -g '*.sh' \
    | sort -u | xargs -d '\n' sha256sum > "$artifact_dir/source-sha256.txt"
sha256sum "$repo_dir/omni_flow/data_flow/client/sequence/identity.py" > "$artifact_dir/compute-sha256.txt"
# This gate loads the built cdylib directly; it does not install or validate a
# wheel. Use the selected Python ABI without resolving wheel metadata for
# unrelated target platforms in an offline build.
PYO3_PYTHON="$python_bin" cargo build --offline --locked --manifest-path "$repo_dir/omni_flow/utils/native_sdk/Cargo.toml" \
    --timings 2>&1 | tee "$artifact_dir/build.log"
"$python_bin" "$script_dir/../tests/native_python/test_native_kernels.py" \
    "$CARGO_TARGET_DIR/debug/libomni_flow_data_flow_v2_native.so" 2>&1 | tee "$artifact_dir/tests.log"
sha256sum -c "$artifact_dir/source-sha256.txt" > "$artifact_dir/source-verified.txt"
sha256sum -c "$artifact_dir/compute-sha256.txt" > "$artifact_dir/compute-verified.txt"
sha256sum -c "$artifact_dir/build-inputs-sha256.txt" > "$artifact_dir/build-inputs-verified.txt"
gate_complete=1
printf 'complete\n' > "$artifact_dir/completed.txt"
