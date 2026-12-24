# Source from Bash to share a persistent cache and one Cargo job budget.
_omni_rust_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
. "$_omni_rust_root/docker/build_env.sh"
# Native Rust executables must link the C++ runtime selected for their C/C++
# dependencies too. Preserve explicit Cargo linker settings and cross targets.
if [[ -n "${CC:-}" ]] && command -v rustc >/dev/null 2>&1; then
    _omni_rust_host="$(rustc -vV | sed -n 's/^host: //p')"
    if [[ -n "$_omni_rust_host" && "${CARGO_BUILD_TARGET:-$_omni_rust_host}" == "$_omni_rust_host" ]]; then
        _omni_linker_key="CARGO_TARGET_${_omni_rust_host^^}_LINKER"
        _omni_linker_key=${_omni_linker_key//-/_}
        if [[ ! -v "$_omni_linker_key" ]]; then
            export "$_omni_linker_key=$CC"
        fi
    fi
    unset _omni_rust_host _omni_linker_key
fi
# Use a faster linker (mold/lld) when available and caller did not override RUSTFLAGS,
# cutting ThinLTO link times across the 18-target native build.
if [[ -z "${OMNI_FLOW_RUST_DISABLE_FAST_LINKER:-}" && "${RUSTFLAGS:-}" != *"-fuse-ld="* ]]; then
    if command -v mold >/dev/null 2>&1; then
        export RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }-C link-arg=-fuse-ld=mold"
    elif command -v ld.lld >/dev/null 2>&1; then
        export RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }-C link-arg=-fuse-ld=lld"
    fi
fi
# Reuse sccache automatically when installed and no explicit wrapper is configured.
if [[ -z "${RUSTC_WRAPPER:-}" && -z "${OMNI_FLOW_RUST_DISABLE_SCCACHE:-}" ]] && command -v sccache >/dev/null 2>&1; then
    export RUSTC_WRAPPER="$(command -v sccache)"
fi
checkout_key="$(printf '%s' "$_omni_rust_root" | sha256sum | cut -c1-16)"
cache_root="${OMNI_FLOW_RUST_CACHE_DIR:-${XDG_CACHE_HOME:-${TMPDIR:-/tmp}/omni-flow-build-$(id -u)}/omni-flow-rust/$checkout_key}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$cache_root/target}"
# Resolve relative overrides before Cargo changes working directories.
mkdir -p "$CARGO_TARGET_DIR"
export CARGO_TARGET_DIR="$(cd "$CARGO_TARGET_DIR" && pwd -P)"

unset _omni_rust_root checkout_key cache_root
