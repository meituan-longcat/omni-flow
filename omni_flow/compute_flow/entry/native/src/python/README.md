# Entry Python bindings

`media.rs` converts native media-load results to Python values. `realtime.rs`
exposes PCM buffers, video sampling and realtime input values. `compute.rs`
exports pinned Python compute callbacks through the shared native service ABI.
The Rust Entry/native-runtime components retain transport and resource ownership.

These adapters are enabled by the optional `python` feature of
`omni-flow-compute-entry`. The framework Python extension calls `python::register`
to retain the existing exported names; Control Flow no longer contains their
implementation. Native-only Entry users do not enable PyO3.
