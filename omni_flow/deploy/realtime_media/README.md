# Realtime media before Entry

Status: static source candidate. No matching component build, native load,
probability parity, actual browser capture, websocket/model CI or performance
result has been obtained for this package.

Qwen3 Omni and MiniCPM-o keep their existing `/v1/realtime` raw PCM/JPEG protocol.
Their deployment composition wraps the prepared Entry factory with
`frontend::RawMediaFactory`. There is one original websocket/session/graph owner:

```
raw PCM/JPEG -> deployment RawMedia -> prepared Entry -> original graph owner
                     |                    |
                VAD + sampler        turn/playback/cancel policy
```

The frontend owns the existing Rust Segmenter and Sampler and invokes a native
VAD numerical service. The in-process Rust boundary passes owned PCM/JPEG bytes in `PreparedInputV1`,
avoiding an internal JSON/base64 round trip. Entry also validates external
versioned `media.speech_started`,
`media.segment` and `media.prefill` messages. Segments/prefills declare version=1,
`pcm_s16le`, 16000 Hz, nonempty base64 PCM and selected base64 JPEG `images`.
Direct prepared Entry validates media format/bounds before graph scheduling.
The raw adapter rejects injected prepared decisions. Non-WebUI clients, including
`omni_flow/ci/benchmark/realtime_cancel_stress.py`, retain raw append+commit support;
no Python request proxy or protocol migration is required.

All graph/output/ACK/cancel/reset/close hooks delegate to the same Entry instance.
Barge-in cancellation retains in-progress media. Reset follows the original
native graph drain and resets that same media instance. Close starts both Entry
cleanup and numerical FIFO close, observes both even on errors/panics and returns
a combined error; failure remains quarantined by the original websocket owner.
There is no extra request/session registry, executor, cancellation loop or socket
forwarder. The frontend queries Entry's original prefill gate through the
read-only `prefill_ready` contract before cloning cumulative media;
Entry rechecks and spends its own budget at actual submission.

## VAD numerical dependency

`numerics/` contains only Silero ONNX/JIT and TEN computations. Its C numerical
ABI is version **2**, distinct from the unchanged shared native service ABI.
All OpenCV includes, symbol lookup, video functions, CMake dependencies and
OpenCV build scripts are removed. This component is an explicit deployment
dependency; the ordinary Rust Entry crate has no VAD provider build/feature.

Startup configuration uses `OMNI_FLOW_REALTIME_MEDIA_MANIFEST` or the existing
explicit `vad.native_assets` setting. The version=1 file/hash manifest preserves
original checkpoint/library identities and the original first-Silero Torch
thread setting. `numerics/make_asset_manifest.py` hashes explicit files.
`numerics/build.sh` requires explicit MEDIA build/install directories,
ONNXRUNTIME/TEN include directories, matching LibTorch prefix and CXX11 ABI.
It never downloads or builds OpenCV, and obeys the enclosing build job budget.

The deployment provider reuses the shared NativeAffinity/PinnedTask executor,
FIFO receipts and same-thread model lifecycle. Accepted execution outlives a
dropped observer. Physical Unknown retains the original model owner and prevents
false close/ACK; no fallback or forced retirement is introduced. Only startup
registration is Python. No Python probability/video/model callback executes
on a request. The Python VAD helpers and `tools/reference.py` remain explicit
offline numerical references, not a runtime implementation. The E09 provider
artifact is historical evidence and cannot validate this changed ABI/layout.

## Optional browser video features

WebUI still captures, rate-limits, resizes and JPEG-encodes frames in its existing
canvas. It additionally sends optional `canvas_rgba_luma_v1`: a separate 32x18
canvas with high-quality browser smoothing followed by rounded BT.601 luma from
RGBA. The descriptor declares width=32, height=18 and 576 finite values in
[0,255]. Source canvases are bounded to 4096 pixels on either edge. Unsupported
versions/dimensions/ranges fail before sampler mutation. Feature unavailability
sends no descriptor and keeps JPEG transport active.

This feature is a **new numerical contract**, not equality with OpenCV's
JPEG-decode/grayscale/INTER_AREA path. The same Rust Sampler still applies fps,
pre-roll, bounded buffering and uniform per-turn selection. Clients without a
signature preserve the prior explicit optional-signature behavior, retaining
those limits while near-duplicate detection is unavailable. This is documented
compatibility, not a silent claim that legacy deduplication still executes.

To prepare actual comparison evidence, serve the repository files locally and
open `tools/capture_video_features.html`, selecting real stills in capture order.
It runs the production browser functions and exports JPEG/features/source hashes
and browser identity. Run `tools/compare_video_selection.py --corpus ... --output
...` with the existing installed OpenCV reference and matching Rust sampler.
The report preserves exact selected JPEG hashes, luma differences and differing
turns for canvas, legacy and no-signature modes. It is a diagnostic, with no
invented acceptance threshold. No browser corpus/comparison has yet been run.

## Required validation

Run Rust frontend/prepared-entry tests (protocol doubles prove ownership and
validation, not inference), startup asset tests and
`node --test omni_flow/deploy/webui/static/realtime_media.test.mjs`.
Then build/load the actual VAD-only component and generate a fresh ABI=2 corpus
with `tools/make_parity_corpus.py`; use `OMNI_FLOW_REALTIME_MEDIA_PARITY` for
ignored actual-provider tests. Old image-bearing corpora are rejected rather
than skipped. Prepare real protocol PCM with `tools/make_protocol_audio.py`, set
`OMNI_FLOW_REALTIME_PROTOCOL_AUDIO` and the media asset manifest, and rerun
`entry/realtime/test_native_speech_route.py`. Cover ONNX/JIT/TEN/auto absence,
reset, observer cancellation, held-GIL progress, close failure/Unknown, original
WS drain and actual Qwen3 Omni/MiniCPM clients. Finally compare TTFT/TPOT and
local prefill copy behavior on the frozen integrated version.
