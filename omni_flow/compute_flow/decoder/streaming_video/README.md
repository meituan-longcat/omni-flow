# Streaming generated video

This package owns incremental video-decoder session expiration, independently
playable H264/fMP4 chunk packaging, and the Graph video Muxer. It assumes
decoded `uint8 [T,H,W,3]` RGB chunks and a model-owned stream of video events;
it does not define camera conditions, diffusion math, causal KV, or a generic
ASR/TTS stream interface. Entry-side NDJSON consumption lives in
`compute_flow/entry/video_stream_client.py`.

Decoder sessions retain incremental decoder state across video chunks; they are
not Entry connection sessions. Entry owns request/connection orchestration, while
the decoder owns the lifetime of this compute state. This package does not own
MM resource allocation or KV-cache lifecycle.

Lifecycle follow-up: `DecoderSessionMixin` still uses a Python thread to sweep
expired idle sessions. Relocating the package preserves this existing behavior;
it does not complete migration to shared native lifecycle management.
