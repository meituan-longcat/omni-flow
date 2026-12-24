"""Thin imports for the shared Rust PCM transport and frame owner."""
from omni_flow.control_flow import native

PcmFrame = native().PcmFrame
PcmFrameBuffer = native().PcmFrameBuffer
decode_base64_pcm = native().decode_base64_pcm

__all__ = ["PcmFrame", "PcmFrameBuffer", "decode_base64_pcm"]
