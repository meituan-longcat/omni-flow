"""Compatibility re-export for streaming-video Role bases.

The cross-modality implementation lives in
``omni_flow.compute_flow.utils.streaming_video_roles`` so Encoder and Diffusion
bases are not owned under ``decoder/``.
"""

from __future__ import annotations

from omni_flow.compute_flow.utils.streaming_video_roles import (
    StreamingVideoDecoderRoleBase,
    StreamingVideoDiffusionRoleBase,
    StreamingVideoEncoderRoleBase,
)

__all__ = [
    "StreamingVideoDecoderRoleBase",
    "StreamingVideoDiffusionRoleBase",
    "StreamingVideoEncoderRoleBase",
]
