#!/usr/bin/env python3
"""Generate a tiny deterministic MP4 for multimodal protocol/load tests."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path


def default_output() -> Path:
    artifact_root = os.environ.get("OMNI_FLOW_CI_ARTIFACT_DIR") or os.environ.get(
        "CI_ARTIFACT_DIR"
    )
    root = Path(artifact_root) if artifact_root else Path(tempfile.gettempdir()) / "omni-flow-ci"
    return root / "fixtures" / "synthetic_motion_v1.mp4"


def generate_video(
    output: Path,
    *,
    width: int = 160,
    height: int = 96,
    fps: int = 8,
    frames: int = 16,
    stationary: bool = False,
) -> Path:
    if min(width, height, fps, frames) <= 0:
        raise ValueError("width, height, fps, and frames must be positive")
    if width % 2 or height % 2:
        raise ValueError("MP4 fixture dimensions must be even")
    try:
        import av
        import numpy as np
    except ImportError as error:
        raise RuntimeError(
            "video fixture generation requires the repository dependencies `av` and `numpy`"
        ) from error

    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    square = max(8, min(width, height) // 4)
    with av.open(str(output), mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.thread_count = 1
        for index in range(frames):
            pixels = np.zeros((height, width, 3), dtype=np.uint8)
            pixels[:, :, :] = (25, 65, 145)
            denominator = max(1, frames - 1)
            left = (
                (width - square) // 2
                if stationary
                else round((width - square) * index / denominator)
            )
            top = (height - square) // 2
            pixels[top : top + square, left : left + square, :] = (220, 35, 35)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default_output())
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=96)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument(
        "--stationary",
        action="store_true",
        help="keep the red square centered instead of moving it left-to-right",
    )
    args = parser.parse_args()
    output = generate_video(
        args.output,
        width=args.width,
        height=args.height,
        fps=args.fps,
        frames=args.frames,
        stationary=args.stationary,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
