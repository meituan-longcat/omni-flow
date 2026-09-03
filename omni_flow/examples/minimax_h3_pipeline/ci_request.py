#!/usr/bin/env python3
"""Validate one H3 request and retain its bound video/audio A/B artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import wave

import av
import numpy as np


def _extract_audio(video: Path, output: Path) -> None:
    """Extract the generated soundtrack without requiring a system ffmpeg binary."""

    chunks: list[np.ndarray] = []
    with av.open(str(video)) as container:
        if not container.streams.audio:
            raise RuntimeError(f"generated video has no audio stream: {video}")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16_000)
        for frame in container.decode(stream):
            converted = resampler.resample(frame)
            converted = converted if isinstance(converted, list) else [converted]
            chunks.extend(
                np.asarray(item.to_ndarray(), dtype="<i2").reshape(-1)
                for item in converted
                if item is not None
            )
        flushed = resampler.resample(None)
        flushed = flushed if isinstance(flushed, list) else [flushed]
        chunks.extend(
            np.asarray(item.to_ndarray(), dtype="<i2").reshape(-1)
            for item in flushed
            if item is not None
        )
    if not chunks:
        raise RuntimeError(f"generated video has no decodable audio frames: {video}")
    with wave.open(str(output), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16_000)
        target.writeframes(np.concatenate(chunks).astype("<i2", copy=False).tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--expected-transcript", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--output-video", type=Path, required=True)
    parser.add_argument("--output-audio", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.output_video.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "omni_flow/examples/minimax_h3_pipeline/validate_e2e.py",
        "--task",
        "t2va",
        "--prompt",
        args.prompt,
        "--seed",
        str(args.seed),
        "--steps",
        str(args.steps),
        "--height",
        str(args.height),
        "--width",
        str(args.width),
        "--duration",
        str(args.duration),
        "--output-path",
        str(args.output_video),
        "--report",
        str(args.report),
    ]
    if args.steps < 50:
        # CI defaults remain quality-valid at 50 sigma points.  An explicitly
        # lowered smoke workload must be labeled by validate_e2e instead of
        # silently pretending to be a quality run.
        command.append("--allow-low-step-smoke")
    subprocess.run(command, check=True)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    generated = Path(report["media"]["path"]).resolve(strict=True)
    if generated != args.output_video.resolve():
        shutil.copy2(generated, args.output_video)
    _extract_audio(args.output_video, args.output_audio)
    with wave.open(str(args.output_audio), "rb") as source:
        audio = {
            "path": str(args.output_audio.resolve()),
            "bytes": args.output_audio.stat().st_size,
            "sample_rate": source.getframerate(),
            "channels": source.getnchannels(),
            "sample_width": source.getsampwidth(),
            "frames": source.getnframes(),
            "expected_transcript": args.expected_transcript,
        }
    if audio["frames"] <= 0 or audio["sample_rate"] != 16000:
        raise RuntimeError("H3 extracted audio is empty or has the wrong sample rate")
    report["media"]["path"] = str(args.output_video.resolve())
    report["media"]["bytes"] = args.output_video.stat().st_size
    report["audio_artifact"] = audio
    report["joint_av_ab_identity"] = {
        "prompt": args.prompt,
        "reference": args.expected_transcript,
        "seed": args.seed,
    }
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
