"""Frozen offline quality evaluators for generated TTS audio."""

from __future__ import annotations

import wave
from typing import Any

from .evaluators import EvaluationContext, _record_path, register_evaluator
from .manifest import EvaluatorSpec


@register_evaluator("tts_audio_integrity")
def tts_audio_integrity(
    spec: EvaluatorSpec, context: EvaluationContext
) -> dict[str, Any]:
    """Fail closed on malformed, silent, clipped, or implausibly long WAVs."""

    try:
        import numpy as np
    except ImportError as error:
        raise ValueError("TTS audio integrity requires numpy") from error
    if not context.audio:
        raise ValueError("TTS audio integrity has no canonical audio")
    evaluations = []
    for record in context.audio:
        path = _record_path(context.case_dir, record)
        with wave.open(str(path), "rb") as reader:
            if reader.getcomptype() != "NONE":
                raise ValueError(f"compressed WAV is not supported: {path}")
            channels = reader.getnchannels()
            sample_width = reader.getsampwidth()
            sample_rate = reader.getframerate()
            frames = reader.getnframes()
            payload = reader.readframes(frames)
        dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(sample_width)
        if dtype is None or frames <= 0 or not payload:
            raise ValueError(f"WAV contains no supported PCM frames: {path}")
        samples = np.frombuffer(payload, dtype=dtype).astype(np.float64)
        if sample_width == 1:
            samples -= 128.0
        peak = float((1 << (sample_width * 8 - 1)) - 1)
        amplitude = np.abs(samples) / peak
        duration = frames / sample_rate
        reference = str(record.get("reference", "")).strip()
        visible_chars = len("".join(reference.split()))
        # Explicit bounds take precedence over the text-length heuristic. A
        # missing reference must not silently impose a five-second ceiling.
        lower = spec.min_duration_s if spec.min_duration_s is not None else max(0.1, visible_chars * 0.012)
        upper = spec.max_duration_s if spec.max_duration_s is not None else (
            min(1200.0, max(5.0, visible_chars * 1.0)) if reference else 1200.0
        )
        checks = {
            "finite": bool(np.isfinite(amplitude).all()),
            "nonzero": bool(np.any(amplitude > 0)),
            "sample_rate": (
                spec.expected_sample_rate_hz is None
                or sample_rate == spec.expected_sample_rate_hz
            ),
            "channels": spec.expected_channels is None or channels == spec.expected_channels,
            "duration": lower <= duration <= upper,
            "silence": float(np.mean(amplitude <= 0.01)) <= spec.max_silence_ratio,
            "clipping": float(np.mean(amplitude >= 0.999)) <= spec.max_clipping_ratio,
        }
        evaluations.append(
            {
                "sample_id": record.get("sample_id"),
                "path": record.get("path"),
                "passed": all(checks.values()),
                "checks": checks,
                "sample_rate_hz": sample_rate,
                "channels": channels,
                "frames": frames,
                "duration_s": duration,
                "duration_bounds_s": [lower, upper],
                "silence_ratio": float(np.mean(amplitude <= 0.01)),
                "clipping_ratio": float(np.mean(amplitude >= 0.999)),
            }
        )
    passed_count = sum(item["passed"] for item in evaluations)
    return {
        "score": passed_count / len(evaluations),
        "passed": passed_count == len(evaluations),
        "actual": evaluations,
        "all_media": spec.all_media,
        "discovered_count": len(context.audio),
        "judged_count": len(evaluations),
        "passed_count": passed_count,
        "media_evaluations": evaluations,
    }

