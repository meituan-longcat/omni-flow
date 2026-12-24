#!/usr/bin/env python3
"""Submit and validate a MiniMax-H3 graph result.

This checks the observable deployment contract (OpenAI SSE, terminal output,
video/audio streams, timebase and basic numerical health).  Semantic quality
still requires visual review; the checkpoint-exact layout tests guard the
known RoPE failure that produced flashing mosaic while remaining decodable.
"""

from __future__ import annotations


import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import json
import math
import re
import statistics
import uuid
from typing import Any

from omni_flow.examples.tools.openai_chat_client import graph_envelope_to_chat, iter_native_frames

import numpy as np

if __package__:
    from .request import build_payload
else:  # Keep ``python path/to/validate_e2e.py`` working from the repository.
    from request import build_payload


class H3ValidationError(RuntimeError):
    """Raised when the public H3 deployment contract is incomplete."""


from omni_flow.utils.client.sync_http import open_response


def _validation_level(steps: int, *, allow_low_step_smoke: bool) -> str:
    if steps < 50:
        if not allow_low_step_smoke:
            raise H3ValidationError(
                "fewer than 50 sigma points is a structural smoke run, not a "
                "quality validation; pass --allow-low-step-smoke explicitly"
            )
        return "structural_smoke_not_for_quality"
    return "quality_candidate_requires_semantic_review"


def _decode_response_value(value: Any) -> dict[str, Any] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if isinstance(value, dict):
        if value.get("status") == "completed" and isinstance(value.get("path"), str):
            return value
        for nested in value.values():
            decoded = _decode_response_value(nested)
            if decoded is not None:
                return decoded
    if isinstance(value, list):
        for nested in value:
            decoded = _decode_response_value(nested)
            if decoded is not None:
                return decoded
    return None


def submit(url: str, payload: dict[str, object]) -> tuple[dict[str, Any], float]:
    request = (url, graph_envelope_to_chat(payload, url))
    terminal: dict[str, Any] | None = None
    finish_count = 0
    with open_response(*request, timeout=24 * 3600) as response:
        if response.status != 200:
            raise H3ValidationError(f"HTTP status is {response.status}, expected 200")
        for line_number, raw in enumerate(iter_native_frames(response), start=1):
            if not raw.strip():
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise H3ValidationError(
                    f"NDJSON line {line_number} is invalid JSON"
                ) from exc
            if not isinstance(event, dict) or event.get("kind") not in {
                "wait",
                "finish",
                "error",
            }:
                raise H3ValidationError(f"invalid NDJSON event at line {line_number}")
            if finish_count:
                raise H3ValidationError("finish must be the last NDJSON event")
            if event["kind"] == "error":
                raise H3ValidationError(f"graph returned error: {event.get('data')!r}")
            candidate = _decode_response_value(event.get("data"))
            if candidate is not None:
                terminal = candidate
            if event["kind"] == "finish":
                finish_count += 1
    elapsed = response.elapsed_ms / 1000
    if finish_count != 1:
        raise H3ValidationError(f"expected one finish event, got {finish_count}")
    if terminal is None:
        raise H3ValidationError("graph returned no completed media response")
    return terminal, elapsed


def inspect_mp4(
    path: str | Path,
    *,
    expected_width: int | None = None,
    expected_height: int | None = None,
    expected_fps: float = 24.0,
    expected_sample_rate: int = 32_000,
) -> dict[str, Any]:
    try:
        import av
    except ImportError as exc:  # pragma: no cover - deployment dependency
        raise H3ValidationError("MP4 validation requires PyAV") from exc

    media = Path(path).expanduser().resolve(strict=True)
    if media.stat().st_size <= 0:
        raise H3ValidationError("output MP4 is empty")
    with av.open(str(media)) as container:
        video_streams = list(container.streams.video)
        audio_streams = list(container.streams.audio)
        if len(video_streams) != 1 or len(audio_streams) != 1:
            raise H3ValidationError(
                f"expected one video and one audio stream, got "
                f"{len(video_streams)}/{len(audio_streams)}"
            )
        video_stream = video_streams[0]
        audio_stream = audio_streams[0]
        width = int(video_stream.codec_context.width)
        height = int(video_stream.codec_context.height)
        fps = float(video_stream.average_rate or 0)
        sample_rate = int(audio_stream.codec_context.sample_rate)
        if expected_width is not None and width != expected_width:
            raise H3ValidationError(f"video width {width} != {expected_width}")
        if expected_height is not None and height != expected_height:
            raise H3ValidationError(f"video height {height} != {expected_height}")
        if not math.isclose(fps, expected_fps, abs_tol=0.01):
            raise H3ValidationError(f"video fps {fps} != {expected_fps}")
        if sample_rate != expected_sample_rate:
            raise H3ValidationError(
                f"audio sample rate {sample_rate} != {expected_sample_rate}"
            )

        frames: list[np.ndarray] = []
        audio_samples = 0
        for packet in container.demux():
            for frame in packet.decode():
                if packet.stream.type == "video":
                    frames.append(frame.to_ndarray(format="rgb24"))
                elif packet.stream.type == "audio":
                    audio_samples += int(frame.samples)
    if not frames:
        raise H3ValidationError("video stream decoded no frames")
    stack = np.stack(frames).astype(np.float32)
    if not np.isfinite(stack).all():
        raise H3ValidationError("decoded video contains non-finite values")
    frame_std = stack.reshape(stack.shape[0], -1).std(axis=1)
    temporal_mae = (
        np.abs(np.diff(stack, axis=0)).mean(axis=(1, 2, 3))
        if len(stack) > 1
        else np.zeros(1, dtype=np.float32)
    )
    if float(frame_std.mean()) < 2.0:
        raise H3ValidationError("decoded video is nearly constant")
    if audio_samples <= 0:
        raise H3ValidationError("audio stream decoded no samples")
    return {
        "path": str(media),
        "bytes": media.stat().st_size,
        "video_codec": video_stream.codec_context.name,
        "audio_codec": audio_stream.codec_context.name,
        "width": width,
        "height": height,
        "fps": fps,
        "frames": len(frames),
        "audio_sample_rate": sample_rate,
        "audio_samples_decoded": audio_samples,
        "frame_std_mean": float(frame_std.mean()),
        "frame_std_min": float(frame_std.min()),
        "temporal_mae_mean": float(temporal_mae.mean()),
        "temporal_mae_max": float(temporal_mae.max()),
    }


def _normalize_transcript(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold(), flags=re.UNICODE))


def inspect_speech(
    path: str | Path,
    *,
    model_path: str | Path,
    device: str = "cuda:0",
    language: str = "en",
    expected_transcript: str | None = None,
    max_duration_seconds: float | None = None,
    max_start_seconds: float | None = None,
) -> dict[str, Any]:
    """Transcribe generated audio and validate word-token timing.

    Whisper's segment timestamps often include leading or trailing ambience.
    Token-alignment timestamps are used here so a quiet lead-in is not
    misreported as slow speech.
    """

    try:
        import av
        import torch
        from transformers import AutoProcessor, WhisperForConditionalGeneration
    except ImportError as exc:  # pragma: no cover - deployment dependency
        raise H3ValidationError(
            "speech validation requires PyAV, PyTorch and transformers"
        ) from exc

    media = Path(path).expanduser().resolve(strict=True)
    samples: list[np.ndarray] = []
    with av.open(str(media)) as container:
        if len(container.streams.audio) != 1:
            raise H3ValidationError("speech validation requires one audio stream")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16_000)
        for frame in container.decode(audio=0):
            for converted in resampler.resample(frame):
                samples.append(converted.to_ndarray().reshape(-1).astype(np.float32))
        for converted in resampler.resample(None):
            samples.append(converted.to_ndarray().reshape(-1).astype(np.float32))
    if not samples:
        raise H3ValidationError("speech validation decoded no audio samples")
    waveform = np.concatenate(samples)

    target_device = torch.device(device)
    dtype = torch.float16 if target_device.type == "cuda" else torch.float32
    checkpoint = Path(model_path).expanduser().resolve(strict=True)
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = (
        WhisperForConditionalGeneration.from_pretrained(
            checkpoint,
            local_files_only=True,
            torch_dtype=dtype,
        )
        .eval()
        .to(target_device)
    )
    inputs = processor(
        waveform,
        sampling_rate=16_000,
        return_tensors="pt",
        return_attention_mask=True,
    )
    with torch.inference_mode():
        generated = model.generate(
            inputs.input_features.to(target_device, dtype=dtype),
            attention_mask=inputs.attention_mask.to(target_device),
            task="transcribe",
            language=language,
            return_timestamps=True,
            return_token_timestamps=True,
            max_new_tokens=128,
        )
    sequence = generated["sequences"][0].detach().cpu().tolist()
    timestamps = generated["token_timestamps"][0].detach().cpu().tolist()
    transcript = processor.tokenizer.decode(sequence, skip_special_tokens=True).strip()
    special_ids = set(processor.tokenizer.all_special_ids)
    aligned = []
    for token_id, timestamp in zip(sequence, timestamps):
        piece = processor.tokenizer.decode([token_id])
        if token_id not in special_ids and piece.strip():
            aligned.append((piece, float(timestamp)))
    if not aligned:
        raise H3ValidationError("Whisper found no aligned speech tokens")
    speech_start = aligned[0][1]
    speech_end = aligned[-1][1]
    speech_duration = max(0.0, speech_end - speech_start)
    normalized = _normalize_transcript(transcript)
    expected_normalized = (
        _normalize_transcript(expected_transcript)
        if expected_transcript is not None
        else None
    )
    checks = {
        "transcript": expected_normalized is None or normalized == expected_normalized,
        "max_duration": max_duration_seconds is None
        or speech_duration <= max_duration_seconds,
        "max_start": max_start_seconds is None or speech_start <= max_start_seconds,
    }
    return {
        "passed": all(checks.values()),
        "transcript": transcript,
        "normalized_transcript": normalized,
        "expected_transcript": expected_transcript,
        "speech_start_seconds": speech_start,
        "speech_end_seconds": speech_end,
        "speech_duration_seconds": speech_duration,
        "checks": checks,
    }


def _performance(response: dict[str, Any], e2e_seconds: float) -> dict[str, Any]:
    raw = response.get("step_ns")
    step_ms = (
        [float(value) / 1_000_000 for value in raw] if isinstance(raw, list) else []
    )
    return {
        "e2e_seconds": e2e_seconds,
        "denoise_forwards": len(step_ms),
        "denoise_seconds": sum(step_ms) / 1_000 if step_ms else None,
        "step_ms_mean": statistics.fmean(step_ms) if step_ms else None,
        "step_ms_p50": statistics.median(step_ms) if step_ms else None,
        "step_ms_max": max(step_ms) if step_ms else None,
        "condition_prepare_seconds": _ns_seconds(response.get("condition_prepare_ns")),
        "condition_refine_seconds": _ns_seconds(response.get("condition_refine_ns")),
        "condition_refine_reuses": response.get("condition_refine_reuses"),
        "static_prepare_seconds": _ns_seconds(response.get("static_prepare_ns")),
        "static_prepare_reuses": response.get("static_prepare_reuses"),
        "cache_dit_skip_steps": response.get("cache_dit_skip_steps"),
        "cache_dit_refresh_steps": response.get("cache_dit_refresh_steps"),
        "cache_dit_resident_bytes": response.get("cache_dit_resident_bytes"),
        "tensor_parallel_size": response.get("tensor_parallel_size"),
        "sequence_parallel_size": response.get("sequence_parallel_size"),
        "attention_backend": response.get("attention_backend"),
        "resolved_attention_backend": response.get("resolved_attention_backend"),
        "compile_mode": response.get("compile_mode"),
        "max_model_batch_rows": response.get("max_model_batch_rows"),
        "max_batch_total_tokens": response.get("max_batch_total_tokens"),
        "batch_wait_ms": response.get("batch_wait_ms"),
        "step_batch_dispatched_batches_total": response.get(
            "step_batch_dispatched_batches_total"
        ),
        "step_batch_dispatched_rows_total": response.get(
            "step_batch_dispatched_rows_total"
        ),
        "denoise_peak_measurement": response.get("denoise_peak_measurement"),
        "decode_seconds": _ns_seconds(response.get("decode_ns")),
        "decode_parallel": response.get("decode_parallel"),
        "mux_seconds": _ns_seconds(response.get("mux_ns")),
        "current_tokens": response.get("current_tokens"),
        "text_rows": response.get("text_rows"),
        "video_condition_rows": response.get("video_condition_rows"),
        "audio_condition_rows": response.get("audio_condition_rows"),
        "denoise_baseline_allocated_bytes": response.get(
            "denoise_baseline_allocated_bytes"
        ),
        "denoise_peak_allocated_bytes": response.get("denoise_peak_allocated_bytes"),
        "denoise_peak_incremental_bytes": response.get(
            "denoise_peak_incremental_bytes"
        ),
        "condition_cache_hit": response.get("condition_cache_hit"),
        "condition_cache_resident_bytes": response.get(
            "condition_cache_resident_bytes"
        ),
        "reference_cache_hit": response.get("reference_cache_hit"),
        "reference_cache_resident_bytes": response.get(
            "reference_cache_resident_bytes"
        ),
    }


def _ns_seconds(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) / 1_000_000_000


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8181/v1/chat/completions")
    parser.add_argument("--inspect-only", type=Path)
    parser.add_argument("--task", choices=("t2va", "fl2va", "ref2va"), default="t2va")
    parser.add_argument("--prompt", default="A red panda plays a tiny piano.")
    parser.add_argument(
        "--prompt-file",
        type=Path,
        help="UTF-8 prompt file; overrides --prompt",
    )
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--video", action="append", default=[])
    parser.add_argument("--audio", action="append", default=[])
    parser.add_argument(
        "--reference",
        action="append",
        default=[],
        metavar="TYPE=URI",
        help="ordered Ref2VA reference; TYPE is image, video, or audio",
    )
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument(
        "--allow-low-step-smoke",
        action="store_true",
        help="allow <50 sigma points for plumbing/performance only; output is not quality-valid",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-path", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--asr-model",
        type=Path,
        help="optional local Whisper checkpoint for transcript/timing validation",
    )
    parser.add_argument("--asr-device", default="cuda:0")
    parser.add_argument("--asr-language", default="en")
    parser.add_argument("--expected-transcript")
    parser.add_argument("--max-speech-duration", type=float)
    parser.add_argument("--max-speech-start", type=float)
    args = parser.parse_args()

    terminal: dict[str, Any] = {}
    elapsed = 0.0
    validation_level = (
        "inspect_only_unknown_sampling_quality"
        if args.inspect_only is not None
        else _validation_level(
            args.steps, allow_low_step_smoke=args.allow_low_step_smoke
        )
    )
    if args.inspect_only is not None:
        media_path = args.inspect_only
    else:
        output = args.output_path or Path("output") / f"h3-{uuid.uuid4().hex}.mp4"
        references: list[tuple[str, str]] = []
        for value in args.reference:
            if "=" not in value:
                parser.error("--reference must use TYPE=URI")
            kind, uri = value.split("=", 1)
            if kind not in {"image", "video", "audio"} or not uri:
                parser.error("--reference TYPE must be image, video, or audio")
            references.append((kind, uri))
        prompt = (
            args.prompt_file.expanduser().read_text(encoding="utf-8")
            if args.prompt_file is not None
            else args.prompt
        )
        payload = build_payload(
            task=args.task,
            prompt=prompt,
            images=args.image,
            videos=args.video,
            audios=args.audio,
            references=references,
            duration=args.duration,
            height=args.height,
            width=args.width,
            steps=args.steps,
            seed=args.seed,
            output_path=str(output),
        )
        terminal, elapsed = submit(args.url, payload)
        media_path = Path(terminal["path"])
    media = inspect_mp4(
        media_path,
        expected_width=args.width,
        expected_height=args.height,
    )
    speech_constraints = (
        args.expected_transcript is not None
        or args.max_speech_duration is not None
        or args.max_speech_start is not None
    )
    if speech_constraints and args.asr_model is None:
        parser.error("speech constraints require --asr-model")
    speech = (
        inspect_speech(
            media_path,
            model_path=args.asr_model,
            device=args.asr_device,
            language=args.asr_language,
            expected_transcript=args.expected_transcript,
            max_duration_seconds=args.max_speech_duration,
            max_start_seconds=args.max_speech_start,
        )
        if args.asr_model is not None
        else None
    )
    passed = speech is None or bool(speech["passed"])
    report = {
        "schema_version": "1.0",
        "passed": passed,
        "structural_passed": True,
        "quality_eligible": validation_level.startswith("quality_candidate"),
        "validation_level": validation_level,
        "task": args.task,
        "media": media,
        "performance": _performance(terminal, elapsed),
        "response": terminal,
        "speech": speech,
        "semantic_review_required": True,
    }
    encoded = json.dumps(report, indent=2, sort_keys=True)
    if args.report is not None:
        target = args.report.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
