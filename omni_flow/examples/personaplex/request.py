#!/usr/bin/env python3
"""Paced full-duplex PCM client for the OmniFlow PersonaPlex example."""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
import sys
import uuid
import wave
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np
import soundfile as sf

try:
    from omni_flow.utils.audio_metadata import (
        WavMetadataError,
        wav_duration_seconds,
    )
    from omni_flow.examples.personaplex.role_impl.protocol import (
        FRAME_SAMPLES,
        SAMPLE_RATE,
    )
    from omni_flow.examples.personaplex.role_impl.audio_io import (
        resample_linear,
    )
    from omni_flow.ci.benchmark.prompt_catalog import (
        select_prompt,
        select_reference,
        write_prompt_record,
        write_reference_record,
    )
except ModuleNotFoundError:
    # Keep the executable script usable from outside the repository checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from omni_flow.utils.audio_metadata import (  # type: ignore[no-redef]
        WavMetadataError,
        wav_duration_seconds,
    )
    from omni_flow.examples.personaplex.role_impl.protocol import (  # type: ignore[no-redef]
        FRAME_SAMPLES,
        SAMPLE_RATE,
    )
    from omni_flow.examples.personaplex.role_impl.audio_io import (  # type: ignore[no-redef]
        resample_linear,
    )
    from omni_flow.ci.benchmark.prompt_catalog import (  # type: ignore[no-redef]
        select_prompt,
        select_reference,
        write_prompt_record,
        write_reference_record,
    )


from omni_flow.ci.benchmark.audio_timing import AudioChunkTiming


def read_pcm_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM/IEEE-float WAV and return contiguous mono float32 samples."""

    # Keep container validation aligned with the shared asset contract.  In
    # particular, stdlib ``wave`` rejects the fixture's IEEE-float format tag
    # before it can expose channel/rate metadata.
    try:
        wav_duration_seconds(path)
    except (OSError, WavMetadataError) as exc:
        raise ValueError(f"invalid or empty WAV file {path}: {exc}") from exc

    try:
        with sf.SoundFile(str(path), mode="r") as source:
            channels = int(source.channels)
            sample_rate = int(source.samplerate)
            frame_count = int(source.frames)
            if channels <= 0:
                raise ValueError(f"input WAV has no audio channels: {path}")
            if sample_rate <= 0:
                raise ValueError(f"input WAV has invalid sample rate: {path}")
            if frame_count <= 0:
                raise ValueError(f"input WAV contains no audio frames: {path}")
            decoded = source.read(
                frames=frame_count,
                dtype="float32",
                always_2d=True,
            )
    except sf.SoundFileRuntimeError as exc:
        raise ValueError(f"cannot decode WAV file {path}: {exc}") from exc

    if decoded.ndim != 2 or decoded.shape[1] != channels:
        raise ValueError(
            f"decoded WAV channel count changed: expected {channels}, "
            f"got shape {decoded.shape}: {path}"
        )
    if decoded.shape[0] != frame_count:
        raise ValueError(
            f"truncated WAV data in {path}: expected {frame_count} frames, "
            f"decoded {decoded.shape[0]}"
        )
    pcm = (
        decoded[:, 0]
        if channels == 1
        else decoded.mean(axis=1, dtype=np.float32)
    )
    pcm = np.ascontiguousarray(pcm, dtype=np.float32)
    if pcm.size == 0:
        raise ValueError(f"input WAV contains no audio samples: {path}")
    if not np.isfinite(pcm).all():
        raise ValueError(f"input WAV contains NaN or infinity: {path}")
    return pcm, sample_rate


def load_input(path: Path, *, input_format: str, strict_sample_rate: bool) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"input audio not found: {path}")
    resolved_format = input_format
    if resolved_format == "auto":
        resolved_format = "f32le" if path.suffix.lower() in {".f32", ".f32le"} else "wav"
    if resolved_format == "f32le":
        raw = path.read_bytes()
        if len(raw) % 4:
            raise ValueError("raw f32le input byte length must be divisible by four")
        pcm = np.frombuffer(raw, dtype="<f4").copy()
        sample_rate = SAMPLE_RATE
    else:
        pcm, sample_rate = read_pcm_wav(path)
    if pcm.ndim != 1:
        raise ValueError(f"input audio must be mono; got shape {pcm.shape}")
    if pcm.size == 0:
        raise ValueError("input audio is empty")
    if sample_rate <= 0:
        raise ValueError(f"input sample rate must be positive; got {sample_rate}")
    if not np.isfinite(pcm).all():
        raise ValueError("input contains NaN or infinity")
    if sample_rate != SAMPLE_RATE:
        if strict_sample_rate:
            raise ValueError(
                f"input sample rate must be {SAMPLE_RATE} Hz; got {sample_rate} Hz"
            )
        print(
            f"resampling input from {sample_rate} Hz to {SAMPLE_RATE} Hz",
            file=sys.stderr,
        )
        pcm = resample_linear(pcm, sample_rate, SAMPLE_RATE)
    if pcm.size == 0:
        raise ValueError("input audio is empty after resampling")
    return np.ascontiguousarray(np.clip(pcm, -1.0, 1.0), dtype=np.float32)


def websocket_url(base: str, *, session_id: str, generation_id: str) -> str:
    parsed = urlsplit(base)
    scheme = {"http": "ws", "https": "wss"}.get(parsed.scheme, parsed.scheme)
    if scheme not in {"ws", "wss"} or not parsed.netloc:
        raise ValueError(f"invalid WebSocket URL: {base!r}")
    path = parsed.path.rstrip("/") or "/v1/realtime"
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query.update(session_id=session_id, generation_id=generation_id)
    return urlunsplit((scheme, parsed.netloc, path, urlencode(query), ""))


def write_wav(path: Path, pcm: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(pcm16.tobytes())


def decode_audio_event(event: dict) -> np.ndarray:
    if event.get("format") != "pcm_f32le":
        raise RuntimeError(f"unsupported server audio format: {event.get('format')!r}")
    if int(event.get("sample_rate", 0)) != SAMPLE_RATE:
        raise RuntimeError(f"server changed sample rate: {event.get('sample_rate')!r}")
    try:
        raw = base64.b64decode(str(event.get("audio") or ""), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise RuntimeError("server returned invalid base64 audio") from exc
    if len(raw) % 4:
        raise RuntimeError("server returned truncated pcm_f32le audio")
    pcm = np.frombuffer(raw, dtype="<f4").copy()
    if not np.isfinite(pcm).all():
        raise RuntimeError("server returned non-finite audio")
    return pcm


def print_timing(timing: dict[str, Any], *, input_seconds: float) -> None:
    """Print only client-observed duplex milestones.

    Missing milestones are omitted instead of being represented by synthetic
    zeroes.  RTF is end-to-end wall time divided by the streamed input duration.
    """

    started = timing.get("request_started")
    finished = timing.get("request_finished")
    parts: list[str] = []

    def elapsed(label: str, key: str, origin: str = "request_started") -> None:
        value = timing.get(key)
        base = timing.get(origin)
        if isinstance(value, (int, float)) and isinstance(base, (int, float)):
            parts.append(f"{label}={max(0.0, float(value - base) * 1000):.1f}ms")

    elapsed("connect", "connected")
    elapsed("hello", "hello")
    elapsed("first_text", "first_text")
    elapsed("ttfa", "first_audio")
    elapsed("post_commit_drain", "flush_done", "committed")
    if (
        isinstance(started, (int, float))
        and isinstance(finished, (int, float))
    ):
        e2e_seconds = max(0.0, float(finished - started))
        parts.append(f"e2e={e2e_seconds * 1000:.1f}ms")
        if input_seconds > 0:
            parts.append(f"rtf={e2e_seconds / input_seconds:.2f}x")
    frames_done = timing.get("frames_done")
    frames_sent = timing.get("frames_sent")
    if isinstance(frames_done, int) and isinstance(frames_sent, int):
        parts.append(f"graph_frames={frames_done} input_frames={frames_sent}")
    if parts:
        print("timing: " + " ".join(parts), file=sys.stderr)


def result_payload(
    timing: dict[str, Any],
    *,
    input_samples: int,
    output_path: Path,
    passed: bool,
    error: str | None,
) -> dict[str, Any]:
    """Build metrics exclusively from observed timestamps and counters."""

    input_seconds = input_samples / SAMPLE_RATE
    output_samples = int(timing.get("output_audio_samples", 0))
    output_seconds = output_samples / SAMPLE_RATE
    metrics: dict[str, float | int] = {
        "input_audio_duration_s": float(input_seconds),
        "input_audio_samples": int(input_samples),
        "input_frames_sent": int(timing.get("frames_sent", 0)),
        "graph_frames_done": int(timing.get("frames_done", 0)),
        "output_audio_duration_s": float(output_seconds),
        "output_audio_samples": output_samples,
        "output_audio_frames": int(timing.get("output_audio_frames", 0)),
        "text_length_chars": int(timing.get("text_length_chars", 0)),
    }
    started = timing.get("request_started")
    finished = timing.get("request_finished")
    if isinstance(started, (int, float)) and isinstance(finished, (int, float)):
        e2e_ms = max(0.0, float(finished - started) * 1000)
        metrics["e2e_ms"] = e2e_ms
        if input_seconds > 0:
            metrics["audio_rtf"] = (e2e_ms / 1000) / input_seconds
    first_audio = timing.get("first_audio")
    if isinstance(started, (int, float)) and isinstance(first_audio, (int, float)):
        metrics["ttfa_ms"] = max(0.0, float(first_audio - started) * 1000)
    first_text = timing.get("first_text")
    if isinstance(started, (int, float)) and isinstance(first_text, (int, float)):
        metrics["first_text_ms"] = max(0.0, float(first_text - started) * 1000)
    committed = timing.get("committed")
    flush_done = timing.get("flush_done")
    if isinstance(committed, (int, float)) and isinstance(flush_done, (int, float)):
        metrics["post_commit_drain_ms"] = max(
            0.0, float(flush_done - committed) * 1000
        )
    generated_frames = int(timing.get("generated_frames_done", 0))
    first_generated_frame = timing.get("first_generated_frame_done")
    last_generated_frame = timing.get("last_generated_frame_done")
    if (
        generated_frames >= 2
        and isinstance(first_generated_frame, (int, float))
        and isinstance(last_generated_frame, (int, float))
    ):
        cadence_seconds = max(
            0.0, float(last_generated_frame - first_generated_frame)
        ) / (generated_frames - 1)
        metrics["observed_frame_period_ms"] = cadence_seconds * 1000
        if cadence_seconds > 0:
            metrics["observed_frame_rate_hz"] = 1.0 / cadence_seconds
    return {
        "schema_version": "1.0",
        "passed": passed,
        "error": error,
        "measurement_policy": {
            "clock": "time.perf_counter",
            "ttfa_origin": "request_started_before_websocket_connect",
            "ttfa_event": "first_nonempty_response_audio_delta",
            "e2e_end": "flush_completed_and_websocket_context_exited",
            "audio_rtf_denominator": "input_audio_duration_s_including_tail",
            "output_audio_frames": "nonempty_response_audio_delta_events",
            "observed_frame_cadence": (
                "client perf_counter interval between response.frame.done events "
                "whose operation is frame; includes transport and scheduling overhead"
            ),
        },
        "output": {
            "audio_path": str(output_path),
            "audio_written": bool(passed and output_path.is_file()),
            "sample_rate": SAMPLE_RATE,
        },
        "metrics": metrics,
        "audio_timing": {
            **timing.get("_audio_timing", AudioChunkTiming()).summary(),
            "clock": "time.perf_counter",
            "origin": "request_started_before_websocket_connect",
        },
    }


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()




def parse_args(argv: list[str] | None = None, *, request_id: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="input PCM WAV or raw f32le")
    parser.add_argument("--output", type=Path, default=Path("personaplex_reply.wav"))
    parser.add_argument(
        "--result-json",
        type=Path,
        help="atomically write observed request metrics on success or failure",
    )
    parser.add_argument("--url", default="ws://127.0.0.1:8181/v1/realtime")
    parser.add_argument("--persona", default="You are a helpful, natural spoken-dialogue assistant.")
    parser.add_argument("--persona-catalog")
    parser.add_argument("--reference-catalog")
    parser.add_argument(
        "--reference-from-output-text",
        action="store_true",
        help=(
            "write this request's generated text beside its output WAV as "
            "reference.txt for intelligibility evaluation"
        ),
    )
    parser.add_argument("--voice", default="NATF2.pt")
    parser.add_argument("--session-id")
    parser.add_argument("--generation-id")
    parser.add_argument("--input-format", choices=("auto", "wav", "f32le"), default="auto")
    parser.add_argument("--tail-seconds", type=float, default=5.0, help="silence streamed after the input so the agent can finish speaking")
    parser.add_argument("--strict-sample-rate", action="store_true")
    parser.add_argument("--connect-timeout", type=float, default=120.0)
    parser.add_argument("--request-timeout", type=float, default=1800.0)
    parser.add_argument(
        "--post-flush-grace",
        type=float,
        default=0.25,
        help=(
            "seconds to drain and validate server events after response.frame.done "
            "operation=flush (default: 0.25)"
        ),
    )
    parser.add_argument("--raw-events", action="store_true")
    parser.add_argument(
        "--require-text",
        action="store_true",
        help="fail when the realtime response contains no non-whitespace text",
    )
    pace = parser.add_mutually_exclusive_group()
    pace.add_argument("--pace", dest="pace", action="store_true", default=True, help="send frames on the real 80 ms clock (default)")
    pace.add_argument("--no-pace", dest="pace", action="store_false", help="send as quickly as backpressure permits")
    args = parser.parse_args(argv)
    if args.tail_seconds < 0:
        parser.error("--tail-seconds must be >= 0")
    if args.connect_timeout <= 0 or args.request_timeout <= 0:
        parser.error("timeouts must be > 0")
    if args.post_flush_grace < 0:
        parser.error("--post-flush-grace must be >= 0")
    if args.persona_catalog:
        if args.persona != "You are a helpful, natural spoken-dialogue assistant.":
            parser.error("--persona and --persona-catalog cannot be used together")
        try:
            args.persona = select_prompt(args.persona_catalog, request_id=request_id)
        except ValueError as error:
            parser.error(str(error))
    if args.reference_catalog:
        if args.reference_from_output_text:
            parser.error(
                "--reference-catalog and --reference-from-output-text cannot be used together"
            )
        if not args.persona_catalog:
            parser.error("--reference-catalog requires --persona-catalog")
        try:
            args.reference = select_reference(args.reference_catalog, request_id=request_id)
        except ValueError as error:
            parser.error(str(error))
    else:
        args.reference = None
    if args.reference_from_output_text and not args.require_text:
        parser.error("--reference-from-output-text requires --require-text")
    return args


def main(argv: list[str] | None = None) -> int:
    from omni_flow.utils.client import batch as native_client
    from omni_flow.ci.benchmark.native_benchmark import execute_prepared
    from omni_flow.examples.personaplex.native_benchmark import prepare
    argv=list(sys.argv[1:] if argv is None else argv)
    args=parse_args(argv)
    directory=native_client.invocation_directory(args.output.with_suffix(".native").resolve())
    prepared=prepare({"argv":[sys.executable,__file__,*argv]},1,0,directory=directory)
    try:
        raw=execute_prepared(prepared,concurrency=1,warmup_concurrency=1,timeout_s=args.request_timeout,directory=directory)
        if not raw["requests"]: raise RuntimeError(f"native session did not start: {raw['errors']}")
        result=prepared.evaluate(raw["requests"][0],directory)
        print(json.dumps(result,ensure_ascii=False))
        return 0 if raw["passed"] and result["passed"] else 1
    finally:
        prepared.close()


if __name__ == "__main__":
    raise SystemExit(main())
