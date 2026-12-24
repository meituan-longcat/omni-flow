#!/usr/bin/env python3
"""Strict one-shot OpenAI multimodal client for functional and load CI cases."""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import uuid
import wave
from pathlib import Path

try:
    from omni_flow.ci.benchmark.prompt_catalog import (
        select_prompt,
        select_reference,
        write_prompt_record,
        write_reference_record,
    )
except ModuleNotFoundError:
    import sys

    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.ci.benchmark.prompt_catalog import (  # type: ignore[no-redef]
        select_prompt,
        select_reference,
        write_prompt_record,
        write_reference_record,
    )


from omni_flow.ci.benchmark.audio_timing import AudioChunkTiming


def data_url(configured: str) -> str:
    path = Path(configured).expanduser().resolve(strict=True)
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def build_content(
    prompt: str,
    *,
    image: str | None = None,
    audio: str | None = None,
    video: str | None = None,
) -> list[dict]:
    content: list[dict] = []
    for kind, configured in (("image", image), ("audio", audio), ("video", video)):
        if configured:
            content.append({
                "type": f"{kind}_url",
                f"{kind}_url": {"url": data_url(configured)},
            })
    content.append({"type": "text", "text": prompt})
    return content


def validate_wav(encoded: str, output: Path) -> dict:
    raw = base64.b64decode(encoded, validate=True)
    return write_wav(raw, output)


def write_wav(raw: bytes, output: Path) -> dict:
    if not raw.startswith(b"RIFF") or raw[8:12] != b"WAVE":
        raise ValueError("response audio is not a RIFF/WAVE payload")
    with wave.open(io.BytesIO(raw), "rb") as source:
        frames = source.getnframes()
        rate = source.getframerate()
        channels = source.getnchannels()
    if frames <= 0 or rate <= 0:
        raise ValueError("response WAV is empty")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(raw)
    return {
        "path": str(output),
        "bytes": len(raw),
        "frames": frames,
        "sample_rate": rate,
        "channels": channels,
        "duration_s": frames / rate,
    }


def read_audio_stream(response, *, started: float, clock) -> dict:
    """Decode captured PCM events using caller-supplied native arrival times.

    This offline parser owns no clock or transport. Chunk spacing is separate
    from token TPOT; text events do not start the audio timeline.
    """
    texts, pcm_parts = [], []
    audio_timing = AudioChunkTiming()
    audio_format = None
    finished = done = False
    event_lines = []
    first_text_ms = None
    for raw in response:
        received_ms = (clock() - started) * 1000
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            event_lines.append(line[5:].lstrip())
            continue
        if line or not event_lines:
            continue
        data = "\n".join(event_lines)
        event_lines.clear()
        if data == "[DONE]":
            done = True
            break
        event = json.loads(data)
        if event.get("error"):
            raise ValueError(f"stream error: {event['error']}")
        choices = event.get("choices", [])
        if not choices:
            continue  # optional usage frame
        if finished:
            raise ValueError("received output after stream finish")
        choice = choices[0]
        delta = choice.get("delta") or {}
        if delta.get("content"):
            if first_text_ms is None:
                first_text_ms = received_ms
            texts.append(delta["content"])
        audio = delta.get("audio") or {}
        if audio.get("data"):
            pcm = base64.b64decode(audio["data"], validate=True)
            if pcm:
                fmt = (audio.get("format"), int(audio.get("sample_rate", 0)),
                       int(audio.get("channels", 0)), int(audio.get("bit_depth", 0)))
                if fmt[0] != "pcm_s16le" or fmt[1] <= 0 or fmt[2] <= 0 or fmt[3] != 16:
                    raise ValueError(f"unsupported streaming audio format: {fmt}")
                if audio_format is not None and fmt != audio_format:
                    raise ValueError("streaming audio format changed")
                audio_format = fmt
                frame_bytes = fmt[2] * 2
                if len(pcm) % frame_bytes:
                    raise ValueError("streaming PCM contains an incomplete sample frame")
                frames = len(pcm) // frame_bytes
                audio_timing.record(received_ms, frames, fmt[1])
                pcm_parts.append(pcm)
        if choice.get("finish_reason") is not None:
            finished = True
    if not done or not finished:
        raise ValueError("audio stream ended without finish and [DONE]")
    timing = {
        **audio_timing.summary(),
        "request_started_at_monotonic_ms": started * 1000,
        "first_text_received_ms": first_text_ms,
    }
    return {"text": "".join(texts), "pcm": b"".join(pcm_parts),
            "format": audio_format, "timing": timing}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8184/v1/chat/completions")
    parser.add_argument("--model", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    prompt_source = parser.add_mutually_exclusive_group(required=True)
    prompt_source.add_argument("--prompt")
    prompt_source.add_argument("--prompt-catalog")
    parser.add_argument("--reference-catalog")
    parser.add_argument("--reference-from-output-text", action="store_true",
                        help="Retain generated text for synthesis alignment judging")
    parser.add_argument("--image")
    parser.add_argument("--audio")
    parser.add_argument("--video")
    parser.add_argument("--output-audio", type=Path)
    parser.add_argument("--session-id")
    parser.add_argument("--voice", default="Ethan")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=660)
    parser.add_argument("--stream", action="store_true", help="Collect audio TTFT and per-chunk arrival timing over SSE")
    parser.add_argument("--input-extra-infos", type=json.loads, default={}, help="JSON model controls passed through the existing request protocol")
    args = parser.parse_args(argv)
    if not isinstance(args.input_extra_infos, dict):
        parser.error("--input-extra-infos must be a JSON object")
    if args.reference_catalog and not args.prompt_catalog:
        parser.error("--reference-catalog requires --prompt-catalog")
    if args.reference_from_output_text and args.reference_catalog:
        parser.error("output-text reference and reference catalog are mutually exclusive")
    return args


def build_request(args, *, request_id=None):
    prompt = (
        select_prompt(args.prompt_catalog, request_id=request_id)
        if args.prompt_catalog
        else str(args.prompt)
    )
    reference = (
        select_reference(args.reference_catalog, request_id=request_id) if args.reference_catalog else None
    )
    payload = {
        "model": args.model,
        "session_id": args.session_id or f"omni-ci-{uuid.uuid4().hex}",
        "messages": [{
            "role": "user",
            "content": build_content(
                prompt, image=args.image, audio=args.audio, video=args.video
            ),
        }],
        "modalities": ["text", "audio"] if args.output_audio else ["text"],
        "voice": args.voice,
        "stream": args.stream,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "timeout": args.timeout,
        "input_extra_infos": args.input_extra_infos,
    }
    return payload, prompt, reference


def prepare_native(options, requests, warmup, *, directory):
    from omni_flow.utils.client import batch as native_client
    from omni_flow.ci.benchmark.audio_native import analyze_audio_stream
    from omni_flow.ci.benchmark.native_benchmark import Prepared, rebase_artifact_path, template_row_id
    from omni_flow.ci.benchmark.native_command import input_cases
    bound, specs = {}, {"requests": [], "warmup": []}
    for identity, path, argv in input_cases(options, requests, warmup, directory):
        args = parse_args(argv)
        payload, prompt, reference = build_request(args, request_id=identity.rsplit("-", 1)[1])
        spec = native_client.http_spec(args.url, payload)
        if not args.stream:
            spec.update(framing="json", terminal=None, output_json_pointers=["/choices/0/message/content"])
        specs["warmup" if identity.startswith("warmup-") else "requests"].append(spec)
        bound[identity] = args, prompt, reference
    def evaluate(row, path):
        args, prompt, reference = bound[template_row_id(row)]
        if row["error"]:
            raise ValueError(row["error"])
        value = analyze_audio_stream(row) if args.stream else json.loads(base64.b64decode(row["events"][0]["data_base64"]))
        message = {"content": value["text"]} if args.stream else value["choices"][0]["message"]
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("response contains no generated text")
        report = {"text": text.strip(), "audio": None}
        if args.output_audio:
            output_audio = rebase_artifact_path(args.output_audio, directory, row, path)
            if args.stream:
                if not value["pcm"] or value["format"] is None:
                    raise ValueError("response contains no generated audio")
                wav = io.BytesIO()
                with wave.open(wav, "wb") as destination:
                    destination.setnchannels(value["format"][2])
                    destination.setsampwidth(2)
                    destination.setframerate(value["format"][1])
                    destination.writeframes(value["pcm"])
                report["audio"] = write_wav(wav.getvalue(), output_audio)
                timing_path = output_audio.with_suffix(".timing.json")
                timing_path.write_text(json.dumps(value["timing"], indent=2)+"\n")
                report["audio_timing"] = dict(value["timing"], path=str(timing_path))
            else:
                encoded = (message.get("audio") or {}).get("data")
                if not isinstance(encoded, str) or not encoded:
                    raise ValueError("response contains no generated audio")
                report["audio"] = validate_wav(encoded, output_audio)
            if args.prompt_catalog:
                write_prompt_record(output_audio, prompt)
            if args.reference_from_output_text:
                write_reference_record(output_audio, text.strip())
            elif reference:
                write_reference_record(output_audio, reference)
        return dict(report, ok=True, passed=True, error="")
    return Prepared(specs["requests"], specs["warmup"], evaluate)


def main(argv=None):
    from omni_flow.utils.client import batch as native_client
    from omni_flow.ci.benchmark.native_benchmark import execute_prepared
    import tempfile
    argv=list(sys.argv[1:] if argv is None else argv)
    args=parse_args(argv)
    directory=native_client.invocation_directory(args.output_audio.with_suffix(".native").resolve()) if args.output_audio else Path(tempfile.mkdtemp(prefix="omni-multimodal-native-"))
    prepared=prepare_native({"argv":[sys.executable,__file__,*argv]},1,0,directory=directory)
    try:
        raw=execute_prepared(prepared,concurrency=1,warmup_concurrency=1,timeout_s=args.timeout,directory=directory)
        if not raw["requests"]: raise RuntimeError(f"native request did not start: {raw['errors']}")
        result=prepared.evaluate(raw["requests"][0],directory)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return 0 if raw["passed"] and result["passed"] else 1
    finally:
        prepared.close()


if __name__ == "__main__":
    raise SystemExit(main())
