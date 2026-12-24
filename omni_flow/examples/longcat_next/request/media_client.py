#!/usr/bin/env python3
"""Strict LongCat-Next image/TTS request client and metrics reporter."""

from __future__ import annotations


import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import argparse
import base64
import json
import os
import tempfile
import wave
from typing import Any


from omni_flow.utils.client.tokens import completion_tokens


from omni_flow.utils.client.sync_http import open_response


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def find_media_url(value: Any, kind: str) -> str | None:
    keys = ("image_url",) if kind == "image" else ("audio_url",)
    if isinstance(value, dict):
        for key in keys:
            candidate = value.get(key)
            if isinstance(candidate, dict):
                candidate = candidate.get("url")
            if isinstance(candidate, str) and candidate.strip():
                return candidate
        for candidate in value.values():
            selected = find_media_url(candidate, kind)
            if selected:
                return selected
    elif isinstance(value, list):
        for candidate in value:
            selected = find_media_url(candidate, kind)
            if selected:
                return selected
    return None


def openai_payload(native: dict[str, Any], media_kind: str) -> dict[str, Any]:
    """Translate the release fixture to LongCat's public OpenAI contract."""

    request = native["input_params"]["input_request"]
    meta = native.get("meta") or {}
    return {
        "model": (
            "longcat-next-image" if media_kind == "image" else "longcat-next-speech"
        ),
        "messages": request["messages"],
        "sampling_params": request.get("sampling_params", {}),
        "input_extra_infos": request.get("input_extra_infos", {}),
        "metadata": {"session_id": meta.get("session_id")},
        "timeout": native.get("timeout", 600),
        "stream": False,
    }


def write_data_url(url: str, destination: Path) -> None:
    if not url.startswith("data:") or ";base64," not in url:
        raise ValueError("OpenAI media response must contain a base64 data URL")
    encoded = url.split(",", 1)[1]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(base64.b64decode(encoded, validate=True))


def validate_media(path: Path, kind: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"LongCat-Next {kind} output is missing: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError(f"LongCat-Next {kind} output is empty: {path}")
    if kind == "image":
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError(f"LongCat-Next image has invalid size: {width}x{height}")
        return {"media_bytes": size, "width": width, "height": height}
    if kind == "audio":
        try:
            with wave.open(str(path), "rb") as audio:
                frames = audio.getnframes()
                sample_rate = audio.getframerate()
                channels = audio.getnchannels()
        except (wave.Error, EOFError):
            import soundfile as soundfile

            info = soundfile.info(str(path))
            frames = int(info.frames)
            sample_rate = int(info.samplerate)
            channels = int(info.channels)
        if frames <= 0 or sample_rate <= 0 or channels <= 0:
            raise ValueError(f"LongCat-Next audio has invalid stream metadata: {path}")
        return {
            "media_bytes": size,
            "audio_duration_s": frames / sample_rate,
            "sample_rate_hz": sample_rate,
            "channels": channels,
        }
    raise ValueError(f"unsupported media kind: {kind}")


def send(
    *,
    url: str,
    payload: dict[str, Any],
    media_kind: str,
    output_media: Path | None,
) -> dict[str, Any]:
    request = (url, openai_payload(payload, media_kind))
    with open_response(*request) as response:
        body = response.read()

    elapsed_ms = response.elapsed_ms
    completion = json.loads(body)
    if "error" in completion:
        error = completion["error"]
        raise RuntimeError(error.get("message", error) if isinstance(error, dict) else error)
    media_url = find_media_url(completion, media_kind)
    if not media_url:
        raise RuntimeError(f"generation finished without OpenAI {media_kind} content")
    if output_media is None:
        suffix = ".png" if media_kind == "image" else ".wav"
        fd, temporary = tempfile.mkstemp(prefix="longcat-next-", suffix=suffix)
        os.close(fd)
        destination = Path(temporary)
    else:
        destination = output_media.expanduser().absolute()
    write_data_url(media_url, destination)

    media = validate_media(destination, media_kind)
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "passed": True,
        "media_kind": media_kind,
        "output_media": str(destination),
        "e2e_ms": elapsed_ms,
        # This nonstream protocol exposes one completed media response.
        "first_output_ms": response.first_output_ms,
        **media,
    }
    tokens = completion_tokens(completion.get("usage"))
    if tokens is not None:
        report["output_tokens"] = tokens
    if media_kind == "audio":
        duration = float(report["audio_duration_s"])
        report["audio_rtf"] = elapsed_ms / 1000 / duration
    return report


def evaluate_exported(row, path, exported):
    if row["error"]:
        raise ValueError(row["error"])
    completion = json.loads(base64.b64decode(row["events"][0]["data_base64"]))
    if "error" in completion:
        raise ValueError(str(completion["error"]))
    kind = exported["media_kind"]
    url = find_media_url(completion, kind)
    if not url:
        raise ValueError(f"generation finished without {kind} content")
    destination = Path(exported["output_media"]) if exported["output_media"] else path / ("generated.png" if kind == "image" else "audio.wav")
    write_data_url(url, destination)
    media = validate_media(destination, kind)
    elapsed = (row["drained_ns"]-row["start_ns"])/1e6
    report = dict(schema_version="1.0", passed=True, media_kind=kind, output_media=str(destination), e2e_ms=elapsed, **media)
    report["first_output_ms"] = (row["events"][0]["observed_ns"]-row["start_ns"])/1e6
    # Nonstream media exposes completion only; do not fabricate a token TTFT.
    tokens = completion_tokens(completion.get("usage"))
    if tokens is not None:
        report["output_tokens"] = tokens
    if kind == "audio":
        report["audio_rtf"] = elapsed/1000/float(report["audio_duration_s"])
    if exported["result_json"]:
        atomic_write_json(Path(exported["result_json"]), report)
    return dict(report, ok=True, error="")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get(
        "OMNI_CI_SERVICE_ENDPOINT", "http://127.0.0.1:8181/v1/chat/completions"
    ))
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--media-kind", choices=("image", "audio"), required=True)
    parser.add_argument("--output-media", type=Path)
    parser.add_argument("--result-json", type=Path)
    parser.add_argument("--export-plan", type=Path)
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.payload.read_text(encoding="utf-8"))
        if args.export_plan:
            atomic_write_json(args.export_plan, dict(export_contract="wire-request-v1", url=args.url,
                payload=openai_payload(payload, args.media_kind), framing="json", media_kind=args.media_kind,
                output_media=str(args.output_media) if args.output_media else None,
                result_json=str(args.result_json) if args.result_json else None))
            return 0
        report = send(
            url=args.url,
            payload=payload,
            media_kind=args.media_kind,
            output_media=args.output_media,
        )
    except Exception as error:
        report = {
            "schema_version": "1.0",
            "passed": False,
            "media_kind": args.media_kind,
            "error": f"{type(error).__name__}: {error}",
        }
        if args.result_json:
            atomic_write_json(args.result_json, report)
        print(report["error"], file=sys.stderr)
        return 1
    if args.result_json:
        atomic_write_json(args.result_json, report)
    # command_stress consumes an auditable subprocess protocol independently
    # of the public HTTP protocol. Emit one terminal record after the OpenAI
    # response has been decoded and persisted.
    print(
        json.dumps(
            {"kind": "finish", "data": report},
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
