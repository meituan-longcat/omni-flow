#!/usr/bin/env python3
"""Concurrent smoke/load client for OmniFlow ASR `/request` endpoints."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib.parse import unquote, urlparse
import uuid

import aiohttp

try:
    from omni_flow.compute_flow.audio_metadata import (
        WavMetadataError,
        wav_duration_seconds,
    )
    from omni_flow.compute_flow.entry.stream_protocol import (
        output_token_delta_count,
    )
    from omni_flow.examples.tools.asr_stream_protocol import (
        parse_frame,
        validate_frames,
    )
except ModuleNotFoundError:
    # Manifests intentionally execute this file by path.  Preserve that public
    # entry point without requiring callers to preconfigure PYTHONPATH.
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.audio_metadata import (
        WavMetadataError,
        wav_duration_seconds,
    )
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        output_token_delta_count,
    )
    from omni_flow.examples.tools.asr_stream_protocol import (
        parse_frame,
        validate_frames,
    )


def normalize_audio_url(value: str) -> str:
    if value.startswith(("file://", "http://", "https://", "data:")):
        return value
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")
    return path.as_uri()


def transcript_from_chunks(chunks: list[dict]) -> str:
    incremental = "".join(
        str((chunk.get("data") or {}).get("output_text") or "")
        for chunk in chunks
        if chunk.get("kind") == "wait" and isinstance(chunk.get("data"), dict)
    )
    for chunk in reversed(chunks):
        data = chunk.get("data")
        if chunk.get("kind") == "finish" and isinstance(data, dict):
            return str(data.get("full_output_text") or incremental)
    return incremental


def validate_chunks(chunks: list[dict]) -> None:
    """Fail closed on HTTP-200 protocol errors and incomplete streams."""

    validate_frames(chunks)


def output_token_count(chunks: list[dict]) -> int | None:
    finish = next(
        (chunk for chunk in reversed(chunks) if chunk.get("kind") == "finish"),
        None,
    )
    finish_data = finish.get("data") if isinstance(finish, dict) else None
    terminal_token_field = False
    if isinstance(finish_data, dict):
        for name in ("full_output_tokens", "output_tokens"):
            tokens = finish_data.get(name)
            if isinstance(tokens, list):
                terminal_token_field = True
                if tokens:
                    return len(tokens)
    token_lists = [
        data["output_tokens"]
        for chunk in chunks
        if isinstance((data := chunk.get("data")), dict)
        and isinstance(data.get("output_tokens"), list)
    ]
    if token_lists:
        return sum(map(len, token_lists))
    return 0 if terminal_token_field else None


def _output_frame_token_count(data: object) -> int:
    return output_token_delta_count(data, text_fallback=True)


def _stream_tpot_ms(
    output_events: list[tuple[float, int]], total_tokens: int | None
) -> float | None:
    """Compute TPOT over the observable decode window only."""

    if total_tokens is None or len(output_events) < 2:
        return None
    first_at_ms, first_batch_count = output_events[0]
    last_at_ms = output_events[-1][0]
    subsequent_tokens = total_tokens - first_batch_count
    if subsequent_tokens <= 0 or last_at_ms <= first_at_ms:
        return None
    return (last_at_ms - first_at_ms) / subsequent_tokens


def audio_duration_seconds(value: str) -> float | None:
    parsed = urlparse(value)
    if parsed.scheme not in {"", "file"}:
        return None
    path = Path(unquote(parsed.path) if parsed.scheme == "file" else value).expanduser()
    try:
        return wav_duration_seconds(path)
    except (OSError, WavMetadataError):
        return None


async def one_request(session, url, audio, language, timeout, audio_duration_s):
    session_id = f"asr-{uuid.uuid4().hex}"
    body = {
        "name": "send_request",
        "meta": {"session_id": session_id},
        "timeout": timeout,
        "input_params": {
            "input_request": {
                "messages": [{
                    "role": "user",
                    "content": [{"type": "audio_url", "audio_url": {"url": audio}}],
                }],
                "language": language,
                "sampling_params": {"temperature": 0.0, "max_new_tokens": 256},
                "input_extra_infos": {},
            }
        },
    }
    started = time.perf_counter()
    chunks = []
    output_events: list[tuple[float, int]] = []
    async with session.post(url, json=body) as response:
        response.raise_for_status()
        while True:
            raw = await response.content.readline()
            if not raw:
                break
            if not raw.strip():
                continue
            chunk = parse_frame(raw, line_number=len(chunks) + 1)
            chunks.append(chunk)
            data = chunk.get("data")
            if (
                chunk.get("kind") == "wait"
                and isinstance(data, dict)
                and (
                    bool(data.get("output_text"))
                    or bool(data.get("output_tokens"))
                )
            ):
                output_events.append((
                    (time.perf_counter() - started) * 1000,
                    _output_frame_token_count(data),
                ))
    e2e_ms = (time.perf_counter() - started) * 1000
    validate_chunks(chunks)
    transcript = transcript_from_chunks(chunks)
    tokens = output_token_count(chunks)
    ttft_ms = output_events[0][0] if output_events else None
    tpot_ms = _stream_tpot_ms(output_events, tokens)
    duration_s = audio_duration_s
    return {
        "passed": bool(transcript.strip()),
        "transcript": transcript,
        "e2e_ms": e2e_ms,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "output_tokens": tokens,
        "audio_duration_s": duration_s,
        "rtf": e2e_ms / 1000 / duration_s if duration_s else None,
        "error": None if transcript.strip() else "empty transcript",
    }


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def metric_summary(results: list[dict], name: str) -> dict | None:
    values = [
        float(result[name]) for result in results
        if isinstance(result.get(name), (int, float))
        and not isinstance(result.get(name), bool)
    ]
    if not values:
        return None
    return {
        "count": len(values), "mean": sum(values) / len(values),
        "min": min(values), "max": max(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
    }


def atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


async def main_async(args):
    audio_url = normalize_audio_url(args.audio)
    # Container metadata is invariant across attempts. Read it before the
    # measured async region instead of blocking the event loop after every
    # response and contaminating request throughput with repeated file I/O.
    duration_s = audio_duration_seconds(audio_url)
    connector = aiohttp.TCPConnector(limit=args.concurrency)
    timeout = aiohttp.ClientTimeout(total=args.timeout + 30)
    semaphore = asyncio.Semaphore(args.concurrency)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        async def guarded(_index):
            async with semaphore:
                return await one_request(
                    session,
                    args.url,
                    audio_url,
                    args.language,
                    args.timeout,
                    duration_s,
                )

        started = time.perf_counter()
        gathered = await asyncio.gather(
            *(guarded(i) for i in range(args.requests)),
            return_exceptions=True,
        )
    elapsed = time.perf_counter() - started
    results = [
        item if isinstance(item, dict) else {
            "passed": False,
            "transcript": "",
            "e2e_ms": None,
            "ttft_ms": None,
            "tpot_ms": None,
            "output_tokens": None,
            "audio_duration_s": duration_s,
            "rtf": None,
            "error": f"{type(item).__name__}: {item}",
        }
        for item in gathered
    ]
    success_count = sum(bool(item["passed"]) for item in results)
    summaries = {
        name: summary
        for name in ("e2e_ms", "ttft_ms", "tpot_ms", "output_tokens", "rtf")
        if (summary := metric_summary(results, name)) is not None
    }
    report = {
        "contract_version": 1,
        "passed": success_count == args.requests,
        "requests": args.requests,
        "concurrency": args.concurrency,
        "success_count": success_count,
        "failure_count": args.requests - success_count,
        "elapsed_s": elapsed,
        "request_throughput_rps": args.requests / elapsed if elapsed else 0.0,
        "statistics": summaries,
        "metrics": {
            name: summary["p50"] for name, summary in summaries.items()
        },
        "results": results,
    }
    if args.output:
        atomic_write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8181/request")
    parser.add_argument("--audio", required=True, help="local path, file:// URL, or HTTP(S) URL")
    parser.add_argument("--language", default="en")
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests < 1 or args.concurrency < 1:
        parser.error("requests and concurrency must be positive")
    report = asyncio.run(main_async(args))
    if not report["passed"]:
        raise SystemExit(f"{report['failure_count']} request(s) failed")


if __name__ == "__main__":
    main()
