#!/usr/bin/env python3
"""Repeat realtime cancellations in one session, then require recovery."""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import soundfile as sf
import soxr


def load_pcm(path: str, seconds: float) -> bytes:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = audio[: int(sample_rate * seconds)]
    if sample_rate != 16_000:
        audio = soxr.resample(audio, sample_rate, 16_000)
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype("<i2")
    if not pcm.size:
        raise ValueError(f"audio fixture is empty: {path}")
    return pcm.tobytes()


async def receive(ws: aiohttp.ClientWebSocketResponse, timeout: float) -> dict:
    message = await asyncio.wait_for(ws.receive(), timeout)
    if message.type == aiohttp.WSMsgType.TEXT:
        event = json.loads(message.data)
        if isinstance(event, dict):
            return event
    raise RuntimeError(
        "websocket closed while waiting: "
        f"type={message.type} data={message.data!r}"
    )


async def receive_before_deadline(
    ws: aiohttp.ClientWebSocketResponse,
    deadline: float,
    phase: str,
) -> dict:
    """Receive without allowing unrelated deltas to reset a phase timeout."""

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RuntimeError(f"{phase} exceeded phase timeout")
    try:
        return await receive(ws, remaining)
    except asyncio.TimeoutError as exc:
        raise RuntimeError(f"{phase} exceeded phase timeout") from exc


async def cancel_cycle(
    ws: aiohttp.ClientWebSocketResponse,
    payload: dict[str, Any],
    *,
    cycle: int,
    phase_timeout: float,
    counts: Counter,
) -> dict[str, Any]:
    started = time.monotonic()
    deadline = started + phase_timeout
    await ws.send_json(payload)
    await ws.send_json({"type": "input_audio_buffer.commit"})

    generation_id = ""
    created_at = 0.0
    first_audio_at = 0.0
    cancel_sent_at = 0.0
    cancelled_at = 0.0
    drained_at = 0.0
    while not cancelled_at or not drained_at:
        event = await receive_before_deadline(
            ws, deadline, f"cancel cycle {cycle}"
        )
        event_type = str(event.get("type") or "")
        counts[event_type] += 1
        if event_type == "error":
            raise RuntimeError(f"server error during cycle {cycle}: {event}")
        if event_type == "response.created":
            generation_id = str(event.get("generation_id") or "")
            created_at = time.monotonic()
        elif event_type == "response.audio.delta" and generation_id:
            if str(event.get("generation_id") or "") != generation_id:
                continue
            if not first_audio_at:
                first_audio_at = time.monotonic()
                await ws.send_json(
                    {
                        "type": "response.cancel",
                        "generation_id": generation_id,
                        "reason": "realtime_cancel_stress",
                    }
                )
                cancel_sent_at = time.monotonic()
        elif (
            event_type == "response.done"
            and generation_id
            and not cancel_sent_at
        ):
            raise RuntimeError(
                f"cycle {cycle} completed before an audio delta could be cancelled"
            )
        elif event_type == "response.cancelled":
            if str(event.get("generation_id") or "") == generation_id:
                cancelled_at = time.monotonic()
        elif event_type == "input_audio_buffer.drained":
            drained_at = time.monotonic()

    if not all((generation_id, created_at, first_audio_at, cancel_sent_at)):
        raise RuntimeError(f"cycle {cycle} missed generation/audio/cancel")
    return {
        "cycle": cycle,
        "generation_id": generation_id,
        "created_ms": round((created_at - started) * 1000, 1),
        "first_audio_ms": round((first_audio_at - started) * 1000, 1),
        "cancel_ack_ms": round((cancelled_at - cancel_sent_at) * 1000, 1),
        "drained_ms": round((drained_at - started) * 1000, 1),
        "cycle_ms": round((time.monotonic() - started) * 1000, 1),
    }


async def recovery_cycle(
    ws: aiohttp.ClientWebSocketResponse,
    payload: dict[str, Any],
    *,
    phase_timeout: float,
    counts: Counter,
) -> dict[str, Any]:
    """Require one terminal audio response after same-session cancel load."""

    started = time.monotonic()
    deadline = started + phase_timeout
    await ws.send_json(payload)
    await ws.send_json({"type": "input_audio_buffer.commit"})
    generation_id = ""
    done = False
    drained = False
    audio_deltas = 0
    text_parts: list[str] = []
    while not done or not drained:
        event = await receive_before_deadline(ws, deadline, "recovery cycle")
        event_type = str(event.get("type") or "")
        counts[event_type] += 1
        if event_type == "error":
            raise RuntimeError(f"server error during recovery: {event}")
        if event_type == "response.created":
            generation_id = str(event.get("generation_id") or "")
        elif event_type == "response.text.delta" and (
            str(event.get("generation_id") or "") == generation_id
        ):
            text_parts.append(str(event.get("text") or ""))
        elif event_type == "response.audio.delta" and (
            str(event.get("generation_id") or "") == generation_id
        ):
            encoded = str(event.get("audio") or "").strip()
            try:
                decoded = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error):
                decoded = b""
            if decoded:
                audio_deltas += 1
        elif event_type == "response.done" and (
            str(event.get("generation_id") or "") == generation_id
        ):
            done = True
        elif event_type == "response.cancelled" and (
            str(event.get("generation_id") or "") == generation_id
        ):
            raise RuntimeError("recovery response was unexpectedly cancelled")
        elif event_type == "input_audio_buffer.drained":
            drained = True

    text = "".join(text_parts).strip()
    if not generation_id or audio_deltas < 1:
        raise RuntimeError(
            "recovery response incomplete: "
            f"generation_id={generation_id!r} text={bool(text)} "
            f"audio_deltas={audio_deltas}"
        )
    return {
        "generation_id": generation_id,
        "duration_ms": round((time.monotonic() - started) * 1000, 1),
        "text": text,
        "audio_deltas": audio_deltas,
    }


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (
        position - lower
    )


async def run(args: argparse.Namespace) -> dict[str, Any]:
    pcm = load_pcm(args.audio, args.audio_seconds)
    payload = {
        "type": "input_audio_buffer.append",
        "format": "pcm_s16le",
        "sample_rate": 16_000,
        "audio": base64.b64encode(pcm).decode("ascii"),
    }
    timeout = aiohttp.ClientTimeout(total=None, connect=30, sock_read=None)
    rows: list[dict[str, Any]] = []
    counts: Counter = Counter()
    started = time.monotonic()
    async with aiohttp.ClientSession(timeout=timeout) as client:
        async with client.ws_connect(
            args.url, heartbeat=20, max_msg_size=24 * 1024 * 1024
        ) as ws:
            first = await receive(ws, args.phase_timeout)
            if first.get("type") != "session.created":
                raise RuntimeError(f"expected session.created, received {first}")
            counts["session.created"] += 1
            for cycle in range(1, args.cycles + 1):
                row = await cancel_cycle(
                    ws,
                    payload,
                    cycle=cycle,
                    phase_timeout=args.phase_timeout,
                    counts=counts,
                )
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)

            await asyncio.sleep(args.settle_seconds)
            recovery = await recovery_cycle(
                ws,
                payload,
                phase_timeout=args.phase_timeout,
                counts=counts,
            )
            await ws.send_json({"type": "session.close"})

    cancel_ms = [float(row["cancel_ack_ms"]) for row in rows]
    cycle_ms = [float(row["cycle_ms"]) for row in rows]
    result = {
        "url": args.url,
        "cycles": len(rows),
        "successes": len(rows),
        "settle_seconds": args.settle_seconds,
        "total_s": round(time.monotonic() - started, 3),
        "cancel_ack_ms": {
            "mean": round(statistics.fmean(cancel_ms), 1),
            "p95": round(percentile(cancel_ms, 0.95), 1),
            "max": max(cancel_ms),
        },
        "cycle_ms": {
            "mean": round(statistics.fmean(cycle_ms), 1),
            "p95": round(percentile(cycle_ms, 0.95), 1),
            "max": max(cycle_ms),
        },
        "event_counts": dict(sorted(counts.items())),
        "recovery": recovery,
        "rows": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "rows"},
            ensure_ascii=False,
        ),
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--audio-seconds", type=float, default=4.0)
    parser.add_argument("--cycles", type=int, default=128)
    parser.add_argument("--settle-seconds", type=float, default=12.0)
    parser.add_argument("--phase-timeout", type=float, default=180.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    if args.audio_seconds <= 0 or args.settle_seconds < 0:
        parser.error("audio seconds must be positive and settle seconds non-negative")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
