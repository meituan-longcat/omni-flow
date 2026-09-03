#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${OMNI_FLOW_QWEN3_OMNI_URL:=http://127.0.0.1:8184/v1/chat/completions}"
: "${OMNI_FLOW_QWEN3_OMNI_SESSION_ID:=qwen3-omni-test-$(date +%s)-$$}"
: "${OMNI_FLOW_QWEN3_OMNI_VOICE:=Ethan}"
: "${OMNI_FLOW_QWEN3_OMNI_MAX_NEW_TOKENS:=64}"
: "${OMNI_FLOW_QWEN3_OMNI_OUTPUT_DIR:=${SCRIPT_DIR}/request_output}"
: "${OMNI_FLOW_QWEN3_OMNI_RESULT_JSON:=${OMNI_FLOW_QWEN3_OMNI_OUTPUT_DIR}/client_result.json}"
: "${OMNI_FLOW_QWEN3_OMNI_ROUND1:=请用一句话介绍蓝鲸，并记住关键词海洋。}"
: "${OMNI_FLOW_QWEN3_OMNI_ROUND2:=请复述上一轮要求你记住的关键词。}"
: "${OMNI_FLOW_QWEN3_OMNI_IMAGE:=${SCRIPT_DIR}/../longcat_next/assets/image_test.png}"
: "${OMNI_FLOW_QWEN3_OMNI_AUDIO:=${SCRIPT_DIR}/../longcat_next/assets/aud_qa.wav}"

export OMNI_FLOW_QWEN3_OMNI_URL
export OMNI_FLOW_QWEN3_OMNI_SESSION_ID
export OMNI_FLOW_QWEN3_OMNI_VOICE
export OMNI_FLOW_QWEN3_OMNI_MAX_NEW_TOKENS
export OMNI_FLOW_QWEN3_OMNI_OUTPUT_DIR
export OMNI_FLOW_QWEN3_OMNI_RESULT_JSON
export OMNI_FLOW_QWEN3_OMNI_ROUND1
export OMNI_FLOW_QWEN3_OMNI_ROUND2
export OMNI_FLOW_QWEN3_OMNI_IMAGE
export OMNI_FLOW_QWEN3_OMNI_AUDIO

"${PYTHON:-python3}" - <<'PY'
from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import pathlib
import time
import urllib.error
import urllib.request
import wave


url = os.environ["OMNI_FLOW_QWEN3_OMNI_URL"]
session_id = os.environ["OMNI_FLOW_QWEN3_OMNI_SESSION_ID"]
voice = os.environ["OMNI_FLOW_QWEN3_OMNI_VOICE"]
max_new_tokens = int(os.environ["OMNI_FLOW_QWEN3_OMNI_MAX_NEW_TOKENS"])
output_dir = pathlib.Path(os.environ["OMNI_FLOW_QWEN3_OMNI_OUTPUT_DIR"])
prompts = (
    os.environ["OMNI_FLOW_QWEN3_OMNI_ROUND1"],
    os.environ["OMNI_FLOW_QWEN3_OMNI_ROUND2"],
)
output_dir.mkdir(parents=True, exist_ok=True)


def data_url(path: str) -> str:
    file = pathlib.Path(path)
    mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(file.read_bytes()).decode('ascii')}"


def send(round_index: int, prompt: str) -> dict:
    content = prompt
    if round_index == 1:
        content = [
            {
                "type": "image_url",
                "image_url": {"url": data_url(os.environ["OMNI_FLOW_QWEN3_OMNI_IMAGE"])},
            },
            {
                "type": "audio_url",
                "audio_url": {"url": data_url(os.environ["OMNI_FLOW_QWEN3_OMNI_AUDIO"])},
            },
            {"type": "text", "text": prompt},
        ]
    payload = {
        "model": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "session_id": session_id,
        "messages": [{"role": "user", "content": content}],
        "modalities": ["text", "audio"],
        "voice": voice,
        "stream": False,
        "max_tokens": max_new_tokens,
        "temperature": 0.0,
        "timeout": 600,
    }
    request = urllib.request.Request(
        url,
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=660) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"round {round_index} failed ({exc.code}): {detail}") from exc

    choice = (result.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    audio = message.get("audio") or {}
    encoded = audio.get("data")
    if not encoded:
        raise SystemExit(f"round {round_index} returned no audio: {result}")
    wav_bytes = base64.b64decode(encoded, validate=True)
    if not wav_bytes.startswith(b"RIFF") or wav_bytes[8:12] != b"WAVE":
        raise SystemExit(f"round {round_index} returned invalid WAV data")
    with wave.open(io.BytesIO(wav_bytes), "rb") as source:
        frames = source.getnframes()
        sample_rate = source.getframerate()
        channels = source.getnchannels()
        duration = frames / sample_rate if sample_rate else 0.0
    if frames <= 0 or duration <= 0:
        raise SystemExit(f"round {round_index} returned an empty WAV")

    output = output_dir / f"round{round_index}.wav"
    output.write_bytes(wav_bytes)
    elapsed = time.monotonic() - started
    text = message.get("content", "")
    if not isinstance(text, str) or not text.strip():
        raise SystemExit(f"round {round_index} returned no text content")
    print(f"round {round_index}: {text}")
    print(
        f"  audio={output} bytes={len(wav_bytes)} frames={frames} "
        f"sample_rate={sample_rate} channels={channels} "
        f"duration={duration:.3f}s elapsed={elapsed:.3f}s"
    )
    return {
        "round": round_index,
        "text": text,
        "audio_file": str(output),
        "audio_bytes": len(wav_bytes),
        "audio_frames": frames,
        "audio_duration_s": duration,
        "e2e_ms": elapsed * 1000.0,
    }


print(f"url={url}")
print(f"session_id={session_id}")
rounds = []
for index, text in enumerate(prompts, start=1):
    print(f"round {index} prompt: {text}")
    rounds.append(send(index, text))

result_path = pathlib.Path(os.environ["OMNI_FLOW_QWEN3_OMNI_RESULT_JSON"])
result_path.parent.mkdir(parents=True, exist_ok=True)
temporary = result_path.with_name(f".{result_path.name}.tmp.{os.getpid()}")
with temporary.open("w", encoding="utf-8") as stream:
    json.dump({
        "schema_version": "1.0",
        "passed": True,
        "round1_text": rounds[0]["text"],
        "round2_text": rounds[1]["text"],
        "rounds": rounds,
    }, stream, ensure_ascii=False, sort_keys=True)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())
os.replace(temporary, result_path)
PY
