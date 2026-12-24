#!/bin/bash
# Usage: bash request.sh [text] [output.wav] [result.json]

set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: bash request.sh [text] [output.wav] [result.json]"
  echo "Set OMNI_FLOW_TTS_STREAM=1 to request streaming PCM; it is saved as WAV."
  echo "OMNI_FLOW_TTS_RESULT_JSON is used when the third argument is omitted."
  exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEXT="${1:-${OMNI_FLOW_TTS_TEXT:-你好，欢迎使用 OmniFlow 语音合成服务。}}"
OUTPUT="${2:-${OMNI_FLOW_TTS_OUTPUT:-${SCRIPT_DIR}/qwen3_tts_test.wav}}"
RESULT_JSON="${3:-${OMNI_FLOW_TTS_RESULT_JSON:-}}"
SAMPLE_MANIFEST="${OMNI_FLOW_TTS_SAMPLE_MANIFEST:-}"
SAMPLE_JSON=""
if [[ -n "${SAMPLE_MANIFEST}" ]]; then
  if [[ ! -f "${SAMPLE_MANIFEST}" ]]; then
    echo "TTS sample manifest is missing: ${SAMPLE_MANIFEST}" >&2
    exit 2
  fi
  REQUEST_ID="${OMNI_STRESS_REQUEST_ID:-0}"
  SAMPLE_JSON="$("${PYTHON:-python3}" - "${SAMPLE_MANIFEST}" "${REQUEST_ID}" <<'PY'
import json
import pathlib
import sys

payload = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
samples = payload.get("samples")
if not isinstance(samples, list) or not samples:
    raise SystemExit("TTS sample manifest is empty")
index = int(sys.argv[2])
if index < 0:
    raise SystemExit("OMNI_STRESS_REQUEST_ID must be non-negative")
sample = samples[index % len(samples)]


def valid_utf8(value):
    if isinstance(value, str):
        return "".join(
            "\ufffd" if 0xD800 <= ord(character) <= 0xDFFF else character
            for character in value
        )
    if isinstance(value, list):
        return [valid_utf8(item) for item in value]
    if isinstance(value, dict):
        return {key: valid_utf8(item) for key, item in value.items()}
    return value


print(json.dumps(valid_utf8(sample), ensure_ascii=True, separators=(",", ":")))
PY
)"
fi
TEXT_CATALOG="${OMNI_FLOW_TTS_TEXT_CATALOG:-}"
if [[ -z "${SAMPLE_MANIFEST}" && -n "${TEXT_CATALOG}" ]]; then
  REQUEST_ID="${OMNI_STRESS_REQUEST_ID:-0}"
  if [[ ! "${REQUEST_ID}" =~ ^[0-9]+$ ]]; then
    echo "OMNI_STRESS_REQUEST_ID must be a non-negative integer" >&2
    exit 2
  fi
  if [[ ! -f "${TEXT_CATALOG}" ]]; then
    echo "TTS text catalog is missing: ${TEXT_CATALOG}" >&2
    exit 2
  fi
  TEXT_COUNT="$(awk 'NF {count++} END {print count+0}' "${TEXT_CATALOG}")"
  if [[ "${TEXT_COUNT}" -lt 1 ]]; then
    echo "TTS text catalog is empty: ${TEXT_CATALOG}" >&2
    exit 2
  fi
  TEXT_INDEX="$((REQUEST_ID % TEXT_COUNT + 1))"
  TEXT="$(awk -v target="${TEXT_INDEX}" 'NF {seen++; if (seen == target) {print; exit}}' "${TEXT_CATALOG}")"
fi

"${PYTHON:-python3}" - "${TEXT}" "${OUTPUT}" "${RESULT_JSON}" "${SAMPLE_JSON}" <<'PY'
from __future__ import annotations

import json
import hashlib
import math
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
import wave
from array import array
from typing import Any


MODEL_FAMILY = "qwen3_tts"
TOOL_NAME = "qwen3_tts_request"
DEFAULT_SAMPLE_RATE = 24000
TRUE_VALUES = {"1", "true", "yes", "on"}


def atomic_write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    )
    try:
        with temporary.open("x", encoding="utf-8") as writer:
            json.dump(
                payload,
                writer,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            writer.write("\n")
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def positive_int(value: str, name: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{name} must be positive")
    return parsed


def positive_float(value: str, name: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise ValueError(f"{name} must be positive")
    return parsed


def response_int(response, header: str, fallback: int) -> int:
    value = response.headers.get(header)
    return positive_int(value if value is not None else str(fallback), header)


def wav_metadata(path: pathlib.Path) -> dict[str, int | float]:
    with wave.open(str(path), "rb") as reader:
        if reader.getcomptype() != "NONE":
            raise ValueError(
                f"unsupported WAV compression: {reader.getcomptype()}"
            )
        channels = reader.getnchannels()
        sample_width = reader.getsampwidth()
        sample_rate = reader.getframerate()
        frames = reader.getnframes()
        pcm = reader.readframes(frames)
    if channels <= 0 or sample_width <= 0 or sample_rate <= 0 or frames <= 0:
        raise ValueError("TTS response contains no decodable WAV audio")
    audio_bytes = frames * channels * sample_width
    typecode = {1: "B", 2: "h", 4: "i"}.get(sample_width)
    if typecode is None:
        raise ValueError(f"unsupported PCM sample width: {sample_width}")
    samples = array(typecode)
    samples.frombytes(pcm)
    if sys.byteorder == "big" and sample_width > 1:
        samples.byteswap()
    peak = float((1 << (sample_width * 8 - 1)) - 1)
    normalized = [abs(float(value - 128 if sample_width == 1 else value)) / peak for value in samples]
    return {
        "sample_rate_hz": sample_rate,
        "channels": channels,
        "sample_width_bytes": sample_width,
        "frames": frames,
        "audio_bytes": audio_bytes,
        "audio_duration_s": frames / sample_rate,
        "zero_ratio": sum(value == 0 for value in normalized) / len(normalized),
        "silence_ratio": sum(value <= 0.01 for value in normalized) / len(normalized),
        "clipping_ratio": sum(value >= 0.999 for value in normalized) / len(normalized),
    }


def temporary_output(path: pathlib.Path) -> pathlib.Path:
    return path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")


def synthesize(text: str, output: pathlib.Path, stream: bool) -> dict[str, Any]:
    stream_format = os.environ.get("OMNI_FLOW_TTS_STREAM_FORMAT", "audio")
    if stream and stream_format.strip().lower() != "audio":
        raise ValueError(
            "streaming WAV output requires OMNI_FLOW_TTS_STREAM_FORMAT=audio"
        )
    payload = {
        "input": text,
        "model_family": MODEL_FAMILY,
        "voice": os.environ.get("OMNI_FLOW_TTS_VOICE", "Vivian"),
        "task_type": os.environ.get("OMNI_FLOW_TTS_TASK_TYPE", "CustomVoice"),
        "language": os.environ.get("OMNI_FLOW_TTS_LANGUAGE", "Auto"),
        "stream": stream,
        "response_format": "pcm" if stream else "wav",
        "stream_format": stream_format,
        "split_granularity": os.environ.get(
            "OMNI_FLOW_TTS_SPLIT_GRANULARITY", "none"
        ),
        "max_segment_chars": int(
            os.environ.get("OMNI_FLOW_TTS_MAX_SEGMENT_CHARS", "0")
        ),
        "initial_codec_chunk_frames": int(
            os.environ.get("OMNI_FLOW_TTS_INITIAL_CODEC_CHUNK_FRAMES", "0")
        ),
        "max_new_tokens": int(
            os.environ.get("OMNI_FLOW_TTS_MAX_NEW_TOKENS", "512")
        ),
        "temperature": float(
            os.environ.get("OMNI_FLOW_TTS_TEMPERATURE", "0.9")
        ),
        "top_p": float(os.environ.get("OMNI_FLOW_TTS_TOP_P", "1.0")),
        "top_k": int(os.environ.get("OMNI_FLOW_TTS_TOP_K", "50")),
        "repetition_penalty": float(
            os.environ.get("OMNI_FLOW_TTS_REPETITION_PENALTY", "1.05")
        ),
    }
    seed = os.environ.get("OMNI_FLOW_TTS_SEED")
    if seed is not None:
        payload["seed"] = int(seed)
    url = "http://{}:{}/v1/audio/speech".format(
        os.environ.get("OMNI_FLOW_TTS_HOST", "127.0.0.1"),
        os.environ.get("OMNI_FLOW_TTS_PORT", "8182"),
    )
    request = urllib.request.Request(
        url,
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    timeout_s = positive_float(
        os.environ.get("OMNI_FLOW_TTS_TIMEOUT_S", "900"),
        "OMNI_FLOW_TTS_TIMEOUT_S",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_output(output)
    started = time.perf_counter()
    first_audio_at: float | None = None
    chunks = 0
    chunk_times: list[float] = []
    try:
        try:
            # Candidate service traffic must remain on the runner network. In
            # particular, inherited install/download proxies must never capture
            # requests to a local or cluster-local TTS endpoint.
            direct_opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({})
            )
            response_context = direct_opener.open(request, timeout=timeout_s)
        except urllib.error.HTTPError as exception:
            detail = exception.read().decode("utf-8", errors="replace").strip()
            suffix = f": {detail[:2000]}" if detail else ""
            raise RuntimeError(f"TTS endpoint returned HTTP {exception.code}{suffix}") from exception
        with response_context as response:
            if stream:
                content_type = response.headers.get_content_type().lower()
                if content_type != "audio/pcm":
                    raise ValueError(
                        f"streaming TTS returned {content_type!r}, expected 'audio/pcm'"
                    )
                default_rate = positive_int(
                    os.environ.get(
                        "OMNI_FLOW_TTS_SAMPLE_RATE", str(DEFAULT_SAMPLE_RATE)
                    ),
                    "OMNI_FLOW_TTS_SAMPLE_RATE",
                )
                default_channels = positive_int(
                    os.environ.get("OMNI_FLOW_TTS_CHANNELS", "1"),
                    "OMNI_FLOW_TTS_CHANNELS",
                )
                default_width = positive_int(
                    os.environ.get("OMNI_FLOW_TTS_SAMPLE_WIDTH_BYTES", "2"),
                    "OMNI_FLOW_TTS_SAMPLE_WIDTH_BYTES",
                )
                sample_rate = response_int(response, "X-Sample-Rate", default_rate)
                channels = response_int(response, "X-Channels", default_channels)
                bit_depth = response.headers.get("X-Bit-Depth")
                if bit_depth is None:
                    sample_width = default_width
                else:
                    parsed_bit_depth = positive_int(bit_depth, "X-Bit-Depth")
                    if parsed_bit_depth % 8:
                        raise ValueError("X-Bit-Depth must be divisible by 8")
                    sample_width = parsed_bit_depth // 8
                frame_width = channels * sample_width
                chunk_size = positive_int(
                    os.environ.get("OMNI_FLOW_TTS_READ_BYTES", "8192"),
                    "OMNI_FLOW_TTS_READ_BYTES",
                )
                audio_bytes = 0
                pending = b""
                with wave.open(str(temporary), "wb") as writer:
                    writer.setnchannels(channels)
                    writer.setsampwidth(sample_width)
                    writer.setframerate(sample_rate)
                    while True:
                        audio = response.read1(chunk_size)
                        if not audio:
                            break
                        if first_audio_at is None:
                            first_audio_at = time.perf_counter()
                        chunk_times.append(time.perf_counter())
                        audio_bytes += len(audio)
                        chunks += 1
                        pending += audio
                        complete_bytes = len(pending) - len(pending) % frame_width
                        if complete_bytes:
                            writer.writeframesraw(pending[:complete_bytes])
                            pending = pending[complete_bytes:]
                if first_audio_at is None or audio_bytes == 0:
                    raise ValueError("streaming TTS response contained no audio")
                if pending:
                    raise ValueError(
                        "streaming TTS returned a truncated PCM audio frame"
                    )
                frames = audio_bytes // frame_width
                metadata: dict[str, Any] = {
                    "sample_rate_hz": sample_rate,
                    "channels": channels,
                    "sample_width_bytes": sample_width,
                    "frames": frames,
                    "audio_bytes": audio_bytes,
                    "audio_duration_s": frames / sample_rate,
                }
            else:
                audio = response.read()
                if not audio:
                    raise ValueError("TTS response contained no audio")
                chunks = 1
                temporary.write_bytes(audio)
                metadata = wav_metadata(temporary)
        os.replace(temporary, output)
        finished = time.perf_counter()
    finally:
        temporary.unlink(missing_ok=True)

    duration_s = float(metadata["audio_duration_s"])
    if duration_s <= 0:
        raise ValueError("TTS response has zero audio duration")
    e2e_ms = (finished - started) * 1000
    metrics: dict[str, int | float] = {
        "e2e_ms": e2e_ms,
        "audio_duration_s": duration_s,
        "audio_bytes": int(metadata["audio_bytes"]),
        "audio_file_bytes": output.stat().st_size,
        "audio_chunks": chunks,
        "audio_rtf": (e2e_ms / 1000) / duration_s,
        "inter_chunk_gap_ms": (
            max((right - left) * 1000 for left, right in zip(chunk_times, chunk_times[1:]))
            if len(chunk_times) > 1 else 0.0
        ),
        "inter_chunk_jitter_ms": 0.0,
    }
    gaps = [(right - left) * 1000 for left, right in zip(chunk_times, chunk_times[1:])]
    if gaps:
        gap_mean = sum(gaps) / len(gaps)
        metrics["inter_chunk_jitter_ms"] = math.sqrt(
            sum((value - gap_mean) ** 2 for value in gaps) / len(gaps)
        )
    if first_audio_at is not None:
        metrics["ttfa_ms"] = (first_audio_at - started) * 1000
    return {
        "metrics": metrics,
        "audio": {
            "output_path": str(output),
            "sample_rate_hz": int(metadata["sample_rate_hz"]),
            "channels": int(metadata["channels"]),
            "sample_width_bytes": int(metadata["sample_width_bytes"]),
            "frames": int(metadata["frames"]),
        },
    }


def main() -> int:
    text, raw_output, raw_result, raw_sample = sys.argv[1:]
    sample = json.loads(raw_sample) if raw_sample else None
    if sample is not None:
        text = str(sample["text"])
    output = pathlib.Path(raw_output).expanduser().absolute()
    result_path = (
        pathlib.Path(raw_result).expanduser().absolute() if raw_result else None
    )
    stream = os.environ.get("OMNI_FLOW_TTS_STREAM", "0").strip().lower() in TRUE_VALUES
    report: dict[str, Any] = {
        "contract_version": 1,
        "tool": TOOL_NAME,
        "kind": "tts",
        "model_family": MODEL_FAMILY,
        "streaming": stream,
        "passed": False,
        "count": 1,
        "success_count": 0,
        "failure_count": 1,
        "input_chars": len(text),
        "metrics": {},
        "errors": [],
        "sample_id": sample.get("sample_id") if sample else None,
        "language": sample.get("language") if sample else None,
        "model_revision": os.environ.get("OMNI_FLOW_TTS_MODEL_REVISION", "unconfigured"),
    }
    request_started: float | None = None
    try:
        request_started = time.perf_counter()
        result = synthesize(text, output, stream)
        report.update(result)
        report.update({"passed": True, "success_count": 1, "failure_count": 0})
    except Exception as exception:
        if request_started is not None:
            report["metrics"]["e2e_ms"] = (
                time.perf_counter() - request_started
            ) * 1000
        report["errors"].append(f"{type(exception).__name__}: {exception}")
        if result_path is not None:
            try:
                atomic_write_json(result_path, report)
            except Exception as report_exception:
                print(
                    f"Failed to write result JSON: {report_exception}",
                    file=sys.stderr,
                )
        print(report["errors"][0], file=sys.stderr)
        return 1

    if result_path is not None:
        try:
            atomic_write_json(result_path, report)
        except Exception as exception:
            print(f"Failed to write result JSON: {exception}", file=sys.stderr)
            return 1
    if sample is not None:
        artifact_dir = output.parent
        prompt = str(sample["text"]).strip()
        reference = str(sample.get("reference", prompt)).strip()
        if not prompt or not reference:
            print("TTS sample prompt/reference cannot be empty", file=sys.stderr)
            return 1
        (artifact_dir / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
        (artifact_dir / "reference.txt").write_text(reference + "\n", encoding="utf-8")
        metadata = {
            **sample,
            "audio_path": output.name,
            "audio_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "audio_size_bytes": output.stat().st_size,
            "streaming": stream,
            "model_family": MODEL_FAMILY,
            "model_revision": report["model_revision"],
            "request_metrics": report["metrics"],
        }
        atomic_write_json(artifact_dir / "metadata.json", metadata)
    metrics = report["metrics"]
    timing = f"e2e={metrics['e2e_ms']:.1f}ms"
    if "ttfa_ms" in metrics:
        timing += f" ttfa={metrics['ttfa_ms']:.1f}ms"
    print(
        f"Saved TTS WAV to {output} ({timing}, "
        f"duration={metrics['audio_duration_s']:.3f}s, "
        f"rtf={metrics['audio_rtf']:.3f})"
    )
    return 0


raise SystemExit(main())
PY

if [[ -z "${SAMPLE_MANIFEST}" && -n "${TEXT_CATALOG}" ]]; then
  PROMPT_RECORD="${OMNI_FLOW_TTS_PROMPT_RECORD:-$(dirname "${OUTPUT}")/prompt.txt}"
  printf '%s\n' "${TEXT}" >"${PROMPT_RECORD}"
fi
