#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SeedTTS/LibriSpeech benchmark for a running OmniFlow Qwen3-ASR service.

The command-line interface and JSON/table output intentionally mirror
sglang-omni's ``benchmarks.eval.benchmark_asr_seedtts``. The transport uses
the OpenAI Audio Transcriptions endpoint.

Examples:

    # Full English sweep, matching the upstream benchmark defaults.
    python omni_flow/examples/qwen3_asr/benchmark_asr_seedtts.py \
        --port 8181 --concurrencies 1,2,4,8,16,32,64 \
        --repeats 3 --warmup --stream

    # Quick local smoke test.
    python omni_flow/examples/qwen3_asr/benchmark_asr_seedtts.py \
        --port 8181 --max-samples 20 --concurrencies 2,8 --repeats 1

    # Use a previously downloaded seed-tts-eval meta.lst.
    python omni_flow/examples/qwen3_asr/benchmark_asr_seedtts.py \
        --port 8181 --meta /data/seed-tts-eval/en/meta.lst

    # EvalScope LibriSpeech-concat from ModelScope.
    python omni_flow/examples/qwen3_asr/benchmark_asr_seedtts.py \
        --benchmark librispeech --port 8181 --max-samples 87 \
        --concurrencies 1,4,8 --repeats 3 --warmup --stream

For Hugging Face sources install ``datasets``, ``jiwer``, ``openai-whisper``,
``zhon`` and the Rust benchmark client. LibriSpeech additionally uses ``evalscope`` and its
selected hub client (``modelscope`` by default). ``pynvml`` and ``psutil`` are
optional and only needed by the resource monitor. ``--stream`` controls
TTFT/ITL reporting; OmniFlow's endpoint itself is always consumed
by the native HTTP owner.
"""

from __future__ import annotations

import argparse
import atexit
import base64
import functools
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any


try:
    from omni_flow.utils.audio_metadata import (
        WavMetadataError,
        wav_duration_seconds,
    )
    from omni_flow.compute_flow.entry.stream_protocol import (
        output_token_delta_count,
        parse_frame,
        validate_frames,
    )
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.utils.audio_metadata import (
        WavMetadataError,
        wav_duration_seconds,
    )
    from omni_flow.compute_flow.entry.stream_protocol import (
        output_token_delta_count,
        parse_frame,
        validate_frames,
    )


SEEDTTS_DATASET_ID = "zhaochenyang20/seed-tts-eval-arrow"
SEEDTTS_DATASET_REVISION = "27f4c1adee83b5b29b7c4b375f6b976324bda308"
LIBRISPEECH_DATASET_ID = "lmms-lab/Librispeech-concat"
LIBRISPEECH_EVAL_SPLIT = "test_clean"
LIBRISPEECH_SUBSET = "default"
QWEN3_ASR_MODEL_PATH = os.environ.get("OMNI_FLOW_MODEL_ROOT", "qwen3_asr")
DEFAULT_CONCURRENCIES = "1,2,4,8,16,32,64"
TTFT_KEYS = (
    "text_ttft_mean_s",
    "text_ttft_median_s",
    "text_ttft_p95_s",
    "text_ttft_p99_s",
    "inter_chunk_mean_s",
    "inter_chunk_p95_s",
    "inter_chunk_p99_s",
)
PREFILL_KEYS = tuple(
    f"{stage}_prefill_{stat}_s"
    for stage in ("encoder", "llm")
    for stat in ("mean", "median", "p95", "p99")
)
PREFILL_RESPONSE_KEYS = {
    "encoder_prefill_ms": "encoder_prefill_s",
    "llm_prefill_ms": "llm_prefill_s",
}


@dataclass
class SampleInput:
    sample_id: str
    ref_text: str
    ref_audio: str
    target_text: str


@dataclass
class RequestResult:
    request_id: str
    text: str = ""
    is_success: bool = False
    latency_s: float = 0.0
    audio_duration_s: float = 0.0
    rtf: float | None = None
    text_ttft_s: float | None = None
    inter_chunk_s: list[float] = field(default_factory=list)
    tpot_s: float | None = None
    output_tokens: int | None = None
    delta_events: int = 0
    status: int = 0
    error: str = ""
    encoder_prefill_s: float | None = None
    llm_prefill_s: float | None = None
    timestamps: list[dict[str, Any]] | None = None
    timestamp_unit: str | None = None
    native_evidence: dict[str, Any] | None = None


@dataclass
class ScoredOutput:
    sample_id: str
    target_text: str
    hypothesis: str = ""
    ref_norm: str = ""
    hyp_norm: str = ""
    wer: float = 0.0
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    hits: int = 0
    audio_duration_s: float = 0.0
    latency_s: float = 0.0
    is_success: bool = False
    error: str = ""


def transcript_from_chunks(chunks: list[dict[str, Any]]) -> str:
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


def output_token_count(chunks: list[dict[str, Any]]) -> int | None:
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


def prefill_timings_from_chunks(
    chunks: list[dict[str, Any]],
) -> tuple[float | None, float | None]:
    """Extract the first valid server timing for each prefill stage."""

    values: dict[str, float] = {}
    for chunk in chunks:
        data = chunk.get("data")
        if not isinstance(data, dict):
            continue
        for response_key, result_key in PREFILL_RESPONSE_KEYS.items():
            value = data.get(response_key)
            while isinstance(value, (list, tuple)) and len(value) == 1:
                value = value[0]
            if result_key in values or isinstance(value, bool):
                continue
            try:
                milliseconds = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(milliseconds) and milliseconds >= 0:
                values[result_key] = milliseconds / 1000.0
    return values.get("encoder_prefill_s"), values.get("llm_prefill_s")


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def _parse_concurrencies(value: str) -> list[int]:
    tokens = [token.strip() for token in value.split(",")]
    if not tokens or any(not token for token in tokens):
        raise argparse.ArgumentTypeError(
            "concurrencies must be a non-empty comma-separated list"
        )
    return [_positive_int(token) for token in tokens]


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _evaluation_input_sha256(
    samples: list[SampleInput], benchmark: str = "seedtts"
) -> str:
    digest = hashlib.sha256(f"{benchmark}-evaluation-input-v1\0".encode())
    for sample in samples:
        for value in (sample.sample_id, sample.ref_text, sample.target_text):
            encoded = value.encode()
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
        with open(sample.ref_audio, "rb") as audio:
            size = os.fstat(audio.fileno()).st_size
            digest.update(size.to_bytes(8, "big"))
            for chunk in iter(lambda: audio.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _resolve_staged_audio_path(root: Path, relative: str) -> Path:
    value = str(relative or "").strip()
    posix, windows = PurePosixPath(value), PureWindowsPath(value)
    if (
        not value
        or posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or windows.root
        or ".." in posix.parts
        or ".." in windows.parts
    ):
        raise ValueError(f"unsafe SeedTTS ref_audio_path: {relative!r}")
    root = root.resolve()
    result = (root / Path(value)).resolve()
    result.relative_to(root)
    return result


def _load_meta_lst(path: str, max_samples: int | None) -> list[SampleInput]:
    base = os.path.dirname(os.path.abspath(path))
    samples: list[SampleInput] = []
    with open(path, encoding="utf-8") as source:
        for line in source:
            parts = line.strip().split("|")
            if len(parts) < 4:
                continue
            samples.append(
                SampleInput(parts[0], parts[1], os.path.join(base, parts[2]), parts[3])
            )
            if max_samples is not None and len(samples) >= max_samples:
                break
    return samples


def load_audio_directory(directory: str, max_samples: int | None = None) -> list[SampleInput]:
    """Read exported audio in manifest order, without staging or copying files."""
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Audio directory does not exist: {root}")
    split_root = root.parent if root.name == "audio" else root
    audio_root = root if root.name == "audio" else root / "audio"
    manifest = split_root / "manifest.jsonl"
    if not manifest.is_file():
        raise ValueError(f"Expected exported dataset manifest: {manifest}")
    samples = []
    seen = set()
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            # Use the selected directory, even if the export was moved.
            audio = audio_root / Path(row["audio_path"]).name
            if not audio.is_file():
                raise ValueError(f"Manifest audio file does not exist: {audio}")
            sample_id = str(row["sample_id"])
            if sample_id in seen:
                raise ValueError(f"Duplicate sample ID in {manifest}: {sample_id}")
            seen.add(sample_id)
            samples.append(SampleInput(
                sample_id, str(row["text"]), str(audio.resolve()),
                str(row.get("target_text", "")),
            ))
            if max_samples is not None and len(samples) >= max_samples:
                break
    return samples


def _load_hf_dataset(
    repo_id: str, split: str, revision: str | None, max_samples: int | None
) -> list[SampleInput]:
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face SeedTTS loading requires `datasets`; alternatively pass "
            "a local meta.lst with --meta"
        ) from exc
    kwargs = {"revision": revision} if revision else {}
    dataset = load_dataset(repo_id, split=split, **kwargs)
    required = {"sample_id", "ref_text", "ref_audio_path", "target_text", "ref_audio"}
    missing = required - set(dataset.column_names)
    if missing:
        raise ValueError(f"Dataset {repo_id}/{split} is missing columns: {missing}")
    dataset = dataset.cast_column("ref_audio", Audio(decode=False))
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    staging = Path(tempfile.mkdtemp(prefix=f"omniflow_seedtts_{split}_"))
    atexit.register(shutil.rmtree, str(staging), True)
    samples: list[SampleInput] = []
    for row in dataset:
        audio_path = _resolve_staged_audio_path(staging, row["ref_audio_path"])
        audio_bytes = (row["ref_audio"] or {}).get("bytes")
        if not audio_bytes:
            raise ValueError(f"empty audio for SeedTTS sample {row['sample_id']}")
        audio_path.parent.mkdir(parents=True, exist_ok=True)
        if not audio_path.exists():
            audio_path.write_bytes(audio_bytes)
        samples.append(
            SampleInput(
                str(row["sample_id"]),
                str(row["ref_text"]),
                str(audio_path),
                str(row["target_text"]),
            )
        )
    return samples


def load_seedtts_samples(
    source: str,
    max_samples: int | None = None,
    *,
    split: str = "en",
    revision: str | None = None,
) -> list[SampleInput]:
    if os.path.isfile(source) or source.endswith(".lst"):
        return _load_meta_lst(source, max_samples)
    if revision is None and source == SEEDTTS_DATASET_ID:
        revision = SEEDTTS_DATASET_REVISION
    return _load_hf_dataset(source, split, revision, max_samples)


def _extract_librispeech_audio_bytes(audio: object, *, sample_id: str) -> bytes:
    if isinstance(audio, (bytes, bytearray)):
        return bytes(audio)
    if isinstance(audio, dict):
        value = audio.get("bytes")
        if isinstance(value, (bytes, bytearray)):
            return bytes(value)
        path = audio.get("path")
        if isinstance(path, str) and Path(path).is_file():
            return Path(path).read_bytes()
    raise ValueError(f"LibriSpeech sample {sample_id} has no readable audio bytes")


def _modelscope_dataset_cache_root() -> Path:
    cache_home = os.environ.get("MODELSCOPE_CACHE")
    if cache_home:
        return Path(cache_home).expanduser() / "datasets"
    return Path.home() / ".cache" / "modelscope" / "hub" / "datasets"


def _find_modelscope_cached_split_files(
    source: str,
    *,
    split: str,
    subset: str,
    revision: str | None = None,
    cache_root: Path | None = None,
) -> list[Path]:
    """Find a prepared datasets Arrow split without contacting ModelScope."""

    root = cache_root or _modelscope_dataset_cache_root()
    if not root.is_dir() or "/" not in source:
        return []

    cache_key = source.replace("/", "___").casefold()
    dataset_dirs = [
        path
        for path in root.iterdir()
        if path.is_dir() and path.name.casefold() == cache_key
    ]
    candidates: list[tuple[float, list[Path]]] = []
    for dataset_dir in dataset_dirs:
        for info_path in dataset_dir.glob("*/*/*/dataset_info.json"):
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if str(info.get("config_name", "default")) != subset:
                continue
            if split not in info.get("splits", {}):
                continue
            if revision is not None and info_path.parent.name != revision:
                continue
            split_marker = f"-{split}"
            arrow_files = sorted(
                path
                for path in info_path.parent.glob("*.arrow")
                if path.name.endswith(f"{split_marker}.arrow")
                or f"{split_marker}-" in path.name
            )
            if arrow_files:
                candidates.append((info_path.stat().st_mtime, arrow_files))

    if not candidates:
        return []
    return max(candidates, key=lambda candidate: candidate[0])[1]


def _load_cached_arrow_files(arrow_files: list[Path]):
    from datasets import Dataset, concatenate_datasets

    datasets = [Dataset.from_file(str(path)) for path in arrow_files]
    return datasets[0] if len(datasets) == 1 else concatenate_datasets(datasets)


def load_librispeech_samples(
    source: str = LIBRISPEECH_DATASET_ID,
    max_samples: int | None = None,
    *,
    split: str = LIBRISPEECH_EVAL_SPLIT,
    subset: str = LIBRISPEECH_SUBSET,
    revision: str | None = None,
    dataset_hub: str = "modelscope",
    offline: bool = False,
) -> list[SampleInput]:
    """Load and locally stage EvalScope's concatenated LibriSpeech records."""

    try:
        from datasets import Audio
    except ImportError as exc:
        raise RuntimeError("LibriSpeech loading requires `datasets`") from exc

    source_path = Path(source).expanduser()
    arrow_files: list[Path] = []
    if source_path.is_file() and source_path.suffix == ".arrow":
        arrow_files = [source_path]
    elif offline and dataset_hub == "modelscope":
        arrow_files = _find_modelscope_cached_split_files(
            source,
            split=split,
            subset=subset,
            revision=revision,
        )
        if not arrow_files:
            raise FileNotFoundError(
                "No prepared ModelScope cache was found for "
                f"{source} subset={subset} split={split} under "
                f"{_modelscope_dataset_cache_root()}. Run once with "
                "DATASET_OFFLINE=0 to populate it."
            )

    if arrow_files:
        print(
            "Loading LibriSpeech directly from local Arrow cache: "
            + ", ".join(str(path) for path in arrow_files),
            flush=True,
        )
        dataset = _load_cached_arrow_files(arrow_files)
    else:
        if offline:
            raise ValueError(
                "Offline LibriSpeech loading supports a local .arrow file or "
                "a prepared ModelScope cache"
            )
        try:
            from evalscope.api.dataset.hub import load_dataset_from_hub
        except ImportError as exc:
            raise RuntimeError(
                "Online LibriSpeech loading requires `evalscope` and the "
                "selected dataset hub client (for example `modelscope`)"
            ) from exc
        dataset = load_dataset_from_hub(
            data_id_or_path=source,
            split=split,
            subset=subset,
            data_source=dataset_hub,
            version=revision,
        )
    required = {"audio", "transcript", "audio_id", "audio_duration"}
    missing = required - set(dataset.column_names)
    if missing:
        raise ValueError(
            f"Dataset {source} subset={subset} split={split} is missing "
            f"columns: {missing}"
        )
    dataset = dataset.cast_column("audio", Audio(decode=False))
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    staging = Path(tempfile.mkdtemp(prefix="omniflow_librispeech_"))
    atexit.register(shutil.rmtree, str(staging), True)
    samples: list[SampleInput] = []
    for index, row in enumerate(dataset):
        sample_id = str(row["audio_id"])
        safe_id = "".join(
            character if character.isalnum() or character in "._-" else "_"
            for character in sample_id
        ).strip("._")
        audio_path = staging / f"{index:04d}_{safe_id or 'audio'}.wav"
        audio_path.write_bytes(
            _extract_librispeech_audio_bytes(row["audio"], sample_id=sample_id)
        )
        samples.append(
            SampleInput(
                sample_id=sample_id,
                ref_text=str(row["transcript"]),
                ref_audio=str(audio_path),
                target_text="",
            )
        )
    return samples


@functools.lru_cache(maxsize=1)
def _english_normalizer():
    try:
        from whisper.normalizers import EnglishTextNormalizer
    except ImportError as exc:
        raise RuntimeError(
            "SeedTTS English WER parity requires openai-whisper"
        ) from exc
    return EnglishTextNormalizer()


def _normalize_librispeech_text(text: str) -> str:
    try:
        from evalscope.metrics.utils.text_normalizer.wer import (
            EvaluationTokenizer,
            normalize_text as evalscope_normalize_text,
        )
    except ImportError as exc:
        raise RuntimeError("LibriSpeech WER parity requires `evalscope`") from exc
    normalized = evalscope_normalize_text(text, "en")
    tokenizer = EvaluationTokenizer(
        tokenizer_type="none",
        lowercase=True,
        punctuation_removal=True,
        character_tokenization=False,
    )
    return tokenizer.tokenize(normalized)


def _normalize_text(text: str, lang: str, benchmark: str = "seedtts") -> str:
    if benchmark == "librispeech":
        return _normalize_librispeech_text(text)
    if lang == "zh":
        try:
            from zhon.hanzi import punctuation as zh_punctuation
        except ImportError as exc:
            raise RuntimeError("SeedTTS Chinese WER parity requires zhon") from exc
        import string

        for character in zh_punctuation + string.punctuation:
            if character != "'":
                text = text.replace(character, "")
        text = text.replace(" ", "").replace("\u3000", "").strip()
        return " ".join(text)
    return _english_normalizer()(text)


def _score(
    sample: SampleInput,
    result: RequestResult,
    lang: str,
    benchmark: str = "seedtts",
) -> ScoredOutput:
    output = ScoredOutput(
        sample_id=sample.sample_id,
        target_text=sample.ref_text,
        hypothesis=result.text,
        audio_duration_s=result.audio_duration_s,
        latency_s=result.latency_s,
        error=result.error,
    )
    if not result.is_success:
        return output
    try:
        from jiwer import process_words
    except ImportError as exc:
        raise RuntimeError("SeedTTS WER parity requires jiwer") from exc
    output.ref_norm = _normalize_text(sample.ref_text, lang, benchmark)
    output.hyp_norm = _normalize_text(result.text, lang, benchmark)
    if not output.ref_norm:
        output.error = "Empty reference after normalization"
        return output
    measures = process_words(output.ref_norm, output.hyp_norm)
    output.wer = float(measures.wer)
    output.substitutions = int(measures.substitutions)
    output.deletions = int(measures.deletions)
    output.insertions = int(measures.insertions)
    output.hits = int(measures.hits)
    output.is_success = True
    return output


def _audio_location(path: str, transport: str) -> str:
    audio_path = Path(path).expanduser().resolve()
    if transport == "file-url":
        return audio_path.as_uri()
    encoded = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    return f"data:audio/wav;base64,{encoded}"


def _build_payload(args: argparse.Namespace, sample: SampleInput) -> dict[str, Any]:
    return {
        "name": "send_request",
        "meta": {"session_id": f"qwen3-asr-{sample.sample_id}-{uuid.uuid4().hex}"},
        "timeout": args.timeout,
        "input_params": {
            "input_request": {
                "messages": [{
                    "role": "user",
                    "content": [{
                        "type": "audio_url",
                        "audio_url": {
                            "url": _audio_location(sample.ref_audio, args.audio_transport)
                        },
                    }],
                }],
                "language": args.lang,
                "return_timestamps": args.return_timestamps,
                "sampling_params": {
                    "temperature": args.temperature,
                    "max_new_tokens": args.max_new_tokens,
                    "top_p": 1.0,
                    "top_k": 1,
                    "repetition_penalty": 1.0,
                    "skip_special_tokens": True,
                },
                "input_extra_infos": {},
            }
        },
    }


def _native_spec(url, args, sample):
    from omni_flow.utils.client.batch import http_spec
    return http_spec(url, dict(model="qwen3-asr-chat", language=args.lang,
        return_timestamps=json.dumps(args.return_timestamps), max_new_tokens=str(args.max_new_tokens),
        temperature=str(args.temperature), messages=[dict(role="user", content=[dict(type="audio_url",
            audio_url=dict(url=Path(sample.ref_audio).resolve().as_uri()))])]), audio=True,
        audio_fields=("model", "language", "return_timestamps", "max_new_tokens", "temperature"))


def run_asr_transcription(samples, *, args, concurrency, warmup_samples=()):
    from omni_flow.utils.client.batch import run_batch, measured_wall_s, artifact_directory
    url = f"http://{args.host}:{args.port}/v1/audio/transcriptions"
    # Input errors remain per-sample failures; no invalid input enters admission.
    results = [RequestResult(request_id=sample.sample_id) for sample in samples]
    specs, indices = [], []
    for index, sample in enumerate(samples):
        try:
            results[index].audio_duration_s = wav_duration_seconds(sample.ref_audio)
            specs.append(_native_spec(url,args,sample)); indices.append(index)
        except (OSError, ValueError, WavMetadataError) as exc:
            results[index].error = f"{type(exc).__name__}: {exc}"
    if not specs:
        return results, 0.0
    warmup = [_native_spec(url,args,sample) for sample in warmup_samples]
    requested_directory=getattr(args,"native_output_dir",None)
    if requested_directory is None and getattr(args,"output",None):
        requested_directory=Path(args.output).with_suffix(".native")
    directory=artifact_directory(requested_directory,prefix="asr-batch")
    native = run_batch(specs,warmup,concurrency=concurrency,
        warmup_concurrency=concurrency,timeout_s=args.timeout+30,directory=directory)
    evidence={key:native[key] for key in ("passed","interrupted","errors","raw_events_file","client_sha256","timing_identity")}
    for result in results:result.native_evidence=dict(evidence)
    sent = set()
    for row in native["requests"]:
        index = indices[int(row["id"].rsplit("-",1)[1])]; sent.add(index)
        result = results[index]
        result.status = row["status"]
        result.native_evidence["arrival"]={key:row[key] for key in ("id","start_ns","headers_ns","terminal_ns","drained_ns")}
        result.latency_s = (row["drained_ns"]-row["start_ns"])/1e9
        try:
            if row.get("error"): raise RuntimeError(row["error"])
            completion = json.loads(b"".join(base64.b64decode(event["data_base64"]) for event in row["events"]))
            result.text = str(completion.get("text") or "").strip()
            from omni_flow.utils.client.tokens import completion_tokens
            result.output_tokens = completion_tokens(completion.get("usage"))
            result.timestamps = completion.get("timestamps")
            result.timestamp_unit = "ms" if result.timestamps is not None else None
            if args.return_timestamps and not isinstance(result.timestamps,list):
                raise ValueError("Requested timestamps missing from terminal response")
            if not result.text: raise ValueError("empty transcript")
            result.is_success = True
            if result.audio_duration_s > 0: result.rtf = result.latency_s/result.audio_duration_s
        except (ValueError, TypeError, RuntimeError) as exc:
            result.error = f"{type(exc).__name__}: {exc}"
    for index in indices:
        if index not in sent: results[index].error = "native request not started; " + "; ".join(native["errors"])
    if not native["passed"] or native["interrupted"] or native["errors"]:
        error="native batch rejected: interrupted="+str(native["interrupted"])+"; "+"; ".join(native["errors"])
        for result in results:
            result.is_success=False
            result.error="; ".join(filter(None,(result.error,error)))
    return results, measured_wall_s(native)


def _fetch_worker_snapshot(host, port):
    from omni_flow.utils.client.batch import run_batch
    try:
        from omni_flow.utils.client.batch import artifact_directory
        native = run_batch([dict(url=f"http://{host}:{port}/workers",method="GET",headers={},body=b"",
            framing="json",terminal=None)],[],concurrency=1,warmup_concurrency=1,timeout_s=2,
            directory=artifact_directory(prefix="worker-snapshot"))
        if not native["passed"]: return None
        return json.loads(b"".join(base64.b64decode(event["data_base64"]) for event in native["requests"][0]["events"]))
    except Exception:
        return None


def _summary_values(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": statistics.fmean(values) if values else None,
        "median": _percentile(values, 0.5),
        "p95": _percentile(values, 0.95),
        "p99": _percentile(values, 0.99),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "count": len(values),
    }


def build_asr_eval_results(
    samples: list[SampleInput],
    outputs: list[RequestResult],
    wall_clock_s: float,
    lang: str,
    *,
    model_path: str,
    concurrency: int,
    include_stream_metrics: bool,
    benchmark: str = "seedtts",
) -> dict[str, Any]:
    by_id = {result.request_id: result for result in outputs}
    scored: list[ScoredOutput] = []
    per_sample: list[dict[str, Any]] = []
    successful_results: list[RequestResult] = []
    for sample in samples:
        result = by_id.get(sample.sample_id) or RequestResult(
            sample.sample_id, error="No transcription"
        )
        score = _score(sample, result, lang, benchmark)
        scored.append(score)
        if score.is_success:
            successful_results.append(result)
        per_sample.append({
            "id": score.sample_id,
            "audio_path": sample.ref_audio,
            "is_success": score.is_success,
            "wer": score.wer if score.is_success else None,
            "ref_text": score.target_text,
            "hyp_text": score.hypothesis,
            "timestamps": result.timestamps,
            "timestamp_unit": result.timestamp_unit,
            "native_evidence": result.native_evidence,
            "ref_norm": score.ref_norm,
            "hyp_norm": score.hyp_norm,
            "audio_duration_s": score.audio_duration_s,
            "latency_s": score.latency_s,
            "rtf": result.rtf,
            "text_ttft_s": result.text_ttft_s if include_stream_metrics else None,
            "inter_chunk_s": result.inter_chunk_s if include_stream_metrics else [],
            "tpot_s": result.tpot_s,
            "encoder_prefill_s": result.encoder_prefill_s,
            "llm_prefill_s": result.llm_prefill_s,
            "output_tokens": result.output_tokens,
            "delta_events": result.delta_events,
            "substitutions": score.substitutions,
            "deletions": score.deletions,
            "insertions": score.insertions,
            "hits": score.hits,
            "error": score.error,
        })

    successes = [item for item in scored if item.is_success]
    wers = [item.wer for item in successes]
    total_errors = sum(
        item.substitutions + item.deletions + item.insertions for item in successes
    )
    total_reference = sum(
        item.substitutions + item.deletions + item.hits for item in successes
    )
    corpus_wer = total_errors / total_reference if total_reference else 0.0
    summary = {
        "lang": lang,
        "total_samples": len(scored),
        "evaluated": len(successes),
        "skipped": len(scored) - len(successes),
        "wer_corpus": corpus_wer,
        "corpus_wer": corpus_wer,
        "wer_per_sample_mean": statistics.fmean(wers) if wers else 0.0,
        "wer_per_sample_median": _percentile(wers, 0.5) or 0.0,
        "wer_per_sample_std": statistics.pstdev(wers) if wers else 0.0,
        "wer_per_sample_p95": _percentile(wers, 0.95) or 0.0,
        "wer_per_sample_max": max(wers) if wers else 0.0,
    }
    latencies = [item.latency_s for item in successful_results]
    rtfs = [item.rtf for item in successful_results if item.rtf is not None]
    audio_seconds = sum(item.audio_duration_s for item in successful_results)
    latency_stats = _summary_values(latencies)
    rtf_stats = _summary_values([float(value) for value in rtfs])
    speed: dict[str, Any] = {
        "asr_model": model_path,
        "asr_concurrency": concurrency,
        "throughput_samples_per_s": (
            len(successful_results) / wall_clock_s if wall_clock_s else 0.0
        ),
        "rtfx": audio_seconds / wall_clock_s if wall_clock_s else 0.0,
        "latency_mean_s": latency_stats["mean"],
        "latency_median_s": latency_stats["median"],
        "latency_p95_s": latency_stats["p95"],
        "latency_p99_s": latency_stats["p99"],
        "rtf_mean": rtf_stats["mean"],
        "rtf_median": rtf_stats["median"],
        "rtf_p95": rtf_stats["p95"],
    }
    for stage in ("encoder", "llm"):
        values = [
            value
            for item in successful_results
            if (value := getattr(item, f"{stage}_prefill_s")) is not None
        ]
        stats = _summary_values([float(value) for value in values])
        speed.update({
            f"{stage}_prefill_{name}_s": value
            for name, value in stats.items()
        })
    tpots = [item.tpot_s for item in successful_results if item.tpot_s is not None]
    tpot_stats = _summary_values([float(value) for value in tpots])
    speed.update({f"tpot_{name}_s": value for name, value in tpot_stats.items()})
    output_tokens = [
        float(item.output_tokens)
        for item in successful_results
        if item.output_tokens is not None
    ]
    output_token_stats = _summary_values(output_tokens)
    speed.update({
        f"output_tokens_{name}": value
        for name, value in output_token_stats.items()
    })
    if include_stream_metrics:
        ttfts = [
            item.text_ttft_s
            for item in successful_results
            if item.text_ttft_s is not None
        ]
        inter_chunks = [
            interval for item in successful_results for interval in item.inter_chunk_s
        ]
        ttft_stats = _summary_values([float(value) for value in ttfts])
        itl_stats = _summary_values(inter_chunks)
        speed.update({
            "text_ttft_mean_s": ttft_stats["mean"],
            "text_ttft_median_s": ttft_stats["median"],
            "text_ttft_p95_s": ttft_stats["p95"],
            "text_ttft_p99_s": ttft_stats["p99"],
            "inter_chunk_mean_s": itl_stats["mean"],
            "inter_chunk_p95_s": itl_stats["p95"],
            "inter_chunk_p99_s": itl_stats["p99"],
        })
    return {"summary": summary, "speed": speed, "per_sample": per_sample}


class ResourceMonitor:
    """Independent resource diagnostics; never schedules traffic or supplies latency clocks."""

    def __init__(self, gpu_index: int, interval_s: float, gpu_process_pids: list[int]):
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self.gpu_process_pids = set(gpu_process_pids)
        self.samples: list[dict[str, float | None]] = []
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "ResourceMonitor":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        try:
            import psutil
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            psutil.cpu_percent(interval=None)
            while not self._stop.is_set():
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
                process_memory = 0.0
                seen = False
                for process in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                    if int(process.pid) in self.gpu_process_pids:
                        process_memory += float(process.usedGpuMemory) / 1024**2
                        seen = True
                self.samples.append({
                    "gpu_memory_used_mib": float(memory.used) / 1024**2,
                    "gpu_process_memory_mib": process_memory if seen else None,
                    "gpu_util_percent": float(utilization.gpu),
                    "power_w": float(power),
                    "system_cpu_percent": float(psutil.cpu_percent(interval=None)),
                    "gpu_process_cpu_percent": None,
                })
                self._stop.wait(self.interval_s)
            pynvml.nvmlShutdown()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(5.0, self.interval_s * 5))
        if not self.samples:
            return {
                "available": False,
                "sample_interval_s": self.interval_s,
                "samples": 0,
                "error": self.error,
            }
        result: dict[str, Any] = {
            "available": True,
            "sample_interval_s": self.interval_s,
            "samples": len(self.samples),
            "error": self.error,
        }
        for key in self.samples[0]:
            values = [
                float(sample[key]) for sample in self.samples if sample[key] is not None
            ]
            result[key] = (
                {
                    "mean": statistics.fmean(values),
                    "steady_mean": statistics.fmean(values[-max(1, min(len(values), 25)):]),
                    "min": min(values),
                    "max": max(values),
                }
                if values
                else None
            )
        return result


def _worker_delta(before: dict | None, after: dict | None) -> dict[str, Any]:
    if not before or not after:
        return {}
    def by_id(snapshot: dict, key: str) -> dict[str, int]:
        return {
            str(worker.get("display_id")): int(worker.get(key, 0))
            for worker in snapshot.get("workers", [])
        }
    output: dict[str, Any] = {}
    for key in ("routed_requests", "successful_requests", "failed_requests"):
        old, new = by_id(before, key), by_id(after, key)
        deltas = {worker: value - old.get(worker, 0) for worker, value in new.items()}
        output[f"total_{key}"] = sum(deltas.values())
        if key == "routed_requests":
            output["per_worker_routed"] = deltas
    return output


def _save_raw_per_sample(
    raw_dir: str, concurrency: int, label: str, per_sample: list[dict[str, Any]]
) -> None:
    path = Path(raw_dir) / f"conc{concurrency}_{label}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in per_sample:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _run_repeat(
    args: argparse.Namespace,
    samples: list[SampleInput],
    concurrency: int,
    repeat: int,
    warmup_samples=(),
) -> dict[str, Any]:
    monitor = (
        None
        if args.disable_resource_monitor
        else ResourceMonitor(
            args.gpu_index, args.monitor_interval_s, args.gpu_process_pids or []
        ).start()
    )
    before = _fetch_worker_snapshot(args.host, args.port)
    try:
        outputs, wall_clock_s = run_asr_transcription(
            samples, args=args, concurrency=concurrency, warmup_samples=warmup_samples
        )
    finally:
        resources = (
            monitor.stop()
            if monitor is not None
            else {"available": False, "error": "resource monitoring disabled"}
        )
    after = _fetch_worker_snapshot(args.host, args.port)
    benchmark = build_asr_eval_results(
        samples,
        outputs,
        wall_clock_s,
        args.lang,
        model_path=args.model_path,
        concurrency=concurrency,
        include_stream_metrics=args.stream,
        benchmark=args.benchmark,
    )
    summary, speed = benchmark["summary"], benchmark["speed"]
    has_samples = summary["evaluated"] > 0
    result: dict[str, Any] = {
        "passed": len(outputs)==len(samples) and all(item.is_success and item.native_evidence and item.native_evidence["passed"]
            and not item.native_evidence["interrupted"] and not item.native_evidence["errors"] for item in outputs),
        "concurrency": concurrency,
        "repeat": repeat,
        "evaluated": summary["evaluated"],
        "total": summary["total_samples"],
        "skipped": summary["skipped"],
        "corpus_wer": summary["corpus_wer"] if has_samples else None,
        "per_sample_wer_max": summary["wer_per_sample_max"] if has_samples else None,
        "wall_clock_s": wall_clock_s,
        "throughput_samples_per_s": speed["throughput_samples_per_s"],
        "rtfx": speed["rtfx"],
        "latency_mean_s": speed["latency_mean_s"] if has_samples else None,
        "latency_median_s": speed["latency_median_s"] if has_samples else None,
        "latency_p95_s": speed["latency_p95_s"] if has_samples else None,
        "latency_p99_s": speed["latency_p99_s"] if has_samples else None,
        "rtf_mean": speed["rtf_mean"] if has_samples else None,
        "rtf_p95": speed["rtf_p95"] if has_samples else None,
        "tpot_mean_s": speed["tpot_mean_s"] if has_samples else None,
        "tpot_p95_s": speed["tpot_p95_s"] if has_samples else None,
        "output_tokens_mean": speed["output_tokens_mean"] if has_samples else None,
        "output_tokens_p95": speed["output_tokens_p95"] if has_samples else None,
        "worker": _worker_delta(before, after),
        "resources": resources,
        "per_sample": benchmark["per_sample"],
    }
    for key in (*TTFT_KEYS, *PREFILL_KEYS):
        if key in speed:
            result[key] = speed[key]
    if args.sample_util:
        result["utilization"] = {
            "available": resources.get("available", False),
            "gpu_util_percent": resources.get("gpu_util_percent"),
            "system_cpu_percent": resources.get("system_cpu_percent"),
        }
    if args.save_raw_dir:
        _save_raw_per_sample(
            args.save_raw_dir, concurrency, f"rep{repeat}", benchmark["per_sample"]
        )
    return result


def _aggregate(repeats: list[dict[str, Any]]) -> dict[str, Any]:
    if not repeats:
        raise ValueError("At least one repeat is required")
    def stat(key: str) -> dict[str, Any]:
        values = [repeat[key] for repeat in repeats if repeat.get(key) is not None]
        return (
            {
                "mean": statistics.fmean(values),
                "min": min(values),
                "max": max(values),
                "n": len(values),
            }
            if values
            else {"mean": None, "min": None, "max": None, "n": 0}
        )
    def resource_metric(*path: str) -> dict[str, Any] | None:
        values: list[float] = []
        for repeat in repeats:
            current: Any = repeat.get("resources")
            for key in path:
                current = current.get(key) if isinstance(current, dict) else None
            if isinstance(current, (int, float)):
                values.append(float(current))
        return (
            {
                "per_repeat": values,
                "mean": statistics.fmean(values),
                "min": min(values),
                "max": max(values),
            }
            if values
            else None
        )
    aggregate: dict[str, Any] = {
        "passed": all(repeat.get("passed") is True for repeat in repeats),
        "concurrency": repeats[0]["concurrency"],
        "repeats": len(repeats),
        "evaluated": sum(repeat["evaluated"] for repeat in repeats),
        "total": sum(repeat["total"] for repeat in repeats),
        "skipped": sum(repeat["skipped"] for repeat in repeats),
        "corpus_wer": stat("corpus_wer"),
        "per_sample_wer_max": stat("per_sample_wer_max"),
        "wall_clock_s": stat("wall_clock_s"),
        "throughput_samples_per_s": stat("throughput_samples_per_s"),
        "rtfx": stat("rtfx"),
        "latency_mean_s": stat("latency_mean_s"),
        "latency_median_s": stat("latency_median_s"),
        "latency_p95_s": stat("latency_p95_s"),
        "latency_p99_s": stat("latency_p99_s"),
        "rtf_mean": stat("rtf_mean"),
        "rtf_p95": stat("rtf_p95"),
        "tpot_mean_s": stat("tpot_mean_s"),
        "tpot_p95_s": stat("tpot_p95_s"),
        "output_tokens_mean": stat("output_tokens_mean"),
        "output_tokens_p95": stat("output_tokens_p95"),
        "resources": {
            "gpu_memory_used_peak_mib": resource_metric("gpu_memory_used_mib", "max"),
            "gpu_memory_used_steady_mib": resource_metric(
                "gpu_memory_used_mib", "steady_mean"
            ),
            "gpu_process_memory_peak_mib": resource_metric(
                "gpu_process_memory_mib", "max"
            ),
            "power_peak_w": resource_metric("power_w", "max"),
            "system_cpu_peak_percent": resource_metric("system_cpu_percent", "max"),
            "gpu_process_cpu_peak_percent": resource_metric(
                "gpu_process_cpu_percent", "max"
            ),
            "monitor_errors": [
                repeat.get("resources", {}).get("error")
                for repeat in repeats
                if repeat.get("resources", {}).get("error")
            ],
        },
        "per_repeat": repeats,
    }
    for key in (*TTFT_KEYS, *PREFILL_KEYS):
        if any(key in repeat for repeat in repeats):
            aggregate[key] = stat(key)
    return aggregate


def _format_metric(value: float | None, digits: int, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:.{digits}f}{suffix}"


def _format_ms(seconds: float | None) -> str:
    return "N/A" if seconds is None else f"{seconds * 1000.0:.2f} ms"


def _per_sample_stats(
    rows: list[dict[str, Any]], key: str, *, scale: float = 1.0
) -> dict[str, float | None]:
    values = [
        float(row[key]) * scale
        for row in rows
        if row.get("is_success") and row.get(key) is not None
    ]
    return _summary_values(values)


def _print_stats(label: str, stats: dict[str, float | None], digits: int) -> None:
    if not stats["count"]:
        print(f"{label}: N/A")
        return
    print(
        f"{label}: mean={stats['mean']:.{digits}f}, "
        f"median={stats['median']:.{digits}f}, "
        f"p95={stats['p95']:.{digits}f}, p99={stats['p99']:.{digits}f}, "
        f"min={stats['min']:.{digits}f}, max={stats['max']:.{digits}f}"
    )


def _print_latency_run(result: dict[str, Any], args: argparse.Namespace) -> None:
    """Print the same request/summary layout as qwen3_asr_latency_client.py."""

    rows = result["per_sample"]
    total = len(rows)
    for request, row in enumerate(rows, 1):
        if not row["is_success"]:
            print(
                f"[{request}/{total}] request={request} sample={row['id']} "
                f"ERROR: {row['error']}"
            )
            continue
        rtf = "N/A" if row["rtf"] is None else f"{row['rtf']:.4f}"
        wer = "" if row["wer"] is None else f", WER={row['wer']:.4f}"
        print(
            f"[{request}/{total}] request={request} sample={row['id']} "
            f"TTFT={_format_ms(row['text_ttft_s'])}, "
            f"Encoder prefill={_format_ms(row['encoder_prefill_s'])}, "
            f"LLM prefill={_format_ms(row['llm_prefill_s'])}, "
            f"TPOT(est.)={_format_ms(row['tpot_s'])}, "
            f"E2E={_format_ms(row['latency_s'])}, RTF={rtf}, "
            f"audio={row['audio_duration_s']:.2f}s, "
            f"tokens={row['output_tokens']}, deltas={row['delta_events']}"
            f"{wer}"
        )
        if args.print_text:
            print(f"  ref: {row['ref_text']}")
            print(f"  hyp: {row['hyp_text']}")

    successful = sum(bool(row["is_success"]) for row in rows)
    print("\nSummary")
    print(f"Successful/failed: {successful}/{total - successful}")
    print(f"Concurrency: {result['concurrency']}")
    print(f"Measured wall time: {result['wall_clock_s']:.3f} s")
    print(
        "Successful throughput: "
        f"{result['throughput_samples_per_s']:.3f} requests/s"
    )
    _print_stats("TTFT ms", _per_sample_stats(rows, "text_ttft_s", scale=1000), 2)
    _print_stats(
        "Encoder prefill ms",
        _per_sample_stats(rows, "encoder_prefill_s", scale=1000),
        2,
    )
    _print_stats(
        "LLM prefill ms",
        _per_sample_stats(rows, "llm_prefill_s", scale=1000),
        2,
    )
    _print_stats(
        "TPOT (client estimate) ms",
        _per_sample_stats(rows, "tpot_s", scale=1000),
        2,
    )
    _print_stats("E2E ms", _per_sample_stats(rows, "latency_s", scale=1000), 2)
    _print_stats("RTF", _per_sample_stats(rows, "rtf"), 4)
    _print_stats("Input audio duration s", _per_sample_stats(rows, "audio_duration_s"), 2)
    _print_stats("Output tokens", _per_sample_stats(rows, "output_tokens"), 2)
    print(f"Corpus WER: {_format_metric(result['corpus_wer'], 4)}")
    if (
        args.benchmark == "librispeech"
        and result["corpus_wer"] is not None
        and result["corpus_wer"] > 0.5
        and any(float(row["audio_duration_s"]) > 30 for row in rows)
    ):
        print(
            "WARNING: high WER on >30 s inputs; check whether the service audio "
            "feature extractor is truncating LibriSpeech-concat samples."
        )


def _print_table(aggregates: list[dict[str, Any]]) -> None:
    include_ttft = any("text_ttft_mean_s" in aggregate for aggregate in aggregates)
    header = (
        "| conc | valid reps (lat/RTF/WER) | evaluated/requests | "
        "wall(s) mean | req/s mean | req/s best | RTFx mean | lat mean(s) | "
        "lat p50(s) | lat p95(s) | TPOT mean(ms) | TPOT p95(ms) | "
        "tokens mean | tokens p95 | RTF mean | RTF p95 | "
    )
    if include_ttft:
        header += "TTFT mean(s) | TTFT p95(s) | ITL mean(s) | "
    header += "corpus WER | max WER |"
    print("\n" + header)
    print("|---:" * (21 if include_ttft else 18) + "|")
    for aggregate in aggregates:
        row = (
            f"| {aggregate['concurrency']} "
            f"| {aggregate['latency_mean_s']['n']}/{aggregate['repeats']} / "
            f"{aggregate['rtf_mean']['n']}/{aggregate['repeats']} / "
            f"{aggregate['corpus_wer']['n']}/{aggregate['repeats']} "
            f"| {aggregate['evaluated']}/{aggregate['total']} "
            f"| {_format_metric(aggregate['wall_clock_s']['mean'], 3)} "
            f"| {_format_metric(aggregate['throughput_samples_per_s']['mean'], 3)} "
            f"| {_format_metric(aggregate['throughput_samples_per_s']['max'], 3)} "
            f"| {_format_metric(aggregate['rtfx']['mean'], 3)} "
            f"| {_format_metric(aggregate['latency_mean_s']['mean'], 3)} "
            f"| {_format_metric(aggregate['latency_median_s']['mean'], 3)} "
            f"| {_format_metric(aggregate['latency_p95_s']['mean'], 3)} "
            f"| {_format_metric(aggregate['tpot_mean_s']['mean'] * 1000 if aggregate['tpot_mean_s']['mean'] is not None else None, 2)} "
            f"| {_format_metric(aggregate['tpot_p95_s']['mean'] * 1000 if aggregate['tpot_p95_s']['mean'] is not None else None, 2)} "
            f"| {_format_metric(aggregate['output_tokens_mean']['mean'], 1)} "
            f"| {_format_metric(aggregate['output_tokens_p95']['mean'], 1)} "
            f"| {_format_metric(aggregate['rtf_mean']['mean'], 4)} "
            f"| {_format_metric(aggregate['rtf_p95']['mean'], 4)} "
        )
        if include_ttft:
            row += (
                f"| {_format_metric(aggregate.get('text_ttft_mean_s', {}).get('mean'), 4)} "
                f"| {_format_metric(aggregate.get('text_ttft_p95_s', {}).get('mean'), 4)} "
                f"| {_format_metric(aggregate.get('inter_chunk_mean_s', {}).get('mean'), 4)} "
            )
        row += (
            f"| {_format_metric(aggregate['corpus_wer']['max'], 4)} "
            f"| {_format_metric(aggregate['per_sample_wer_max']['max'], 4)} |"
        )
        print(row)


def _run_command(*command: str) -> str | None:
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=10, check=False
        )
        return completed.stdout.strip() if completed.returncode == 0 else None
    except Exception:
        return None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _collect_provenance(
    args: argparse.Namespace,
    dataset_revision: str | None,
    evaluation_input_sha256: str,
    server_config: dict[str, Any],
) -> dict[str, Any]:
    status = _run_command("git", "status", "--porcelain")
    return {
        "schema_version": 1,
        "repository": {
            "commit": _run_command("git", "rev-parse", "HEAD"),
            "branch": _run_command("git", "branch", "--show-current"),
            "dirty": None if status is None else bool(status),
        },
        "host": {
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
        },
        "gpu": {
            "nvidia_smi_csv": _run_command(
                "nvidia-smi",
                "--query-gpu=index,name,uuid,memory.total,driver_version,pstate,"
                "power.limit,clocks.sm,clocks.mem,compute_cap",
                "--format=csv,noheader,nounits",
            ),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "packages": {
            name: _package_version(name)
            for name in ("torch", "sglang", "transformers", "omni-flow")
        },
        "artifacts": {
            "requested_model_id": args.model_path,
            "declared_model_revision": args.model_revision,
            "benchmark": args.benchmark,
            "dataset_id": args.meta,
            "dataset_hub": args.dataset_hub,
            "dataset_subset": args.dataset_subset,
            "dataset_split": args.dataset_split,
            "dataset_revision": dataset_revision,
            "evaluation_input_sha256": evaluation_input_sha256,
        },
        "normalization": {
            "en": (
                "EvalScope LibriSpeech English normalizer and evaluation tokenizer"
                if args.benchmark == "librispeech"
                else "whisper.normalizers.EnglishTextNormalizer"
            ),
            "zh": "strip zhon+ASCII punctuation, remove spaces, score characters",
        },
        "launch_command": args.launch_command,
        "declared_server_config": server_config,
    }


def _sweep(
    args: argparse.Namespace,
    samples: list[SampleInput],
    concurrencies: list[int],
) -> list[dict[str, Any]]:
    aggregates: list[dict[str, Any]] = []
    for concurrency in concurrencies:
        warmup_count = args.warmup_requests or (len(samples) if args.warmup else 0)
        warmup_samples = [samples[index % len(samples)] for index in range(warmup_count)]
        repeats: list[dict[str, Any]] = []
        for repeat in range(1, args.repeats + 1):
            result = _run_repeat(args, samples, concurrency, repeat, warmup_samples if repeat == 1 else ())
            repeats.append(result)
            if args.latency_output:
                if args.repeats > 1 or len(concurrencies) > 1:
                    print(f"\nConcurrency {concurrency}, repeat {repeat}")
                _print_latency_run(result, args)
                continue
            line = (
                f"[conc={concurrency} rep={repeat}] "
                f"wall={result['wall_clock_s']:.3f}s "
                f"thrpt={result['throughput_samples_per_s']:.3f}/s "
                f"rtfx={result['rtfx']:.3f} "
                f"lat_mean={_format_metric(result['latency_mean_s'], 3, 's')} "
                f"lat_p95={_format_metric(result['latency_p95_s'], 3, 's')} "
                f"rtf_mean={_format_metric(result['rtf_mean'], 4)} "
            )
            if "text_ttft_mean_s" in result:
                line += (
                    "ttft_mean="
                    f"{_format_metric(result['text_ttft_mean_s'], 4, 's')} "
                )
            if "encoder_prefill_mean_s" in result:
                line += (
                    "encoder_prefill_mean="
                    f"{_format_metric(result['encoder_prefill_mean_s'], 4, 's')} "
                    "llm_prefill_mean="
                    f"{_format_metric(result['llm_prefill_mean_s'], 4, 's')} "
                )
            line += (
                f"tpot_mean={_format_metric(result['tpot_mean_s'] * 1000 if result['tpot_mean_s'] is not None else None, 2, 'ms')} "
                f"tokens_mean={_format_metric(result['output_tokens_mean'], 1)} "
            )
            line += (
                f"corpus_wer={_format_metric(result['corpus_wer'], 4)} "
                f"evaluated={result['evaluated']}/{result['total']}"
            )
            print(line, flush=True)
        aggregate = _aggregate(repeats)
        if args.profile_events:
            aggregate["profile"] = {
                "available": False,
                "error": (
                    "Audio Transcriptions currently exposes no "
                    "/start_request_profile event endpoint"
                ),
            }
        aggregates.append(aggregate)
    return aggregates


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port", type=int, required=True, help="Port of the running OmniFlow entry."
    )
    parser.add_argument(
        "--benchmark",
        choices=["seedtts", "librispeech"],
        default="seedtts",
        help="Dataset adapter and WER normalization to use.",
    )
    parser.add_argument(
        "--meta",
        "--dataset",
        dest="meta",
        default=None,
        help=(
            "Dataset ID/path. SeedTTS also accepts a local meta.lst; defaults "
            "according to --benchmark."
        ),
    )
    parser.add_argument("--lang", default="en", choices=["en", "zh"])
    parser.add_argument(
        "--audio-dir",
        help="Exported split or audio/ directory; reads manifest order and defaults to file-url.",
    )
    parser.add_argument(
        "--dataset-hub",
        choices=["modelscope", "huggingface", "local"],
        default="modelscope",
        help="LibriSpeech data source used by EvalScope.",
    )
    parser.add_argument(
        "--dataset-offline",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Load LibriSpeech directly from an existing prepared ModelScope "
            "Arrow cache and never contact the hub."
        ),
    )
    parser.add_argument(
        "--dataset-split",
        default=None,
        help="Defaults to en/zh for SeedTTS or test_clean for LibriSpeech.",
    )
    parser.add_argument(
        "--dataset-subset",
        default=LIBRISPEECH_SUBSET,
        help="LibriSpeech subset passed to EvalScope's hub loader.",
    )
    parser.add_argument(
        "--max-samples", type=int, default=0, help="Limit samples (0 = full set)."
    )
    parser.add_argument(
        "--concurrencies",
        type=_parse_concurrencies,
        default=_parse_concurrencies(DEFAULT_CONCURRENCIES),
        help="Comma-separated positive ASR concurrency levels to sweep.",
    )
    parser.add_argument("--repeats", type=_positive_int, default=3)
    parser.add_argument("--model-path", default=QWEN3_ASR_MODEL_PATH)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--dataset-revision", default=None)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--quantization", default=None)
    parser.add_argument("--attention-backend", default=None)
    parser.add_argument("--mm-attention-backend", default=None)
    parser.add_argument(
        "--cuda-graph", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--torch-compile", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--max-running-requests", type=int, default=None)
    parser.add_argument("--mem-fraction-static", type=float, default=None)
    parser.add_argument(
        "--launch-command",
        default=(
            os.environ.get("OMNI_FLOW_BENCHMARK_LAUNCH_COMMAND")
            or os.environ.get("SGLANG_OMNI_BENCHMARK_LAUNCH_COMMAND")
        ),
    )
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--monitor-interval-s", type=float, default=0.2)
    parser.add_argument(
        "--gpu-process-pid",
        dest="gpu_process_pids",
        type=_positive_int,
        action="append",
    )
    parser.add_argument("--disable-resource-monitor", action="store_true")
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=0,
        help="Number of warmup requests, matching qwen3_asr_latency_client.py.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Include TTFT and inter-chunk metrics in aligned output.",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--latency-output",
        action="store_true",
        help=(
            "Print per-request and Summary sections matching the SGLang-Omni "
            "Qwen3-ASR latency client."
        ),
    )
    parser.add_argument(
        "--print-text",
        action="store_true",
        help="Print reference and hypothesis after every successful request.",
    )
    parser.add_argument("--save-raw-dir", default="")
    parser.add_argument("--profile-events", action="store_true")
    parser.add_argument("--profile-urls", default="")
    parser.add_argument("--profile-event-dir", default="/tmp/asr_bench_profile")
    parser.add_argument("--sample-util", action="store_true")
    parser.add_argument("--util-gpu-ids", default="")
    parser.add_argument("--util-interval", type=float, default=1.0)
    parser.add_argument("--fingerprint", action="store_true")
    # OmniFlow-only transport/sampling controls; upstream-compatible defaults
    # remain unchanged for every shared argument above.
    parser.add_argument("--native-output-dir",type=Path,help="retain native plans, events and executable identity here")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--temperature", type=float, default=0.01)
    parser.add_argument(
        "--return-timestamps", action=argparse.BooleanOptionalAction, default=True,
        help="Request forced alignment and save millisecond timestamps (default: enabled).",
    )
    parser.add_argument("--max-new-tokens", type=_positive_int, default=None)
    parser.add_argument(
        "--audio-transport",
        choices=["data-uri", "file-url"],
        default=None,
        help="data-uri uses base64 JSON; file-url requires a shared filesystem.",
    )
    args = parser.parse_args(argv)
    if args.audio_transport is None:
        args.audio_transport = "file-url" if args.audio_dir else "data-uri"
    if args.max_samples < 0:
        parser.error("max-samples must be non-negative")
    if args.warmup_requests < 0:
        parser.error("warmup-requests must be non-negative")
    if args.monitor_interval_s <= 0 or args.util_interval <= 0 or args.timeout <= 0:
        parser.error("monitor intervals and timeout must be positive")
    if args.benchmark == "librispeech" and args.lang != "en":
        parser.error("LibriSpeech-concat is an English-only benchmark")
    if args.meta is None:
        args.meta = (
            LIBRISPEECH_DATASET_ID
            if args.benchmark == "librispeech"
            else SEEDTTS_DATASET_ID
        )
    if args.dataset_split is None:
        args.dataset_split = (
            LIBRISPEECH_EVAL_SPLIT
            if args.benchmark == "librispeech"
            else args.lang
        )
    if args.max_new_tokens is None:
        args.max_new_tokens = 4096 if args.benchmark == "librispeech" else 256
    if args.output is None:
        args.output = f"qwen3-asr-{args.benchmark}.json"
    if not args.profile_urls:
        args.profile_urls = f"http://{args.host}:{args.port}"
    return args


def main() -> int:
    args = parse_args()
    maximum = args.max_samples if args.max_samples > 0 else None
    source_path = Path(args.meta).expanduser()
    is_local = source_path.exists() or args.meta.endswith(".lst")
    if args.audio_dir:
        args.meta = str(Path(args.audio_dir).expanduser().resolve())
        args.dataset_hub = "local"
        dataset_revision = None
        samples = load_audio_directory(args.audio_dir, maximum)
    elif args.benchmark == "librispeech":
        dataset_revision = None if is_local else args.dataset_revision
        if is_local:
            args.dataset_hub = "local"
        samples = load_librispeech_samples(
            args.meta,
            max_samples=maximum,
            split=args.dataset_split,
            subset=args.dataset_subset,
            revision=dataset_revision,
            dataset_hub=args.dataset_hub,
            offline=args.dataset_offline,
        )
    else:
        args.dataset_hub = "local" if is_local else "huggingface"
        args.dataset_subset = None
        dataset_revision = (
            None
            if is_local
            else (
                args.dataset_revision
                if args.dataset_revision is not None
                else (
                    SEEDTTS_DATASET_REVISION
                    if args.meta == SEEDTTS_DATASET_ID
                    else None
                )
            )
        )
        samples = load_seedtts_samples(
            args.meta,
            max_samples=maximum,
            split=args.dataset_split,
            revision=dataset_revision,
        )
    if not samples:
        raise RuntimeError(
            f"No {args.benchmark} samples loaded from {args.meta!r}"
        )
    evaluation_input_sha256 = _evaluation_input_sha256(samples, args.benchmark)
    print(
        f"Loaded {len(samples)} {args.benchmark} {args.dataset_split} samples; "
        f"sweeping concurrency={args.concurrencies} x {args.repeats} repeats "
        f"against {args.host}:{args.port} ({args.model_path})",
        flush=True,
    )
    aggregates = _sweep(args, samples, args.concurrencies)
    if not args.latency_output:
        _print_table(aggregates)

    server_config = {
        "dtype": args.dtype,
        "quantization": args.quantization,
        "attention_backend": args.attention_backend,
        "mm_attention_backend": args.mm_attention_backend,
        "cuda_graph": args.cuda_graph,
        "torch_compile": args.torch_compile,
        "max_running_requests": args.max_running_requests,
        "mem_fraction_static": args.mem_fraction_static,
    }
    payload: dict[str, Any] = {
        "passed": all(aggregate.get("passed") is True for aggregate in aggregates),
        "schema_version": 2,
        "provenance": _collect_provenance(
            args, dataset_revision, evaluation_input_sha256, server_config
        ),
        "config": {
            "host": args.host,
            "port": args.port,
            "benchmark": args.benchmark,
            "meta": args.meta,
            "dataset": args.meta,
            "dataset_hub": args.dataset_hub,
            "dataset_subset": args.dataset_subset,
            "dataset_split": args.dataset_split,
            "lang": args.lang,
            "return_timestamps": args.return_timestamps,
            "model_path": args.model_path,
            "declared_model_revision": args.model_revision,
            "dataset_revision": dataset_revision,
            "num_samples": len(samples),
            "concurrencies": args.concurrencies,
            "repeats": args.repeats,
            "warmup": (
                args.warmup_requests
                if args.warmup_requests
                else (len(samples) if args.warmup else 0)
            ),
            "stream": args.stream,
            "latency_output": args.latency_output,
            "metrics_definition": {
                "text_ttft_s": "request start to first non-empty text delta",
                "tpot_s": (
                    "unavailable for non-streaming Audio Transcriptions; never inferred from terminal text"
                ),
                "latency_s": "Rust CLOCK_MONOTONIC first send to response drain",
                "encoder_prefill_s": (
                    "server audio-encoder role wall time from admitted dynamic "
                    "batch execution through published encoder output"
                ),
                "llm_prefill_s": (
                    "server LLM role wall time from role invocation/admission "
                    "through its first SGLang output frame"
                ),
                "rtf": "E2E latency divided by input audio duration",
                "output_tokens": "explicit protocol completion_tokens; absent usage remains unknown",
            },
            "declared_server": server_config,
            "resource_monitor": {
                "enabled": not args.disable_resource_monitor,
                "gpu_index": args.gpu_index,
                "interval_s": args.monitor_interval_s,
                "gpu_process_pids": args.gpu_process_pids or [],
            },
            "profile_events": args.profile_events,
            "sample_util": args.sample_util,
            "omniflow": {
                "url": f"http://{args.host}:{args.port}/v1/audio/transcriptions",
                "audio_transport": args.audio_transport,
                "timeout": args.timeout,
                "temperature": args.temperature,
                "max_new_tokens": args.max_new_tokens,
            },
        },
        "results": aggregates,
    }
    if args.fingerprint:
        payload["environment_fingerprint"] = {
            "client": payload["provenance"],
            "server": {
                "available": False,
                "error": "OmniFlow entry exposes no benchmark identity endpoint",
            },
        }
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nWrote results to {output_path}")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
