"""Shared types and low-level helpers for dataset benchmark plugins."""

from __future__ import annotations

import ast
import importlib.util
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any


@dataclass
class Media:
    kind: str
    data: bytes
    mime_type: str


def image_media(data: bytes) -> Media:
    if data.startswith(b"\xff\xd8\xff"):
        mime_type = "image/jpeg"
    elif data.startswith(b"GIF"):
        mime_type = "image/gif"
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        mime_type = "image/webp"
    else:
        mime_type = "image/png"
    return Media("image", data, mime_type)


@dataclass
class Sample:
    sample_id: str
    prompt: str
    media: list[Media]
    reference: Any
    choices: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def parquet_rows(files: Iterable[Path]) -> Iterator[dict[str, Any]]:
    try:
        from pyarrow import parquet
    except ImportError as error:
        raise SystemExit(
            "benchmark requires pyarrow; install dependencies with "
            "`python3 -m pip install -r omni_flow/examples/benchmark/requirements.txt`"
        ) from error
    for path in sorted(files):
        parquet_file = parquet.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=8):
            yield from batch.to_pylist()


def image_bytes(value: Any, base_dir: Path | None = None) -> bytes:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return bytes(value["bytes"])
        value = value.get("path")
    if isinstance(value, str) and value:
        path = Path(value)
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        return path.read_bytes()
    raise ValueError("row does not contain image bytes or a readable image path")


def parse_options(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    if isinstance(value, str) and value.strip():
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return []
        if isinstance(parsed, (list, tuple)):
            return [str(item) for item in parsed]
    return []


def format_options(options: list[str]) -> str:
    return "\n".join(
        f"{chr(65 + index)}. {option}" for index, option in enumerate(options)
    )


def selected_rows(
    files: Iterable[Path], offset: int, limit: int | None
) -> Iterator[tuple[int, dict[str, Any]]]:
    emitted = 0
    for index, row in enumerate(parquet_rows(files)):
        if index < offset:
            continue
        if limit is not None and emitted >= limit:
            break
        emitted += 1
        yield index, row


def load_dataset(name: str) -> ModuleType:
    path = Path(__file__).parent.parent / name / "benchmark.py"
    if not path.is_file():
        raise ValueError(f"unknown dataset {name!r}: missing {path}")
    module_name = f"omni_benchmark_dataset_{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load dataset plugin: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    required = ("DEFAULT_SPLIT", "DEFAULT_MAX_TOKENS", "iter_samples", "evaluate", "summarize")
    missing = [attribute for attribute in required if not hasattr(module, attribute)]
    if missing:
        raise TypeError(f"dataset plugin {path} is missing: {', '.join(missing)}")
    return module
