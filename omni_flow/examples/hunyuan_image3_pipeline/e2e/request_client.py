#!/usr/bin/env python3
"""Strict native client for HunyuanImage-3 generation/edit requests."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        parse_frame,
        validate_frames,
    )
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        parse_frame,
        validate_frames,
    )


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def find_image_path(value: Any) -> str | None:
    if isinstance(value, dict):
        for key in ("image_path", "image_b64", "image_file", "path"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate
        for candidate in value.values():
            selected = find_image_path(candidate)
            if selected:
                return selected
    elif isinstance(value, list):
        for candidate in value:
            selected = find_image_path(candidate)
            if selected:
                return selected
    elif isinstance(value, str) and Path(value).suffix.lower() in {
        ".png", ".jpg", ".jpeg", ".webp",
    }:
        return value
    return None


def validate_image(path: Path) -> dict[str, int]:
    from PIL import Image

    if not path.is_file():
        raise FileNotFoundError(f"HunyuanImage-3 output image is missing: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError(f"HunyuanImage-3 output image is empty: {path}")
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"HunyuanImage-3 image has invalid size: {width}x{height}")
    return {"media_bytes": size, "width": width, "height": height}


def send(
    *,
    url: str,
    payload: dict[str, Any],
    expect_image: bool,
    output_image: Path | None,
) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    frames: list[dict[str, Any]] = []
    first_wait_ms: float | None = None
    with urllib.request.urlopen(request) as response:
        for line_number, raw in enumerate(response, start=1):
            line = raw.decode("utf-8", errors="strict").rstrip("\r\n")
            print(line, flush=True)
            if not line.strip():
                continue
            value = parse_frame(line, line_number=line_number)
            if value["kind"] == "wait" and first_wait_ms is None:
                first_wait_ms = (time.perf_counter() - started) * 1000
            frames.append(value)

    elapsed_ms = (time.perf_counter() - started) * 1000
    validate_frames(frames)
    finishes = [frame for frame in frames if frame["kind"] == "finish"]
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "passed": True,
        "frame_count": len(frames),
        "e2e_ms": elapsed_ms,
        "ttft_ms": first_wait_ms if first_wait_ms is not None else elapsed_ms,
    }
    if expect_image:
        raw_path = find_image_path(finishes[0].get("data"))
        if not raw_path:
            raise RuntimeError("generation finished without an image path")
        source = Path(raw_path).expanduser().resolve(strict=True)
        destination = output_image.expanduser().absolute() if output_image else source
        if destination != source:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        report.update(validate_image(destination))
        report.update({
            "media_kind": "image",
            "source_media": str(source),
            "output_media": str(destination),
        })
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default=os.environ.get(
            "OMNI_CI_SERVICE_ENDPOINT", "http://127.0.0.1:8181/request"
        ),
    )
    parser.add_argument(
        "--payload", default="-",
        help="JSON payload path, or '-' to read it from stdin",
    )
    parser.add_argument("--expect-image", action="store_true")
    parser.add_argument("--output-image", type=Path)
    parser.add_argument("--result-json", type=Path)
    args = parser.parse_args(argv)
    report: dict[str, Any]
    try:
        payload_text = (
            sys.stdin.read()
            if args.payload == "-"
            else Path(args.payload).read_text(encoding="utf-8")
        )
        payload = json.loads(payload_text)
        report = send(
            url=args.url,
            payload=payload,
            expect_image=args.expect_image,
            output_image=args.output_image,
        )
    except Exception as error:
        report = {
            "schema_version": "1.0",
            "passed": False,
            "error": f"{type(error).__name__}: {error}",
        }
        if args.result_json:
            atomic_write_json(args.result_json, report)
        print(report["error"], file=sys.stderr)
        return 1
    if args.result_json:
        atomic_write_json(args.result_json, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
