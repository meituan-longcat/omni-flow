#!/usr/bin/env python3
"""Strict OpenAI Chat client for HunyuanImage-3 generation/edit requests."""

from __future__ import annotations


import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import argparse
import json
import os
import shutil
from typing import Any

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        parse_frame,
    )
    from omni_flow.examples.tools.openai_chat_client import (
        graph_envelope_to_chat,
        iter_native_frames,
    )
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        parse_frame,
    )
    from omni_flow.examples.tools.openai_chat_client import (  # type: ignore[no-redef]
        graph_envelope_to_chat,
        iter_native_frames,
    )


from omni_flow.utils.client.sync_http import open_response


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


def chat_payload(payload: dict[str, Any], url: str) -> dict[str, Any]:
    # These are public protocol modes, not runtime optimization switches.
    # Discovery's first model is the understanding endpoint, so it cannot
    # select a generation/edit mode on behalf of the caller.
    params = payload.get("input_params") or {}
    task = params.get("task", "understand")
    models = {"understand": "hunyuan-image3-understand",
              "generate": "hunyuan-image3-generate",
              "auto_split": "hunyuan-image3-auto"}
    if task not in models:
        raise ValueError(f"unsupported HunyuanImage-3 request task: {task!r}")
    return graph_envelope_to_chat(payload, url, model=models[task])


def send(
    *,
    url: str,
    payload: dict[str, Any],
    expect_image: bool,
    output_image: Path | None,
) -> dict[str, Any]:
    request = (url, chat_payload(payload, url))
    frames: list[dict[str, Any]] = []
    first_wait_ms: float | None = None
    with open_response(*request) as response:
        for line_number, raw in enumerate(iter_native_frames(response), start=1):
            line = raw.decode("utf-8", errors="strict").rstrip("\r\n")
            print(line, flush=True)
            if not line.strip():
                continue
            value = parse_frame(line, line_number=line_number)
            if value["kind"] == "wait" and first_wait_ms is None:
                first_wait_ms = response.first_output_ms
            frames.append(value)

    elapsed_ms = response.elapsed_ms
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "passed": True,
        "frame_count": len(frames),
        "e2e_ms": elapsed_ms,
        "ttft_ms": first_wait_ms,
    }
    if expect_image:
        raw_path = next((path for frame in reversed(frames)
                         if (path := find_image_path(frame.get("data")))), None)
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


def evaluate_exported(row, path, exported):
    from omni_flow.utils.client import batch as native_client
    frames = native_client.native_frames(row, path)
    report = dict(schema_version="1.0", passed=True, frame_count=len(frames),
                  e2e_ms=(row["drained_ns"]-row["start_ns"])/1e6)
    if exported["expect_image"]:
        raw_path = next((candidate for frame in reversed(frames)
                         if (candidate := find_image_path(frame.get("data")))), None)
        if not raw_path:
            raise ValueError("generation finished without an image path")
        source = Path(raw_path).expanduser().resolve(strict=True)
        destination = Path(exported["output_media"]).expanduser().absolute() if exported["output_media"] else source
        if destination != source:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        report.update(validate_image(destination))
        report.update(media_kind="image", source_media=str(source), output_media=str(destination))
    if exported["result_json"]:
        atomic_write_json(Path(exported["result_json"]), report)
    return dict(report, ok=True, error="")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default=os.environ.get(
            "OMNI_CI_SERVICE_ENDPOINT", "http://127.0.0.1:8181/v1/chat/completions"
        ),
    )
    parser.add_argument(
        "--payload", default="-",
        help="JSON payload path, or '-' to read it from stdin",
    )
    parser.add_argument("--expect-image", action="store_true")
    parser.add_argument("--output-image", type=Path)
    parser.add_argument("--result-json", type=Path)
    parser.add_argument("--export-plan", type=Path)
    args = parser.parse_args(argv)
    report: dict[str, Any]
    try:
        payload_text = (
            sys.stdin.read()
            if args.payload == "-"
            else Path(args.payload).read_text(encoding="utf-8")
        )
        payload = json.loads(payload_text)
        if args.export_plan:
            atomic_write_json(args.export_plan, dict(export_contract="wire-request-v1", url=args.url,
                payload=chat_payload(payload, args.url), framing="sse", expect_image=args.expect_image,
                output_json_pointers=["/choices/0/delta/content/0/image_url/url"] if args.expect_image else ["/choices/0/delta/content"],
                output_media=str(args.output_image) if args.output_image else None,
                result_json=str(args.result_json) if args.result_json else None))
            return 0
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
