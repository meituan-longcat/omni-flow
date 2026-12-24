#!/usr/bin/env python3
"""Prepare four diverse Cosmos3 model-card assets for concurrent I2V CI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


def resolve_ffmpeg(command: str) -> str:
    executable = shutil.which(command)
    if executable is not None:
        return executable
    if command == "ffmpeg":
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    raise FileNotFoundError(f"ffmpeg executable not found: {command}")


def prepare_catalog(
    model_root: Path,
    case_specs: Path,
    output_media_catalog: Path,
    output_prompt_catalog: Path,
    *,
    ffmpeg: str = "ffmpeg",
    case_ids: tuple[str, ...] | None = None,
) -> list[Path]:
    assets = model_root.resolve(strict=True) / "assets"
    if not assets.is_dir():
        raise FileNotFoundError(assets)
    specs = json.loads(case_specs.read_text(encoding="utf-8"))
    cases = specs.get("cases") if isinstance(specs, dict) else None
    if not isinstance(cases, list) or len(cases) != 4:
        raise ValueError("Cosmos3 C4 case specs must contain exactly four cases")
    ids = [str(case.get("id", "")) for case in cases if isinstance(case, dict)]
    if len(ids) != 4 or any(not value for value in ids) or len(set(ids)) != 4:
        raise ValueError("Cosmos3 C4 case IDs must be non-empty and distinct")
    if case_ids is not None:
        if not case_ids or len(set(case_ids)) != len(case_ids):
            raise ValueError("selected case IDs must be non-empty and distinct")
        unknown = set(case_ids) - set(ids)
        if unknown:
            raise ValueError(f"unknown case IDs: {sorted(unknown)}")
        by_id = {case["id"]: case for case in cases}
        cases = [by_id[case_id] for case_id in case_ids]
    if output_media_catalog.parent != output_prompt_catalog.parent:
        raise ValueError("media and prompt catalogs must share one output directory")
    output_media_catalog.parent.mkdir(parents=True, exist_ok=True)
    media = []
    prompts = []
    executable = None
    for case in cases:
        if "image_asset" in case:
            selected = assets / str(case["image_asset"])
            if not selected.is_file():
                raise FileNotFoundError(selected)
        elif "video_asset" in case and "frame_name" in case:
            source = assets / str(case["video_asset"])
            if not source.is_file():
                raise FileNotFoundError(source)
            selected = output_media_catalog.parent / str(case["frame_name"])
            if selected.name != case["frame_name"]:
                raise ValueError(f"unsafe frame_name: {case['frame_name']!r}")
            if executable is None:
                executable = resolve_ffmpeg(ffmpeg)
            subprocess.run(
                [
                    executable,
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(source),
                    "-frames:v",
                    "1",
                    str(selected),
                ],
                check=True,
            )
            if not selected.is_file() or selected.stat().st_size == 0:
                raise RuntimeError(
                    f"ffmpeg did not create a condition image: {selected}"
                )
        else:
            raise ValueError(f"case {case['id']!r} requires one condition asset")
        media.append(selected)
        if "prompt_asset" in case:
            prompt_path = assets / str(case["prompt_asset"])
            prompt = json.loads(prompt_path.read_text(encoding="utf-8"))
        else:
            prompt = case.get("prompt")
        if not isinstance(prompt, dict) or not prompt:
            raise ValueError(f"case {case['id']!r} requires a structured prompt")
        prompts.append(
            json.dumps(prompt, ensure_ascii=True, separators=(",", ":"))
        )
    if len(media) != len(cases) or len({path.resolve() for path in media}) != len(cases):
        raise RuntimeError("selected media catalog must contain distinct files")
    for destination, rows in (
        (output_media_catalog, [str(path.resolve()) for path in media]),
        (output_prompt_catalog, prompts),
    ):
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(
                "".join(f"{value}\n" for value in rows), encoding="utf-8"
            )
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return media


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--case-specs", type=Path, required=True)
    parser.add_argument("--output-media-catalog", type=Path, required=True)
    parser.add_argument("--output-prompt-catalog", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--case-id", action="append", help="Select case IDs in output order; default: all four")
    args = parser.parse_args()
    prepare_catalog(
        args.model_root,
        args.case_specs,
        args.output_media_catalog,
        args.output_prompt_catalog,
        ffmpeg=args.ffmpeg,
        case_ids=tuple(args.case_id) if args.case_id is not None else None,
    )


if __name__ == "__main__":
    main()
