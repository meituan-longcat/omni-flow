#!/usr/bin/env python3
"""Generate single-output edits for IDEA-Bench image-reference cases."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

try:
    from omni_flow.examples.benchmark.utils import image_generation
except ModuleNotFoundError:  # Direct execution by an absolute script path.
    repository_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repository_root))
    from omni_flow.examples.benchmark.utils import image_generation


DATASET = "idea_bench"
IMAGE_NAME = re.compile(r"^(\d{4})\.jpg$")
REQUIRED_META = {
    "task_name",
    "image_reference",
    "multi_image_reference",
    "multi_image_output",
    "uid",
    "output_image_count",
    "case_id",
}


def _input_images(case_dir: Path) -> tuple[Path, ...]:
    images = sorted(case_dir.glob("*.jpg"))
    for index, image in enumerate(images, start=1):
        match = IMAGE_NAME.fullmatch(image.name)
        if match is None or int(match.group(1)) != index:
            raise ValueError(
                f"IDEA-Bench input image sequence is invalid in {case_dir.name}"
            )
    return tuple(images)


def load_samples(
    data_root: Path, *, max_input_images: int | None = None
) -> list[image_generation.GenerationSample]:
    dataset_root = data_root / "IDEA-Bench" / "dataset"
    case_dirs = sorted(path for path in dataset_root.iterdir() if path.is_dir())
    if not case_dirs:
        raise FileNotFoundError(f"IDEA-Bench cases are missing: {dataset_root}")

    groups: dict[tuple[int, str], list[image_generation.GenerationSample]] = {}
    for case_dir in case_dirs:
        meta_path = case_dir / "meta.json"
        instruction_path = case_dir / "instruction.txt"
        eval_path = case_dir / "eval.json"
        if (
            not meta_path.is_file()
            or not instruction_path.is_file()
            or not eval_path.is_file()
        ):
            raise FileNotFoundError(f"IDEA-Bench case is incomplete: {case_dir}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or not REQUIRED_META.issubset(meta):
            raise ValueError(f"IDEA-Bench meta schema is invalid: {meta_path}")

        images = _input_images(case_dir)
        has_images = bool(images)
        is_multi_image = len(images) > 1
        if bool(meta["image_reference"]) != has_images:
            raise ValueError(
                f"IDEA-Bench image_reference disagrees with files: {case_dir}"
            )
        if bool(meta["multi_image_reference"]) != is_multi_image:
            raise ValueError(
                f"IDEA-Bench multi_image_reference disagrees with files: {case_dir}"
            )
        if not has_images or bool(meta["multi_image_output"]):
            continue
        if int(meta["output_image_count"]) != 1:
            continue
        if max_input_images is not None and len(images) > max_input_images:
            continue

        instruction = instruction_path.read_text(encoding="utf-8").strip()
        if not instruction:
            raise ValueError(f"IDEA-Bench instruction is empty: {instruction_path}")
        uid = str(meta["uid"])
        case_id = str(meta["case_id"])
        sample = image_generation.GenerationSample(
            sample_id=f"idea-bench-{uid}-{case_id}",
            prompt=instruction,
            input_images=images,
            metadata={
                "task_name": str(meta["task_name"]),
                "uid": uid,
                "case_id": case_id,
                "input_image_count": str(len(images)),
                "source_case": case_dir.name,
                "evaluation_file": str(eval_path.relative_to(data_root / "IDEA-Bench")),
                "has_auto_evaluation": str(
                    (case_dir / "auto_eval.jsonl").is_file()
                ).lower(),
            },
        )
        groups.setdefault((len(images), uid), []).append(sample)

    if not groups:
        raise ValueError(
            "IDEA-Bench selection contains no single-output image-reference cases"
        )
    samples: list[image_generation.GenerationSample] = []
    for row_index in range(max(map(len, groups.values()))):
        for group in groups.values():
            if row_index < len(group):
                samples.append(group[row_index])
    return samples


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(dataset=DATASET)
    parser.add_argument(
        "--data-root", type=Path, default=image_generation.DEFAULT_DATA_ROOT
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-input-images", type=int)
    image_generation.add_runner_arguments(parser)
    args = parser.parse_args(argv)
    image_generation.validate_runner_arguments(parser, args)
    if args.max_input_images is not None and args.max_input_images < 1:
        parser.error("max-input-images must be positive")
    if args.output_dir is None:
        args.output_dir = image_generation.default_output_dir(
            DATASET, args.run_name, Path(__file__).resolve().parent
        )
    return args


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        samples = load_samples(
            args.data_root.expanduser().resolve(),
            max_input_images=args.max_input_images,
        )
        return image_generation.run(args, samples)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"IDEA-Bench generation failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
