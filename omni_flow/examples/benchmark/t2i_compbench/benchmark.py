#!/usr/bin/env python3
"""Generate images for T2I-CompBench prompts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from omni_flow.examples.benchmark.utils import image_generation
except ModuleNotFoundError:  # Direct execution by an absolute script path.
    repository_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repository_root))
    from omni_flow.examples.benchmark.utils import image_generation


DATASET = "t2i_compbench"
CATEGORIES = (
    "color",
    "shape",
    "texture",
    "spatial",
    "non_spatial",
    "complex",
    "3d_spatial",
)


def _nonempty_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"benchmark prompt file is missing: {path}")
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_samples(data_root: Path) -> list[image_generation.GenerationSample]:
    """Load all seven prompt groups in deterministic round-robin order."""

    prompt_root = data_root / "T2I-CompBench" / "prompts"
    groups = {
        category: _nonempty_lines(prompt_root / f"{category}_val.txt")
        for category in CATEGORIES
    }
    samples: list[image_generation.GenerationSample] = []
    for row_index in range(max(len(group) for group in groups.values())):
        for category in CATEGORIES:
            prompts = groups[category]
            if row_index >= len(prompts):
                continue
            samples.append(
                image_generation.GenerationSample(
                    sample_id=f"t2i-compbench-{category}-{row_index:04d}",
                    prompt=prompts[row_index],
                    metadata={"category": category, "source_row": str(row_index)},
                )
            )
    return samples


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(dataset=DATASET)
    parser.add_argument(
        "--data-root", type=Path, default=image_generation.DEFAULT_DATA_ROOT
    )
    parser.add_argument("--output-dir", type=Path)
    image_generation.add_runner_arguments(parser)
    args = parser.parse_args(argv)
    image_generation.validate_runner_arguments(parser, args)
    if args.output_dir is None:
        args.output_dir = image_generation.default_output_dir(
            DATASET, args.run_name, Path(__file__).resolve().parent
        )
    return args


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        return image_generation.run(
            args, load_samples(args.data_root.expanduser().resolve())
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"T2I-CompBench generation failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
