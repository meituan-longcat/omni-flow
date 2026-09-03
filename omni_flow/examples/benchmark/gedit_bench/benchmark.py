#!/usr/bin/env python3
"""Generate edits for the single-image GEdit-Bench dataset."""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
from PIL import Image

try:
    from omni_flow.examples.benchmark.utils import image_generation
except ModuleNotFoundError:  # Direct execution by an absolute script path.
    repository_root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(repository_root))
    from omni_flow.examples.benchmark.utils import image_generation


DATASET = "gedit_bench"
MIXED_PROFILE = "mixed_1_2_3_images"
MIXED_COUNTS_BY_LIMIT = {
    6: {1: 3, 2: 2, 3: 1},
    12: {1: 6, 2: 4, 3: 2},
    16: {1: 8, 2: 6, 3: 2},
}
MIXED_COUNTS = MIXED_COUNTS_BY_LIMIT[16]
PINNED_IDEA_COUNTS = {2: 26, 3: 7}


def _stable_key(sample: image_generation.GenerationSample) -> tuple[str, str]:
    return (
        hashlib.sha256(sample.sample_id.encode("utf-8")).hexdigest(),
        sample.sample_id,
    )


def _read_arrow(path: Path) -> pa.Table:
    with pa.memory_map(str(path), "r") as stream:
        return ipc.open_stream(stream).read_all()


def load_samples(data_root: Path) -> list[image_generation.GenerationSample]:
    source = data_root / "GEdit-Bench"
    shards = sorted(source.glob("data-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"GEdit-Bench Arrow shards are missing: {source}")

    groups: dict[tuple[str, str], list[image_generation.GenerationSample]] = {}
    occurrence: defaultdict[tuple[str, str], int] = defaultdict(int)
    for shard in shards:
        table = _read_arrow(shard)
        required = {
            "key",
            "instruction",
            "instruction_language",
            "task_type",
            "input_image_raw",
        }
        missing = required - set(table.column_names)
        if missing:
            raise ValueError(
                f"GEdit-Bench shard {shard.name} is missing {sorted(missing)}"
            )
        for row_index in range(len(table)):
            key = str(table["key"][row_index].as_py() or "").strip()
            instruction = str(table["instruction"][row_index].as_py() or "").strip()
            language = str(
                table["instruction_language"][row_index].as_py() or ""
            ).strip()
            task_type = str(table["task_type"][row_index].as_py() or "").strip()
            if not key or not instruction or not language or not task_type:
                raise ValueError(
                    f"GEdit-Bench has an incomplete row at {shard.name}:{row_index}"
                )
            duplicate_index = occurrence[(key, language)]
            occurrence[(key, language)] += 1
            sample = image_generation.GenerationSample(
                sample_id=f"gedit-bench-{key}-{language}-{duplicate_index}",
                prompt=instruction,
                metadata={
                    "source_dataset": "gedit_bench",
                    "key": key,
                    "language": language,
                    "task_type": task_type,
                    "input_image_count": "1",
                    "source_shard": shard.name,
                    "source_row": str(row_index),
                },
            )
            groups.setdefault((task_type, language), []).append(sample)

    samples: list[image_generation.GenerationSample] = []
    for row_index in range(max(map(len, groups.values()))):
        for group in groups.values():
            if row_index < len(group):
                samples.append(group[row_index])
    return samples


def load_mixed_samples(
    data_root: Path,
    *,
    counts: dict[int, int] | None = None,
) -> list[image_generation.GenerationSample]:
    """Build a fixed single/two/three-image edit workload.

    GEdit-Bench itself contains only single-image edits. IDEA-Bench supplies
    genuine multi-reference, single-output edit cases, so the mixed profile
    combines the two pinned sources instead of attaching unrelated images to
    GEdit requests.
    """

    try:
        from omni_flow.examples.benchmark.idea_bench.benchmark import (
            load_samples as load_idea_samples,
        )
    except ModuleNotFoundError:  # Direct execution by an absolute script path.
        from idea_bench.benchmark import load_samples as load_idea_samples

    counts = counts or MIXED_COUNTS
    singles = sorted(load_samples(data_root), key=_stable_key)
    idea = load_idea_samples(data_root, max_input_images=3)
    by_count = {
        count: sorted(
            (sample for sample in idea if len(sample.input_images) == count),
            key=_stable_key,
        )
        for count in (2, 3)
    }
    available = {1: len(singles), 2: len(by_count[2]), 3: len(by_count[3])}
    if any(available[count] != required for count, required in PINNED_IDEA_COUNTS.items()):
        raise ValueError(
            "mixed GEdit/IDEA source distribution changed: "
            f"expected multi-image counts={{2: 26, 3: 7}}, actual={available}"
        )
    if len(singles) < counts[1]:
        raise ValueError(
            f"GEdit-Bench has only {len(singles)} single-image rows; "
            f"{counts[1]} are required"
        )

    selected = singles[: counts[1]]
    selected.extend(by_count[2][: counts[2]])
    selected.extend(by_count[3][: counts[3]])
    normalized = [
        replace(
            sample,
            metadata={
                **sample.metadata,
                "source_dataset": sample.metadata.get(
                    "source_dataset", "idea_bench"
                ),
                "selection_profile": MIXED_PROFILE,
            },
        )
        for sample in selected
    ]
    return sorted(normalized, key=_stable_key)


def prepare_inputs(
    samples: list[image_generation.GenerationSample],
    output_dir: Path,
    *,
    data_root: Path,
) -> list[image_generation.GenerationSample]:
    output_dir.mkdir(parents=True, exist_ok=True)
    by_shard: dict[str, list[tuple[int, image_generation.GenerationSample]]] = {}
    for sample in samples:
        if sample.input_images:
            continue
        shard = sample.metadata["source_shard"]
        by_shard.setdefault(shard, []).append(
            (int(sample.metadata["source_row"]), sample)
        )

    prepared: dict[str, image_generation.GenerationSample] = {}
    for sample in samples:
        if sample.input_images:
            retained_inputs = []
            for index, source in enumerate(sample.input_images):
                if source.is_symlink():
                    raise ValueError(f"edit input image must not be a symlink: {source}")
                resolved = source.resolve(strict=True)
                if not resolved.is_file():
                    raise ValueError(f"edit input image is not a regular file: {source}")
                suffix = resolved.suffix.casefold() or ".png"
                target = output_dir / f"{sample.sample_id}-{index}{suffix}"
                shutil.copyfile(resolved, target)
                retained_inputs.append(target)
            prepared[sample.sample_id] = replace(
                sample, input_images=tuple(retained_inputs)
            )
    for shard_name, selected in by_shard.items():
        table = _read_arrow(data_root / "GEdit-Bench" / shard_name)
        for row_index, sample in selected:
            image = table["input_image_raw"][row_index].as_py()
            data = image.get("bytes") if isinstance(image, dict) else None
            if not data:
                raise ValueError(
                    f"GEdit-Bench input image is empty: {shard_name}:{row_index}"
                )
            with Image.open(io.BytesIO(data)) as image_file:
                suffix = ".jpg" if image_file.format == "JPEG" else ".png"
                image_file.verify()
            target = output_dir / f"{sample.sample_id}-0{suffix}"
            target.write_bytes(data)
            prepared[sample.sample_id] = replace(sample, input_images=(target,))
    return [prepared[sample.sample_id] for sample in samples]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(dataset=DATASET)
    parser.add_argument(
        "--data-root", type=Path, default=image_generation.DEFAULT_DATA_ROOT
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--model-profile",
        choices=("single_image", MIXED_PROFILE),
        default="single_image",
    )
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
        data_root = args.data_root.expanduser().resolve()
        if args.model_profile == MIXED_PROFILE:
            counts = MIXED_COUNTS_BY_LIMIT.get(args.limit)
            if counts is None or args.offset != 0:
                raise ValueError(
                    f"{MIXED_PROFILE} requires --limit 6, 12, or 16 and --offset 0"
                )
            samples = load_mixed_samples(data_root, counts=counts)
        else:
            samples = load_samples(data_root)
        return image_generation.run(
            args,
            samples,
            lambda selected, output: prepare_inputs(
                selected, output, data_root=data_root
            ),
        )
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"GEdit-Bench generation failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
