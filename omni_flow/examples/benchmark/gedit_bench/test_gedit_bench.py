from __future__ import annotations

import io
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc
from PIL import Image

from omni_flow.examples.benchmark.gedit_bench import benchmark
from omni_flow.examples.benchmark.utils.image_generation import GenerationSample


def _png(color: str) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (8, 6), color).save(output, format="PNG")
    return output.getvalue()


def test_mixed_profile_keeps_deterministic_image_count_distributions():
    assert benchmark.MIXED_COUNTS == {1: 8, 2: 6, 3: 2}
    assert benchmark.MIXED_COUNTS_BY_LIMIT == {
        6: {1: 3, 2: 2, 3: 1},
        12: {1: 6, 2: 4, 3: 2},
        16: {1: 8, 2: 6, 3: 2},
    }


def _write_fixture(root: Path) -> None:
    dataset = root / "GEdit-Bench"
    dataset.mkdir()
    table = pa.table(
        {
            "task_type": ["add", "remove", "add", "remove"],
            "key": ["one", "two", "three", "four"],
            "instruction": ["add a cat", "remove it", "添加一只猫", "移除它"],
            "instruction_language": ["en", "en", "cn", "cn"],
            "input_image_raw": [
                {"bytes": _png(color), "path": None}
                for color in ("red", "blue", "green", "white")
            ],
        }
    )
    with (dataset / "data-00000-of-00001.arrow").open("wb") as stream:
        with ipc.new_stream(stream, table.schema) as writer:
            writer.write_table(table)


def test_loads_balanced_single_image_samples_and_materializes_inputs(tmp_path: Path):
    _write_fixture(tmp_path)

    samples = benchmark.load_samples(tmp_path)

    assert [sample.metadata["language"] for sample in samples] == [
        "en",
        "en",
        "cn",
        "cn",
    ]
    assert [sample.metadata["task_type"] for sample in samples] == [
        "add",
        "remove",
        "add",
        "remove",
    ]
    prepared = benchmark.prepare_inputs(
        samples[:2], tmp_path / "prepared", data_root=tmp_path
    )
    assert all(len(sample.input_images) == 1 for sample in prepared)
    assert all(sample.input_images[0].is_file() for sample in prepared)
    with Image.open(prepared[0].input_images[0]) as image:
        assert image.size == (8, 6)


def test_prepare_inputs_copies_existing_multi_image_sources_into_run(tmp_path: Path):
    external = tmp_path / "dataset"
    external.mkdir()
    sources = []
    for index, color in enumerate(("red", "blue")):
        source = external / f"{index + 1:04d}.jpg"
        Image.new("RGB", (8, 6), color).save(source)
        sources.append(source)
    sample = GenerationSample(
        sample_id="idea-two-images",
        prompt="combine the references",
        input_images=tuple(sources),
        metadata={"source_dataset": "idea_bench"},
    )
    output = tmp_path / "run-inputs"

    prepared = benchmark.prepare_inputs([sample], output, data_root=tmp_path)

    assert [path.parent for path in prepared[0].input_images] == [output, output]
    assert all(path.is_file() for path in prepared[0].input_images)
    assert prepared[0].input_images != sample.input_images


def test_rejects_incomplete_rows(tmp_path: Path):
    dataset = tmp_path / "GEdit-Bench"
    dataset.mkdir()
    shard = tmp_path / "GEdit-Bench/data-00000-of-00001.arrow"
    table = pa.table(
        {
            "task_type": ["add"],
            "key": ["one"],
            "instruction": ["add a cat"],
            "instruction_language": ["en"],
        }
    )
    with shard.open("wb") as stream:
        with ipc.new_stream(stream, table.schema) as writer:
            writer.write_table(table)

    try:
        benchmark.load_samples(tmp_path)
    except ValueError as error:
        assert "input_image_raw" in str(error)
    else:
        raise AssertionError("missing image column must be rejected")
