from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from omni_flow.examples.benchmark.idea_bench import benchmark


def _case(
    root: Path,
    name: str,
    *,
    uid: str,
    input_count: int,
    output_count: int = 1,
) -> Path:
    case = root / "IDEA-Bench" / "dataset" / name
    case.mkdir(parents=True)
    (case / "instruction.txt").write_text(f"instruction for {name}", encoding="utf-8")
    (case / "eval.json").write_text('{"questions": []}', encoding="utf-8")
    (case / "meta.json").write_text(
        json.dumps(
            {
                "task_name": name,
                "num_of_cases": 1,
                "image_reference": input_count > 0,
                "multi_image_reference": input_count > 1,
                "multi_image_output": output_count > 1,
                "uid": uid,
                "output_image_count": output_count,
                "case_id": "0001",
            }
        ),
        encoding="utf-8",
    )
    for index in range(1, input_count + 1):
        Image.new("RGB", (4, 3), (index, 0, 0)).save(case / f"{index:04d}.jpg")
    return case


def test_loads_single_and_multi_image_cases_in_file_order(tmp_path: Path):
    _case(tmp_path, "a_single", uid="0001", input_count=1)
    _case(tmp_path, "b_double", uid="0002", input_count=2)
    _case(tmp_path, "c_four", uid="0003", input_count=4)
    _case(tmp_path, "d_t2i", uid="0004", input_count=0)
    _case(tmp_path, "e_multi_output", uid="0005", input_count=1, output_count=3)

    samples = benchmark.load_samples(tmp_path)

    assert [len(sample.input_images) for sample in samples] == [1, 2, 4]
    assert [path.name for path in samples[1].input_images] == ["0001.jpg", "0002.jpg"]
    assert samples[1].metadata["input_image_count"] == "2"
    assert samples[1].metadata["evaluation_file"].endswith("b_double/eval.json")

    limited = benchmark.load_samples(tmp_path, max_input_images=3)
    assert [len(sample.input_images) for sample in limited] == [1, 2]


def test_rejects_non_contiguous_input_image_order(tmp_path: Path):
    case = _case(tmp_path, "broken", uid="0001", input_count=1)
    Image.new("RGB", (4, 3), "red").save(case / "0003.jpg")

    try:
        benchmark.load_samples(tmp_path)
    except ValueError as error:
        assert "sequence is invalid" in str(error)
    else:
        raise AssertionError("non-contiguous inputs must be rejected")
