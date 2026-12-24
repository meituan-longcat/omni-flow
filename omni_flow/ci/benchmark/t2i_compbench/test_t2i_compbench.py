from __future__ import annotations

from pathlib import Path

import pytest

from omni_flow.ci.benchmark.t2i_compbench import benchmark


def _write_dataset(root: Path, lines: int = 2) -> None:
    prompt_root = root / "T2I-CompBench/prompts"
    prompt_root.mkdir(parents=True)
    for category in benchmark.CATEGORIES:
        (prompt_root / f"{category}_val.txt").write_text(
            "".join(f"{category} prompt {index}\n" for index in range(lines)),
            encoding="utf-8",
        )


def test_selection_round_robins_all_seven_categories(tmp_path: Path):
    _write_dataset(tmp_path)

    samples = benchmark.load_samples(tmp_path)

    assert len(samples) == 14
    assert [sample.metadata["category"] for sample in samples[:7]] == list(
        benchmark.CATEGORIES
    )
    assert [sample.prompt for sample in samples[:2]] == [
        "color prompt 0",
        "shape prompt 0",
    ]
    assert samples[0].sample_id == "t2i-compbench-color-0000"


def test_entry_point_has_fixed_dataset_and_local_output(monkeypatch):
    monkeypatch.delenv("OMNI_FLOW_CI_ARTIFACT_DIR", raising=False)
    monkeypatch.delenv("CI_ARTIFACT_DIR", raising=False)
    args = benchmark.parse_args(["--run-name", "candidate"])

    assert args.dataset == "t2i_compbench"
    assert (
        args.output_dir
        == Path(benchmark.__file__).resolve().parent / "result/candidate"
    )


def test_replacement_preserves_ci_category_mix_and_source_identity(tmp_path):
    _write_dataset(tmp_path, lines=5)
    original = benchmark.load_samples(tmp_path)
    selected = benchmark.replace_samples(
        original, [("t2i-compbench-shape-0001", "t2i-compbench-shape-0004")]
    )
    assert len(selected[:12]) == 12
    assert [s.metadata["category"] for s in selected[:12]] == [
        s.metadata["category"] for s in original[:12]
    ]
    ids = [s.sample_id for s in selected]
    assert "t2i-compbench-shape-0001" not in ids
    assert ids.count("t2i-compbench-shape-0004") == 1
    assert len(ids) == len(set(ids))
    replacement = selected[8]
    assert replacement.prompt == "shape prompt 4"
    assert replacement.metadata == {"category": "shape", "source_row": "4"}
    assert benchmark.replace_samples(original, []) == original


@pytest.mark.parametrize("replacement", [
    ("missing", "t2i-compbench-shape-0000"),
    ("t2i-compbench-shape-0000", "t2i-compbench-shape-0000"),
    ("t2i-compbench-shape-0000", "t2i-compbench-color-0000"),
])
def test_invalid_replacements_fail_closed(tmp_path, replacement):
    _write_dataset(tmp_path)
    with pytest.raises(ValueError):
        benchmark.replace_samples(benchmark.load_samples(tmp_path), [replacement])
