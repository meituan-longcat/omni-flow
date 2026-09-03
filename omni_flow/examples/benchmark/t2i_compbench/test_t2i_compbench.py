from __future__ import annotations

from pathlib import Path

from omni_flow.examples.benchmark.t2i_compbench import benchmark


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
