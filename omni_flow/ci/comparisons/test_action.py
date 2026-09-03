import json
from pathlib import Path

import pytest

from omni_flow.ci.comparisons.action import ActionABError, capture, compare


def _candidate(tmp_path: Path) -> Path:
    results = []
    for request_id in range(4):
        request_dir = tmp_path / f"request-{request_id}"
        request_dir.mkdir()
        (request_dir / "prompt.txt").write_text(f"task {request_id}\n")
        (request_dir / "result.json").write_text(
            json.dumps({"actions": [[float(request_id), 1.0]]})
        )
        results.append({"request_id": request_id, "request_dir": str(request_dir)})
    stress = tmp_path / "stress.json"
    stress.write_text(
        json.dumps({"passed": True, "concurrency": 4, "results": results})
    )
    return stress


def test_action_ab_compares_sample_aligned_tensors(tmp_path: Path) -> None:
    stress = _candidate(tmp_path)
    samples = []
    for request_id in range(4):
        request_dir = tmp_path / f"request-{request_id}"
        prompt = f"task {request_id}"
        actions = [[float(request_id), 1.0]]
        samples.append(
            {"sample_id": str(request_id), "prompt": prompt, "actions": actions}
        )
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"samples": samples}))

    result = compare(stress, baseline, minimum_cosine=0.999, maximum_mae=0.01)

    assert result["passed"] is True
    assert result["score"] == 1.0


def test_action_ab_capture_is_aligned_and_refuses_overwrite(tmp_path: Path) -> None:
    stress = _candidate(tmp_path)
    baseline = tmp_path / "baselines/action-c4.json"

    result = capture(stress, baseline)

    assert result["passed"] is True
    payload = json.loads(baseline.read_text())
    assert payload["sample_count"] == payload["concurrency"] == 4
    assert [sample["sample_id"] for sample in payload["samples"]] == [
        "0",
        "1",
        "2",
        "3",
    ]
    assert len({sample["prompt"] for sample in payload["samples"]}) == 4
    with pytest.raises(ActionABError, match="refusing to overwrite"):
        capture(stress, baseline)


def test_action_ab_reads_candidate_file_separate_from_stress_result(tmp_path: Path) -> None:
    stress = _candidate(tmp_path)
    for request_id in range(4):
        request_dir = tmp_path / f"request-{request_id}"
        (request_dir / "result.json").rename(request_dir / "actions.json")
        (request_dir / "result.json").write_text(
            json.dumps({"ok": True, "request_id": request_id})
        )
    baseline = tmp_path / "baselines/action-c4.json"

    result = capture(stress, baseline, candidate_file="actions.json")

    assert result["passed"] is True
    assert json.loads(baseline.read_text())["samples"][0]["shape"] == [1, 2]


def test_action_ab_can_compare_in_checkpoint_normalized_space(tmp_path: Path) -> None:
    stress = _candidate(tmp_path)
    samples = []
    for request_id in range(4):
        request_dir = tmp_path / f"request-{request_id}"
        candidate = json.loads((request_dir / "result.json").read_text())
        candidate["actions"][0][0] += 0.1
        (request_dir / "result.json").write_text(json.dumps(candidate))
        samples.append(
            {
                "sample_id": str(request_id),
                "prompt": f"task {request_id}",
                "actions": [[float(request_id), 1.0]],
            }
        )
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {
                "comparison_normalization": {
                    "mode": "mean_std",
                    "mean": [0.0, 0.0],
                    "std": [100.0, 1.0],
                },
                "samples": samples,
            }
        )
    )

    result = compare(
        stress, baseline, minimum_cosine=0.999, maximum_mae=0.01
    )

    assert result["passed"] is True
    assert result["comparison_space"] == "normalized"
    assert all(
        item["comparison_space"] == "normalized"
        for item in result["comparisons"]
    )


def test_action_ab_can_allow_one_strict_sample_miss_without_loosening_thresholds(
    tmp_path: Path,
) -> None:
    stress = _candidate(tmp_path)
    samples = []
    for request_id in range(4):
        samples.append(
            {
                "sample_id": str(request_id),
                "prompt": f"task {request_id}",
                "actions": [[float(request_id), 1.0]],
            }
        )
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"samples": samples}))
    changed = tmp_path / "request-2" / "result.json"
    changed.write_text(json.dumps({"actions": [[-5.0, -5.0]]}))

    strict = compare(
        stress,
        baseline,
        minimum_cosine=0.999,
        maximum_mae=0.01,
    )
    tolerant = compare(
        stress,
        baseline,
        minimum_cosine=0.999,
        maximum_mae=0.01,
        minimum_pass_ratio=0.75,
    )

    assert strict["passed"] is False
    assert tolerant["passed"] is True
    assert tolerant["score"] == 0.75
    assert tolerant["minimum_pass_ratio"] == 0.75
