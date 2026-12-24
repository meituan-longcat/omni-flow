from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from omni_flow.ci.evaluators import EvaluationContext, evaluate, load_evaluator_plugins
from omni_flow.ci.manifest import EvaluatorSpec
from omni_flow.ci.benchmark.tts.selection import load_selection


ROOT = Path(__file__).resolve().parents[3]
SELECTIONS = ROOT / "omni_flow/ci/benchmark/selections/tts"


@pytest.mark.parametrize(
    "name",
    ("seed_tts_eval_fixed128", "fleurs_tts_fixed128"),
)
def test_checked_in_tts_selections_are_complete_and_receipted(name: str):
    payload = load_selection(
        SELECTIONS / f"{name}.json",
        SELECTIONS / f"{name}.receipt.json",
    )
    assert payload["sample_count"] == 128
    assert payload["language_counts"] == {"en": 64, "zh": 64}
    assert len({sample["sample_id"] for sample in payload["samples"]}) == 128
    assert len({sample["text"] for sample in payload["samples"]}) > 100
    assert all(len(sample["source_sha256"]) == 64 for sample in payload["samples"])


def test_tts_selection_receipt_fails_closed_on_manifest_change(tmp_path: Path):
    source = SELECTIONS / "fleurs_tts_fixed128.json"
    receipt = SELECTIONS / "fleurs_tts_fixed128.receipt.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["samples"][0]["text"] += " changed"
    changed = tmp_path / "selection.json"
    changed.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="receipt hash mismatch"):
        load_selection(changed, receipt)


def _wav(path: Path, *, silent: bool) -> None:
    sample_rate = 24000
    values = np.zeros(sample_rate, dtype=np.int16)
    if not silent:
        values[::20] = 2000
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(values.tobytes())


def test_tts_audio_integrity_rejects_all_zero_audio(tmp_path: Path):
    load_evaluator_plugins(["omni_flow.ci.tts_evaluators"])
    good = tmp_path / "good.wav"
    silent = tmp_path / "silent.wav"
    _wav(good, silent=False)
    _wav(silent, silent=True)
    spec = EvaluatorSpec.model_validate(
        {
            "id": "integrity",
            "kind": "tts_audio_integrity",
            "all_media": True,
            "blocking": True,
            "expected_sample_rate_hz": 24000,
            "expected_channels": 1,
        }
    )
    records = [
        {"path": path.name, "reference": "hello world", "sample_id": path.stem}
        for path in (good, silent)
    ]
    result = evaluate([spec], EvaluationContext(case_dir=tmp_path, audio=records))
    assert result["passed"] is False
    evaluation = result["evaluations"][0]
    assert evaluation["passed_count"] == 1
    assert evaluation["media_evaluations"][1]["checks"]["nonzero"] is False


@pytest.mark.parametrize("reference,limit,passed", [("", None, True), ("hi", 120.0, True), ("hi", 5.0, False)])
def test_integrity_duration_bounds(tmp_path: Path, reference, limit, passed):
    load_evaluator_plugins(["omni_flow.ci.tts_evaluators"])
    path = tmp_path / "speech.wav"
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(24000)
        values = (2000 * np.sin(np.arange(24000 * 8) * 0.1)).astype(np.int16)
        output.writeframes(values.tobytes())
    spec = EvaluatorSpec(id="integrity", kind="tts_audio_integrity", all_media=True, max_duration_s=limit)
    result = evaluate([spec], EvaluationContext(case_dir=tmp_path, audio=[{"path": path.name, "reference": reference}]))
    assert result["evaluations"][0]["passed"] is passed


def test_tts_measured_manifest_preserves_references_and_excludes_warmup(tmp_path: Path):
    from omni_flow.ci.benchmark.tts.benchmark import _write_generated_samples
    from omni_flow.ci.runner import _generated_media_batch, _attach_generated_sample_metadata

    outputs = tmp_path / "outputs"
    for name in ("request-0", "warmup-0"):
        directory = outputs / name
        directory.mkdir(parents=True)
        _wav(directory / "audio.wav", silent=False)
        (directory / "metadata.json").write_text(json.dumps({"sample_id": name, "text": "你好", "reference": "你好", "language": "zh"}))
    report = {
        "requests": 1, "success_count": 1, "measured_failure_count": 0,
        "results": [{"request_dir": str(outputs / "request-0")}],
        "measurement_policy": {"measured_request_count": 1, "warmup_excluded_from_samples": True, "warmup_excluded_from_wall_time": True},
    }
    _write_generated_samples(outputs / "accuracy.json", report)
    count, paths, metadata = _generated_media_batch(tmp_path)
    assert count == 1
    assert paths == [(outputs / "request-0/audio.wav").resolve()]
    assert metadata[paths[0]]["reference"] == "你好"
    assert metadata[paths[0]]["sample_id"] == "request-0"
    records = _attach_generated_sample_metadata(tmp_path, tmp_path, [{"source_path": "outputs/request-0/audio.wav"}])
    assert records[0]["prompt"] == "你好"
    assert records[0]["reference"] == "你好"
    assert records[0]["sample_id"] == "request-0"
    assert records[0]["language"] == "zh"
