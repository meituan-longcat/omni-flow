"""Keep local offline TTS audits without relaxing the upstream CI budget."""

from pathlib import Path

import pytest
import yaml

from omni_flow.ci.manifest import Manifest, _expand_environment


ROOT = Path(__file__).resolve().parents[2]
@pytest.mark.parametrize("model", ["qwen3_tts", "fish_speech_s2_pro"])
def test_tts_manifests_validate(model: str) -> None:
    manifest_path = ROOT / f"omni_flow/examples/{model}/ci/ci.yaml"
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    Manifest.model_validate(_expand_environment(payload))


def test_tts_quality_runs_do_not_require_separate_judge_configuration() -> None:
    for model in ("qwen3_tts", "fish_speech_s2_pro"):
        manifest_path = ROOT / f"omni_flow/examples/{model}/ci/ci.yaml"
        payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        accuracy = next(suite for suite in payload["suites"] if suite["id"] == "tts_accuracy")
        required = {
            item["name"]: item
            for item in accuracy["runs"][0]["required_environment"]
        }
        assert required == {}


@pytest.mark.parametrize("model", ["qwen3_tts", "fish_speech_s2_pro"])
def test_tts_smoke_batch_audio_has_per_artifact_blocking_asr(model: str) -> None:
    manifest_path = ROOT / f"omni_flow/examples/{model}/ci/ci.yaml"
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    smoke = next(suite for suite in payload["suites"] if suite["id"] == "tts_smoke")
    for run in smoke["runs"][:2]:
        evaluators = run["assertions"]["evaluators"]
        assert any(
            evaluator["kind"] == "asr_judge"
            and evaluator["asr_reference_mode"] == "artifact"
            and evaluator["all_media"] is True
            and evaluator["blocking"] is True
            for evaluator in evaluators
        )


@pytest.mark.parametrize(
    "count,blocking,deferred,accepted",
    [(16, False, True, True), (17, False, True, False)],
)
def test_tts_asr_pairwise_respects_the_upstream_sample_budget(
    count, blocking, deferred, accepted,
):
    path = Path(__file__).resolve().parents[2] / "omni_flow/examples/qwen3_tts/ci/ci.yaml"
    payload = yaml.safe_load(path.read_text())
    suite = next(s for s in payload["suites"] if s["id"] == "tts_asr_pairwise")
    evaluator = suite["runs"][0]["assertions"]["evaluators"][0]
    evaluator.update(pairwise_sample_count=count, blocking=blocking, deferred=deferred)
    payload = _expand_environment(payload)
    if accepted:
        Manifest.model_validate(payload)
    else:
        with pytest.raises(ValueError, match="sample.*budget"):
            Manifest.model_validate(payload)
