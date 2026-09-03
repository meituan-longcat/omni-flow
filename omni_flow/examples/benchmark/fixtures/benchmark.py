"""Small multimodal fixture cases for functional and performance coverage."""

from __future__ import annotations

import importlib.util
import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

import yaml

try:
    from omni_flow.examples.benchmark.utils.dataset_utils import Media, Sample
except ModuleNotFoundError:  # Direct execution from benchmark/.
    from utils.dataset_utils import Media, Sample


DEFAULT_SPLIT = "functional"
DEFAULT_MAX_TOKENS = 128
BENCHMARK_ROOT = Path(__file__).resolve().parent.parent
CASES_PATH = BENCHMARK_ROOT / "cases.yaml"
ASSET_ROOT = BENCHMARK_ROOT.parents[1] / "ci" / "assets"
_ACTIVE_MODEL_PROFILE: str | None = None


def _normalized(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).strip().casefold()
    return " ".join(re.findall(r"[\w]+", value, flags=re.UNICODE))


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"manifest must be a mapping: {path}")
    return payload


def _asset_index() -> dict[str, dict[str, Any]]:
    manifest = _load_yaml(ASSET_ROOT / "manifest.yaml")
    return {str(item["id"]): item for item in manifest.get("assets") or []}


def configure(*, model_profile: str | None = None) -> None:
    """Select the capability profile supplied by the generic benchmark runner."""
    payload = _load_yaml(CASES_PATH)
    profiles = payload.get("model_profiles") or {}
    if model_profile is not None and model_profile not in profiles:
        raise ValueError(f"unknown fixture model profile {model_profile!r}")
    global _ACTIVE_MODEL_PROFILE
    _ACTIVE_MODEL_PROFILE = model_profile


def _generated_asset(asset: dict[str, Any]) -> Path:
    recipe = asset["generated"]
    artifact_root = os.environ.get("OMNI_FLOW_CI_ARTIFACT_DIR") or os.environ.get(
        "CI_ARTIFACT_DIR"
    )
    cache_root = (
        Path(artifact_root) / "fixtures"
        if artifact_root
        else Path(tempfile.gettempdir()) / "omni-flow-ci" / "fixtures"
    )
    output = (cache_root / str(recipe["output_name"])).resolve()
    if output.is_file():
        return output
    script_path = (ASSET_ROOT / str(recipe["script"])).resolve()
    spec = importlib.util.spec_from_file_location("omni_fixture_video_generator", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load generated asset recipe: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    metadata = asset["metadata"]
    return module.generate_video(
        output,
        width=int(metadata["width"]),
        height=int(metadata["height"]),
        fps=int(metadata["fps"]),
        frames=int(metadata["frames"]),
    )


def _media(asset_id: str, assets: dict[str, dict[str, Any]]) -> Media:
    try:
        asset = assets[asset_id]
    except KeyError as error:
        raise ValueError(f"fixture case references unknown asset {asset_id!r}") from error
    path = (
        (ASSET_ROOT / str(asset["path"])).resolve()
        if asset.get("path")
        else _generated_asset(asset)
    )
    return Media(str(asset["kind"]), path.read_bytes(), str(asset["mime_type"]))


def iter_samples(_data_root: Path, split: str, offset: int, limit: int | None):
    payload = _load_yaml(CASES_PATH)
    assets = _asset_index()
    selected = [case for case in payload.get("cases") or [] if split in case["suites"]]
    if _ACTIVE_MODEL_PROFILE is not None:
        profile = payload["model_profiles"][_ACTIVE_MODEL_PROFILE]
        included = {str(value) for value in profile.get("include_cases") or []}
        selected = [case for case in selected if str(case["id"]) in included]
    if not selected:
        suffix = (
            f" for model profile {_ACTIVE_MODEL_PROFILE!r}"
            if _ACTIVE_MODEL_PROFILE is not None
            else ""
        )
        raise ValueError(f"fixture suite {split!r} has no cases{suffix}")
    stop = None if limit is None else offset + limit
    for case in selected[offset:stop]:
        asset_ids = [str(value) for value in case.get("assets") or []]
        yield Sample(
            sample_id=str(case["id"]),
            prompt=str(case["question"]),
            media=[_media(asset_id, assets) for asset_id in asset_ids],
            reference=case.get("reference"),
            choices=[str(value) for value in case.get("acceptable_answers") or []],
            metadata={
                "asset_ids": asset_ids,
                "input_modalities": case["input_modalities"],
                "scoring": case["scoring"],
                "accuracy_eligible": bool(case["accuracy_eligible"]),
                "synthetic": bool(case["synthetic"]),
                "purpose": ["functional", "performance"],
            },
        )


def evaluate(sample: Sample, prediction: str):
    scoring = sample.metadata["scoring"]
    scoring_type = scoring["type"]
    normalized = _normalized(prediction)
    acceptable = [_normalized(value) for value in sample.choices]
    if scoring_type == "non_empty":
        correct = bool(normalized)
    elif scoring_type == "normalized_exact":
        correct = normalized in acceptable
    elif scoring_type == "normalized_contains_any":
        correct = any(value and value in normalized for value in acceptable)
    else:
        raise ValueError(f"unsupported fixture scoring type: {scoring_type}")
    # Non-eligible cases retain their functional result but cannot contribute
    # to the accuracy_score below.
    return normalized, correct


def summarize(records: list[dict[str, Any]]):
    passed = [record for record in records if record.get("ok") and record.get("correct")]
    eligible = [record for record in records if record["metadata"]["accuracy_eligible"]]
    eligible_passed = [record for record in eligible if record.get("ok") and record.get("correct")]
    synthetic_count = sum(bool(record["metadata"]["synthetic"]) for record in records)
    return {
        "metric": "functional_pass_rate",
        "score_protocol": "multimodal_fixture_contract_v1",
        "score": len(passed) / len(records) if records else 0.0,
        "accuracy_score": len(eligible_passed) / len(eligible) if eligible else None,
        "accuracy_sample_count": len(eligible),
        "synthetic_sample_count": synthetic_count,
        "synthetic_accuracy_eligible": False,
        "purposes": ["functional", "performance"],
    }
