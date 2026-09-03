from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


validator = load_module("omni_asset_validator", ROOT / "validate.py")
generator = load_module(
    "omni_asset_video_generator", ROOT / "scripts/generate_video_fixture.py"
)


def test_asset_manifest_has_only_verified_inputs():
    report = validator.validate_manifest()
    assert report == {
        "schema_version": 1,
        "valid": True,
        "manifest": str((ROOT / "manifest.yaml").resolve()),
        "asset_count": 11,
        "stored_count": 10,
        "generated_count": 1,
        "ground_truth_count": 11,
        "errors": [],
    }


def test_manifest_does_not_catalog_model_outputs():
    payload = validator.load_manifest()
    forbidden = {"output", "request_output", "result", "results"}
    for asset in payload["assets"]:
        if "path" in asset:
            assert forbidden.isdisjoint(Path(asset["path"]).parts)


def test_synthetic_video_is_generated_outside_the_source_tree(tmp_path: Path):
    pytest.importorskip("av")
    output = generator.generate_video(
        tmp_path / "fixture.mp4", width=64, height=48, fps=2, frames=2
    )
    assert output.is_file()
    assert output.read_bytes()[4:8] == b"ftyp"
    assert ROOT not in output.parents


def test_synthetic_video_generation_is_byte_deterministic(tmp_path: Path):
    pytest.importorskip("av")
    first = generator.generate_video(tmp_path / "first.mp4")
    second = generator.generate_video(tmp_path / "second.mp4")
    assert first.read_bytes() == second.read_bytes()


def test_stationary_video_keeps_the_red_square_fixed(tmp_path: Path):
    av = pytest.importorskip("av")
    output = generator.generate_video(
        tmp_path / "stationary.mp4",
        width=64,
        height=48,
        fps=2,
        frames=3,
        stationary=True,
    )
    with av.open(str(output)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    assert len(frames) == 3
    assert all((frames[0] == frame).all() for frame in frames[1:])
