import json
import sys
from types import ModuleType
from pathlib import Path

from PIL import Image
import pytest
import yaml

from omni_flow.examples.cosmos3.ci.tools.prepare_i2v_catalog import prepare_catalog, resolve_ffmpeg


def test_checked_in_i2v_timelines_fit_release_clip():
    def seconds(value):
        minutes, remainder = map(int, value.split(":"))
        return minutes * 60 + remainder

    root = Path(__file__).resolve().parents[1] / "ci"
    manifest = yaml.safe_load((root / "ci.yaml").read_text())
    cases = json.loads((root / "cases/diffusion_v2_i2v_cases.json").read_text())["cases"]
    for case in cases:
        prompt = case["prompt"]
        clip_seconds = manifest["profiles"]["release"]["video_frames"] / prompt.get("fps", 24)
        if "duration" in prompt:
            clip_seconds = min(clip_seconds, float(prompt["duration"].removesuffix("s")))
        for field, time_key in (("actions", "time"), ("segments", "time_range")):
            for event in prompt.get(field, []):
                start, end = map(seconds, event[time_key].split("-"))
                assert 0 <= start < end <= clip_seconds, (
                    case["id"], field, event[time_key], clip_seconds,
                )


def test_ffmpeg_fallback_and_explicit_override(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda command: None)
    portable = ModuleType("imageio_ffmpeg")
    portable.get_ffmpeg_exe = lambda: "/portable/ffmpeg"
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", portable)
    assert resolve_ffmpeg("ffmpeg") == "/portable/ffmpeg"
    with pytest.raises(FileNotFoundError, match="custom-ffmpeg"):
        resolve_ffmpeg("custom-ffmpeg")


def test_image_only_catalog_does_not_require_ffmpeg(tmp_path, monkeypatch):
    assets = tmp_path / "model/assets"
    assets.mkdir(parents=True)
    cases = []
    for index in range(4):
        name = f"image-{index}.png"
        Image.new("RGB", (8, 8)).save(assets / name)
        cases.append({"id": str(index), "image_asset": name, "prompt": {"index": index}})
    specs = tmp_path / "cases.json"
    specs.write_text(json.dumps({"cases": cases}))

    def unexpected_resolution(command):
        pytest.fail("image-only catalogs must not resolve ffmpeg")

    monkeypatch.setattr(
        "omni_flow.examples.cosmos3.ci.tools.prepare_i2v_catalog.resolve_ffmpeg",
        unexpected_resolution,
    )
    media = prepare_catalog(
        tmp_path / "model", specs, tmp_path / "out/media.txt", tmp_path / "out/prompts.txt"
    )
    assert len(media) == 4


def test_prepare_catalog_uses_two_images_and_two_video_frames(
    tmp_path: Path, monkeypatch
) -> None:
    assets = tmp_path / "model/assets"
    assets.mkdir(parents=True)
    for name in ("example_i2v_input.jpg", "example_reasoning_input.png"):
        (assets / name).write_bytes(name.encode())
    (assets / "official.json").write_text('{"official":true}', encoding="utf-8")
    for name in (
        "example_action_id_av_0_input.mp4",
        "example_action_id_av_1_input.mp4",
    ):
        (assets / name).write_bytes(name.encode())
    fake_ffmpeg = tmp_path / "ffmpeg"
    fake_ffmpeg.write_text("executable", encoding="utf-8")
    fake_ffmpeg.chmod(0o755)

    def run(command, *, check):
        assert check is True
        Image.new("RGB", (16, 9), (20, 40, 60)).save(command[-1])

    monkeypatch.setattr(
        "omni_flow.examples.cosmos3.ci.tools.prepare_i2v_catalog.shutil.which",
        lambda value: str(fake_ffmpeg) if value == "ffmpeg" else None,
    )
    monkeypatch.setattr(
        "omni_flow.examples.cosmos3.ci.tools.prepare_i2v_catalog.subprocess.run", run
    )
    specs = tmp_path / "cases.json"
    specs.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "first",
                        "image_asset": "example_i2v_input.jpg",
                        "prompt_asset": "official.json",
                    },
                    {
                        "id": "second",
                        "image_asset": "example_reasoning_input.png",
                        "prompt": {"case": 2},
                    },
                    {
                        "id": "third",
                        "video_asset": "example_action_id_av_0_input.mp4",
                        "frame_name": "daytime-road.png",
                        "prompt": {"case": 3},
                    },
                    {
                        "id": "fourth",
                        "video_asset": "example_action_id_av_1_input.mp4",
                        "frame_name": "night-intersection.png",
                        "prompt": {"case": 4},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    media_output = tmp_path / "run/inputs/media.txt"
    prompt_output = tmp_path / "run/inputs/prompts.txt"

    media = prepare_catalog(
        tmp_path / "model", specs, media_output, prompt_output
    )

    assert len(media) == 4
    assert media_output.read_text().splitlines() == [
        str(path.resolve()) for path in media
    ]
    assert [json.loads(row) for row in prompt_output.read_text().splitlines()] == [
        {"official": True},
        {"case": 2},
        {"case": 3},
        {"case": 4},
    ]
    assert Image.open(media[2]).size == (16, 9)


def test_pairwise_reference_prompts_match_current_i2v_catalog():
    root = Path(__file__).resolve().parents[1] / "ci"
    cases = json.loads((root / "cases/diffusion_v2_i2v_cases.json").read_text())["cases"]
    baseline = json.loads(
        (root / "baselines/pairwise/official_i2v/baseline/artifacts.json").read_text()
    )
    samples = {sample["sample_id"]: sample for sample in baseline["samples"]}
    assert len(samples) == len(cases)
    for index, case in enumerate(cases):
        sample = samples[f"request-{index:06d}"]
        assert json.loads(sample["prompt"]) == case["prompt"], case["id"]
        assert sample["reference"] == sample["prompt"]


def test_selected_case_does_not_require_unconsumed_assets(tmp_path):
    assets = tmp_path / 'model/assets'
    assets.mkdir(parents=True)
    Image.new('RGB', (8, 8)).save(assets / 'selected.png')
    cases = [{'id': str(i), 'image_asset': 'selected.png' if i == 1 else f'missing-{i}.png',
              'prompt': {'index': i}} for i in range(4)]
    specs = tmp_path / 'cases.json'
    specs.write_text(json.dumps({'cases': cases}))
    arguments = (tmp_path / 'model', specs, tmp_path / 'out/media.txt', tmp_path / 'out/prompts.txt')
    media = prepare_catalog(*arguments, case_ids=('1',))
    assert media == [assets / 'selected.png']
    assert json.loads(arguments[-1].read_text()) == {'index': 1}
    with pytest.raises(FileNotFoundError):
        prepare_catalog(*arguments)
    for selection in [(), ('1', '1'), ('unknown',)]:
        with pytest.raises(ValueError):
            prepare_catalog(*arguments, case_ids=selection)
