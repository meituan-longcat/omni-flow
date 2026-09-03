import json
from pathlib import Path

from PIL import Image

from omni_flow.examples.cosmos3.ci.tools.prepare_i2v_catalog import prepare_catalog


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
