from __future__ import annotations

import json
from pathlib import Path

from omni_flow.examples.cosmos3 import request


def test_reason_messages_normalize_local_image(tmp_path: Path) -> None:
    image = tmp_path / "fixture.png"
    image.write_bytes(b"fixture")

    messages = request._reason_messages("describe it", str(image))

    media = messages[0]["content"][0]
    assert media["type"] == "image_url"
    assert media["image_url"]["url"] == image.as_uri()
    assert messages[0]["content"][1] == {"type": "text", "text": "describe it"}


def test_generation_result_copies_media_and_records_size(tmp_path: Path) -> None:
    source = tmp_path / "service.mp4"
    source.write_bytes(b"generated video")
    destination = tmp_path / "run" / "generated.mp4"
    result_json = tmp_path / "run" / "result.json"
    frames = [
        {"kind": "wait", "data": {"video_response": str(source)}},
        {"kind": "finish", "data": {"video_response": str(source)}},
    ]

    request._write_result(
        result_json,
        graph="generate_video",
        frames=frames,
        output_media=destination,
    )

    assert destination.read_bytes() == b"generated video"
    result = json.loads(result_json.read_text())
    assert result == {
        "schema_version": "1.0",
        "passed": True,
        "graph": "generate_video",
        "stream_frames": 2,
        "media_bytes": len(b"generated video"),
    }


def test_action_result_persists_complete_tensor(tmp_path: Path) -> None:
    result_json = tmp_path / "result.json"
    action = {
        "actions": [[0.25, -0.5]],
        "model": "cosmos3",
        "action_horizon": 1,
        "action_dim": 2,
        "normalized": False,
        "metadata": {"domain": "agibotworld"},
    }
    request._write_result(
        result_json,
        graph="predict_action",
        frames=[
            {"kind": "finish", "data": {"action_response": json.dumps(action)}}
        ],
        output_media=None,
    )
    result = json.loads(result_json.read_text())
    assert result["actions"] == [[0.25, -0.5]]
    assert result["action_horizon"] == 1
    assert result["action_dim"] == 2
    assert result["action_values"] == 2
    assert json.loads((tmp_path / "actions.json").read_text()) == result
