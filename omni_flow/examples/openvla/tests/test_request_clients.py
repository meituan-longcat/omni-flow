from __future__ import annotations

import sys
import json

import pytest

from omni_flow.examples.openvla import request, request_oft


@pytest.mark.parametrize(
    ("module", "model", "extra_args"),
    [
        (request, "openvla", ["--state", "0", "--unnorm-key", "bridge_orig"]),
        (
            request_oft,
            "openvla-oft",
            [
                "--state",
                "0",
                "0",
                "1",
                "3",
                "0",
                "0",
                "0.02",
                "-0.02",
                "--unnorm-key",
                "libero_goal_no_noops",
            ],
        ),
    ],
)
def test_openvla_clients_delegate_to_strict_shared_transport(
    monkeypatch, tmp_path, capsys, module, model, extra_args
):
    image = tmp_path / "camera.png"
    image.write_bytes(b"offline fixture")
    images = ["--image", str(image)]
    if module is request_oft:
        images.extend(["--image", str(image)])
    captured = {}
    result_json = tmp_path / "result.json"

    def post(url, payload, *, timeout):
        captured.update(url=url, payload=payload, timeout=timeout)
        return [{"actions": [[0.1, 0.2]], "model": model}]

    monkeypatch.setattr(module, "post_action_request", post)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            module.__file__,
            *images,
            "--task",
            "move",
            *extra_args,
            "--result-json",
            str(result_json),
        ],
    )

    module.main()

    assert captured["payload"]["input_params"]["input_request"]["model"] == model
    assert captured["timeout"] > 0
    assert f'"model": "{model}"' in capsys.readouterr().out
    result = json.loads(result_json.read_text())
    assert result["passed"] is True
    assert result["action_horizon"] == 1
    assert result["action_dim"] == 2
    assert result["action_values"] == 2
    assert result["model"] == model
    assert result["normalized"] is False
    assert result["actions"] == [[0.1, 0.2]]
    assert result["metadata"] == {"response_chunks": [{}]}
