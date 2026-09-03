from __future__ import annotations

import sys
import json

from omni_flow.examples.smolvla import request


def test_smolvla_client_delegates_to_strict_shared_transport(
    monkeypatch, tmp_path, capsys
):
    image = tmp_path / "camera.png"
    image.write_bytes(b"offline fixture")
    captured = {}
    result_json = tmp_path / "result.json"

    def post(url, payload, *, timeout):
        captured.update(url=url, payload=payload, timeout=timeout)
        return [{"actions": [[0.1, 0.2]], "model": "smolvla"}]

    monkeypatch.setattr(request, "post_action_request", post)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            request.__file__,
            "--image",
            str(image),
            "--state",
            "0",
            "0",
            "0",
            "0",
            "0",
            "0",
            "--task",
            "move",
            "--unnorm-key",
            "aloha",
            "--result-json",
            str(result_json),
        ],
    )

    request.main()

    payload = captured["payload"]["input_params"]["input_request"]
    assert payload["model"] == "smolvla"
    assert captured["timeout"] > 0
    assert '"model": "smolvla"' in capsys.readouterr().out
    result = json.loads(result_json.read_text())
    assert result["passed"] is True
    assert result["action_horizon"] == 1
    assert result["action_dim"] == 2
    assert result["action_values"] == 2
    assert result["model"] == "smolvla"
    assert result["normalized"] is False
    assert result["metadata"] == {"response_chunks": [{}]}
    assert result["actions"] == [[0.1, 0.2]]


def test_smolvla_result_rejects_inconsistent_chunk_models(tmp_path):
    result_json = tmp_path / "result.json"

    try:
        request._write_result(
            result_json,
            [
                {"actions": [[0.1]], "model": "smolvla"},
                {"actions": [[0.2]], "model": "another-model"},
            ],
        )
    except ValueError as error:
        assert "one consistent model" in str(error)
    else:
        raise AssertionError("inconsistent response models must be rejected")
