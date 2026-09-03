from __future__ import annotations

import json

import pytest

from omni_flow.compute_flow.entry.stream_protocol import StreamProtocolError
from omni_flow.compute_flow.llm.vla.client import parse_action_response_stream


def _line(kind: str, data) -> bytes:
    return json.dumps({"kind": kind, "data": data}).encode("utf-8") + b"\n"


def test_parse_action_response_stream_requires_complete_terminal_stream():
    action = {"actions": [[0.1, 0.2]], "model": "smolvla"}
    responses = parse_action_response_stream(
        [
            _line("ack", {}),
            _line("wait", {"action_response": json.dumps(action)}),
            _line("finish", {}),
        ]
    )

    assert responses == [action]


@pytest.mark.parametrize(
    ("lines", "match"),
    [
        ([], "empty"),
        ([_line("finish", {})], "no action_response"),
        ([_line("wait", {"action_response": "{}"})], "exactly one finish"),
        (
            [
                _line("wait", {"action_response": "{}"}),
                _line("finish", {}),
                _line("finish", {}),
            ],
            "exactly one finish",
        ),
        (
            [
                _line("finish", {}),
                _line("wait", {"action_response": "{}"}),
            ],
            "finish frame must terminate",
        ),
        (
            [_line("error", "decoder failed")],
            "server error",
        ),
    ],
)
def test_parse_action_response_stream_fails_closed(lines, match):
    with pytest.raises(StreamProtocolError, match=match):
        parse_action_response_stream(lines)


@pytest.mark.parametrize("payload", ["not-json", "[]", "null"])
def test_parse_action_response_stream_rejects_invalid_action_object(payload):
    with pytest.raises(StreamProtocolError, match="invalid action_response"):
        parse_action_response_stream(
            [
                _line("wait", {"action_response": payload}),
                _line("finish", {}),
            ]
        )


def test_parse_action_response_stream_rejects_normalized_actions():
    with pytest.raises(StreamProtocolError, match="physical, unnormalized"):
        parse_action_response_stream(
            [
                _line(
                    "wait",
                    {
                        "action_response": json.dumps(
                            {
                                "actions": [[0.1, 0.2]],
                                "model": "smolvla",
                                "normalized": True,
                            }
                        )
                    },
                ),
                _line("finish", {}),
            ]
        )
