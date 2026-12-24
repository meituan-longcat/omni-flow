from pathlib import Path

import pytest
import yaml

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.examples.qwen3_vl.entry import (
    Entry,
    MODEL_ALIASES,
    MODEL_ID,
    build_openai_envelope,
    _REQUEST_CONVERTER,
)


def test_openai_envelope_preserves_multimodal_messages_and_maps_sampling():
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA=="},
                },
                {"type": "text", "text": "describe it"},
            ],
        }
    ]
    envelope = build_openai_envelope(
        {
            "model": MODEL_ID,
            "messages": messages,
            "stream": True,
            "max_tokens": 37,
            "temperature": 0.2,
            "top_p": 0.8,
            "metadata": {"session_id": "session-1"},
            "extra_body": {"top_k": 9, "timeout": 42},
        }
    )

    request = envelope["input_params"]["input_request"]
    assert request["messages"] == messages
    assert request["sampling_params"] == {
        "max_new_tokens": 37,
        "temperature": 0.2,
        "top_p": 0.8,
        "top_k": 9,
    }
    assert envelope["meta"] == {"session_id": "session-1"}
    assert envelope["timeout"] == 42
    assert envelope["_openai"]["stream"] is True


def test_openai_envelope_accepts_public_model_alias():
    alias = "Qwen3-VL-8B-Instruct"
    assert alias in MODEL_ALIASES

    envelope = build_openai_envelope(
        {"model": alias, "messages": [{"role": "user", "content": "hello"}]}
    )

    assert envelope["_openai"]["model"] == alias


def test_openai_envelope_isolates_nested_message_mutations():
    messages = [{"role": "user", "content": [
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}},
        {"type": "text", "text": "描述视频 🎥"},
    ]}]
    envelope = build_openai_envelope({"model": MODEL_ID, "messages": messages})
    copied = envelope["input_params"]["input_request"]["messages"]
    assert copied == messages
    copied[0]["content"][0]["video_url"]["url"] = "replacement"
    copied[0]["content"].append({"type": "text", "text": "new"})
    assert messages[0]["content"][0]["video_url"]["url"] == "data:video/mp4;base64,AA=="
    assert len(messages[0]["content"]) == 2
    messages[0]["content"][1]["text"] = "changed"
    assert copied[0]["content"][1]["text"] == "描述视频 🎥"


@pytest.mark.parametrize(
    "payload, message",
    [
        ({"model": "wrong", "messages": [{}]}, "unknown model"),
        ({"model": MODEL_ID, "messages": []}, "non-empty array"),
        ({"model": MODEL_ID, "messages": ["bad"]}, "must be an object"),
        ({"model": MODEL_ID, "messages": [{}], "extra_body": []}, "extra_body"),
    ],
)
def test_openai_envelope_rejects_invalid_public_requests(payload, message):
    with pytest.raises(ValueError, match=message):
        build_openai_envelope(payload)


def test_entry_mounts_openai_without_native_request_route(monkeypatch):
    routes = []

    class Server:
        def require_native_inference_routes(self):
            pass

        def register_administrative_route(self, method, path, handler):
            pass

        def register_route(self, method, path, handler):
            routes.append((method, path, handler))

        def start(self):
            pass

    bound = object()
    def prepare_route(self, prepare, *, chat_options=None):
        assert prepare is _REQUEST_CONVERTER
        return bound
    monkeypatch.setattr(EntryImpl, "prepared_chat_http", prepare_route)
    entry = object.__new__(Entry)
    entry._startup_gc_enabled = False
    entry._startup_gc_configured = True
    entry.outer_http_server = Server()
    entry.start_outer_http(mount_timeline=False)

    assert [(method, path) for method, path, _ in routes] == [
        ("POST", "/v1/chat/completions")
    ]
    assert routes[0][2] is bound


def test_ci_uses_openai_endpoint_for_every_benchmark():
    manifest_path = Path(__file__).resolve().parents[1] / "ci" / "ci.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))

    assert manifest["endpoint"]["url"].endswith("/v1/chat/completions")
    benchmark_suite = next(
        suite
        for suite in manifest["suites"]
        if suite["id"] == "benchmark_performance"
    )
    assert benchmark_suite["runs"]
    assert all(
        "--backend openai" in run["command"]
        and "--backend omniflow" not in run["command"]
        for run in benchmark_suite["runs"]
    )
