from __future__ import annotations

import asyncio
import importlib.util
import json

import pytest

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.control_flow.sdk.role import GraphCallResult
from omni_flow.data_flow.client.tmp import DataFlowV2Tmp
from omni_flow.data_flow.client.types import AllocationInfo
from omni_flow.examples.qwen3_asr.entry import Entry as Qwen3Entry
from omni_flow.examples.whisper_asr.entry import Entry as WhisperEntry

_HAS_LLAMA_MOE_ASR = importlib.util.find_spec("omni_flow.examples.llama_moe_asr") is not None
if _HAS_LLAMA_MOE_ASR:
    from omni_flow.examples.llama_moe_asr.entry import Entry as LlamaMoEEntry
else:
    LlamaMoEEntry = None

_ASR_ENTRIES = [Qwen3Entry, WhisperEntry] + ([LlamaMoEEntry] if _HAS_LLAMA_MOE_ASR else [])
_ASR_WEBUI_CASES = [
    (Qwen3Entry, ["qwen3-asr-chat", "qwen3-asr-realtime"]),
    (WhisperEntry, ["whisper-asr-chat", "whisper-asr-realtime"]),
] + ([(LlamaMoEEntry, ["llama-moe-asr-chat", "llama-moe-asr-realtime"])] if _HAS_LLAMA_MOE_ASR else [])


def test_graph_result_payload_consumes_direct_python_values() -> None:
    wait = {"output_text": "hello", "output_tokens": [1, 2], "step": 2}
    finish = {"finish": True}

    wait_result = GraphCallResult(
        success=True,
        session_id="session-1",
        gc_id="gc-1",
        wait_outputs_or=wait,
    )
    finish_result = GraphCallResult(
        success=True,
        session_id="session-1",
        gc_id="gc-1",
        finish_flags_or=finish,
    )

    assert EntryImpl.graph_result_payload(wait_result) == (wait, {})
    assert EntryImpl.graph_result_payload(finish_result) == ({}, finish)


def _inline_alloc(value, dtype: str, shape=()) -> AllocationInfo:
    return AllocationInfo(
        device="cpu",
        dtype=dtype,
        shape=list(shape),
        value=value,
        is_tensor=False,
    )


def test_resolved_graph_result_payload_requires_native_http_implementation() -> None:
    entry = EntryImpl.__new__(EntryImpl)
    entry.memory_manager = DataFlowV2Tmp()
    entry.memory_manager._resource_pools = {"cpu": {}}
    # This fixture contains only inline values, with no replica alternatives.
    from types import SimpleNamespace
    entry.memory_manager._resources = SimpleNamespace(
        select_input_replicas=lambda items, target: list(range(len(items))))

    result = GraphCallResult(
        success=True,
        session_id="session-1",
        gc_id="gc-1",
        wait_outputs_or={
            "output_text": [_inline_alloc("hello", "str")],
            "output_tokens": [_inline_alloc([1, 2], "torch.int64", (2,))],
            "step": [_inline_alloc(2, "torch.int64")],
        },
        finish_flags_or={
            "finish": [_inline_alloc(True, "torch.bool")],
        },
    )

    with pytest.raises(TypeError, match="requires an explicit native HTTP implementation"):
        asyncio.run(entry.resolved_graph_result_payload(result))


def test_graph_result_payload_propagates_graph_error() -> None:
    result = GraphCallResult(
        success=False,
        session_id="session-1",
        gc_id="gc-1",
        error="decoder failed",
    )
    with pytest.raises(RuntimeError, match="decoder failed"):
        EntryImpl.graph_result_payload(result)


def test_output_text_hook_normalizes_scalar_and_batched_fragments() -> None:
    entry = EntryImpl.__new__(EntryImpl)
    assert entry.graph_http_output_text({"output_text": "hello"}) == "hello"
    assert entry.graph_http_output_text({"output_text": ["hello", " world"]}) == "hello world"
    assert entry.graph_http_output_text({"output_text": None}) == ""


def test_all_asr_examples_use_entry_compute_node() -> None:
    for entry_cls in _ASR_ENTRIES:
        assert issubclass(entry_cls, EntryImpl)


def test_native_graph_request_preserves_transcription_controls() -> None:
    from omni_flow.control_flow import native
    from omni_flow.compute_flow.entry.entry import _OPENAI_GRAPH_INPUT_FIELDS
    payload = {
        "model": "asr", "messages": [], "language": "zh",
        "task": "transcribe", "return_timestamps": True,
        "timestamp_granularities": ["word"],
    }
    request = native().http_graph_request(
        payload, [{"id": "asr"}], list(_OPENAI_GRAPH_INPUT_FIELDS))
    inputs = request["input_params"]["input_request"]
    for name in ("language", "task", "return_timestamps", "timestamp_granularities"):
        assert inputs[name] == payload[name]


def test_asr_selects_chat_and_transcription_native_protocol_declarations(monkeypatch) -> None:
    from types import SimpleNamespace
    entry = WhisperEntry.__new__(WhisperEntry)
    routes = []
    entry.outer_http_server = SimpleNamespace(
        require_native_inference_routes=lambda: None,
        register_route=lambda method, path, handler: routes.append((path, handler)),
        start=lambda: None)
    entry.resolve_entry_bind = lambda **_: ("127.0.0.1", 8181)
    entry.mount_webui_http = lambda *args, **kwargs: None
    entry._native_graph_http_route = lambda protocol, fallback: protocol
    entry._startup_gc_configured = True
    entry.start_outer_http(mount_timeline=False)
    assert routes == [
        ("/v1/chat/completions", "openai_chat"),
        ("/v1/audio/transcriptions", "openai_transcription"),
    ]


@pytest.mark.parametrize("entry_cls", _ASR_ENTRIES)
def test_asr_examples_declare_shared_http_hooks(entry_cls) -> None:
    assert entry_cls.WEBUI_API == "openai_audio_transcriptions"
    assert not hasattr(entry_cls, "GRAPH_HTTP_SESSION_PAGE_NAMES")
    assert entry_cls.SERVER_REGISTER_QUERY_INTERVAL == 0.1


def test_graph_http_finish_hook_appends_full_text() -> None:
    entry = EntryImpl.__new__(EntryImpl)
    assert entry.graph_http_finish_payload({"finish": True}, "hello") == {
        "finish": True,
        "full_output_text": "hello",
    }


@pytest.mark.parametrize(("entry_cls", "expected_ids"), _ASR_WEBUI_CASES)
def test_asr_examples_advertise_their_webui_modes(entry_cls, expected_ids) -> None:
    entry = entry_cls.__new__(entry_cls)
    response = asyncio.run(entry._handle_models_request(None))
    payload = json.loads(response.text)
    assert [row["id"] for row in payload["data"]] == expected_ids


@pytest.mark.parametrize("modalities", [["text"], ["audio"], ["text", "audio"]])
def test_native_graph_request_preserves_output_modalities(modalities) -> None:
    from omni_flow.control_flow import native
    from omni_flow.compute_flow.entry.entry import _OPENAI_GRAPH_INPUT_FIELDS
    payload = {"model": "declared", "messages": [{"role": "user", "content": "hello"}],
               "modalities": modalities, "audio": {"voice": "default", "format": "pcm16"}}
    request = native().http_graph_request(payload, [{"id": "declared"}], list(_OPENAI_GRAPH_INPUT_FIELDS))
    inputs = request["input_params"]["input_request"]
    assert inputs["modalities"] == modalities
    assert inputs["audio"] == payload["audio"]


@pytest.mark.parametrize("enabled", [False, True])
def test_native_graph_request_preserves_explicit_thinking_control(enabled) -> None:
    from omni_flow.control_flow import native
    from omni_flow.compute_flow.entry.entry import _OPENAI_GRAPH_INPUT_FIELDS

    payload = {"messages": [{"role": "user", "content": "answer"}],
               "enable_thinking": enabled, "max_tokens": 32}
    request = native().http_graph_request(payload, [], list(_OPENAI_GRAPH_INPUT_FIELDS))
    inputs = request["input_params"]["input_request"]
    assert inputs["enable_thinking"] is enabled
    assert inputs["sampling_params"]["max_new_tokens"] == 32
    del payload["enable_thinking"]
    request = native().http_graph_request(payload, [], list(_OPENAI_GRAPH_INPUT_FIELDS))
    assert "enable_thinking" not in request["input_params"]["input_request"]
