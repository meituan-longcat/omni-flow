from __future__ import annotations

import asyncio
import json

import pytest

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.control_flow.roles.role import GraphCallResult
from omni_flow.data_flow.memory_manager_client import MemoryManagerClient
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo
from omni_flow.examples.llama_moe_asr.entry import Entry as LlamaMoEEntry
from omni_flow.examples.qwen3_asr.entry import Entry as Qwen3Entry
from omni_flow.examples.whisper_asr.entry import Entry as WhisperEntry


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
        tensor_name="",
        offset=0,
        size=None,
        dtype=dtype,
        shape=shape,
        value=value,
    )


def test_resolved_graph_result_payload_unwraps_shared_asr_fields() -> None:
    entry = EntryImpl.__new__(EntryImpl)
    entry.memory_manager = MemoryManagerClient.__new__(MemoryManagerClient)
    entry.memory_manager.local_mem_pool_dict = {}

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

    wait, finish = entry.resolved_graph_result_payload(result)

    assert wait == {
        "output_text": "hello",
        "output_tokens": [1, 2],
        "step": 2,
    }
    assert finish == {"finish": True}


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
    assert issubclass(WhisperEntry, EntryImpl)
    assert issubclass(Qwen3Entry, EntryImpl)
    assert issubclass(LlamaMoEEntry, EntryImpl)


@pytest.mark.parametrize("entry_cls", [Qwen3Entry, WhisperEntry, LlamaMoEEntry])
def test_asr_examples_declare_shared_http_hooks(entry_cls) -> None:
    assert entry_cls.WEBUI_API == "asr_ndjson"
    assert not hasattr(entry_cls, "GRAPH_HTTP_SESSION_PAGE_NAMES")
    assert entry_cls.SERVER_REGISTER_QUERY_INTERVAL == 0.1


def test_graph_http_finish_hook_appends_full_text() -> None:
    entry = EntryImpl.__new__(EntryImpl)
    assert entry.graph_http_finish_payload({"finish": True}, "hello") == {
        "finish": True,
        "full_output_text": "hello",
    }


@pytest.mark.parametrize(
    ("entry_cls", "expected_ids"),
    [
        (Qwen3Entry, ["qwen3-asr-chat", "qwen3-asr-realtime"]),
        (WhisperEntry, ["whisper-asr-chat", "whisper-asr-realtime"]),
        (LlamaMoEEntry, ["llama-moe-asr-chat", "llama-moe-asr-realtime"]),
    ],
)
def test_asr_examples_advertise_their_webui_modes(entry_cls, expected_ids) -> None:
    entry = entry_cls.__new__(entry_cls)
    response = asyncio.run(entry._handle_models_request(None))
    payload = json.loads(response.text)
    assert [row["id"] for row in payload["data"]] == expected_ids
