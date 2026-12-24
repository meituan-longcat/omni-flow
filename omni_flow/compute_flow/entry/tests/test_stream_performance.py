"""Offline timing contracts; Entry runtime contains no Python logging loop."""
import pytest
from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.compute_flow.entry.stream_protocol import TimedTokenAccumulator
from omni_flow.control_flow import native


def test_native_frames_and_token_accounting_preserve_merged_first_batch():
    state = native().GraphHttpState("generate")
    timing = TimedTokenAccumulator()
    for payload, text, at in [({"output_text": "ab", "output_tokens": [1, 2]}, "ab", 100.1),
                              ({"output_text": "cde", "output_tokens": [3, 4, 5]}, "cde", 100.16)]:
        frame = state.wait(payload, text)
        timing.record(EntryImpl.graph_http_output_token_count(frame["data"]), at)
    state.finish({}, True)
    state.commit_finish()  # physical-drain delay is outside the decode window
    assert timing.total == 5 and timing.first_batch_count == 2
    assert timing.tpot_ms == pytest.approx(20.)
    assert state.full_text == "abcde"


def test_entry_token_counter_ignores_non_token_wait_payloads():
    assert EntryImpl.graph_http_output_token_count({"response_json": "/x.png"}) == 0
    assert EntryImpl.graph_http_output_token_count({"output_tokens": [1, [2, 3]]}) == 3
    assert EntryImpl.graph_http_output_token_count({"output_tokens": []}) == 0


def test_text_only_frame_never_fabricates_token_tpot():
    state = native().GraphHttpState("generate")
    frame = state.wait({"output_text": "hello"}, "hello")
    assert EntryImpl.graph_http_output_token_count(frame["data"]) == 0
    assert TimedTokenAccumulator().tpot_ms is None
