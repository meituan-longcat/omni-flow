"""Offline contracts for the dependency-light stream helpers."""

from __future__ import annotations

import pytest

from omni_flow.compute_flow.entry.stream_protocol import (
    StreamProtocolError,
    TimedTokenAccumulator,
    canonical_output_token_ids,
    output_token_delta_count,
)


def test_timed_tokens_exclude_the_complete_first_batch_and_process_tail():
    timing = TimedTokenAccumulator()

    timing.record(2, 10.0)
    timing.record(3, 10.06)
    # No record is made for SYSTEM_FINISH/process teardown at 10.50.

    assert timing.first_batch_count == 2
    assert timing.total == 5
    assert timing.first_ts == 10.0
    assert timing.last_ts == 10.06
    assert timing.decode_tokens == 3
    assert timing.tpot_ms == pytest.approx(20.0)
    assert timing.decode_throughput_tokens_s == pytest.approx(50.0)


def test_timed_tokens_require_a_real_post_first_batch_interval():
    timing = TimedTokenAccumulator()
    timing.record(4, 1.0)

    assert timing.tpot_ms is None
    assert timing.decode_throughput_tokens_s is None
    with pytest.raises(RuntimeError, match="first_batch_tokens=4"):
        timing.require_tpot_ms(label="decode")


def test_token_delta_count_flattens_ids_but_ignores_empty_bookkeeping():
    assert output_token_delta_count({"output_tokens": [1, [2, 3]]}) == 3
    assert output_token_delta_count({"output_tokens": []}) == 0
    assert output_token_delta_count({"output_text": "legacy"}, text_fallback=True) == 1
    assert output_token_delta_count({"output_text": ""}, text_fallback=True) == 0
    with pytest.raises(StreamProtocolError, match="integer token ids"):
        output_token_delta_count({"output_tokens": [True]})


def test_timed_tokens_reject_timestamp_regression():
    timing = TimedTokenAccumulator()
    timing.record(1, 2.0)

    with pytest.raises(ValueError, match="monotonic"):
        timing.record(1, 1.0)


def test_canonical_tokens_use_wait_deltas_and_terminal_cumulative_fallback():
    frames = [
        {"kind": "wait", "data": {"output_tokens": [1, 2]}},
        {"kind": "wait", "data": {"output_tokens": [3, 4, 5]}},
        {
            "kind": "finish",
            "data": {
                "full_output_tokens": [1, 2, 3, 4, 5],
            },
        },
    ]

    assert canonical_output_token_ids(frames) == [1, 2, 3, 4, 5]


def test_http_protocol_import_does_not_load_native_server_runtime():
    import subprocess
    import sys

    script = '''
import importlib.abc
import sys
class RejectServerRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("omni_flow.control_flow", "torch", "sglang")):
            raise AssertionError("client imported server dependency: " + fullname)
sys.meta_path.insert(0, RejectServerRuntime())
from omni_flow.compute_flow.entry import TimedTokenAccumulator
assert TimedTokenAccumulator().total == 0
# Accessing the server-only symbol must still require the real native runtime.
try:
    from omni_flow.compute_flow.entry import GraphHttpTerminalPolicy
except AssertionError as exc:
    assert "omni_flow.control_flow" in str(exc)
else:
    raise AssertionError("server symbol did not require native runtime")
'''
    subprocess.run([sys.executable, "-c", script], check=True)


def test_physical_finish_is_required_after_visible_business_finish():
    from omni_flow.compute_flow.entry.stream_protocol import validate_frames
    business = {"kind": "finish", "data": {"result": 4}}
    physical = {"kind": "finish", "data": {"__system_finish__": [], "result": 4}}
    validate_frames([business, physical])
    for frames in ([business], [physical, business], [physical, physical],
                   [{"kind": "wait", "data": {"__system_finish__": []}}],
                   [{"kind": "finish", "data": {"__system_finish__": True}}],
                   [business, {"kind": "error", "data": "late failure"}]):
        with pytest.raises(StreamProtocolError):
            validate_frames(frames)
