"""Generation sender acceptance and original-owner retirement boundary.

The Python boundary cases inject the ring's result, not a physical ring. The
native case uses the actual Host MM and original generation Entry, with that
same sender method as its numerical egress callback. A rejected delivery stays
Unknown; private-fixture teardown does not acknowledge or retire it.
"""
import ast
import os
import sys
from array import array
from pathlib import Path
from types import SimpleNamespace as NS

import msgspec
import pytest


def generation_sender():
    root = os.environ.get("OMNI_FLOW_SOURCE_DIR")
    if root:
        source = Path(root) / "sglang/python/sglang/srt/rust_server/server.py"
    else:
        source = next((parent / "sglang/python/sglang/srt/rust_server/server.py"
                       for parent in Path(__file__).absolute().parents
                       if (parent / "sglang/python/sglang/srt/rust_server/server.py").is_file()), None)
    assert source is not None and source.is_file(), "explicit RustServer source not found"
    tree = ast.parse(source.read_text(), filename=str(source))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RustServer")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "push_generation")
    trailing_defaults = [
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_BATCH_HEADER_TRAILING_DEFAULTS" for t in node.targets)
    ]
    future_ann = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future_ann, *trailing_defaults, method], type_ignores=[])
    )
    namespace = {"msgspec": msgspec, "array": array, "BatchTokenIDOutput": object}
    import operator
    namespace["operator"] = operator
    namespace["_EXTRAS_HEADER_COLS"] = 12
    exec(compile(module, str(source), "exec"), namespace)
    return namespace["push_generation"]


def payload(rid="delivery"):
    return NS(rids=[rid], finished_reasons=[{"type": "length", "length": 1}],
              prompt_tokens=[1], output_ids_flat=array("q", [7]),
              output_ids_offsets=array("q", [0, 1]),
              cached_tokens=[0], reasoning_tokens=[0],
              weight_versions=None, image_tokens=None, audio_tokens=None,
              video_tokens=None, customized_info=None,
              output_token_logprobs_val=None, input_token_logprobs_val=None,
              output_top_logprobs_val=None, input_top_logprobs_val=None,
              output_token_ids_logprobs_val=None, input_token_ids_logprobs_val=None,
              output_hidden_states=None)


@pytest.mark.parametrize("outcome", [True, False, "throw"])
def test_generation_result_requires_ring_acceptance(outcome):
    frames = []
    failure = OSError("original generation egress failure")
    def push(header, data):
        frames.append((msgspec.msgpack.decode(header), data))
        if outcome == "throw":
            raise failure
        return outcome
    send = generation_sender()
    endpoint = NS(
        server=NS(push_decode_result_batch=push),
        _multimodal_enabled=False,
        _customized_info_json=lambda info: b"",
    )
    if outcome is True:
        assert send(endpoint, payload(), {}) is None
    elif outcome is False:
        with pytest.raises(RuntimeError, match="generation response transport did not accept"):
            send(endpoint, payload(), {})
    else:
        with pytest.raises(OSError) as caught:
            send(endpoint, payload(), {})
        assert caught.value is failure
    assert frames == [
        ([["delivery"], [{"type": "length", "length": 1}], [1], [1], [0], [0]],
         [array("q", [7]).tobytes()])
    ]


def test_generation_sender_appends_exact_metadata_without_moving_numerical_columns():
    frames = []
    def push(header, data):
        frames.append((msgspec.msgpack.decode(header), data))
        return True
    values = payload()
    values.native_output_extra_infos = [{"native_output_rows": [{"operation": (1 << 64) - 1}]}]
    values.native_customized_info = [{"tokens": {"audio": [[1, 2]]}, "request": {"tag": 9}}]
    endpoint = NS(
        server=NS(push_decode_result_batch=push),
        _multimodal_enabled=False,
        _customized_info_json=lambda info: b"",
    )
    generation_sender()(endpoint, values, {})
    header, columns = frames[0]
    assert header[6:18] == [[]] * 12
    assert header[18:28] == [[], [], [], [], [], [], b"", [], None, []]
    assert header[28:] == [values.native_output_extra_infos, values.native_customized_info]
    assert columns == [array("q", [7]).tobytes()]


def run_unknown_owner_case(name, *arguments):
    """Unknown is intentionally uncloseable: assert it in a fresh process.

    Never let an expected failure poison the interpreter-wide shutdown owner of
    later successful cases, and never manufacture a successful physical fence.
    """
    import json
    import subprocess
    script = r'''
import importlib, json, os, sys, traceback

def expected_shutdown(args):
    cause = args.exc_value.__cause__
    if (str(args.exc_value) != "native host shutdown failed (1 error(s))"
        or not isinstance(cause, BaseExceptionGroup)
        or len(cause.exceptions) != 1
        or str(cause.exceptions[0]) != "async loop has undrained retained calls"):
        traceback.print_exception(args.exc_value)
        os._exit(2)
    print("EXPECTED_UNDRAINED_OWNER", file=sys.stderr, flush=True)

sys.unraisablehook = expected_shutdown
module = importlib.import_module("omni_flow.compute_flow.llm.backends.tests.test_native_generation_delivery")
getattr(module, sys.argv[1])(*json.loads(sys.argv[2]))
'''
    result = subprocess.run([sys.executable, "-c", script, name, json.dumps(arguments)],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr.count("EXPECTED_UNDRAINED_OWNER") == 1, result.stdout + result.stderr


@pytest.mark.parametrize("outcome", [False, "throw"])
def test_rejected_generation_delivery_retains_original_native_entry(outcome):
    run_unknown_owner_case("_rejected_generation_delivery", outcome)


def _rejected_generation_delivery(outcome):
    import torch
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture

    fixture = NativeBatchFixture()
    fixture.__enter__()
    failure = OSError("original generation egress failure")
    attempts = []
    send = generation_sender()
    def push(header, data):
        attempts.append((header, data))
        if outcome == "throw":
            raise failure
        return False
    endpoint = NS(
        server=NS(push_decode_result_batch=push),
        _multimodal_enabled=False,
        _customized_info_json=lambda info: b"",
    )
    def stream(requests, return_logprob):
        assert len(requests) == 1
        send(endpoint, payload(requests[0].rid), {})
    fixture.engine.output_streamer = NS(stream_output=stream)
    try:
        # Actual original Reader/Registry claims are prepared and physically
        # closed by the generation terminal before this egress failure.
        current = fixture.current({"value": torch.tensor([[3.]], dtype=torch.float32)})
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=0,
                                     native_input_views=current))
        request.finished_reason = {"type": "length"}
        assert fixture.scheduler.ready_outputs([request]) == []
        with pytest.raises(RuntimeError, match="SGLang final output delivery unconfirmed") as rejected:
            fixture.wait(lambda: bool(attempts))
        expected = "original generation egress failure" if outcome == "throw" else "Rust generation response transport did not accept the response"
        assert expected in str(rejected.value)
        assert len(attempts) == 1
        assert fixture.control.active_requests == 1
        assert request not in fixture.engine.delivered
        with pytest.raises(RuntimeError, match="physically drain and retire"):
            fixture.scheduler.close()
        with pytest.raises(RuntimeError, match="drain original requests"):
            fixture.control.close()
        # A later observation cannot turn the failed send into a successful
        # delivery or resubmit it implicitly.
        try:
            fixture.scheduler.poll()
        except RuntimeError:
            # Unknown remains an error on subsequent observations as well.
            pass
        assert len(attempts) == 1 and fixture.control.active_requests == 1
    finally:
        # This deliberately Unknown owner is isolated, never force-retired by
        # the normal fixture's success cleanup or a fabricated delivery ACK.
        fixture.engine.close_test_sockets()
        fixture._fixture.__exit__(*sys.exc_info())


def test_actual_host_cancel_uses_original_native_push_abort_wire_and_retires_only_after_acceptance():
    import torch
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture
    with NativeBatchFixture() as fixture:
        current = fixture.current({"value": torch.tensor([[3.]], dtype=torch.float32)})
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=0, native_input_views=current))
        fixture.finish(request, cancelled=True)
        assert len(fixture.engine.failure_outputs) == 1
        output = fixture.engine.failure_outputs[0]
        assert output.rid == request.rid
        assert output.http_worker_ipc is None
        assert not output.abort_all and output.abort_message is None
        assert output.weight_versions is None
        assert output.finished_reason["type"] == "abort"
        assert output.finished_reason["status_code"] == 499
        assert fixture.control.active_requests == 0
        # A second poll cannot resubmit the original accepted frame.
        fixture.scheduler.poll()
        fixture.engine.observe_failure_outputs(fixture.requests)
        assert len(fixture.engine.failure_outputs) == 1


def test_actual_emitter_without_native_sender_is_rejected_before_binding():
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture
    with NativeBatchFixture() as fixture:
        with pytest.raises(ValueError, match="actual emitter requires exactly"):
            fixture.native.NativeGenerationScheduler(fixture.control, fixture.engine,
                fixture.rpc, [], [0], 0, emits_output=True)
        assert fixture.control.active_requests == 0


def test_actual_host_native_failure_sender_rejection_keeps_same_entry_without_resend():
    run_unknown_owner_case("_native_failure_sender_rejection")


def _native_failure_sender_rejection():
    import torch
    from sglang.srt.managers.io_struct import AbortReq
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture
    fixture = NativeBatchFixture()
    fixture.__enter__()
    try:
        current = fixture.current({"value": torch.tensor([[3.]], dtype=torch.float32)})
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=0, native_input_views=current))
        # Actual original native socket is now closed, so its retained sender
        # service returns a failed acceptance receipt. No injected send result.
        fixture.engine.native_output_socket.close()
        fixture.scheduler.abort(AbortReq(rid=request.rid), set())
        with pytest.raises(Exception, match="unconfirmed|not confirmed"):
            fixture.wait(lambda: request in fixture.engine.delivered)
        assert fixture.control.active_requests == 1
        assert fixture.engine.failure_outputs == []
        with pytest.raises(RuntimeError, match="physically drain and retire"):
            fixture.scheduler.close()
        # Closing/cancelling the same original request never creates a retry.
        try:
            fixture.scheduler.poll()
        except Exception:
            pass
        assert fixture.control.active_requests == 1 and not fixture.engine.failure_outputs
    finally:
        fixture.engine.close_test_sockets()
        fixture._fixture.__exit__(*sys.exc_info())


def test_original_abort_optional_fields_and_weight_spans_cross_actual_native_push_codec():
    import torch
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.utils.weight_versions import WeightVersionSpan
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture
    with NativeBatchFixture() as fixture:
        current = fixture.current({"value": torch.tensor([[3.]], dtype=torch.float32)})
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=0, native_input_views=current))
        original = AbortReq(rid=request.rid, http_worker_ipc="original-worker", finished_reason=None,
            abort_message="cancel detail", weight_versions=[WeightVersionSpan(version="v1", start=0, end=2)])
        fixture.scheduler.reject(request, original)
        fixture.wait(lambda: request in fixture.engine.delivered)
        output = fixture.engine.failure_outputs[0]
        assert output == original
        assert output.finished_reason is None
        assert output.weight_versions[0].version == "v1"
        assert fixture.control.active_requests == 0


def test_scheduler_abort_drops_compute_row_but_retains_original_native_terminal_delivery():
    """A cancelled running row needs no cleanup decode on the closed owner."""
    from types import MethodType
    from unittest.mock import Mock
    import torch
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.request_list import IndexedReqList, ListKind
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture

    with NativeBatchFixture() as fixture:
        current = fixture.current({"value": torch.tensor([[3.]], dtype=torch.float32)})
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=0, native_input_views=current))
        fixture.require_ready([request])
        request.to_finish = None
        request.beam_group = None
        request.get_group_specs = lambda: (None, None)
        request.request_finish = MethodType(Req.request_finish, request)
        request.update_finish_state = MethodType(Req.update_finish_state, request)
        request.release_mm_inputs_on_abort = Mock()
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.request_bridge = fixture.scheduler
        scheduler.collect_inflight_reqs = lambda: [request]
        scheduler.waiting_queue = IndexedReqList(ListKind.WAITING)
        scheduler.grammar_manager = NS(grammar_queue=[], abort_requests=Mock())
        scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        scheduler.request_lists = lambda: {}
        scheduler.disaggregation_mode = None
        scheduler.mm_receiver = None
        scheduler.dllm_config = None
        scheduler.abort_request(AbortReq(rid=request.rid))
        assert request.finished()
        assert fixture.control.active_requests == 1
        assert fixture.engine.failure_outputs == []
        request.release_mm_inputs_on_abort.assert_not_called()
        batch = ScheduleBatch.__new__(ScheduleBatch)
        batch.reqs = [request]
        batch.filter_batch()
        assert batch.is_empty()
        fixture.wait(lambda: request in fixture.engine.delivered)
        assert fixture.control.active_requests == 0
        assert len(fixture.engine.failure_outputs) == 1
        assert fixture.engine.failure_outputs[0].finished_reason["status_code"] == 499
