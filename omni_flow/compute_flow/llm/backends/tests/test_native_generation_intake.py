"""Actual SG intake ordering; native MM/TP lifetime gates live in Rust tests.

These cases use the production scheduler method with a recording native-boundary
stand-in. They do not claim a physical MM fence or a real TP collective.
"""
from contextlib import ExitStack
from types import SimpleNamespace as NS

import pytest


@pytest.fixture
def intake(monkeypatch):
    from sglang.srt.managers import scheduler as module
    from sglang.srt.integration import request_runtime
    from sglang.srt.integration import runtime_hooks

    class Input:
        def __init__(self, rid, *, invalid=None, health=False):
            self.rid = rid
            self.input_extra_infos = None
            self.session_params = self.session_id = None
            self.positional_embed_overrides = self.mm_inputs = None
            self.omni_admission_error = invalid
            self.health = health

    class Batch(list):
        pass

    monkeypatch.setattr(module, "TokenizedGenerateReqInput", Input)
    monkeypatch.setattr(module, "BatchTokenizedGenerateReqInput", Batch)
    monkeypatch.setattr(runtime_hooks, "_io_struct_types", lambda: (object, object, Input, Batch))
    monkeypatch.setattr(module, "get_mm", lambda: NS(mm_feature_transport="none"))
    monkeypatch.setattr(module, "get_disagg", lambda: NS(enable_pd_role_switch=False))
    monkeypatch.setattr(module, "is_health_check_generate_req", lambda req: getattr(req, "health", False))
    events = []
    scheduler = object.__new__(module.Scheduler)
    scheduler.scheduler_stage_metrics = None
    scheduler.session_controller = NS(maybe_reap=lambda now: None)
    scheduler.chunked_prefill_size = None
    scheduler.flush_wrapper = NS(check_pending=lambda: None)
    scheduler.external_corpus_manager = None
    scheduler.return_health_check_ipcs = []
    scheduler.is_fully_idle = lambda **kwargs: False
    scheduler._request_dispatcher = lambda req: events.append(("control", req))
    scheduler._reject_prepared_request = lambda req, message, status: events.append(("reject", req.rid, message, status))

    def cleanup(req):
        stack = ExitStack()
        stack.callback(lambda: events.append(("cleanup", req.rid)))
        return stack

    scheduler._input_transport_cleanup = cleanup
    scheduler.request_bridge = NS(
        admit_batch=lambda rows: events.append(("admit", tuple(req.rid for req in rows))),
        poll=lambda: events.append(("poll",)),
    )
    monkeypatch.setattr(request_runtime, "poll_request_bridge", lambda scheduler: events.append(("poll",)))
    return module, scheduler, Input, Batch, events


def test_contiguous_generation_uses_one_original_intake_segment(intake):
    _, scheduler, Input, Batch, events = intake
    scheduler.process_input_requests([Input("first"), Batch([Input("second"), Input("third")])])
    assert events == [("admit", ("first", "second", "third")), ("poll",)]


def test_controls_flush_before_dispatch_without_reordering(intake):
    _, scheduler, Input, _, events = intake
    control = object()
    scheduler.process_input_requests([Input("before"), control, Input("after")])
    assert events == [("admit", ("before",)), ("control", control), ("admit", ("after",)), ("poll",)]


def test_invalid_generation_splits_segment_and_keeps_original_cleanup(intake):
    _, scheduler, Input, _, events = intake
    scheduler.process_input_requests([Input("before"), Input("invalid", invalid="bad range"), Input("after")])
    assert events == [("admit", ("before",)), ("reject", "invalid", "bad range", 400),
                      ("cleanup", "invalid"), ("admit", ("after",)), ("poll",)]


def test_skipped_health_never_consumes_a_generation_slot(intake):
    _, scheduler, Input, _, events = intake
    scheduler.process_input_requests([Input("before"), Input("health", health=True), Input("after")])
    assert events == [("admit", ("before",)), ("admit", ("after",)), ("poll",)]
    assert scheduler.return_health_check_ipcs == [None]


def test_unconfirmed_intake_releases_only_original_numerical_transport(intake):
    _, scheduler, Input, _, events = intake

    def fail(rows):
        events.append(("admit_failed", tuple(req.rid for req in rows)))
        raise RuntimeError("native collective completion unknown")

    scheduler.request_bridge.admit_batch = fail
    with pytest.raises(RuntimeError, match="completion unknown"):
        scheduler.process_input_requests([Input("first"), Input("second")])
    assert events == [("admit_failed", ("first", "second")), ("cleanup", "first"), ("cleanup", "second")]


def test_existing_vmm_error_is_carried_to_original_numerical_resume(intake, monkeypatch):
    module, scheduler, Input, _, events = intake
    monkeypatch.setattr(module, "get_mm", lambda: NS(mm_feature_transport="cuda_vmm"))
    first, second = Input("first"), Input("second")

    def materialize(req):
        events.append(("vmm", req.rid))
        return ["original numerical input failed"] if req is first else [None]

    scheduler._materialize_cuda_vmm_inputs = materialize
    scheduler.process_input_requests([first, second])
    assert first._omni_mm_input_error == "original numerical input failed"
    assert not hasattr(second, "_omni_mm_input_error")
    assert events == [("vmm", "first"), ("vmm", "second"), ("admit", ("first", "second")), ("poll",)]


def test_native_intake_bounded_wait_resumes_in_same_poll_tick(monkeypatch):
    """Configured bounded intake wait resumes newly admitted requests in the first poll tick."""
    import torch
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import (
        NativeBatchFixture,
        NumericalRequest,
    )

    def _make_req(rid, metadata):
        return NumericalRequest(
            rid=rid,
            origin_input_ids=[0],
            input_extra_infos=dict(omni_flow=metadata),
            session_id=None,
            session_params=None,
            finished_reason=None,
            finished_output=False,
            output_extra_info={},
            return_logprob=False,
            output_ids=[],
            finished_len=None,
        )

    # Explicit bounded wait (20 ms in test to avoid CI jitter):
    # admit_batch + single poll() should resume in the same tick.
    monkeypatch.setenv("OMNI_FLOW_NATIVE_INTAKE_READY_WAIT_MS", "20")
    with NativeBatchFixture() as fixture:
        current = fixture.current({"value": torch.tensor([[1.0]], dtype=torch.float32)})
        req = _make_req("same-tick-0", dict(prefill_len=1, max_new_tokens=0, native_input_views=current))
        fixture.requests.append(req)
        fixture.scheduler.admit_batch([req])
        fixture.scheduler.poll()
        assert req in fixture.engine.ready, "expected single poll() tick to observe ready preparation"
        fixture.scheduler.borrow(req, req)
        fixture.finish(req)
        fixture.wait(lambda: fixture.control.active_requests == 0)

    # Default (unset -> 6 ms bounded wait) resumes cleanly in the same tick.
    monkeypatch.delenv("OMNI_FLOW_NATIVE_INTAKE_READY_WAIT_MS", raising=False)
    with NativeBatchFixture() as fixture:
        current = fixture.current({"value": torch.tensor([[2.0]], dtype=torch.float32)})
        req = _make_req("zero-wait-0", dict(prefill_len=1, max_new_tokens=0, native_input_views=current))
        fixture.requests.append(req)
        fixture.scheduler.admit_batch([req])
        fixture.scheduler.poll()
        fixture.wait(lambda: req in fixture.engine.ready)
        fixture.scheduler.borrow(req, req)
        fixture.finish(req)
        fixture.wait(lambda: fixture.control.active_requests == 0)

    # Explicit 0 ms disables bounded wait cleanly and still completes on subsequent poll.
    monkeypatch.setenv("OMNI_FLOW_NATIVE_INTAKE_READY_WAIT_MS", "0")
    with NativeBatchFixture() as fixture:
        current = fixture.current({"value": torch.tensor([[3.0]], dtype=torch.float32)})
        req = _make_req("explicit-zero-0", dict(prefill_len=1, max_new_tokens=0, native_input_views=current))
        fixture.requests.append(req)
        fixture.scheduler.admit_batch([req])
        fixture.scheduler.poll()
        fixture.wait(lambda: req in fixture.engine.ready)
        fixture.scheduler.borrow(req, req)
        fixture.finish(req)
        fixture.wait(lambda: fixture.control.active_requests == 0)


def test_native_intake_bounded_wait_rejects_invalid_env(monkeypatch):
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture

    for bad_value in ("-1", "101", "not-a-number"):
        monkeypatch.setenv("OMNI_FLOW_NATIVE_INTAKE_READY_WAIT_MS", bad_value)
        with pytest.raises(ValueError, match="OMNI_FLOW_NATIVE_INTAKE_READY_WAIT_MS"):
            with NativeBatchFixture():
                pass


def test_native_intake_bounded_wait_respects_abort_and_drains(monkeypatch):
    """Aborting a freshly admitted request drains cleanly without stalling."""
    import time
    import torch
    from sglang.srt.managers.io_struct import AbortReq
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import (
        NativeBatchFixture,
        NumericalRequest,
    )

    monkeypatch.setenv("OMNI_FLOW_NATIVE_INTAKE_READY_WAIT_MS", "50")
    with NativeBatchFixture() as fixture:
        current = fixture.current({"value": torch.tensor([[3.0]], dtype=torch.float32)})
        req = NumericalRequest(
            rid="abort-during-wait",
            origin_input_ids=[0],
            input_extra_infos=dict(
                omni_flow=dict(prefill_len=1, max_new_tokens=0, native_input_views=current)
            ),
            session_id=None,
            session_params=None,
            finished_reason=None,
            finished_output=False,
            output_extra_info={},
            return_logprob=False,
            output_ids=[],
            finished_len=None,
        )
        fixture.requests.append(req)
        fixture.scheduler.admit_batch([req])
        started = time.monotonic()
        fixture.scheduler.abort(AbortReq(rid=req.rid), set())
        fixture.scheduler.poll()
        elapsed_ms = (time.monotonic() - started) * 1000.0
        assert elapsed_ms < 45.0, f"abort did not wake promptly: {elapsed_ms:.2f} ms"
        fixture.wait(lambda: fixture.control.active_requests == 0)


def test_build_server_args_pops_native_intake_ready_wait_ms(monkeypatch, tmp_path):
    """sglang config's native_intake_ready_wait_ms is popped in OmniFlow and attached to server_args."""
    import json
    from types import SimpleNamespace as NS
    from omni_flow.compute_flow.llm.backends.sglang import initialization

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"hidden_size": 16}), encoding="utf-8")

    captured_cli = []

    def fake_prepare_server_args(cli_args):
        captured_cli.clear()
        captured_cli.extend(cli_args)
        return NS(model_path=str(model_dir), decrypted_config_file=None)

    monkeypatch.setattr(initialization, "prepare_server_args", fake_prepare_server_args)
    monkeypatch.setattr(initialization, "configure_omni_language_only", lambda args: args)

    server_args, _ = initialization.build_server_args_from_backend_params(
        {"model_path": str(model_dir), "native_intake_ready_wait_ms": 6}
    )
    assert server_args.omni_native_intake_ready_wait_ms == 6
    assert not any("native-intake-ready-wait-ms" in arg or "native_intake_ready_wait_ms" in arg for arg in captured_cli)

    for bad_value in (-1, 101, True, "4"):
        with pytest.raises(ValueError, match="native_intake_ready_wait_ms"):
            initialization.build_server_args_from_backend_params(
                {"model_path": str(model_dir), "native_intake_ready_wait_ms": bad_value}
            )


def test_build_server_args_pops_prefill_batch_params(monkeypatch, tmp_path):
    """prefill_batch_max_wait_ms and prefill_batch_min_tokens are popped and attached to server_args."""
    import json
    from types import SimpleNamespace as NS
    from omni_flow.compute_flow.llm.backends.sglang import initialization

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"hidden_size": 16}), encoding="utf-8")

    captured_cli = []

    def fake_prepare_server_args(cli_args):
        captured_cli.clear()
        captured_cli.extend(cli_args)
        return NS(model_path=str(model_dir), decrypted_config_file=None)

    monkeypatch.setattr(initialization, "prepare_server_args", fake_prepare_server_args)
    monkeypatch.setattr(initialization, "configure_omni_language_only", lambda args: args)

    server_args, _ = initialization.build_server_args_from_backend_params(
        {
            "model_path": str(model_dir),
            "prefill_batch_max_wait_ms": 10,
            "prefill_batch_min_tokens": 512,
        }
    )
    assert server_args.prefill_batch_max_wait_ms == 10
    assert server_args.prefill_batch_min_tokens == 512
    assert not any("prefill" in arg for arg in captured_cli)

    for bad_wait in (-1, 201, True, "5"):
        with pytest.raises(ValueError, match="prefill_batch_max_wait_ms"):
            initialization.build_server_args_from_backend_params(
                {"model_path": str(model_dir), "prefill_batch_max_wait_ms": bad_wait}
            )

    for bad_tokens in (0, -10, True, "512"):
        with pytest.raises(ValueError, match="prefill_batch_min_tokens"):
            initialization.build_server_args_from_backend_params(
                {"model_path": str(model_dir), "prefill_batch_min_tokens": bad_tokens}
            )


def test_prefill_batch_holds_below_min_tokens_and_releases_on_threshold_or_timeout(monkeypatch):
    """Prefill batch holds below prefill_batch_min_tokens, then releases on min_tokens or timeout."""
    import time
    import torch
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import (
        NativeBatchFixture,
        NumericalRequest,
    )

    def _make_req(rid, prefill_len, current):
        return NumericalRequest(
            rid=rid,
            origin_input_ids=[0] * prefill_len,
            input_extra_infos=dict(
                omni_flow=dict(prefill_len=prefill_len, max_new_tokens=0, native_input_views=current)
            ),
            session_id=None,
            session_params=None,
            finished_reason=None,
            finished_output=False,
            output_extra_info={},
            return_logprob=False,
            output_ids=[],
            finished_len=None,
        )

    monkeypatch.setenv("OMNI_FLOW_NATIVE_INTAKE_READY_WAIT_MS", "20")
    monkeypatch.setenv("OMNI_FLOW_PREFILL_BATCH_MAX_WAIT_MS", "30")
    monkeypatch.setenv("OMNI_FLOW_PREFILL_BATCH_MIN_TOKENS", "2")
    with NativeBatchFixture() as fixture:
        c1 = fixture.current({"value": torch.tensor([[1.0]], dtype=torch.float32)})
        r1 = _make_req("pb-hold-1", 1, c1)
        fixture.requests.append(r1)
        fixture.scheduler.admit_batch([r1])
        fixture.scheduler.poll()
        assert r1 not in fixture.engine.ready

        c2 = fixture.current({"value": torch.tensor([[2.0]], dtype=torch.float32)})
        r2 = _make_req("pb-hold-2", 1, c2)
        fixture.requests.append(r2)
        fixture.scheduler.admit_batch([r2])
        fixture.scheduler.poll()
        assert r1 in fixture.engine.ready
        assert r2 in fixture.engine.ready

        fixture.scheduler.borrow(r1, r1)
        fixture.scheduler.borrow(r2, r2)
        fixture.finish(r1)
        fixture.finish(r2)
        fixture.wait(lambda: fixture.control.active_requests == 0)

        c3 = fixture.current({"value": torch.tensor([[3.0]], dtype=torch.float32)})
        r3 = _make_req("pb-timeout-3", 1, c3)
        fixture.requests.append(r3)
        fixture.scheduler.admit_batch([r3])
        fixture.scheduler.poll()
        assert r3 not in fixture.engine.ready
        time.sleep(0.035)
        fixture.scheduler.poll()
        assert r3 in fixture.engine.ready
        fixture.scheduler.borrow(r3, r3)
        fixture.finish(r3)
        fixture.wait(lambda: fixture.control.active_requests == 0)
