"""Inject real primary preparation failures on one original Gloo/MM rank.

Requires the matched native bundle with torch-collective. Never falls back to
TP1 or replaces the original numerical/input/publication owner with a mock.
These tests are CPU-only; CUDA stream failure remains a separate validation.
"""
import pytest


def _settled_failure_leaves(error, native):
    """Inspect real exception identities and every retained diagnostic edge."""
    import asyncio
    from concurrent.futures import CancelledError
    from omni_flow.utils.native_runtime.errors import EngineTerminalUnconfirmed
    unknown = (native.NativeQuarantined, native.NativeRpcUnconfirmed,
               EngineTerminalUnconfirmed, asyncio.CancelledError,
               CancelledError, TimeoutError)
    pending, seen, leaves = [error], set(), []
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        assert not isinstance(current, unknown), (
            "ordinary cohort preparation became physically unconfirmed",
            type(current), str(current))
        pending.extend((current.__cause__, current.__context__))
        if isinstance(current, BaseExceptionGroup):
            pending.extend(reversed(current.exceptions))
        else:
            leaves.append(current)
    assert leaves, "failure aggregate lost its original leaf diagnostics"
    return leaves


def _cohort_failure_worker(rank, store, mode, report):
    import datetime
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace as NS
    import torch
    import torch.distributed as dist
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.managers.io_struct import AbortReq
    from .native_batch_collective_fixture import NativeCollectiveBatchFixture

    dist.init_process_group("gloo", init_method="file://" + store, rank=rank,
        world_size=2, timeout=datetime.timedelta(seconds=45))
    fixture = NativeCollectiveBatchFixture(rank, dist.group.WORLD)
    entered = False
    try:
        fixture.__enter__()
        entered = True
        if mode == "intake_row":
            from .native_request_batch_fixture import NumericalRequest
            requests = []
            for index in range(2):
                metadata = dict(prefill_len=1, max_new_tokens=1)
                # Non-object metadata fails in IntakeRows itself. Negative
                # prefill_len is parsed later by request preparation and would
                # test a different boundary (and a later terminal status).
                extra = dict(omni_flow=1 if rank == 1 and index == 0 else metadata)
                request = NumericalRequest(rid=f"intake-{index}", origin_input_ids=[1],
                    input_extra_infos=extra, session_id=None,
                    session_params=None, finished_reason=None, finished_output=False,
                    output_extra_info={}, return_logprob=False, output_ids=[], finished_len=None)
                requests.append(request)
            fixture.requests.extend(requests)
            fixture.scheduler.admit_batch(requests)
            bad, healthy = requests
            fixture.wait(lambda: healthy in fixture.engine.ready)
            assert not hasattr(bad, "native_prepared_request")
            fixture.scheduler.borrow(healthy, healthy)
            assert fixture.control.active_requests == 1
            if rank == 0:
                # Rejection submit already joined its original send receipt.
                # This rank only observes the existing wire: another fixture
                # wait() would advance Preparation/Binding/Terminal collectives
                # while rank1 has already entered the numerical Input stage.
                if bad not in fixture.engine.delivered:
                    assert fixture.engine.output_receiver.poll(timeout=15000), "missing ACKed intake rejection frame"
                    fixture.engine.observe_failure_outputs(requests)
                assert bad in fixture.engine.delivered
                assert bad.finished_reason["status_code"] == 400
            # A subsequent original Input + numerical collective + Publication
            # proves that rejecting the peer-bad row did not skew sequence.
            batch, _ = fixture.forward([healthy], [(0, 1)], {})
            dist.all_reduce(torch.ones(1))
            healthy_accepted = healthy.native_prepared_request.accepted_end
            assert healthy_accepted == 1
            fixture.scheduler.abort(AbortReq(rid=healthy.rid), set())
            fixture.wait(lambda: fixture.control.active_requests == 0)
            Path(report).write_text(json.dumps(dict(rank=rank, mode=mode,
                kernels=0, healthy_accepted=healthy_accepted,
                active=fixture.control.active_requests)))
            return
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=1,
            native_input_views=fixture.current({"feature": torch.ones(1, 2)})), ids=[1])
        fixture.require_ready([request])
        original_info = request.input_extra_infos
        if mode == "prepare_ranges" and rank == 1:
            # The actual prepare_ranges DTO lookup fails before an invocation
            # can be attached, while rank0 reaches its ordinary Input stage.
            del request.input_extra_infos
        kernels = []

        def initialize(batch):
            if mode == "initialize" and rank == 1:
                raise ValueError("one rank initialize failed")

        def allocate(rows):
            if mode == "allocate_inputs" and rank == 1:
                raise ValueError("one rank allocate_inputs failed")
            return {"feature": torch.empty(rows, 2)}

        def kernel(batch):
            kernels.append(True)
            # A divergent healthy-rank model admission would enter this
            # collective and fail the test's bounded original PG sequence.
            dist.all_reduce(torch.ones(1))
            return None

        driver = fixture.native.NativeNumericalDriver(fixture.scheduler,
            kernel, initialize, None, rank, "cpu", 64, False,
            input_names=["feature"], allocate_inputs=allocate)
        batch = NS(reqs=[request], forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens_cpu=[0], extend_seq_lens_cpu=[1],
            encoder_lens_cpu=None, encoder_cached=None,
            request_cache_input=None, seq_lens_cpu=torch.tensor([1]))
        with pytest.raises(Exception) as caught:
            driver.forward(batch, (), {})
        leaves = _settled_failure_leaves(caught.value, fixture.native)
        origin = {"initialize": "one rank initialize failed",
                  "allocate_inputs": "one rank allocate_inputs failed",
                  "prepare_ranges": "input_extra_infos"}[mode]
        assert any(origin in str(error) for error in leaves), (
            "cohort failure lost the original preparation diagnostic", rank, mode,
            [(type(error).__name__, str(error)) for error in leaves])
        if rank == 1:
            original_type = AttributeError if mode == "prepare_ranges" else ValueError
            assert any(type(error) is original_type and origin in str(error)
                       for error in leaves), "failing rank lost its original exception identity"
        request.input_extra_infos = original_info
        assert not kernels, "peer global input failure must prevent every model kernel"
        assert request.native_prepared_request.accepted_end == 0
        # This is a normal business/schema failure, not a transport Unknown.
        # Prove the same original owner remains usable through terminal drain.
        fixture.scheduler.abort(AbortReq(rid=request.rid), set())
        fixture.wait(lambda: fixture.control.active_requests == 0)
        if rank == 0:
            fixture.engine.observe_failure_outputs([request])
            assert len(fixture.engine.failure_outputs) == 1
        assert fixture.control.active_requests == 0
        # Reuse the same Entry/MM/PG owners after the settled failure. This
        # completes another native Input/numerical/Publication sequence.
        healthy = fixture.admit(dict(prefill_len=1, max_new_tokens=1), ids=[1])
        fixture.require_ready([healthy])
        fixture.forward([healthy], [(0, 1)], {})
        dist.all_reduce(torch.ones(1))
        healthy_accepted = healthy.native_prepared_request.accepted_end
        assert healthy_accepted == 1
        fixture.scheduler.abort(AbortReq(rid=healthy.rid), set())
        fixture.wait(lambda: fixture.control.active_requests == 0)
        Path(report).write_text(json.dumps(dict(rank=rank, mode=mode, origin=origin,
            failures=[dict(type=type(error).__name__, message=str(error)) for error in leaves],
            kernels=len(kernels), healthy_accepted=healthy_accepted,
            active=fixture.control.active_requests)))
    finally:
        if entered:
            fixture.__exit__(*sys.exc_info())
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["initialize", "allocate_inputs", "prepare_ranges", "intake_row"])
def test_primary_early_failure_joins_same_input_and_publication_on_both_ranks(tmp_path, mode):
    import json
    import multiprocessing
    import time
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=_cohort_failure_worker,
        args=(rank, str(tmp_path / "input-cpu-group"), mode,
              str(tmp_path / f"rank-{rank}.json"))) for rank in range(2)]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + 150
        for process in processes:
            process.join(max(0, deadline - time.monotonic()))
        assert [process.exitcode for process in processes] == [0, 0], "original TP2 Input/Publication sequence diverged"
        reports = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]
        assert [row["kernels"] for row in reports] == [0, 0]
        assert [row["active"] for row in reports] == [0, 0]
        assert [row["healthy_accepted"] for row in reports] == [1, 1]
        if mode != "intake_row":
            assert reports[0]["origin"] == reports[1]["origin"]
            assert all(any(row["origin"] in error["message"] for error in row["failures"])
                       for row in reports), reports
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
