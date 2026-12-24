"""Decode preparation must agree before the first auxiliary numerical collective.

Runs real original Gloo/MM/Entry owners. The numerical stage deliberately calls
an auxiliary driver before a target driver, matching SG speculative decode.
No resource, cleanup, acknowledgement or collective transport is mocked.
"""
import pytest


def _bundle_preparation_worker(rank, store, mode, report):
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
    from .test_native_input_cohort_failures import _settled_failure_leaves

    dist.init_process_group("gloo", init_method="file://" + store, rank=rank,
        world_size=2, timeout=datetime.timedelta(seconds=45))
    fixture = NativeCollectiveBatchFixture(rank, dist.group.WORLD)
    entered = False
    try:
        fixture.__enter__()
        entered = True
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=3), ids=[1])
        fixture.require_ready([request])
        request.kv = NS(mamba_pool_idx=torch.tensor(1), req_pool_idx=0)
        original_info = request.input_extra_infos
        if mode == "prepare_ranges" and rank == 1:
            del request.input_extra_infos

        stage_calls, draft_calls, target_calls = [], [], []
        auxiliary_group = "absent-auxiliary-state" if mode == "auxiliary_init" and rank == 1 else None
        declarations = ([("aux.state", auxiliary_group, None, torch.zeros(4, 1))]
                        if auxiliary_group else [])
        combined = fixture.native.NativeNumericalLayout(declarations)
        target_layout = fixture.native.NativeNumericalLayout([])
        auxiliary_layout = fixture.native.NativeNumericalLayout(declarations)

        def draft_kernel(batch):
            draft_calls.append(True)
            # A healthy rank must never enter this earlier model collective
            # when another rank failed the bundle's preparation stage.
            dist.all_reduce(torch.ones(1))
            return None

        def target_kernel(batch):
            target_calls.append(True)
            return None

        primary = fixture.native.NativeNumericalDriver(fixture.scheduler,
            target_kernel, lambda batch: None, combined, rank, "cpu", 64, False)
        auxiliary = fixture.native.NativeNumericalDriver(fixture.scheduler,
            draft_kernel, lambda batch: None, auxiliary_layout, rank, "cpu", 64, False,
            state_group=auxiliary_group, auxiliary=True)

        class Stage:
            speculative_num_draft_tokens = 2

            def activate_step_by_batch(self, rows):
                if mode == "select_width" and rank == 1:
                    raise ValueError("one rank bundle width selection failed")

            def forward(self, batch, **kwargs):
                stage_calls.append(True)
                # This order is essential: draft/auxiliary compute precedes
                # target.forward and its ordinary Input checkpoint.
                draft = NS(reqs=[request], forward_mode=ForwardMode.DECODE,
                    spec_info=NS(num_tokens_per_req=1), _omni_auxiliary_step=0,
                    _omni_numerical_invocation=batch._omni_numerical_invocation,
                    seq_lens_cpu=torch.tensor([1]), encoder_lens_cpu=None,
                    request_cache_input=None)
                auxiliary.forward(draft, (), {})
                target = NS(reqs=[request], forward_mode=ForwardMode.TARGET_VERIFY,
                    spec_info=NS(draft_token_num=2),
                    _omni_numerical_invocation=batch._omni_numerical_invocation,
                    seq_lens_cpu=torch.tensor([1]), encoder_lens_cpu=None,
                    request_cache_input=None)
                return primary.forward(target, (), {})

        class Batch(NS):
            def __setattr__(self, name, value):
                if (mode == "attach" and rank == 1
                        and name == "_omni_numerical_invocation" and value is not None):
                    raise ValueError("one rank invocation attachment failed")
                super().__setattr__(name, value)

        stage = Stage()
        sampler = fixture.native.NativeNumericalSampler(lambda *args: None, None)
        bundle = fixture.native.NativeNumericalBundleDriver(primary, stage.forward, None,
            [(auxiliary, None, auxiliary_layout)], target_layout, None, sampler,
            lambda *args: None, lambda *args: None, 2)
        batch = Batch(reqs=[request], forward_mode=ForwardMode.DECODE,
            seq_lens_cpu=torch.tensor([1]), spec_info=None)
        with pytest.raises(Exception) as caught:
            bundle.forward(batch, (), {})
        leaves = _settled_failure_leaves(caught.value, fixture.native)
        origin = {"select_width": "one rank bundle width selection failed",
                  "prepare_ranges": "input_extra_infos",
                  "attach": "one rank invocation attachment failed",
                  "auxiliary_init": "checkpoint lacks native resource-group placements"}[mode]
        assert any(origin in str(error) for error in leaves), (
            "bundle failure lost the original preparation diagnostic", rank, mode,
            [(type(error).__name__, str(error)) for error in leaves])
        if rank == 1:
            original_type = AttributeError if mode == "prepare_ranges" else ValueError
            assert any(type(error) is original_type and origin in str(error)
                       for error in leaves), "failing rank lost its original exception identity"
        request.input_extra_infos = original_info
        assert not stage_calls and not draft_calls and not target_calls, (
            "bundle preparation must agree before auxiliary/model collectives",
            rank, mode, stage_calls, draft_calls, target_calls)
        assert request.native_prepared_request.accepted_end == 0
        fixture.scheduler.abort(AbortReq(rid=request.rid), set())
        fixture.wait(lambda: fixture.control.active_requests == 0)
        if rank == 0:
            fixture.engine.observe_failure_outputs([request])
            assert len(fixture.engine.failure_outputs) == 1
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
            healthy_accepted=healthy_accepted,
            stage_calls=len(stage_calls), draft_calls=len(draft_calls),
            target_calls=len(target_calls), active=fixture.control.active_requests)))
    finally:
        if entered:
            fixture.__exit__(*sys.exc_info())
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["select_width", "prepare_ranges", "attach", "auxiliary_init"])
def test_decode_bundle_preparation_failure_prevents_auxiliary_first_collective(tmp_path, mode):
    import json
    import multiprocessing
    import time
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=_bundle_preparation_worker,
        args=(rank, str(tmp_path / "bundle-cpu-group"), mode,
              str(tmp_path / f"rank-{rank}.json"))) for rank in range(2)]
    try:
        for process in processes:
            process.start()
        deadline = time.monotonic() + 150
        for process in processes:
            process.join(max(0, deadline - time.monotonic()))
        assert [process.exitcode for process in processes] == [0, 0], "bundle Preparation/Publication sequence diverged"
        reports = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]
        assert all(row[key] == 0 for row in reports
                   for key in ("stage_calls", "draft_calls", "target_calls", "active"))
        assert [row["healthy_accepted"] for row in reports] == [1, 1]
        assert reports[0]["origin"] == reports[1]["origin"]
        assert all(any(row["origin"] in error["message"] for error in row["failures"])
                   for row in reports), reports
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
