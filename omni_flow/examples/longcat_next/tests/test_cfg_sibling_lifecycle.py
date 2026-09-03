"""Deterministic ownership tests for Longcat CFG sibling requests."""

import asyncio
import json
import math
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.llm.sglang_backend import (
    KVPhysicalCapacityError,
    _HashPlan,
    _SglangTerminalUnconfirmed,
    _WeightedPageAdmission,
)
from omni_flow.compute_flow.llm.sglang_backend_test import (
    FakeEngine,
    FakeMemoryManager,
    make_backend,
    make_meta,
    make_output,
)
from omni_flow.data_flow.global_params_memory_pool.history_schema import (
    HistoryFieldSpec,
    PersistedHistorySchema,
)
from omni_flow.data_flow.global_params_memory_pool.page_allocation import (
    PageSlotCountError,
)
from omni_flow.examples.longcat_next.role_impl.sglang_backend_next import (
    SglangBackendNext,
    _CfgSiblingHandle,
    _CfgSiblingOutcome,
)


class _RecordingMemoryManager(FakeMemoryManager):
    def __init__(self):
        super().__init__()
        self.cfg_releases = []
        self.fail_tmp_release = False
        self.required_history_append_fields = set()
        self.history_append_payloads = []
        self.history_plan_calls = []
        self.history_snapshot_calls = []

    def get_history_plan_strict(self, session_id, *args, **kwargs):
        self.history_plan_calls.append((session_id, args, dict(kwargs)))
        return super().get_history_plan_strict(session_id, *args, **kwargs)

    def read_history_snapshot(self, plan, fields, **kwargs):
        self.history_snapshot_calls.append(
            (plan.session_id, tuple(fields), dict(kwargs))
        )
        return super().read_history_snapshot(plan, fields, **kwargs)

    def append_to_global_parameters(
        self, param_name, session_id, req_id, update_tensor_dict,
        start_idx=None, session_metadata=None,
    ):
        if param_name == "history_info":
            missing = (
                self.required_history_append_fields
                - set(update_tensor_dict)
            )
            if missing:
                raise AssertionError(
                    "incomplete history append schema: "
                    f"missing={sorted(missing)} "
                    f"present={sorted(update_tensor_dict)}"
                )
            self.history_append_payloads.append({
                name: value.clone() if hasattr(value, "clone") else value
                for name, value in update_tensor_dict.items()
            })
        return super().append_to_global_parameters(
            param_name, session_id, req_id, update_tensor_dict,
            start_idx=start_idx, session_metadata=session_metadata,
        )

    def release_tmp_cache(self, req_id, session_id):
        super().release_tmp_cache(req_id, session_id)
        self.cfg_releases.append(("tmp", req_id, session_id))
        if self.fail_tmp_release:
            raise RuntimeError("injected sibling tmp release failure")

    def release_global_cache(self, session_id):
        self.cfg_releases.append(("global", session_id))


class _ControlledTokenizerManager:
    def __init__(self):
        self.rid_to_state = {}
        self.aborted = []
        self.abort_called = asyncio.Event()

    def abort_request(self, rid):
        self.aborted.append(rid)
        self.abort_called.set()

class _ControlledSiblingEngine:
    def __init__(self, *, dispatch_time=1.0, dispatch_finish=1.0, fail=False):
        self.tokenizer_manager = _ControlledTokenizerManager()
        self.state = SimpleNamespace(
            time_stats=SimpleNamespace(
                api_server_dispatch_time=dispatch_time,
                api_server_dispatch_finish_time=dispatch_finish,
            ),
            finished=False,
        )
        self.fail = fail
        self.yielded = asyncio.Event()
        self.terminal_allowed = asyncio.Event()

    async def async_generate(self, *args, **kwargs):
        rid = kwargs["rid"]

        async def stream():
            self.tokenizer_manager.rid_to_state[rid] = self.state
            self.yielded.set()
            yield {"chunk": 1}
            if self.fail:
                raise RuntimeError("sibling iterator failed")
            await self.terminal_allowed.wait()
            self.state.finished = True

        return stream()


def _make_longcat_backend(engine):
    memory_manager = _RecordingMemoryManager()
    base = make_backend(
        memory_manager, engine, has_history=False, has_kv=False,
    )
    backend = object.__new__(SglangBackendNext)
    backend.__dict__.update(base.__dict__)
    # CFG lifecycle fixtures do not run production initialization, but the
    # sibling prompt still writes one strict history row group.
    backend._history_schema = PersistedHistorySchema.from_specs((
        HistoryFieldSpec(
            backend.history_input_ids_key, torch.int32, (1,),
        ),
    ))
    return backend, memory_manager


def test_generated_modality_tokens_are_copied_to_managed_output():
    backend, memory_manager = _make_longcat_backend(FakeEngine([]))
    allocations = []
    original_create_output = memory_manager.create_output

    def record_create_output(param_name, **kwargs):
        allocations.append((param_name, dict(kwargs)))
        return original_create_output(param_name, **kwargs)

    memory_manager.create_output = record_create_output
    source = torch.arange(24, dtype=torch.int64).reshape(3, 8)

    output = backend._copy_generated_tokens_to_output_pool(
        source,
        param_name="audio_tokens",
        rid="request-23",
        session_id="session-23",
    )

    assert torch.equal(output, source)
    assert output.data_ptr() != source.data_ptr()
    assert allocations == [(
        "audio_tokens",
        {
            "req_id": "request-23",
            "session_id": "session-23",
            "shape": (3, 8),
            "dtype": torch.int64,
            "device": str(source.device),
        },
    )]


def _cfg_primary_plan(prompt_ids, *, max_new_tokens=1):
    prompt_ids = [int(value) for value in prompt_ids]
    return _HashPlan(
        engine_input_ids=prompt_ids,
        hash_ids=list(prompt_ids),
        prefix_len=0,
        extend_len=len(prompt_ids),
        prefill_len=len(prompt_ids),
        max_new_tokens=int(max_new_tokens),
        engine_prefix_len=0,
        engine_extend_len=len(prompt_ids),
        enable_kv_publish=True,
        content_page_ids=tuple(range(
            math.ceil((len(prompt_ids) + max_new_tokens) / 64)
        )),
    )


async def _start_sibling(backend, rid="sibling-rid"):
    abort_requested = asyncio.Event()
    task = asyncio.create_task(
        backend._run_cfg_sibling_lifecycle(
            sibling_rid=rid,
            sibling_sampling={},
            sibling_extra={},
            dp_room=0,
            abort_requested=abort_requested,
        )
    )
    return _CfgSiblingHandle(
        gc_id=rid,
        session_id="sibling-session",
        abort_requested=abort_requested,
        task=task,
    )


@pytest.mark.parametrize("normal_finish", [False, True])
def test_cfg_sibling_cancel_or_timeout_waits_iterator_terminal_before_release(
    normal_finish,
):
    async def scenario():
        engine = _ControlledSiblingEngine()
        backend, memory_manager = _make_longcat_backend(engine)
        backend._CFG_SIBLING_TIMEOUT_S = 0.01
        lease = await backend._acquire_generate_slot(
            "primary-session", "primary-rid",
        )
        handle = await _start_sibling(backend)
        finalize_task = None
        try:
            await asyncio.wait_for(engine.yielded.wait(), timeout=1.0)
            finalize_task = asyncio.create_task(
                backend._finalize_cfg_sibling(
                    handle,
                    primary_finished_normally=normal_finish,
                    lease=lease,
                )
            )
            await asyncio.wait_for(
                engine.tokenizer_manager.abort_called.wait(), timeout=1.0,
            )
            assert memory_manager.cfg_releases == []

            engine.terminal_allowed.set()
            await asyncio.wait_for(finalize_task, timeout=1.0)
            assert memory_manager.cfg_releases == [
                ("tmp", "sibling-rid", "sibling-session"),
                ("global", "sibling-session"),
            ]
        finally:
            engine.terminal_allowed.set()
            if finalize_task is not None and not finalize_task.done():
                finalize_task.cancel()
                await asyncio.gather(finalize_task, return_exceptions=True)
            if not handle.task.done():
                handle.abort_requested.set()
                await asyncio.gather(handle.task, return_exceptions=True)
            backend._release_generate_slot("primary-session", lease)

    asyncio.run(scenario())


def test_cfg_sibling_iterator_error_is_not_terminal_even_if_state_finished():
    async def scenario():
        engine = _ControlledSiblingEngine(fail=True)
        backend, memory_manager = _make_longcat_backend(engine)
        lease = await backend._acquire_generate_slot(
            "primary-session", "primary-rid",
        )
        handle = await _start_sibling(backend)
        finalize_task = asyncio.create_task(
            backend._finalize_cfg_sibling(
                handle, primary_finished_normally=True, lease=lease,
            )
        )
        try:
            await asyncio.wait_for(
                engine.tokenizer_manager.abort_called.wait(), timeout=1.0,
            )
            assert memory_manager.cfg_releases == []

            engine.state.finished = True
            with pytest.raises(_SglangTerminalUnconfirmed, match="natural iterator"):
                await asyncio.wait_for(finalize_task, timeout=1.0)
            assert memory_manager.cfg_releases == []
            assert lease.poisoned_error is not None
        finally:
            engine.state.finished = True
            if not finalize_task.done():
                finalize_task.cancel()
                await asyncio.gather(finalize_task, return_exceptions=True)
            backend._release_generate_slot("primary-session", lease)

    asyncio.run(scenario())


def test_cfg_sibling_finalizer_defers_repeated_cancellation_until_release():
    async def scenario():
        engine = _ControlledSiblingEngine()
        backend, memory_manager = _make_longcat_backend(engine)
        backend._CFG_SIBLING_TIMEOUT_S = 10.0
        lease = await backend._acquire_generate_slot(
            "primary-session", "primary-rid",
        )
        handle = await _start_sibling(backend)
        await asyncio.wait_for(engine.yielded.wait(), timeout=1.0)
        finalize_task = asyncio.create_task(
            backend._finalize_cfg_sibling(
                handle, primary_finished_normally=True, lease=lease,
            )
        )
        try:
            await asyncio.sleep(0)
            finalize_task.cancel()
            await asyncio.wait_for(
                engine.tokenizer_manager.abort_called.wait(), timeout=1.0,
            )
            # A second cancellation while joining must also be deferred.
            finalize_task.cancel()
            await asyncio.sleep(0)
            assert not finalize_task.done()
            assert memory_manager.cfg_releases == []

            engine.terminal_allowed.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(finalize_task, timeout=1.0)
            assert memory_manager.cfg_releases == [
                ("tmp", "sibling-rid", "sibling-session"),
                ("global", "sibling-session"),
            ]
        finally:
            engine.terminal_allowed.set()
            if not finalize_task.done():
                finalize_task.cancel()
                await asyncio.gather(finalize_task, return_exceptions=True)
            backend._release_generate_slot("primary-session", lease)

    asyncio.run(scenario())


def test_cfg_sibling_iterator_error_without_dispatch_proof_is_quarantined():
    async def scenario():
        engine = _ControlledSiblingEngine(
            dispatch_time=1.0, dispatch_finish=0.0, fail=True,
        )
        backend, memory_manager = _make_longcat_backend(engine)
        lease = await backend._acquire_generate_slot(
            "primary-session", "primary-rid",
        )
        handle = await _start_sibling(backend)

        with pytest.raises(_SglangTerminalUnconfirmed):
            await asyncio.wait_for(
                backend._finalize_cfg_sibling(
                    handle, primary_finished_normally=True, lease=lease,
                ),
                timeout=1.0,
            )

        assert memory_manager.cfg_releases == []
        assert lease.poisoned_error is not None
        lock, leases = backend._generate_lease_registry()
        with lock:
            assert leases["primary-session"] is lease

    asyncio.run(scenario())


def test_cfg_sibling_is_not_prepared_before_same_session_admission():
    async def scenario():
        output = make_output(
            [7], prefill_len=2, completion_tokens=1, finish=True,
        )
        backend, _ = _make_longcat_backend(FakeEngine([output]))
        backend._defer_generate_admission_until_tmp_release = True
        predecessor = await backend._acquire_generate_slot(
            "same-session", "old-rid",
        )
        backend._mark_generate_backend_done(predecessor)

        spawn_called = asyncio.Event()

        async def fake_spawn(meta, input_params, primary_extra, lease):
            spawn_called.set()
            return None

        backend._spawn_cfg_sibling_request = fake_spawn
        params = {
            "input_ids": [48, 1],
            "max_new_tokens": 1,
            "sampling_params": json.dumps({"max_new_tokens": 1}),
            "input_extra_infos": json.dumps({
                "gen_image": True,
                "cfg_scale": 2.0,
            }),
        }

        async def collect():
            return [
                item
                async for item in backend.generate(
                    make_meta("same-session", "new-rid"), params,
                )
            ]

        task = asyncio.create_task(collect())
        try:
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not spawn_called.is_set()
            assert backend.engine.calls == []

            backend._mark_generate_framework_resources_released(
                "same-session", "old-rid",
            )
            result = await asyncio.wait_for(task, timeout=1.0)
            assert spawn_called.is_set()
            assert result[-1]["finish"] is True
        finally:
            backend._mark_generate_framework_resources_released(
                "same-session", "new-rid",
            )
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())


def test_cfg_sibling_prepares_complete_persisted_history_schema():
    backend, memory_manager = _make_longcat_backend(FakeEngine([]))
    backend.history_input_embs_key = "history_input_embs"
    backend.input_keys = [
        backend.history_input_ids_key,
        backend.history_input_embs_key,
    ]
    backend.output_keys = [
        backend.history_input_hash_ids_key,
        backend.history_input_embs_key,
        "multi_tokens",
    ]
    backend.server_output_keys = ["multi_tokens"]
    backend.all_cache_info = [
        (backend.history_input_ids_key, torch.int32, 1),
        (backend.history_input_hash_ids_key, torch.int32, 1),
        (backend.history_input_embs_key, torch.float32, 4),
        ("multi_tokens", torch.int64, 8),
    ]
    backend._history_schema = PersistedHistorySchema.from_cache_info(
        backend.all_cache_info,
        input_names=backend.input_keys,
        output_names=backend.output_keys,
        server_output_names=backend.server_output_keys,
    )
    resource_plan = backend._build_cfg_sibling_resource_plan(
        primary_prompt_ids=[7, 48, 11, 12],
        primary_max_new_tokens=2,
        sampling_params={"max_new_tokens": 2},
    )

    prepared = backend._prepare_cfg_sibling_resources(
        sibling_rid="sibling-rid",
        sibling_session_id="sibling-session",
        prepared=resource_plan,
    )

    assert prepared["input_ids"] == [11, 12]
    assert len(prepared["slots"]) == resource_plan["total_slots"]
    assert memory_manager._history_input_ids["sibling-session"] == [11, 12]
    assert memory_manager._history["sibling-session"] == [11, 12]
    assert set(memory_manager.appends[-1]["keys"]) == {
        backend.history_input_ids_key,
        backend.history_input_hash_ids_key,
        backend.history_input_embs_key,
    }


def test_cfg_combined_footprint_fails_before_admission_or_mm_mutation():
    async def scenario():
        backend, memory_manager = _make_longcat_backend(FakeEngine([]))
        backend.page_count = 3
        backend.kv_capacity_tokens = 3 * 64
        backend._kv_page_admission = _WeightedPageAdmission(2)
        prompt_ids = [48, *range(100, 165)]
        plan = _cfg_primary_plan(prompt_ids, max_new_tokens=1)
        lease = await backend._acquire_generate_slot(
            "primary-session", "primary-rid",
        )

        extra = await backend._additional_kv_page_admission_demand(
            meta=make_meta("primary-session", "primary-rid"),
            input_params={},
            sampling_params={"max_new_tokens": 1},
            input_extra_infos={"gen_image": True, "cfg_scale": 2.0},
            plan=plan,
            lease=lease,
        )
        assert backend._page_admission_demand(plan, 64).total_pages == 2
        assert extra.total_pages == 2

        with pytest.raises(
            KVPhysicalCapacityError,
            match=r"demand=4 pages.*page_count=3",
        ):
            await backend._reserve_kv_capacity(lease, plan, extra)

        # The active budget would otherwise grant an oversized exclusive
        # reservation.  Physical-cap rejection happens before both that
        # admission and every sibling history/KV mutation.
        assert lease.capacity_lease is None
        assert backend._kv_page_admission.snapshot() == {
            "total_pages": 2,
            "available_pages": 2,
            "active_pages": 0,
            "queued_requests": 0,
        }
        assert memory_manager.history_append_payloads == []
        assert memory_manager._alloc_cache == {}
        backend._release_generate_slot("primary-session", lease)

    asyncio.run(scenario())


def test_cfg_combined_reservation_is_one_lease_and_releases_once():
    async def scenario():
        backend, _ = _make_longcat_backend(FakeEngine([]))
        backend.page_count = 4
        backend.kv_capacity_tokens = 4 * 64
        backend._kv_page_admission = _WeightedPageAdmission(3)
        prompt_ids = [48, *range(100, 165)]
        plan = _cfg_primary_plan(prompt_ids, max_new_tokens=1)
        lease = await backend._acquire_generate_slot(
            "primary-session", "primary-rid",
        )
        extra = await backend._additional_kv_page_admission_demand(
            meta=make_meta("primary-session", "primary-rid"),
            input_params={},
            sampling_params={"max_new_tokens": 1},
            input_extra_infos={"gen_image": True, "cfg_scale": 2.0},
            plan=plan,
            lease=lease,
        )
        await backend._reserve_kv_capacity(lease, plan, extra)
        assert lease.capacity_lease is not None
        assert lease.capacity_lease.private_pages == 4
        # Combined demand is valid for the four-page physical pool but larger
        # than the three-page active budget, so the existing exclusive policy
        # remains intact.
        assert lease.capacity_lease.exclusive

        spawn_count = 0

        async def fake_spawn(meta, input_params, primary_extra, owner):
            nonlocal spawn_count
            spawn_count += 1
            assert owner is lease
            assert owner.capacity_lease.exclusive
            return None

        backend._spawn_cfg_sibling_request = fake_spawn
        await backend._after_kv_capacity_reserved(
            meta=make_meta("primary-session", "primary-rid"),
            input_params={},
            sampling_params={"max_new_tokens": 1},
            input_extra_infos={"gen_image": True, "cfg_scale": 2.0},
            plan=plan,
            lease=lease,
        )
        assert spawn_count == 1

        backend._release_generate_slot("primary-session", lease)
        assert lease.capacity_lease.state == "released"
        released = backend._kv_page_admission.snapshot()
        assert released["available_pages"] == 3
        # A stale/finally duplicate is an idempotent registry no-op; it never
        # invokes PageAdmissionLease.release a second time.
        backend._release_generate_slot("primary-session", lease)
        assert backend._kv_page_admission.snapshot() == released

    asyncio.run(scenario())


def test_cfg_sibling_post_prepare_construction_failure_rolls_back():
    async def scenario():
        backend, memory_manager = _make_longcat_backend(FakeEngine([]))
        memory_manager.seed_history(
            "primary-session", [1, 2, 3], input_ids=[48, 11, 12],
        )
        lease = await backend._acquire_generate_slot(
            "primary-session", "primary-rid",
        )
        backend.page_count = 2
        backend.kv_capacity_tokens = 2 * 64
        backend._kv_page_admission = _WeightedPageAdmission(2)
        plan = _cfg_primary_plan([48, 11, 12], max_new_tokens=2)
        extra = await backend._additional_kv_page_admission_demand(
            meta=make_meta("primary-session", "primary-rid"),
            input_params={},
            sampling_params={"max_new_tokens": 2},
            input_extra_infos={"gen_image": True, "cfg_scale": 2.0},
            plan=plan,
            lease=lease,
        )
        await backend._reserve_kv_capacity(lease, plan, extra)
        assert lease.capacity_lease.private_pages == 2
        original_wrap = memory_manager.wrap_output_for_return

        def fail_primary_patch(payload):
            if "input_extra_infos" in payload:
                raise RuntimeError("injected post-prepare construction failure")
            return original_wrap(payload)

        memory_manager.wrap_output_for_return = fail_primary_patch
        params = {
            "prefill_len": 3,
            "max_new_tokens": 2,
            "sampling_params": json.dumps({"max_new_tokens": 2}),
        }
        with pytest.raises(
            RuntimeError, match="post-prepare construction failure",
        ):
            await backend._spawn_cfg_sibling_request(
                make_meta("primary-session", "primary-rid"),
                params,
                {"gen_image": True, "cfg_scale": 2.0},
                lease,
            )

        assert backend.engine.calls == []
        assert [entry[0] for entry in memory_manager.cfg_releases] == [
            "tmp", "global",
        ]
        assert lease.poisoned_error is None
        backend._release_generate_slot("primary-session", lease)
        released = backend._kv_page_admission.snapshot()
        assert released["available_pages"] == 2
        backend._release_generate_slot("primary-session", lease)
        assert backend._kv_page_admission.snapshot() == released

    asyncio.run(scenario())


def test_cfg_sibling_prepare_appends_complete_output_only_hash_schema():
    """CFG's private history row must satisfy the persisted MM schema.

    ``history_input_hash_ids`` is bookkeeping output, not a model-forward
    input.  The common backend therefore intentionally excludes it from
    ``input_keys`` while retaining it in the complete ``history_info`` schema.
    This is the production LongCat configuration that a permissive fake with
    ``has_history=False`` used to miss.
    """
    backend, memory_manager = _make_longcat_backend(FakeEngine([]))
    backend.history_input_ids_key = "history_input_ids"
    backend.history_input_hash_ids_key = "history_input_hash_ids"
    backend.input_keys = ["history_input_ids", "history_input_embs"]
    backend.output_keys = [
        "multi_tokens",
        "history_input_ids",
        "history_input_hash_ids",
        "history_input_embs",
    ]
    backend.server_output_keys = ["multi_tokens"]
    backend.all_cache_info = [
        ("multi_tokens", torch.int64, 8),
        ("history_input_ids", torch.int32, 1),
        ("history_input_hash_ids", torch.int32, 1),
        ("history_input_embs", torch.bfloat16, 4),
    ]
    backend._history_schema = PersistedHistorySchema.from_cache_info(
        backend.all_cache_info,
        input_names=backend.input_keys,
        output_names=backend.output_keys,
        server_output_names=backend.server_output_keys,
    )
    memory_manager.required_history_append_fields = {
        "history_input_ids",
        "history_input_hash_ids",
        "history_input_embs",
    }
    resource_plan = backend._build_cfg_sibling_resource_plan(
        primary_prompt_ids=[101, 48, 31, 32],
        primary_max_new_tokens=2,
        sampling_params={"max_new_tokens": 2},
    )

    prepared = backend._prepare_cfg_sibling_resources(
        sibling_rid="sibling-rid",
        sibling_session_id="sibling-session",
        prepared=resource_plan,
    )

    assert prepared["input_ids"] == [31, 32]
    assert len(prepared["slots"]) == resource_plan["total_slots"]
    assert memory_manager.history_plan_calls == []
    assert memory_manager.history_snapshot_calls == []
    assert len(memory_manager.history_append_payloads) == 1
    payload = memory_manager.history_append_payloads[0]
    assert payload["history_input_ids"].view(-1).tolist() == [31, 32]
    assert payload["history_input_hash_ids"].view(-1).tolist() == [31, 32]
    assert tuple(payload["history_input_embs"].shape) == (2, 4)
    assert not payload["history_input_embs"].count_nonzero().item()


def test_cfg_sibling_typed_private_allocation_fails_closed_and_cleans_up():
    backend, memory_manager = _make_longcat_backend(FakeEngine([]))
    resource_plan = backend._build_cfg_sibling_resource_plan(
        primary_prompt_ids=[48, *range(100, 170)],
        primary_max_new_tokens=2,
        sampling_params={"max_new_tokens": 2},
    )
    assert resource_plan["total_slots"] == 2

    memory_manager.underallocate_by = 1
    with pytest.raises(PageSlotCountError, match="private slots"):
        backend._prepare_cfg_sibling_resources(
            sibling_rid="underallocated-sibling",
            sibling_session_id="underallocated-session",
            prepared=resource_plan,
        )

    # PageAllocationIntent.bind owns semantic count validation.  The client
    # must release every request-scoped slot before surfacing that typed error.
    assert memory_manager.release_calls == [{
        "req_id": "underallocated-sibling",
        "session_id": "underallocated-session",
    }]


def test_cfg_preflight_reuses_authoritative_multiround_history_ids():
    backend, memory_manager = _make_longcat_backend(FakeEngine([]))
    backend._has_history_info = True
    history_ids = [9, 48, 11, 12, 77, 48, 31, 32]
    memory_manager.seed_history(
        "primary-session", history_ids, input_ids=history_ids,
    )
    input_params = {
        "prefill_len": len(history_ids),
        "max_new_tokens": 2,
        "sampling_params": json.dumps({"max_new_tokens": 2}),
    }
    sampling_params = {"max_new_tokens": 2}
    plan = backend._resolve_hash_plan(
        make_meta("primary-session", "primary-rid"),
        input_params,
        sampling_params,
    )

    # _resolve_hash_plan's history branch already obtained the strict
    # [0:prefill_len] snapshot.  Its engine IDs are that authoritative value,
    # including prior joined rounds, rather than an optional direct fast path.
    assert plan.engine_input_ids == history_ids
    assert len(memory_manager.history_snapshot_calls) == 1

    async def stage():
        lease = await backend._acquire_generate_slot(
            "primary-session", "primary-rid",
        )
        await backend._additional_kv_page_admission_demand(
            meta=make_meta("primary-session", "primary-rid"),
            input_params=input_params,
            sampling_params=sampling_params,
            input_extra_infos={"gen_image": True, "cfg_scale": 2.0},
            plan=plan,
            lease=lease,
        )
        prepared = lease.adapter_state[backend._CFG_LEASE_STATE_KEY][
            "prepared"
        ]
        # LongCat's established rule uses the final assistant marker, so this
        # retains only the current CFG-unconditional suffix across rounds.
        assert prepared["input_ids"] == [31, 32]
        assert len(memory_manager.history_snapshot_calls) == 1
        backend._release_generate_slot("primary-session", lease)

    asyncio.run(stage())


def test_cfg_sibling_prepare_failure_rolls_back_and_fails_before_dispatch():
    """Image CFG cannot safely degrade to a primary-only scheduler request."""
    async def scenario():
        backend, memory_manager = _make_longcat_backend(FakeEngine([]))
        lease = await backend._acquire_generate_slot(
            "primary-session", "primary-rid",
        )
        backend.page_count = 2
        backend.kv_capacity_tokens = 2 * 64
        backend._kv_page_admission = _WeightedPageAdmission(2)
        plan = _cfg_primary_plan([48, 1], max_new_tokens=1)
        extra = await backend._additional_kv_page_admission_demand(
            meta=make_meta("primary-session", "primary-rid"),
            input_params={},
            sampling_params={"max_new_tokens": 1},
            input_extra_infos={"gen_image": True, "cfg_scale": 2.0},
            plan=plan,
            lease=lease,
        )
        await backend._reserve_kv_capacity(lease, plan, extra)

        def fail_prepare(*args, **kwargs):
            raise RuntimeError("injected CFG prepare failure")

        backend._prepare_cfg_sibling_resources = fail_prepare
        try:
            with pytest.raises(RuntimeError, match="CFG prepare failure"):
                await backend._spawn_cfg_sibling_request(
                    make_meta("primary-session", "primary-rid"),
                    {
                        "prefill_len": 1,
                        "max_new_tokens": 1,
                        "sampling_params": json.dumps({"max_new_tokens": 1}),
                    },
                    {"gen_image": True, "cfg_scale": 2.0},
                    lease,
                )

            assert backend.engine.calls == []
            assert [entry[0] for entry in memory_manager.cfg_releases] == [
                "tmp", "global",
            ]
            assert lease.poisoned_error is None
        finally:
            backend._release_generate_slot("primary-session", lease)

    asyncio.run(scenario())


def test_cfg_sibling_release_failure_poison_primary_admission():
    async def scenario():
        backend, memory_manager = _make_longcat_backend(FakeEngine([]))
        memory_manager.fail_tmp_release = True
        lease = await backend._acquire_generate_slot(
            "primary-session", "primary-rid",
        )

        async def terminal_outcome():
            return _CfgSiblingOutcome(scheduler_safe=True)

        handle = _CfgSiblingHandle(
            gc_id="sibling-rid",
            session_id="sibling-session",
            abort_requested=asyncio.Event(),
            task=asyncio.create_task(terminal_outcome()),
        )
        with pytest.raises(
            RuntimeError, match="injected sibling tmp release failure",
        ):
            await backend._finalize_cfg_sibling(
                handle, primary_finished_normally=True, lease=lease,
            )

        assert [entry[0] for entry in memory_manager.cfg_releases] == [
            "tmp", "global",
        ]
        assert lease.poisoned_error is not None
        lock, leases = backend._generate_lease_registry()
        with lock:
            assert leases["primary-session"] is lease

    asyncio.run(scenario())
