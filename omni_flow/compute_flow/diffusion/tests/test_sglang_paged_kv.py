from __future__ import annotations

import asyncio
from .test_sequence_provider import AsyncEndpointDouble

from omni_flow.compute_flow.diffusion.tests.test_sequence_provider import SequenceProviderDouble, NativeScopeDouble

from types import SimpleNamespace

import pytest
import torch

from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.data_flow.client.allocation import (
    PageSlotAssignment,
)

from ..backends.sglang.paged_kv import (
    PagedKVBranch,
    PagedKVPlannerError,
    PrefixResidency,
    SglangPagedKVPlanner,
)
from ..identity import RequestGeneration


class _Facade(NativeScopeDouble):
    def __init__(self) -> None:
        self.sequence_provider = SequenceProviderDouble(self)
        self.next_slot = 10
        self.resident = {}
        self.owners = {}
        self.releases = []
        self.publishes = []

    def allocate_pages(
        self, name, intent, alloc_num=None, *, req_id, session_id, blocking, timeout=None
    ):
        if alloc_num is not None:
            return self._allocate_raw_pages(name, intent, alloc_num, req_id=req_id, session_id=session_id, blocking=blocking, timeout=timeout)
        del name, blocking, timeout
        matched = []
        for page_id in intent.query_page_ids:
            if page_id not in self.resident:
                self.resident[page_id] = self.next_slot
                self.next_slot += 1
            matched.append(self.resident[page_id])
        private = tuple(range(self.next_slot, self.next_slot + intent.private_pages))
        self.next_slot += intent.private_pages
        self.owners[req_id] = session_id
        return PageSlotAssignment(tuple(matched), None, private)

    def _allocate_raw_pages(
        self,
        name,
        page_ids,
        alloc_num,
        *,
        req_id,
        session_id=None,
        blocking=False,
        timeout=None,
        copy_last_page=False,
    ):
        del name, blocking, timeout, copy_last_page
        matched = []
        for page_id in page_ids:
            if page_id not in self.resident:
                break
            matched.append(self.resident[page_id])
        new_count = len(page_ids) - len(matched) + alloc_num
        new = tuple(range(self.next_slot, self.next_slot + new_count))
        self.next_slot += new_count
        self.owners[req_id] = session_id
        return SimpleNamespace(matched=tuple(matched), new=new)

    def publish_global_params(
        self,
        name,
        session_id,
        req_id,
        page_ids,
        slots,
        prefix_len,
        end_len,
        retain_session_mapping=True,
    ):
        del name
        assert self.owners[req_id] == session_id
        assert len(page_ids) == len(slots)
        for page_id, slot in zip(page_ids, slots):
            self.resident.setdefault(page_id, slot)
        self.publishes.append(
            (
                tuple(page_ids),
                tuple(slots),
                prefix_len,
                end_len,
                retain_session_mapping,
            )
        )
        return True

    def release_tmp_cache(self, req_id, session_id):
        owner_session = self.owners.pop(req_id, session_id)
        assert owner_session == session_id
        self.releases.append((req_id, session_id))


def _generation(index=0):
    return RequestGeneration(RequestKey("session", "request"), index)


def test_resident_page_projection_reuses_exact_ids_without_hashing(monkeypatch):
    facade = _Facade()
    facade.resident.update({101: 10, 202: 11})
    facade.next_slot = 12  # Seeded resident pages already occupy slots 10 and 11.
    planner = SglangPagedKVPlanner(facade, param_name="kv_cache", page_size=4,
                                  page_capacity=100, device="cpu")
    monkeypatch.setattr("omni_flow.data_flow.client.sequence.identity.gen_page_ids",
                        lambda *args: pytest.fail("resident pages must not be rehashed"))
    branch = PagedKVBranch("cond", 3, resident_page_ids=(101, 202), resident_tokens=6)
    assert branch.prefix_residency is PrefixResidency.RESIDENT
    plan = asyncio.run(planner.allocate_async(_generation(), session_id="session", branches=(branch,)))
    assert plan.extend_prefix_lens == (6,)
    assert plan.slot_ids.tolist() == [48, 49, 50]
    assert plan.row_prefix_slot_ids[0].tolist() == [40, 41, 42, 43, 44, 45]
    asyncio.run(planner.release_request_async(_generation()))
    with pytest.raises(PagedKVPlannerError, match="page count"):
        asyncio.run(planner.allocate_async(_generation(1), session_id="session", branches=(
            PagedKVBranch("cond", 3, resident_page_ids=(101,), resident_tokens=6),)))



def _prepared_endpoint(planner, plan, generation=None, callback=None):
    from dataclasses import replace
    from unittest.mock import patch
    import json
    from omni_flow.compute_flow.diffusion.tests.test_sequence_provider import ProducerDouble
    for owner, prepared in tuple(planner._prepared.items()):
        planner._prepared[owner] = replace(prepared, slots_by_rank={
            "0": list(prepared.assignment.position_slots)})
    class Endpoint(AsyncEndpointDouble):
        supports_native_kv_capabilities = supports_retained_native_kv = True
        def prepare_workspace(self, context, input_bytes, output_bytes, capabilities, **kwargs):
            return SimpleNamespace(slot_bindings=kwargs["native_kv_slot_bindings"])
        def release_workspace(self, workspace):
            pass
        def release_native_kv(self, capabilities):
            pass
        async def forward_async(self, **kwargs):
            assert kwargs.pop("prepared_workspace") is not None
            assert kwargs.pop("native_kv_retained")
            assert kwargs.pop("native_kv_slot_bindings")
            return callback(**kwargs) if callback is not None else None
    endpoint = Endpoint()
    with patch.object(ProducerDouble, "capabilities_json", json.dumps([
            {"participant": {"rank": 0}, "request": 1}])):
        asyncio.run(planner.prepare_workspace_async(generation or _generation(), endpoint, 256, 128, plan))
    return endpoint

def test_each_denoise_forward_has_private_native_authority_and_failure_cleanup():
    facade = _Facade()
    planner = SglangPagedKVPlanner(facade, param_name="kv_cache", page_size=4,
                                  page_capacity=100, device="cpu")
    plan = asyncio.run(planner.allocate_async(_generation(), session_id="session",
                            branches=(PagedKVBranch("cond", 5),)))
    calls = []
    def compute(value):
        calls.append(value)
        if value == 3:
            raise RuntimeError("forward enqueued then failed")
        return value + 1
    endpoint = _prepared_endpoint(planner, plan, callback=compute)
    owners = dict(planner._forward_accesses)
    for step in range(3):
        assert asyncio.run(planner.forward_async([plan], endpoint.forward_async, value=step)) == step + 1
        assert planner._forward_accesses == owners
    with pytest.raises(RuntimeError, match="enqueued"):
        asyncio.run(planner.forward_async([plan], endpoint.forward_async, value=3))
    assert calls == [0, 1, 2, 3]
    asyncio.run(planner.release_request_async(_generation()))
    assert not planner._forward_accesses


def test_forward_batches_owners_and_drains_successes_after_sibling_failure(monkeypatch):
    from omni_flow.compute_flow.diffusion.tests.test_sequence_provider import NativeClientDouble
    facade = _Facade()
    facade._native_client = NativeClientDouble()
    planner = SglangPagedKVPlanner(facade, param_name="kv_cache", page_size=4,
                                  page_capacity=100, device="cpu")
    plan = asyncio.run(planner.allocate_async(_generation(), session_id="session",
        branches=(PagedKVBranch("cond", 5), PagedKVBranch("uncond", 5))))
    prepare = facade._native_client.prepare_forward
    batches = []
    def partial(operations, **kwargs):
        batches.append(len(operations))
        results = prepare(operations, **kwargs)
        # An attach failure must not lose the sibling owner's imported grant.
        results[1][0].append(RuntimeError("component import failed"))
        return results
    monkeypatch.setattr(facade._native_client, "prepare_forward", partial)
    with pytest.raises(RuntimeError, match="component import failed"):
        _prepared_endpoint(planner, plan, callback=lambda: pytest.fail("partial prepare ran kernels"))
    assert batches == [2]
    assert len(planner._forward_accesses) == 1
    asyncio.run(planner.release_request_async(_generation()))
    assert not planner._forward_accesses


def test_paged_kv_plans_independent_prefix_and_query_rows() -> None:
    facade = _Facade()
    planner = SglangPagedKVPlanner(
        facade,
        param_name="kv_cache",
        page_size=4,
        page_capacity=100,
        device="cpu",
    )
    plan = asyncio.run(planner.allocate_async(
        _generation(),
        session_id="session",
        branches=(
            PagedKVBranch("cond", 5, (1, 2, 3, 4, 5, 6)),
            PagedKVBranch("uncond", 3),
        ),
    ))
    assert plan.seq_lens == (11, 3)
    assert plan.extend_prefix_lens == (6, 0)
    assert plan.extend_seq_lens == (5, 3)
    assert plan.slot_ids.dtype is torch.int32
    assert plan.slot_ids.numel() == 8
    assert plan.prefix_slot_ids.numel() == 6
    assert len(plan.row_views[0]) == 2
    assert len(plan.row_views[1]) == 1
    asyncio.run(planner.release_request_async(_generation()))
    assert len(facade.releases) == 2
    assert not facade.owners


def test_paged_kv_uses_container_independent_native_page_identity() -> None:
    from omni_flow.data_flow.client.sequence.identity import gen_page_ids

    facade = _Facade()
    planner = SglangPagedKVPlanner(
        facade,
        param_name="kv_cache",
        page_size=2,
        page_capacity=100,
        device="cpu",
    )
    hashes = (11, 22, 33)

    asyncio.run(planner.allocate_async(
        _generation(),
        session_id="session",
        branches=(PagedKVBranch("cond", 2, hashes),),
    ))

    assert tuple(facade.resident) == tuple(gen_page_ids(list(hashes), 2))
    assert tuple(facade.resident) == tuple(gen_page_ids(hashes, 2))


def test_paged_kv_rolls_back_all_owners_on_partial_failure() -> None:
    class Failing(_Facade):
        def allocate_pages(self, *args, **kwargs):
            if self.owners:
                raise RuntimeError("allocation failed")
            return super().allocate_pages(*args, **kwargs)

    facade = Failing()
    planner = SglangPagedKVPlanner(
        facade,
        param_name="kv_cache",
        page_size=4,
        page_capacity=100,
        device="cpu",
    )
    with pytest.raises(RuntimeError, match="allocation failed"):
        asyncio.run(planner.allocate_async(
            _generation(),
            session_id="session",
            branches=(PagedKVBranch("a", 2), PagedKVBranch("b", 2)),
        ))
    assert not facade.owners
    # Only acknowledged prepared operations are retired individually. An
    # unknown RPC remains under the original parent scope, never a child scope.
    assert len(facade.releases) == 1


def test_paged_kv_rejects_duplicate_live_generation() -> None:
    planner = SglangPagedKVPlanner(
        _Facade(),
        param_name="kv_cache",
        page_size=4,
        page_capacity=100,
        device="cpu",
    )
    asyncio.run(planner.allocate_async(
        _generation(), session_id="session", branches=(PagedKVBranch("a", 2),)
    ))
    with pytest.raises(PagedKVPlannerError, match="already owns"):
        asyncio.run(planner.allocate_async(
            _generation(),
            session_id="session",
            branches=(PagedKVBranch("a", 2),),
        ))


def test_cacheable_prefix_cold_prefills_once_then_global_param_hits() -> None:
    facade = _Facade()
    planner = SglangPagedKVPlanner(
        facade,
        param_name="kv_cache",
        page_size=4,
        page_capacity=100,
        device="cpu",
    )
    hashes = (11, 22, 33, 44, 55, 66)
    first = asyncio.run(planner.allocate_async(
        _generation(),
        session_id="session",
        branches=(
            PagedKVBranch(
                "uncond", 3, cacheable_causal_prefix_hash_ids=hashes
            ),
        ),
    ))
    calls = []

    def prefill(miss, **kwargs):
        calls.append(miss)
        assert miss.token_start == 0
        assert miss.token_stop == len(hashes)
        assert miss.slot_ids.numel() == len(hashes)

    _prepared_endpoint(planner, first)
    assert asyncio.run(planner.ensure_prefix_materialized_async(first, "uncond", prefill))
    assert not asyncio.run(planner.ensure_prefix_materialized_async(first, "uncond", prefill))
    assert len(calls) == 1
    assert facade.publishes[0][2:] == (0, len(hashes), False)
    asyncio.run(planner.release_request_async(_generation()))

    second_generation = _generation(1)
    second = asyncio.run(planner.allocate_async(
        second_generation,
        session_id="session-2",
        branches=(
            PagedKVBranch(
                "uncond", 3, cacheable_causal_prefix_hash_ids=hashes
            ),
        ),
    ))
    assert second.prefix_misses == (None,)
    assert not asyncio.run(planner.ensure_prefix_materialized_async(second, "uncond", prefill))
    assert len(calls) == 1
    asyncio.run(planner.release_request_async(second_generation))


def test_cacheable_prefix_prefills_only_suffix_after_partial_page_hit() -> None:
    from omni_flow.data_flow.client.sequence.identity import gen_page_ids

    facade = _Facade()
    hashes = (11, 22, 33, 44, 55, 66)
    page_ids = gen_page_ids(list(hashes), 4)
    facade.resident[page_ids[0]] = 7
    planner = SglangPagedKVPlanner(
        facade,
        param_name="kv_cache",
        page_size=4,
        page_capacity=100,
        device="cpu",
    )
    plan = asyncio.run(planner.allocate_async(
        _generation(),
        session_id="session",
        branches=(
            PagedKVBranch(
                "uncond", 2, cacheable_causal_prefix_hash_ids=hashes
            ),
        ),
    ))
    observed = []
    _prepared_endpoint(planner, plan)
    assert asyncio.run(planner.ensure_prefix_materialized_async(
        plan, "uncond", lambda miss, **kwargs: observed.append(miss)
    ))
    assert observed[0].token_start == 4
    assert observed[0].token_count == 2
    assert observed[0].page_ids == (page_ids[1],)
    assert facade.publishes[0][2:] == (4, 6, False)


def test_private_prefix_materializes_full_row_without_publication() -> None:
    facade = _Facade()
    planner = SglangPagedKVPlanner(
        facade,
        param_name="kv_cache",
        page_size=4,
        page_capacity=100,
        device="cpu",
    )
    plan = asyncio.run(planner.allocate_async(
        _generation(),
        session_id="session",
        branches=(PagedKVBranch("uncond", 3, private_prefix_tokens=6),),
    ))

    miss = plan.prefix_misses[0]
    assert (
        PagedKVBranch("uncond", 3, private_prefix_tokens=6).prefix_residency
        is PrefixResidency.PRIVATE
    )
    assert miss is not None
    assert miss.token_start == 0
    assert miss.token_stop == 6
    assert miss.slot_ids.numel() == 6
    assert miss.page_ids == ()
    assert plan.prefix_slot_ids.numel() == 6
    assert plan.slot_ids.numel() == 3

    endpoint = _prepared_endpoint(planner, plan)
    asyncio.run(planner.forward_async([plan], endpoint.forward_async))
    assert planner.acknowledge_private_prefix_materialized(plan, "uncond")
    assert not planner.acknowledge_private_prefix_materialized(plan, "uncond")
    assert facade.publishes == []


@pytest.mark.parametrize("failed", [False, True])
def test_private_prefix_prefill_reuses_request_workspace_until_terminal_drain(failed, monkeypatch):
    from omni_flow.data_flow.client import forward as forward_access

    facade = _Facade()
    planner = SglangPagedKVPlanner(facade, param_name="kv_cache", page_size=4,
                                  page_capacity=100, device="cpu")
    generation = _generation()
    plan = asyncio.run(planner.allocate_async(generation, session_id="session", branches=(
        PagedKVBranch("cond", 3),
        PagedKVBranch("uncond", 3, private_prefix_tokens=6),
    )))
    endpoint = _prepared_endpoint(planner, plan)
    workspace = planner._workspaces[generation.digest][0]
    miss = plan.prefix_misses[1]
    access = planner._forward_accesses[miss.owner_id]
    assert set(miss.page_slots).issubset(access.retained_slots)
    events = []
    monkeypatch.setattr(forward_access, "prepare_forward_accesses",
                        lambda *a, **kw: pytest.fail("prefix reopened a retained writer"))
    monkeypatch.setattr(endpoint, "release_workspace", lambda value: events.append("workspace_close"))
    monkeypatch.setattr(endpoint, "release_native_kv", lambda caps: events.append("drain"))

    def prefill(value, **kwargs):
        assert value is miss
        assert kwargs["prepared_workspace"] is workspace
        assert kwargs["native_kv_slot_bindings"] is workspace.slot_bindings
        assert kwargs["native_kv_retained"]
        events.append("prefill")
        if failed:
            raise RuntimeError("prefill failed after enqueue")

    if failed:
        with pytest.raises(RuntimeError, match="prefill failed after enqueue"):
            asyncio.run(planner.ensure_prefix_materialized_async(plan, "uncond", prefill))
        with pytest.raises(PagedKVPlannerError, match="not retryable"):
            asyncio.run(planner.ensure_prefix_materialized_async(plan, "uncond", prefill))
    else:
        assert asyncio.run(planner.ensure_prefix_materialized_async(plan, "uncond", prefill))
        assert not asyncio.run(planner.ensure_prefix_materialized_async(plan, "uncond", prefill))
        asyncio.run(planner.forward_async([plan], endpoint.forward_async))
    assert events == ["prefill"]
    assert facade.publishes == []
    assert planner._forward_accesses[miss.owner_id] is access
    assert planner._workspaces[generation.digest][0] is workspace
    asyncio.run(planner.release_request_async(generation))
    assert events == ["prefill", "workspace_close", "drain", "drain"]
    assert not planner._forward_accesses and not planner._prepared
    assert not facade.owners


def test_private_prefix_can_be_acknowledged_after_atomic_full_row_forward() -> None:
    facade = _Facade()
    planner = SglangPagedKVPlanner(
        facade,
        param_name="kv_cache",
        page_size=4,
        page_capacity=100,
        device="cpu",
    )
    plan = asyncio.run(planner.allocate_async(
        _generation(),
        session_id="session",
        branches=(PagedKVBranch("cond", 3, private_prefix_tokens=6),),
    ))

    assert planner.acknowledge_private_prefix_materialized(plan, "cond")
    assert not planner.acknowledge_private_prefix_materialized(plan, "cond")
    assert facade.publishes == []


def test_branch_exposes_canonical_prefix_residency() -> None:
    assert PagedKVBranch("none", 1).prefix_residency is PrefixResidency.NONE
    assert (
        PagedKVBranch("resident", 1, prefix_hash_ids=(1,)).prefix_residency
        is PrefixResidency.RESIDENT
    )
    assert (
        PagedKVBranch(
            "cacheable",
            1,
            cacheable_causal_prefix_hash_ids=(1,),
        ).prefix_residency
        is PrefixResidency.CACHEABLE_CAUSAL
    )


def test_branch_rejects_ambiguous_resident_and_cacheable_prefixes() -> None:
    with pytest.raises(PagedKVPlannerError, match="cannot combine"):
        PagedKVBranch(
            "uncond",
            2,
            prefix_hash_ids=(1,),
            cacheable_causal_prefix_hash_ids=(1,),
        )

    with pytest.raises(PagedKVPlannerError, match="cannot combine"):
        PagedKVBranch(
            "uncond",
            2,
            prefix_hash_ids=(1,),
            private_prefix_tokens=1,
        )


def test_failed_prefix_forward_is_not_published_or_silently_retried() -> None:
    facade = _Facade()
    planner = SglangPagedKVPlanner(
        facade,
        param_name="kv_cache",
        page_size=4,
        page_capacity=100,
        device="cpu",
    )
    plan = asyncio.run(planner.allocate_async(
        _generation(),
        session_id="session",
        branches=(
            PagedKVBranch(
                "uncond", 2, cacheable_causal_prefix_hash_ids=(1, 2, 3)
            ),
        ),
    ))

    _prepared_endpoint(planner, plan)

    def fail(_miss, **kwargs):
        raise RuntimeError("prefill failed")

    with pytest.raises(RuntimeError, match="prefill failed"):
        asyncio.run(planner.ensure_prefix_materialized_async(plan, "uncond", fail))
    assert facade.publishes == []
    with pytest.raises(PagedKVPlannerError, match="not retryable"):
        asyncio.run(planner.ensure_prefix_materialized_async(plan, "uncond", lambda _miss: None))


def test_async_allocation_and_release_share_sync_ownership():
    import asyncio

    async def scenario():
        facade = _Facade()
        planner = SglangPagedKVPlanner(facade, param_name="kv_cache", page_size=4,
                                      page_capacity=100, device="cpu")
        plan = await planner.allocate_async(_generation(), session_id="session",
                                            branches=(PagedKVBranch("cond", 5),))
        assert len(plan.extend_seq_lens) == 1
        assert facade.owners
        await planner.release_request_async(_generation())
        assert not facade.owners
        assert not planner._prepared
    asyncio.run(scenario())


def test_last_usable_page_indexes_physical_extent_including_reserved_prefix():
    from ..artifacts import ArtifactContractError
    facade = _Facade()
    # Five usable pages plus a reserved page zero: physical ID 5 is valid.
    facade.next_slot = 5
    planner = SglangPagedKVPlanner(facade, param_name="kv_cache", page_size=4,
                                  page_capacity=6, device="cpu")
    plan = asyncio.run(planner.allocate_async(_generation(), session_id="session",
                            branches=(PagedKVBranch("cond", 4),)))
    assert plan.slot_ids.tolist() == [20, 21, 22, 23]
    asyncio.run(planner.release_request_async(_generation()))
    # The true out-of-range position is still rejected, not clamped or hidden.
    facade.next_slot = 6
    with pytest.raises(ArtifactContractError, match="physical page_id exceeds"):
        asyncio.run(planner.allocate_async(_generation(1), session_id="session",
                         branches=(PagedKVBranch("cond", 4),)))


def test_external_forward_carries_native_rank_views_for_private_prefix_and_suffix(monkeypatch):
    from dataclasses import replace
    from omni_flow.data_flow.client import forward as forward_access
    from omni_flow.compute_flow.utils.paged_kv_slots import remap_token_locations

    planner = SglangPagedKVPlanner(_Facade(), param_name="kv_cache", page_size=4,
                                  page_capacity=100, device="cpu")
    plan = asyncio.run(planner.allocate_async(_generation(), session_id="session",
        branches=(PagedKVBranch("cond", 5, private_prefix_tokens=3),)))
    for owner, prepared in tuple(planner._prepared.items()):
        slots = prepared.assignment.position_slots
        planner._prepared[owner] = replace(prepared, slots_by_rank={
            "0": list(slots), "1": [s + 30 for s in slots]})
    accesses = []
    def prepare(_client, operations, **kwargs):
        assert kwargs["remote"]
        for _ in operations:
            accesses.append(SimpleNamespace(remote=True, capabilities=[{"request": 1}],
                                             finish_private=lambda: None))
        return accesses
    monkeypatch.setattr(forward_access, "prepare_forward_accesses", prepare)
    class External(AsyncEndpointDouble):
        supports_native_kv_capabilities = supports_retained_native_kv = True
        def prepare_workspace(self, context, input_bytes, output_bytes, capabilities, **kwargs):
            return SimpleNamespace(slot_bindings=kwargs["native_kv_slot_bindings"])
        def release_workspace(self, workspace):
            pass
        def release_native_kv(self, capabilities):
            pass
        async def forward_async(self, *, native_kv_slot_bindings, slot_ids, prefix_slot_ids, **kwargs):
            assert kwargs["prepared_workspace"] is workspace
            assert kwargs["native_kv_retained"]
            assert "native_kv_capabilities" not in kwargs
            assert torch.equal(remap_token_locations(slot_ids, native_kv_slot_bindings, 1), slot_ids + 120)
            assert torch.equal(remap_token_locations(prefix_slot_ids, native_kv_slot_bindings, 1), prefix_slot_ids + 120)
            return "forward completed"
    endpoint = External()
    workspace = asyncio.run(planner.prepare_workspace_async(_generation(), endpoint, 256, 128, plan))
    monkeypatch.setattr(forward_access, "prepare_forward_accesses",
                        lambda *a, **kw: pytest.fail("forward reopened a prepared writer"))
    assert asyncio.run(planner.forward_async([plan], endpoint.forward_async,
        slot_ids=plan.slot_ids, prefix_slot_ids=plan.prefix_slot_ids)) == "forward completed"
    assert planner._forward_accesses
    asyncio.run(planner.release_request_async(_generation()))


def test_missing_external_rank_views_fail_before_opening_writers(monkeypatch):
    from omni_flow.data_flow.client import forward as forward_access
    planner = SglangPagedKVPlanner(_Facade(), param_name="kv_cache", page_size=4,
                                  page_capacity=100, device="cpu")
    plan = asyncio.run(planner.allocate_async(_generation(), session_id="session",
                            branches=(PagedKVBranch("cond", 5),)))
    monkeypatch.setattr(forward_access, "prepare_forward_accesses",
                        lambda *a, **kw: pytest.fail("invalid binding opened a writer"))
    class External(AsyncEndpointDouble):
        supports_native_kv_capabilities = supports_retained_native_kv = True
        def release_native_kv(self, capabilities):
            pass
        async def forward_async(self, **kwargs):
            pytest.fail("invalid binding ran a collective")
    with pytest.raises(PagedKVPlannerError, match="request-prepared workspace"):
        asyncio.run(planner.forward_async([plan], External().forward_async))
    with pytest.raises(ValueError, match="rank slot views"):
        asyncio.run(planner.prepare_forward_async([plan], External()))
    assert not planner._forward_accesses
    asyncio.run(planner.release_request_async(_generation()))


def test_external_cold_prefix_receives_rank_map_and_preserves_warm_hit(monkeypatch):
    import json
    from dataclasses import replace
    from omni_flow.compute_flow.diffusion.tests.test_sequence_provider import ProducerDouble
    from omni_flow.compute_flow.utils.paged_kv_slots import remap_token_locations
    monkeypatch.setattr(ProducerDouble, "capabilities_json", json.dumps([
        {"participant": {"rank": rank}, "request": 1} for rank in range(2)]))
    facade = _Facade()
    planner = SglangPagedKVPlanner(facade, param_name="kv_cache", page_size=4,
                                  page_capacity=100, device="cpu")
    branches = (PagedKVBranch("uncond", 3, cacheable_causal_prefix_hash_ids=(11, 22, 33, 44, 55, 66)),)
    plan = asyncio.run(planner.allocate_async(_generation(), session_id="session", branches=branches))
    for owner, prepared in tuple(planner._prepared.items()):
        slots = prepared.assignment.position_slots
        planner._prepared[owner] = replace(prepared, slots_by_rank={
            "0": list(slots), "1": [s + 30 for s in slots]})
    calls = []
    class Endpoint(AsyncEndpointDouble):
        supports_native_kv_capabilities = supports_retained_native_kv = True
        def prepare_workspace(self, context, input_bytes, output_bytes, capabilities, **kwargs):
            assert context == (facade, 1)
            assert len(capabilities) == 2
            return SimpleNamespace(slot_bindings=kwargs["native_kv_slot_bindings"])
        def release_workspace(self, workspace):
            pass
        def release_native_kv(self, capabilities):
            pass
    endpoint = Endpoint()
    asyncio.run(planner.prepare_workspace_async(_generation(), endpoint, 256, 128, plan))
    def prefill(miss, *, prepared_workspace, native_kv_retained, native_kv_slot_bindings):
        calls.append(miss)
        assert native_kv_retained and prepared_workspace is not None
        assert torch.equal(remap_token_locations(miss.slot_ids, native_kv_slot_bindings, 1), miss.slot_ids + 120)
    assert asyncio.run(planner.ensure_prefix_materialized_async(plan, "uncond", prefill))
    assert not asyncio.run(planner.ensure_prefix_materialized_async(plan, "uncond", prefill))
    asyncio.run(planner.release_request_async(_generation()))
    warm = asyncio.run(planner.allocate_async(_generation(1), session_id="session2", branches=branches))
    assert not asyncio.run(planner.ensure_prefix_materialized_async(warm, "uncond", prefill))
    assert len(calls) == 1
    asyncio.run(planner.release_request_async(_generation(1)))

@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("release_failure", [False, True])
def test_external_retained_writer_reuses_authority_and_drains_before_lease(failed, release_failure, monkeypatch):
    from dataclasses import replace
    from omni_flow.data_flow.client import forward as forward_access
    planner = SglangPagedKVPlanner(_Facade(), param_name="kv_cache", page_size=4,
                                  page_capacity=100, device="cpu")
    generation = _generation()
    plan = asyncio.run(planner.allocate_async(generation, session_id="session",
        branches=(PagedKVBranch("cond", 5, private_prefix_tokens=3),)))
    for owner, prepared in tuple(planner._prepared.items()):
        slots = prepared.assignment.position_slots
        planner._prepared[owner] = replace(prepared, slots_by_rank={"0": list(slots)})
    events = []
    def prepare(_client, operations, **kwargs):
        assert kwargs["remote"] and kwargs["request_scope"]
        events.append("prepare")
        return [SimpleNamespace(remote=True, capabilities=[{"request": 1}],
            finish_private=lambda: events.append("retire")) for _ in operations]
    monkeypatch.setattr(forward_access, "prepare_forward_accesses", prepare)
    class External(AsyncEndpointDouble):
        supports_native_kv_capabilities = True
        supports_retained_native_kv = True
        def prepare_workspace(self, context, input_bytes, output_bytes, capabilities, **kwargs):
            return SimpleNamespace(slot_bindings=kwargs["native_kv_slot_bindings"])
        def release_workspace(self, workspace):
            events.append("workspace_close")
        async def forward_async(self, **kwargs):
            assert kwargs["native_kv_retained"]
            assert kwargs["prepared_workspace"] is workspace
            events.append("forward")
            if failed and events.count("forward") == 2:
                raise RuntimeError("compute failed after enqueue")
        def release_native_kv(self, capabilities):
            assert capabilities == [{"request": 1}]
            events.append("fence")
            if release_failure and events.count("fence") == 1:
                raise RuntimeError("terminal IO not confirmed")
    endpoint = External()
    workspace = asyncio.run(planner.prepare_workspace_async(generation, endpoint, 256, 128, plan))
    monkeypatch.setattr(forward_access, "prepare_forward_accesses",
                        lambda *a, **kw: pytest.fail("forward reopened a retained writer"))
    asyncio.run(planner.forward_async([plan], endpoint.forward_async))
    if failed:
        with pytest.raises(RuntimeError, match="compute failed"):
            asyncio.run(planner.forward_async([plan], endpoint.forward_async))
    else:
        asyncio.run(planner.forward_async([plan], endpoint.forward_async))
    assert events == ["prepare", "forward", "forward"]
    assert planner._forward_accesses
    if release_failure:
        with pytest.raises(PagedKVPlannerError, match="failed to release"):
            asyncio.run(planner.release_request_async(generation))
        assert planner._forward_accesses and planner._prepared
        assert "retire" not in events
    asyncio.run(planner.release_request_async(generation))
    assert events == ["prepare", "forward", "forward"] + ["workspace_close"] + ["fence"] * (2 if release_failure else 1) + ["retire"]
    assert not planner._forward_accesses and not planner._prepared


def test_prepared_cold_prefix_has_disjoint_writer_and_drains_before_publish(monkeypatch):
    import json
    from dataclasses import replace
    from omni_flow.compute_flow.diffusion.tests.test_sequence_provider import ProducerDouble
    monkeypatch.setattr(ProducerDouble, "capabilities_json", json.dumps([
        {"participant": {"rank": 0}, "request": 1}]))
    facade = _Facade()
    planner = SglangPagedKVPlanner(facade, param_name="kv_cache", page_size=4,
                                  page_capacity=100, device="cpu")
    generation = _generation()
    plan = asyncio.run(planner.allocate_async(generation, session_id="session", branches=(
        PagedKVBranch("uncond", 3, cacheable_causal_prefix_hash_ids=(11,22,33,44,55,66)),)))
    for owner, prepared in tuple(planner._prepared.items()):
        planner._prepared[owner] = replace(prepared, slots_by_rank={"0": list(prepared.assignment.position_slots)})
    events = []
    class Endpoint(AsyncEndpointDouble):
        supports_native_kv_capabilities = supports_retained_native_kv = True
        def prepare_workspace(self, context, input_bytes, output_bytes, capabilities, **kwargs):
            result = SimpleNamespace(slot_bindings=kwargs['native_kv_slot_bindings'], identity=len(events))
            events.append(('prepare', result))
            return result
        def release_native_kv(self, capabilities):
            events.append(('drain', capabilities))
        def release_workspace(self, workspace):
            events.append(('workspace_close', workspace))
    endpoint = Endpoint()
    workspace = asyncio.run(planner.prepare_workspace_async(generation, endpoint, 256, 128, plan))
    miss = plan.prefix_misses[0]
    main = planner._forward_accesses[miss.owner_id]
    assert not set(main.retained_slots).intersection(miss.page_slots)
    phase = planner._prefix_workspaces[miss.owner_id]
    assert phase[0] is not workspace and phase[2] is not main
    def prefill(_miss, **kwargs):
        assert kwargs['prepared_workspace'] is phase[0]
        assert kwargs['native_kv_retained']
        assert 'native_kv_capabilities' not in kwargs
        events.append(('compute', phase[0]))
    original_publish = facade.publish_global_params
    def publish(*args, **kwargs):
        assert [event[0] for event in events][-2:] == ['drain', 'workspace_close']
        return original_publish(*args, **kwargs)
    monkeypatch.setattr(facade, 'publish_global_params', publish)
    assert asyncio.run(planner.ensure_prefix_materialized_async(plan, 'uncond', prefill))
    assert miss.owner_id not in planner._prefix_workspaces
    assert planner._forward_accesses[miss.owner_id] is main
    assert not asyncio.run(planner.ensure_prefix_materialized_async(plan, 'uncond', prefill))
    asyncio.run(planner.release_request_async(generation))


@pytest.mark.parametrize("fails", [False, True])
def test_private_prefix_preparation_borrows_original_writer_until_terminal(fails):
    facade = _Facade()
    planner = SglangPagedKVPlanner(facade, param_name="kv_cache", page_size=4,
                                  page_capacity=100, device="cpu")
    generation = _generation()
    plan = asyncio.run(planner.allocate_async(generation, session_id="session", branches=(
        PagedKVBranch("uncond", 3, private_prefix_tokens=6),)))
    endpoint = _prepared_endpoint(planner, plan)
    workspace = planner._workspaces[generation.digest][0]
    miss = plan.prefix_misses[0]
    original = planner._forward_accesses[miss.owner_id]
    events = []
    def prefill(actual, **kwargs):
        assert actual is miss
        assert kwargs["prepared_workspace"] is workspace
        assert kwargs["native_kv_slot_bindings"] is workspace.slot_bindings
        assert planner._forward_accesses[miss.owner_id] is original
        events.append("physical-prefill")
        if fails:
            raise RuntimeError("prefix forward failed")
    if fails:
        with pytest.raises(RuntimeError, match="prefix forward failed"):
            asyncio.run(planner.ensure_prefix_materialized_async(plan, "uncond", prefill))
        with pytest.raises(PagedKVPlannerError, match="not retryable"):
            asyncio.run(planner.ensure_prefix_materialized_async(plan, "uncond", prefill))
    else:
        assert asyncio.run(planner.ensure_prefix_materialized_async(plan, "uncond", prefill))
        assert not asyncio.run(planner.ensure_prefix_materialized_async(plan, "uncond", prefill))
        asyncio.run(planner.forward_async([plan], endpoint.forward_async))
    assert events == ["physical-prefill"]
    assert planner._forward_accesses[miss.owner_id] is original
    assert planner._workspaces[generation.digest][0] is workspace
    assert not planner._prefix_workspaces
    asyncio.run(planner.release_request_async(generation))
    assert not planner._workspaces and not planner._prepared


@pytest.fixture(autouse=True)
def adapter_contract_doubles(monkeypatch):
    from .test_sequence_provider import install_adapter_doubles
    install_adapter_doubles(monkeypatch)


@pytest.mark.parametrize("failed", [False, True])
def test_prefix_submit_does_not_wait_and_final_drain_keeps_all_owners(monkeypatch, failed):
    from concurrent.futures import Future
    facade = _Facade()
    planner = SglangPagedKVPlanner(facade, param_name="kv_cache", page_size=4,
        page_capacity=100, device="cpu")
    plan = asyncio.run(planner.allocate_async(_generation(), session_id="session", branches=(
        PagedKVBranch("cold", 4, cacheable_causal_prefix_hash_ids=(1, 2, 3, 4)),
        PagedKVBranch("private", 4))))
    endpoint = _prepared_endpoint(planner, plan)
    receipt = Future()
    monkeypatch.setattr(facade.sequence_provider, "publish", lambda request: receipt)
    async def scenario():
        assert await asyncio.wait_for(planner.ensure_prefix_materialized_async(
            plan, "cold", lambda miss, **kwargs: None), 1)
        assert not receipt.done()
        drain = asyncio.create_task(planner.release_request_async(_generation()))
        await asyncio.sleep(0.02)
        assert not drain.done()
        assert len(planner._prepared) == 2
        assert not facade.releases
        if failed:
            receipt.set_exception(RuntimeError("directory failure"))
            with pytest.raises(PagedKVPlannerError, match="failed to release"):
                await drain
        else:
            receipt.set_result(True)
            await drain
        assert len(facade.releases) == 2
        assert not planner._prepared
    asyncio.run(scenario())


def test_native_declaration_future_preserves_plan_and_reports_invalid_geometry():
    """Exercise the owned-Future ABI used by a bound Rust declaration hook."""
    import omni_flow_data_flow_v2_native as native
    from omni_flow.utils.native_runtime.asyncio import call_native

    async def exercise():
        planner = native.NativePagedResourcePlanner()
        declaration = dict(page_size=4, branches=[dict(branch="row", suffix_tokens=3,
            prefix=dict(kind="private", tokens=5))])
        plan = await call_native(planner.plan_async, native.NativeCompletionPort,
                                 request=declaration)
        assert isinstance(plan, native.NativePagedResourcePlan)
        bound = plan.bind(0, (), (10, 11, 12))
        assert tuple(bound["prefix"]) == (10, 11)
        assert tuple(bound["suffix"]) == (12,)
        assert bound["requires_materialization"]
        assert not bound["missing_content"]
        with pytest.raises(ValueError, match="page size"):
            await call_native(planner.plan_async, native.NativeCompletionPort,
                              request={**declaration, "page_size": 0})
    asyncio.run(exercise())
