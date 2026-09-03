from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from omni_flow.control_flow.protocol.ids import RequestKey
from omni_flow.data_flow.global_params_memory_pool.page_allocation import (
    PageSlotAssignment,
)

from .backends.sglang.paged_kv import (
    PagedKVBranch,
    PagedKVPlannerError,
    PrefixResidency,
    SglangPagedKVPlanner,
)
from .identity import RequestGeneration


class _Facade:
    def __init__(self) -> None:
        self.next_slot = 10
        self.resident = {}
        self.owners = {}
        self.releases = []
        self.publishes = []

    def allocate_page_intent(
        self, name, intent, *, req_id, session_id, blocking, timeout=None
    ):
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

    def allocate_pages_strict(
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


def test_paged_kv_plans_independent_prefix_and_query_rows() -> None:
    facade = _Facade()
    planner = SglangPagedKVPlanner(
        facade,
        param_name="kv_cache",
        page_size=4,
        page_capacity=100,
        device="cpu",
    )
    plan = planner.allocate(
        _generation(),
        session_id="session",
        branches=(
            PagedKVBranch("cond", 5, (1, 2, 3, 4, 5, 6)),
            PagedKVBranch("uncond", 3),
        ),
    )
    assert plan.seq_lens == (11, 3)
    assert plan.extend_prefix_lens == (6, 0)
    assert plan.extend_seq_lens == (5, 3)
    assert plan.slot_ids.dtype is torch.int32
    assert plan.slot_ids.numel() == 8
    assert plan.prefix_slot_ids.numel() == 6
    assert len(plan.row_views[0]) == 2
    assert len(plan.row_views[1]) == 1
    planner.release_request(_generation())
    assert len(facade.releases) == 2
    assert not facade.owners


def test_paged_kv_uses_llm_list_page_identity_for_frozen_hashes() -> None:
    from omni_flow.compute_flow.utils.gen_page_ids import gen_page_ids

    facade = _Facade()
    planner = SglangPagedKVPlanner(
        facade,
        param_name="kv_cache",
        page_size=2,
        page_capacity=100,
        device="cpu",
    )
    hashes = (11, 22, 33)

    planner.allocate(
        _generation(),
        session_id="session",
        branches=(PagedKVBranch("cond", 2, hashes),),
    )

    assert tuple(facade.resident) == tuple(gen_page_ids(list(hashes), 2))
    assert tuple(facade.resident) != tuple(gen_page_ids(hashes, 2))


def test_paged_kv_rolls_back_all_owners_on_partial_failure() -> None:
    class Failing(_Facade):
        def allocate_page_intent(self, *args, **kwargs):
            if self.owners:
                raise RuntimeError("allocation failed")
            return super().allocate_page_intent(*args, **kwargs)

    facade = Failing()
    planner = SglangPagedKVPlanner(
        facade,
        param_name="kv_cache",
        page_size=4,
        page_capacity=100,
        device="cpu",
    )
    with pytest.raises(RuntimeError, match="allocation failed"):
        planner.allocate(
            _generation(),
            session_id="session",
            branches=(PagedKVBranch("a", 2), PagedKVBranch("b", 2)),
        )
    assert not facade.owners
    # The owner is reserved before each RPC, so rollback covers both the
    # acknowledged allocation and the completion-unknown call.
    assert len(facade.releases) == 2


def test_paged_kv_rejects_duplicate_live_generation() -> None:
    planner = SglangPagedKVPlanner(
        _Facade(),
        param_name="kv_cache",
        page_size=4,
        page_capacity=100,
        device="cpu",
    )
    planner.allocate(
        _generation(), session_id="session", branches=(PagedKVBranch("a", 2),)
    )
    with pytest.raises(PagedKVPlannerError, match="already owns"):
        planner.allocate(
            _generation(),
            session_id="session",
            branches=(PagedKVBranch("a", 2),),
        )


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
    first = planner.allocate(
        _generation(),
        session_id="session",
        branches=(
            PagedKVBranch(
                "uncond", 3, cacheable_causal_prefix_hash_ids=hashes
            ),
        ),
    )
    calls = []

    def prefill(miss):
        calls.append(miss)
        assert miss.token_start == 0
        assert miss.token_stop == len(hashes)
        assert miss.slot_ids.numel() == len(hashes)

    assert planner.ensure_prefix_materialized(first, "uncond", prefill)
    assert not planner.ensure_prefix_materialized(first, "uncond", prefill)
    assert len(calls) == 1
    assert facade.publishes[0][2:] == (0, len(hashes), False)
    planner.release_request(_generation())

    second_generation = _generation(1)
    second = planner.allocate(
        second_generation,
        session_id="session-2",
        branches=(
            PagedKVBranch(
                "uncond", 3, cacheable_causal_prefix_hash_ids=hashes
            ),
        ),
    )
    assert second.prefix_misses == (None,)
    assert not planner.ensure_prefix_materialized(second, "uncond", prefill)
    assert len(calls) == 1
    planner.release_request(second_generation)


def test_cacheable_prefix_prefills_only_suffix_after_partial_page_hit() -> None:
    from omni_flow.compute_flow.utils.gen_page_ids import gen_page_ids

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
    plan = planner.allocate(
        _generation(),
        session_id="session",
        branches=(
            PagedKVBranch(
                "uncond", 2, cacheable_causal_prefix_hash_ids=hashes
            ),
        ),
    )
    observed = []
    assert planner.ensure_prefix_materialized(
        plan, "uncond", lambda miss: observed.append(miss)
    )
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
    plan = planner.allocate(
        _generation(),
        session_id="session",
        branches=(PagedKVBranch("uncond", 3, private_prefix_tokens=6),),
    )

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

    observed = []
    assert planner.ensure_prefix_materialized(
        plan, "uncond", lambda item: observed.append(item)
    )
    assert observed == [miss]
    assert facade.publishes == []
    assert not planner.ensure_prefix_materialized(
        plan, "uncond", lambda item: observed.append(item)
    )


def test_private_prefix_can_be_acknowledged_after_atomic_full_row_forward() -> None:
    facade = _Facade()
    planner = SglangPagedKVPlanner(
        facade,
        param_name="kv_cache",
        page_size=4,
        page_capacity=100,
        device="cpu",
    )
    plan = planner.allocate(
        _generation(),
        session_id="session",
        branches=(PagedKVBranch("cond", 3, private_prefix_tokens=6),),
    )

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
    plan = planner.allocate(
        _generation(),
        session_id="session",
        branches=(
            PagedKVBranch(
                "uncond", 2, cacheable_causal_prefix_hash_ids=(1, 2, 3)
            ),
        ),
    )

    def fail(_miss):
        raise RuntimeError("prefill failed")

    with pytest.raises(RuntimeError, match="prefill failed"):
        planner.ensure_prefix_materialized(plan, "uncond", fail)
    assert facade.publishes == []
    with pytest.raises(PagedKVPlannerError, match="not retryable"):
        planner.ensure_prefix_materialized(plan, "uncond", lambda _miss: None)
