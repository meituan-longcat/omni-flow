from __future__ import annotations

from random import Random

import pytest

from omni_flow.control_flow.sdk.protocol import RequestKey

from ..identity import BatchRowKey, FrozenParams, RequestGeneration
from ..runtime.admission import (
    AdmissionBudget,
    AdmissionController,
    AdmissionError,
    AdmissionPoisonedError,
    DistributedResourceEstimate,
    RankResourceEstimate,
    ResourceDemand,
    check_budget,
)
from ..runtime.batch import (
    BatchExecutionState,
    BatchPlanError,
    BatchRowSpec,
    CompatibilityKey,
    InvocationCandidate,
)
from ..runtime.scheduler import (
    DiffusionScheduler,
    DuplicateInvocationError,
    QueueFullError,
    SchedulerConfig,
    SessionOrderError,
    UnschedulableCandidateError,
)
from ..runtime.fairness import FairQueueState, FairnessConfig


def test_starved_session_cannot_be_overtaken_by_new_zero_service_sessions() -> None:
    fairness = FairQueueState(FairnessConfig(starvation_ns=10))
    old = _candidate("old", enqueued_ns=1)
    for _ in range(100):
        fairness.account(old)
    scheduler = DiffusionScheduler(AdmissionController(_budget()), fairness=fairness)
    scheduler.submit(old)
    for index in range(8):
        scheduler.submit(_candidate(
            f"new-{index}", compatibility="other", enqueued_ns=20 + index,
        ))
    tick = scheduler.schedule(now_ns=100)
    assert tick.plan is not None
    assert tick.plan.candidates == (old,)


def test_aging_preserves_weighted_service_before_threshold_and_deadlines() -> None:
    fairness = FairQueueState(FairnessConfig(starvation_ns=100))
    old = _candidate("old", enqueued_ns=1)
    new = _candidate("new", enqueued_ns=2)
    fairness.account(old)
    key = lambda candidate, now: fairness.rank(
        candidate, now_ns=now, enqueue_sequence=0,
    )
    assert key(new, 10) < key(old, 10)
    assert key(old, 200) < key(new, 200)
    urgent = _candidate("urgent", enqueued_ns=2, deadline_ns=300)
    assert key(urgent, 200) < key(old, 200)


def _budget(**overrides: int) -> AdmissionBudget:
    values = {
        "max_running_requests": 8,
        "max_total_tokens": 64,
        "max_request_batch_size": 4,
        "max_model_batch_rows": 16,
        "max_attention_work": 8_192,
        "max_batched_kv_pages": 32,
        "max_private_pages_per_request": 8,
        "max_latent_bytes": 4_096,
        "max_cache_bytes": 2_048,
        "max_workspace_bytes": 2_048,
        "max_output_bytes": 4_096,
        "max_inflight_materializations": 2,
    }
    values.update(overrides)
    return AdmissionBudget(**values)


def _candidate(
    name: str,
    *,
    session: str | None = None,
    compatibility: str = "default",
    row_tokens: tuple[int, ...] = (4,),
    visible_tokens: int = 16,
    shared_pages: tuple[str, ...] = (),
    private_pages: int = 1,
    max_fused_requests: int = 16,
    max_fused_rows: int = 16,
    max_fused_tokens: int = 4096,
    priority: int = 0,
    deadline_ns: int | None = None,
    enqueued_ns: int = 0,
    ready_after_ns: int = 0,
    output_backpressured: bool = False,
    chunk_index: int | None = None,
    step_index: int | None = None,
) -> InvocationCandidate:
    generation = RequestGeneration(RequestKey(session or name, name), 0)
    rows = tuple(
        BatchRowSpec(
            BatchRowKey(generation, f"output-{index}", "cond"),
            current_tokens=tokens,
            visible_tokens=visible_tokens,
        )
        for index, tokens in enumerate(row_tokens)
    )
    demand = ResourceDemand(
        current_tokens=sum(row_tokens),
        physical_rows=len(rows),
        shared_page_ids=shared_pages,
        private_kv_pages=private_pages,
        attention_work=sum(tokens * visible_tokens for tokens in row_tokens),
        latent_bytes=128 * len(rows),
        workspace_bytes=64,
    )
    return InvocationCandidate(
        request_generation=generation,
        invocation_id=f"invoke:{name}",
        compatibility=CompatibilityKey(
            "denoiser_forward",
            "1",
            "domain-digest",
            FrozenParams({
                "profile": compatibility,
                **({} if step_index is None else {"step_index": step_index}),
            }),
        ),
        rows=rows,
        demand=demand,
        collective_signature=("tp.all_reduce",),
        max_fused_requests=max_fused_requests,
        max_fused_rows=max_fused_rows,
        max_fused_tokens=max_fused_tokens,
        priority=priority,
        deadline_ns=deadline_ns,
        enqueued_ns=enqueued_ns,
        ready_after_ns=ready_after_ns,
        output_backpressured=output_backpressured,
        chunk_index=chunk_index,
    )


def test_resource_demand_counts_current_rows_but_not_visible_history() -> None:
    short = _candidate(
        "short", row_tokens=(4, 4), visible_tokens=8, shared_pages=("prefix",)
    )
    long = _candidate(
        "long", row_tokens=(4, 4), visible_tokens=512, shared_pages=("prefix",)
    )

    assert short.demand.current_tokens == long.demand.current_tokens == 8
    assert short.demand.physical_rows == long.demand.physical_rows == 2
    assert long.demand.attention_work > short.demand.attention_work
    combined = ResourceDemand.combine((short.demand, long.demand))
    assert combined.current_tokens == 16
    assert combined.shared_page_ids == ("prefix",)
    assert combined.total_kv_pages == 3  # one shared page + two private pages.


def test_cfg_and_multi_output_are_charged_as_expanded_physical_rows() -> None:
    candidate = _candidate(
        "h3-expanded",
        row_tokens=(8,) * 8,
        visible_tokens=64,
        max_fused_rows=8,
    )
    assert candidate.demand.current_tokens == 64
    assert candidate.demand.physical_rows == 8
    assert candidate.demand.attention_work == 8 * 8 * 64

    controller = AdmissionController(_budget(max_total_tokens=64))
    assert (
        controller.check(
            candidate.demand,
            request_count=1,
            per_request_demands=(candidate.demand,),
        )
        == ()
    )


def test_distributed_capacity_uses_max_local_work_not_replicated_sum() -> None:
    rank_zero = ResourceDemand(
        8,
        2,
        shared_page_ids=("prompt",),
        private_kv_pages=2,
        attention_work=512,
        workspace_bytes=128,
    )
    rank_one = ResourceDemand(
        12,
        3,
        shared_page_ids=("prompt", "history"),
        private_kv_pages=1,
        attention_work=768,
        workspace_bytes=96,
    )
    estimate = DistributedResourceEstimate(
        (RankResourceEstimate(1, rank_one), RankResourceEstimate(0, rank_zero))
    )

    assert tuple(item.rank for item in estimate.estimates) == (0, 1)
    assert estimate.global_logical_tokens == 20
    assert estimate.capacity_demand.current_tokens == 12
    assert estimate.capacity_demand.physical_rows == 3
    assert estimate.capacity_demand.private_kv_pages == 2
    assert estimate.capacity_demand.shared_page_ids == ("history", "prompt")


def test_single_atom_over_hard_cap_fails_at_submit() -> None:
    scheduler = DiffusionScheduler(AdmissionController(_budget(max_total_tokens=7)))
    with pytest.raises(UnschedulableCandidateError, match="total_tokens=8>7"):
        scheduler.submit(_candidate("oversized", row_tokens=(8,)))


def test_scheduler_fuses_compatible_requests_across_incompatible_head_gap() -> None:
    scheduler = DiffusionScheduler(AdmissionController(_budget()))
    first = _candidate("first", compatibility="x")
    incompatible = _candidate("middle", compatibility="y")
    compatible = _candidate("last", compatibility="x")
    for item in (first, incompatible, compatible):
        scheduler.submit(item)

    tick = scheduler.schedule(now_ns=10)
    assert tick.plan is not None
    assert tick.plan.candidates == (first, compatible)
    assert tick.hol_skips == 1
    assert scheduler.waiting == (incompatible,)
    assert tuple(row.row_key for row in tick.plan.rows) == (
        first.rows[0].row_key,
        compatible.rows[0].row_key,
    )
    scheduler.complete(tick.plan.digest)


def test_bounded_hol_scan_does_not_search_unbounded_queue() -> None:
    scheduler = DiffusionScheduler(
        AdmissionController(_budget()),
        config=SchedulerConfig(max_queue_size=8, hol_scan_limit=2),
    )
    first = _candidate("scan-first", compatibility="x")
    middle = _candidate("scan-middle", compatibility="y")
    outside = _candidate("scan-outside", compatibility="x")
    for item in (first, middle, outside):
        scheduler.submit(item)

    tick = scheduler.schedule(now_ns=10)
    assert tick.plan is not None
    assert tick.plan.candidates == (first,)
    assert scheduler.waiting == (middle, outside)
    scheduler.complete(tick.plan.digest)


def test_skipped_candidate_does_not_reduce_later_operation_row_limit() -> None:
    scheduler = DiffusionScheduler(AdmissionController(_budget()))
    first = _candidate("row-limit-first", compatibility="x", max_fused_rows=8)
    too_small = _candidate("row-limit-small", compatibility="x", max_fused_rows=1)
    later = _candidate("row-limit-later", compatibility="x", max_fused_rows=8)
    for item in (first, too_small, later):
        scheduler.submit(item)

    tick = scheduler.schedule(now_ns=10)
    assert tick.plan is not None
    assert tick.plan.candidates == (first, later)
    assert scheduler.waiting == (too_small,)
    scheduler.complete(tick.plan.digest)


@pytest.mark.parametrize(
    ("limited", "later"),
    (
        (
            _candidate(
                "request-cap-limited",
                compatibility="request-cap",
                max_fused_requests=1,
            ),
            _candidate("request-cap-later", compatibility="request-cap"),
        ),
        (
            _candidate(
                "token-cap-limited",
                compatibility="token-cap",
                max_fused_tokens=4,
            ),
            _candidate("token-cap-later", compatibility="token-cap"),
        ),
    ),
)
def test_candidate_domain_request_and_token_caps_bound_fusion(
    limited: InvocationCandidate, later: InvocationCandidate
) -> None:
    scheduler = DiffusionScheduler(AdmissionController(_budget()))
    scheduler.submit(limited)
    scheduler.submit(later)

    tick = scheduler.schedule(now_ns=10)
    assert tick.plan is not None
    assert tick.plan.candidates == (limited,)
    assert scheduler.waiting == (later,)
    scheduler.complete(tick.plan.digest)


def test_session_head_blocks_later_chunk_but_not_peer_session() -> None:
    scheduler = DiffusionScheduler(AdmissionController(_budget()))
    blocked = _candidate(
        "chunk-0",
        session="stream-session",
        output_backpressured=True,
    )
    later = _candidate("chunk-1", session="stream-session", priority=100)
    peer = _candidate("peer", session="peer-session")
    for item in (blocked, later, peer):
        scheduler.submit(item)

    tick = scheduler.schedule(now_ns=10)
    assert tick.plan is not None and tick.plan.candidates == (peer,)
    scheduler.complete(tick.plan.digest)
    assert scheduler.abort_queued(blocked.request_generation) == (blocked,)
    next_tick = scheduler.schedule(now_ns=11)
    assert next_tick.plan is not None and next_tick.plan.candidates == (later,)
    scheduler.complete(next_tick.plan.digest)


def test_semantic_chunk_submission_must_be_monotonic_within_session() -> None:
    scheduler = DiffusionScheduler(AdmissionController(_budget()))
    scheduler.submit(_candidate("ordered-1", session="ordered", chunk_index=1))
    with pytest.raises(SessionOrderError, match="increase"):
        scheduler.submit(_candidate("ordered-0", session="ordered", chunk_index=0))


def test_next_session_chunk_waits_for_inflight_chunk_completion() -> None:
    scheduler = DiffusionScheduler(AdmissionController(_budget()))
    first = _candidate("inflight-0", session="inflight", chunk_index=0)
    second = _candidate("inflight-1", session="inflight", chunk_index=1)
    scheduler.submit(first)
    first_plan = scheduler.schedule(now_ns=1).plan
    assert first_plan is not None
    scheduler.submit(second)

    assert scheduler.schedule(now_ns=2).plan is None
    scheduler.complete(first_plan.digest)
    second_plan = scheduler.schedule(now_ns=3).plan
    assert second_plan is not None and second_plan.candidates == (second,)
    scheduler.complete(second_plan.digest)


def test_deadline_is_expired_before_dispatch() -> None:
    scheduler = DiffusionScheduler(AdmissionController(_budget()))
    expired = _candidate("expired", deadline_ns=9)
    peer = _candidate("deadline-peer")
    scheduler.submit(expired)
    scheduler.submit(peer)

    tick = scheduler.schedule(now_ns=10)
    assert tick.expired == (expired,)
    assert tick.plan is not None and tick.plan.candidates == (peer,)
    scheduler.complete(tick.plan.digest)


def test_future_deadline_and_priority_order_ready_session_heads() -> None:
    scheduler = DiffusionScheduler(AdmissionController(_budget()))
    normal = _candidate("normal", compatibility="normal")
    high_priority = _candidate("priority", compatibility="priority", priority=10)
    deadline = _candidate("deadline", compatibility="deadline", deadline_ns=50)
    for item in (normal, high_priority, deadline):
        scheduler.submit(item)

    tick = scheduler.schedule(now_ns=10)
    assert tick.plan is not None
    assert tick.plan.candidates[0] is deadline
    scheduler.complete(tick.plan.digest)

    priority_tick = scheduler.schedule(now_ns=11)
    assert priority_tick.plan is not None
    assert priority_tick.plan.candidates[0] is high_priority
    scheduler.complete(priority_tick.plan.digest)


def test_burst_coalescing_wait_is_bounded_and_deadline_bypasses_it() -> None:
    scheduler = DiffusionScheduler(
        AdmissionController(_budget()),
        config=SchedulerConfig(batch_wait_ns=5),
    )
    waiting = _candidate("coalesce", enqueued_ns=10)
    scheduler.submit(waiting)
    assert scheduler.schedule(now_ns=12).plan is None
    tick = scheduler.schedule(now_ns=15)
    assert tick.plan is not None
    scheduler.complete(tick.plan.digest)

    urgent = _candidate("urgent", enqueued_ns=20, deadline_ns=23)
    scheduler.submit(urgent)
    urgent_tick = scheduler.schedule(now_ns=21)
    assert urgent_tick.plan is not None
    scheduler.complete(urgent_tick.plan.digest)


def test_initial_step_gets_longer_rendezvous_but_full_batch_dispatches_early() -> None:
    scheduler = DiffusionScheduler(
        AdmissionController(_budget()),
        config=SchedulerConfig(
            batch_wait_ns=5,
            initial_batch_wait_ns=20,
        ),
    )
    initial = _candidate(
        "initial", enqueued_ns=10, step_index=0, max_fused_requests=2
    )
    scheduler.submit(initial)
    assert scheduler.schedule(now_ns=15).plan is None

    peer = _candidate(
        "peer", enqueued_ns=15, step_index=0, max_fused_requests=2
    )
    scheduler.submit(peer)
    full = scheduler.schedule(now_ns=16)
    assert full.plan is not None
    assert full.plan.candidates == (initial, peer)
    scheduler.complete(full.plan.digest)

    steady = _candidate("steady", enqueued_ns=30, step_index=1)
    scheduler.submit(steady)
    assert scheduler.schedule(now_ns=34).plan is None
    ready = scheduler.schedule(now_ns=35)
    assert ready.plan is not None
    scheduler.complete(ready.plan.digest)


def test_active_leases_enforce_running_and_aggregate_resource_caps() -> None:
    controller = AdmissionController(
        _budget(max_running_requests=2, max_total_tokens=8)
    )
    scheduler = DiffusionScheduler(controller)
    first = _candidate("active-first", row_tokens=(4,), compatibility="a")
    second = _candidate("active-second", row_tokens=(4,), compatibility="b")
    third = _candidate("active-third", row_tokens=(4,), compatibility="c")
    for item in (first, second, third):
        scheduler.submit(item)

    first_plan = scheduler.schedule(now_ns=1).plan
    assert first_plan is not None
    second_plan = scheduler.schedule(now_ns=2).plan
    assert second_plan is not None
    assert scheduler.schedule(now_ns=3).plan is None
    scheduler.complete(first_plan.digest)
    third_plan = scheduler.schedule(now_ns=4).plan
    assert third_plan is not None
    scheduler.complete(second_plan.digest)
    scheduler.complete(third_plan.digest)


def test_estimator_overrun_poisons_new_admission_but_releases_lease() -> None:
    controller = AdmissionController(_budget(max_workspace_bytes=128))
    estimate = ResourceDemand(4, 1, attention_work=4, workspace_bytes=64)
    lease = controller.acquire(
        estimate,
        request_count=1,
        per_request_demands=(estimate,),
    )
    actual = ResourceDemand(4, 1, attention_work=4, workspace_bytes=96)
    assert controller.report_actual(lease.lease_id, actual) == ()
    controller.release(lease.lease_id)
    assert controller.poison_reason is not None
    with pytest.raises(AdmissionPoisonedError, match="underestimated"):
        controller.acquire(estimate, request_count=1)


def test_queue_bounds_duplicate_identity_and_private_page_limit() -> None:
    scheduler = DiffusionScheduler(
        AdmissionController(_budget()),
        config=SchedulerConfig(max_queue_size=1),
    )
    candidate = _candidate("only")
    scheduler.submit(candidate)
    with pytest.raises(QueueFullError):
        scheduler.submit(_candidate("another"))

    scheduler = DiffusionScheduler(AdmissionController(_budget()))
    scheduler.submit(candidate)
    with pytest.raises(DuplicateInvocationError):
        scheduler.submit(candidate)
    with pytest.raises(UnschedulableCandidateError, match="private_pages"):
        scheduler.submit(_candidate("private", private_pages=9))


def test_random_workload_never_dispatches_a_plan_over_hard_caps() -> None:
    rng = Random(7)
    budget = _budget(
        max_total_tokens=32,
        max_model_batch_rows=8,
        max_attention_work=2_048,
        max_batched_kv_pages=16,
    )
    scheduler = DiffusionScheduler(AdmissionController(budget))
    for index in range(40):
        tokens = rng.randint(1, 8)
        visible = rng.randint(tokens, 32)
        scheduler.submit(
            _candidate(
                f"random-{index}",
                compatibility=f"bucket-{index % 3}",
                row_tokens=(tokens,),
                visible_tokens=visible,
            )
        )

    dispatched = 0
    while scheduler.waiting:
        tick = scheduler.schedule(now_ns=100)
        assert tick.plan is not None
        plan = tick.plan
        assert (
            check_budget(
                budget,
                plan.demand,
                request_count=len(plan.candidates),
                per_request_demands=tuple(item.demand for item in plan.candidates),
            )
            == ()
        )
        dispatched += len(plan.candidates)
        scheduler.complete(plan.digest)
    assert dispatched == 40


def test_combined_shared_pages_are_deduplicated_but_private_pages_are_not() -> None:
    first = _candidate("shared-a", shared_pages=("p0", "p1"), private_pages=2)
    second = _candidate("shared-b", shared_pages=("p1", "p2"), private_pages=3)
    combined = ResourceDemand.combine((first.demand, second.demand))
    assert combined.shared_page_ids == ("p0", "p1", "p2")
    assert combined.private_kv_pages == 5
    assert combined.total_kv_pages == 8

    violations = check_budget(
        _budget(max_batched_kv_pages=7),
        combined,
        request_count=2,
        per_request_demands=(first.demand, second.demand),
    )
    assert [item.resource for item in violations] == ["batched_kv_pages"]


def test_collective_abort_masks_rows_until_safe_compaction_boundary() -> None:
    scheduler = DiffusionScheduler(AdmissionController(_budget()))
    target = _candidate("collective-target", compatibility="collective")
    peer = _candidate("collective-peer", compatibility="collective")
    scheduler.submit(target)
    scheduler.submit(peer)
    plan = scheduler.schedule(now_ns=1).plan
    assert plan is not None and len(plan.candidates) == 2

    execution = BatchExecutionState(plan)
    with pytest.raises(BatchPlanError, match="signature"):
        execution.begin_collective(("wrong-collective",))
    assert not execution.collective_active
    execution.begin_collective(plan.collective_signature)
    with pytest.raises(BatchPlanError, match="already active"):
        execution.begin_collective(plan.collective_signature)
    affected = execution.mark_request_inactive(target.request_generation)
    assert affected == (target.rows[0].row_key,)
    assert execution.active_mask == (False, True)
    with pytest.raises(BatchPlanError, match="collective is active"):
        execution.compact()
    with pytest.raises(BatchPlanError, match="signature mismatch"):
        execution.end_collective(("wrong-collective",))
    assert execution.collective_active

    execution.end_collective(plan.collective_signature)
    compacted = execution.compact()
    assert compacted.removed_rows == target.rows
    assert compacted.retained_rows == peer.rows
    scheduler.complete(plan.digest)


def test_admission_rejects_malformed_demand_and_double_release() -> None:
    with pytest.raises(AdmissionError, match="physical row"):
        ResourceDemand(1, 0)
    with pytest.raises(AdmissionError, match="unique"):
        ResourceDemand(1, 1, shared_page_ids=("p", "p"))

    controller = AdmissionController(_budget())
    demand = ResourceDemand(1, 1, attention_work=1)
    lease = controller.acquire(demand, request_count=1)
    controller.release(lease.lease_id)
    with pytest.raises(AdmissionError, match="already released"):
        controller.release(lease.lease_id)
    with pytest.raises(AdmissionError, match="released lease"):
        controller.report_actual(lease.lease_id, demand)

    private = ResourceDemand(1, 1, private_kv_pages=1, attention_work=1)
    with pytest.raises(AdmissionError, match="per_request_demands"):
        controller.acquire(private, request_count=1)


def test_native_admission_preserves_public_identity_and_acquisition_order() -> None:
    from ..identity import stable_digest
    controller = AdmissionController(_budget(max_running_requests=16))
    leases = []
    for index in range(8):
        demand = ResourceDemand(1, 1, shared_page_ids=(f"页-{index}", "shared"),
            attention_work=1, estimator="静态")
        lease = controller.acquire(demand, request_count=1)
        assert lease.lease_id == stable_digest(
            "diffusion-v2/admission-lease", index + 1, 1, demand)
        leases.append(lease)
    assert controller.active_leases == tuple(leases)
    for lease in leases[::2]:
        controller.release(lease.lease_id)
    assert controller.active_leases == tuple(leases[1::2])
    for lease in leases[1::2]:
        controller.release(lease.lease_id)
    assert controller.active_leases == ()


def test_native_scheduler_preserves_inherited_default_and_rejects_actual_policy_override() -> None:
    from ..runtime.scheduler import SchedulerError
    class Inherited(FairQueueState):
        pass
    scheduler = DiffusionScheduler(AdmissionController(_budget()), fairness=Inherited())
    scheduler.submit(_candidate("inherited-default"))
    plan = scheduler.schedule(now_ns=1).plan
    assert plan is not None
    scheduler.complete(plan.digest)

    class Custom(FairQueueState):
        def rank(self, *args, **kwargs):
            return (0, 0, 0, 0, 0, 0)
    class InheritedCustom(Custom):
        pass
    for fairness in (Custom(), InheritedCustom()):
        with pytest.raises(SchedulerError, match="strategy override"):
            DiffusionScheduler(AdmissionController(_budget()), fairness=fairness)
    fairness = FairQueueState()
    fairness.rank = lambda *args, **kwargs: (0, 0, 0, 0, 0, 0)
    with pytest.raises(SchedulerError, match="strategy override"):
        DiffusionScheduler(AdmissionController(_budget()), fairness=fairness)
    admission = AdmissionController(_budget())
    admission.acquire = lambda *args, **kwargs: None
    with pytest.raises(SchedulerError, match="strategy override"):
        DiffusionScheduler(admission)


def test_native_scheduler_exposes_queued_dto_cycles_to_python_gc() -> None:
    import dataclasses
    import gc
    import weakref
    class DerivedCandidate(InvocationCandidate):
        pass
    original = _candidate("gc-queued")
    candidate = DerivedCandidate(**{field.name: getattr(original, field.name)
        for field in dataclasses.fields(original) if field.init})
    scheduler = DiffusionScheduler(AdmissionController(_budget()))
    object.__setattr__(candidate, "owner", scheduler)
    scheduler.submit(candidate)
    reference = weakref.ref(scheduler)
    del scheduler, candidate
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("owner,name", [
    (FairQueueState, "rank"), (FairQueueState, "account"),
    (FairQueueState, "service"), (AdmissionController, "check"),
    (AdmissionController, "acquire"), (AdmissionController, "release"),
    (AdmissionController, "report_actual"),
])
def test_native_scheduler_rejects_base_policy_monkeypatch(monkeypatch, owner, name):
    from ..runtime.scheduler import SchedulerError
    monkeypatch.setattr(owner, name, lambda *args, **kwargs: None)
    with pytest.raises(SchedulerError, match="strategy override"):
        DiffusionScheduler(AdmissionController(_budget()))


@pytest.mark.parametrize("failure", ["constructor", "digest"])
def test_native_scheduler_projection_failure_releases_original_permit(monkeypatch, failure):
    from ..runtime import scheduler as module
    original_plan = module.BatchPlan
    fail = True

    def project(**kwargs):
        if fail:
            if failure == "constructor":
                raise RuntimeError("injected DTO construction failure")
            return object()  # Missing public digest must also roll back the permit.
        return original_plan(**kwargs)

    monkeypatch.setattr(module, "BatchPlan", project)
    admission = AdmissionController(_budget(max_running_requests=1))
    scheduler = DiffusionScheduler(admission)
    scheduler.submit(_candidate("projection-failure"))
    with pytest.raises((RuntimeError, AttributeError)):
        scheduler.schedule(now_ns=1)
    assert admission.active_leases == ()
    assert scheduler.metrics.inflight_plans == 0
    fail = False
    scheduler.submit(_candidate("after-projection-failure"))
    plan = scheduler.schedule(now_ns=2).plan
    assert plan is not None
    scheduler.complete(plan.digest)
    assert admission.active_leases == ()
