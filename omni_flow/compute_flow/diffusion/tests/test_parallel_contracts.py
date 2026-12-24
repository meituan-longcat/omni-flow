from __future__ import annotations

from dataclasses import replace

import pytest

from ..backends.sglang.collectives import SglangCollectiveProvider
from ..domains import GroupRef
from ..identity import RequestGeneration
from ..parallel.cfg import plan_cfg_waves
from ..parallel.contracts import (
    CollectiveDescriptor,
    CollectiveKind,
    CollectiveSchedule,
    ParallelBinding,
    ParallelContractError,
    ParallelCoordinates,
    ParallelTopology,
    build_collective_schedule,
    shard_range,
)
from ..parallel.ep import balanced_expert_placement
from ..parallel.runtime import (
    CollectiveCompletion,
    CollectiveCompletionUnknown,
    CollectiveExecutor,
    ParallelExecutionAborted,
)
from ..runtime.abort import AbortReason, RequestAbortToken
from ..runtime.admission import AdmissionController
from ..runtime.batch import BatchExecutionState
from ..runtime.scheduler import DiffusionScheduler
from .test_contracts_config import _request
from .test_scheduler_admission import _budget, _candidate


def _group(role: str, ranks: tuple[int, ...], global_rank: int) -> GroupRef:
    return GroupRef(
        f"{role}.test",
        role,
        len(ranks),
        ranks,
        local_rank=ranks.index(global_rank),
        handle_ref=f"handle/{role}",
    )


def _binding(global_rank: int = 3) -> ParallelBinding:
    topology = ParallelTopology(dp_size=1, cfg_size=2, sp_size=2, tp_size=2)
    coordinates = topology.coordinates(global_rank)
    groups = [_group("world", tuple(range(8)), global_rank)]
    for role in ("cfg", "sp", "tp"):
        groups.append(_group(role, topology.axis_ranks(role, coordinates), global_rank))
    return ParallelBinding(topology, global_rank, tuple(groups))


def test_parallel_coordinate_formula_and_axis_groups_round_trip() -> None:
    topology = ParallelTopology(dp_size=2, cfg_size=2, sp_size=2, tp_size=2)
    seen = set()
    for global_rank in range(topology.world_size):
        coordinates = topology.coordinates(global_rank)
        assert topology.global_rank(coordinates) == global_rank
        seen.add(coordinates)
    assert len(seen) == topology.world_size
    coordinates = ParallelCoordinates(1, 0, 1, 0)
    assert topology.axis_ranks("tp", coordinates) == (10, 11)
    assert topology.axis_ranks("cfg", coordinates) == (10, 14)


def test_ep_is_an_orthogonal_topology_axis() -> None:
    topology = ParallelTopology(cfg_size=2, ep_size=2, sp_size=2, tp_size=2)
    assert topology.world_size == 16
    coordinates = ParallelCoordinates(0, 1, 1, 0, 1)
    rank = topology.global_rank(coordinates)
    assert topology.coordinates(rank) == coordinates
    assert topology.axis_ranks("ep", coordinates) == (10, 14)
    assert topology.axis_ranks("sp", coordinates) == (12, 14)
    assert topology.axis_ranks("tp", coordinates) == (14, 15)


def test_parallel_binding_rejects_rank_order_or_membership_drift() -> None:
    binding = _binding()
    assert binding.coordinates == ParallelCoordinates(0, 0, 1, 1)
    assert binding.group("sp").ranks == (1, 3)
    groups = list(binding.groups)
    index = next(index for index, group in enumerate(groups) if group.role == "sp")
    groups[index] = _group("sp", (3, 1), 3)
    with pytest.raises(ParallelContractError, match="rank order"):
        ParallelBinding(binding.topology, 3, tuple(groups))
    world_index = next(
        index for index, group in enumerate(binding.groups) if group.role == "world"
    )
    wrong_local = list(binding.groups)
    wrong_local[world_index] = replace(wrong_local[world_index], local_rank=0)
    with pytest.raises(ParallelContractError, match="another global rank"):
        ParallelBinding(binding.topology, 3, tuple(wrong_local))


def test_shard_range_is_deterministic_and_padding_is_explicit() -> None:
    shards = tuple(shard_range(10, 3, rank, allow_padding=True) for rank in range(3))
    assert tuple((item.start, item.stop, item.valid_stop) for item in shards) == (
        (0, 4, 4),
        (4, 8, 8),
        (8, 12, 10),
    )
    assert shards[-1].padding == 2
    with pytest.raises(ParallelContractError, match="not divisible"):
        shard_range(10, 3, 0, allow_padding=False)


def test_cfg_waves_keep_fixed_rank_width_and_inactive_padding() -> None:
    waves = plan_cfg_waves(("cond", "uncond", "image_neg"), 2)
    assert tuple(wave.branch_by_cfg_rank for wave in waves) == (
        ("cond", "uncond"),
        ("image_neg", None),
    )
    assert waves[1].active_mask == (True, False)


def test_ep_placement_is_not_dual_dit_routing() -> None:
    group = _group("ep", (0, 1, 2), 0)
    placement = balanced_expert_placement(group, 8)
    assert tuple(len(item) for item in placement.experts_by_local_rank) == (3, 3, 2)
    assert placement.owner_local_rank(0) == 0
    assert placement.owner_local_rank(7) == 2


def _schedule() -> CollectiveSchedule:
    binding = _binding()
    return build_collective_schedule(
        binding,
        ("tp.output.all_reduce", "cfg.prediction.all_gather"),
        (
            CollectiveDescriptor(
                "tp",
                CollectiveKind.ALL_REDUCE,
                "hidden_states",
            ),
            CollectiveDescriptor(
                "cfg",
                CollectiveKind.ALL_GATHER,
                "noise_prediction",
            ),
        ),
    )


class _Provider:
    def __init__(
        self,
        *,
        fail: bool = False,
        incomplete: bool = False,
        abort_token: RequestAbortToken | None = None,
    ) -> None:
        self.calls = []
        self.fail = fail
        self.incomplete = incomplete
        self.abort_token = abort_token

    def execute(self, step, value):
        self.calls.append(step.signature)
        if self.fail:
            raise TimeoutError("collective completion unknown")
        if self.abort_token is not None and len(self.calls) == 1:
            self.abort_token.request_abort(AbortReason.CLIENT, observed_ns=1)
        ranks = step.participants[:-1] if self.incomplete else step.participants
        return CollectiveCompletion(step.signature, f"done:{value}", ranks)


def _abort_token() -> RequestAbortToken:
    request = _request()
    assert isinstance(request.request_generation, RequestGeneration)
    return RequestAbortToken(request.request_generation)


def test_collective_executor_runs_exact_order_and_proves_convergence() -> None:
    provider = _Provider()
    schedule = _schedule()
    token = _abort_token()
    result = CollectiveExecutor(provider).run(
        schedule,
        {
            "tp.output.all_reduce": "tp",
            "cfg.prediction.all_gather": "cfg",
        },
        abort_token=token,
    )
    assert provider.calls == list(schedule.signatures)
    assert result == {
        "tp.output.all_reduce": "done:tp",
        "cfg.prediction.all_gather": "done:cfg",
    }
    assert token.snapshot()["collective"] is None


def test_collective_abort_only_wins_before_next_collective() -> None:
    token = _abort_token()
    token.request_abort(AbortReason.CLIENT, observed_ns=1)
    provider = _Provider()
    with pytest.raises(ParallelExecutionAborted):
        CollectiveExecutor(provider).run(
            _schedule(),
            {
                "tp.output.all_reduce": object(),
                "cfg.prediction.all_gather": object(),
            },
            abort_token=token,
        )
    assert not provider.calls


def test_abort_during_collective_sequence_does_not_diverge_later_steps() -> None:
    token = _abort_token()
    provider = _Provider(abort_token=token)
    schedule = _schedule()
    result = CollectiveExecutor(provider).run(
        schedule,
        {signature: signature for signature in schedule.signatures},
        abort_token=token,
    )
    assert provider.calls == list(schedule.signatures)
    assert token.requested
    assert token.snapshot()["collective"] is None
    assert set(result) == set(schedule.signatures)


def test_collective_executor_holds_batch_compaction_fence_for_sequence() -> None:
    scheduler = DiffusionScheduler(AdmissionController(_budget()))
    scheduler.submit(_candidate("parallel-runtime"))
    plan = scheduler.schedule(now_ns=1).plan
    assert plan is not None
    batch_state = BatchExecutionState(plan)
    binding = _binding()
    schedule = build_collective_schedule(
        binding,
        plan.collective_signature,
        (CollectiveDescriptor("tp", CollectiveKind.ALL_REDUCE, "hidden_states"),),
    )
    result = CollectiveExecutor(_Provider()).run(
        schedule,
        {"tp.all_reduce": "value"},
        abort_token=tuple(
            RequestAbortToken(item.request_generation) for item in plan.candidates
        ),
        batch_state=batch_state,
    )
    assert result["tp.all_reduce"] == "done:value"
    assert not batch_state.collective_active


def test_aborted_request_is_masked_but_peer_finishes_collective_sequence() -> None:
    scheduler = DiffusionScheduler(AdmissionController(_budget()))
    first = _candidate("parallel-first", compatibility="parallel")
    second = _candidate("parallel-second", compatibility="parallel")
    scheduler.submit(first)
    scheduler.submit(second)
    plan = scheduler.schedule(now_ns=1).plan
    assert plan is not None and len(plan.candidates) == 2
    batch_state = BatchExecutionState(plan)
    tokens = tuple(
        RequestAbortToken(item.request_generation) for item in plan.candidates
    )
    tokens[0].request_abort(AbortReason.CLIENT, observed_ns=1)
    schedule = build_collective_schedule(
        _binding(),
        plan.collective_signature,
        (CollectiveDescriptor("tp", CollectiveKind.ALL_REDUCE, "hidden_states"),),
    )
    CollectiveExecutor(_Provider()).run(
        schedule,
        {"tp.all_reduce": "value"},
        abort_token=tokens,
        batch_state=batch_state,
    )
    assert batch_state.active_mask == (False, True)
    assert not batch_state.collective_active


def test_unknown_completion_keeps_batch_compaction_fenced() -> None:
    scheduler = DiffusionScheduler(AdmissionController(_budget()))
    scheduler.submit(_candidate("parallel-unknown"))
    plan = scheduler.schedule(now_ns=1).plan
    assert plan is not None
    batch_state = BatchExecutionState(plan)
    schedule = build_collective_schedule(
        _binding(),
        plan.collective_signature,
        (CollectiveDescriptor("tp", CollectiveKind.ALL_REDUCE, "hidden_states"),),
    )
    with pytest.raises(CollectiveCompletionUnknown):
        CollectiveExecutor(_Provider(fail=True)).run(
            schedule,
            {"tp.all_reduce": "value"},
            abort_token=tuple(
                RequestAbortToken(item.request_generation) for item in plan.candidates
            ),
            batch_state=batch_state,
        )
    assert batch_state.collective_active


@pytest.mark.parametrize("provider", (_Provider(fail=True), _Provider(incomplete=True)))
def test_collective_failure_remains_completion_unknown(provider) -> None:
    token = _abort_token()
    with pytest.raises(CollectiveCompletionUnknown):
        CollectiveExecutor(provider).run(
            _schedule(),
            {
                "tp.output.all_reduce": object(),
                "cfg.prediction.all_gather": object(),
            },
            abort_token=token,
        )
    assert token.snapshot()["collective"] is not None


def test_collective_schedule_rejects_asymmetric_participants() -> None:
    schedule = _schedule()
    bad = replace(schedule.steps[0], participants=(2,))
    with pytest.raises(ParallelContractError, match="participants"):
        CollectiveSchedule(schedule.binding, (bad, schedule.steps[1]))


def test_sglang_collective_bridge_uses_only_injected_handle_and_leaf_callable() -> None:
    calls = []

    class Kernels:
        def _run(self, kind, value, handle_ref, *, tensor_role):
            calls.append((kind, value, handle_ref, tensor_role))
            return f"{kind}:{value}"

        def all_reduce(self, value, handle_ref, *, tensor_role):
            return self._run("all_reduce", value, handle_ref, tensor_role=tensor_role)

        def all_gather(self, value, handle_ref, *, tensor_role):
            return self._run("all_gather", value, handle_ref, tensor_role=tensor_role)

        def reduce_scatter(self, value, handle_ref, *, tensor_role):
            return self._run(
                "reduce_scatter", value, handle_ref, tensor_role=tensor_role
            )

        def all_to_all(self, value, handle_ref, *, tensor_role):
            return self._run("all_to_all", value, handle_ref, tensor_role=tensor_role)

        def broadcast(self, value, handle_ref, *, tensor_role):
            return self._run("broadcast", value, handle_ref, tensor_role=tensor_role)

    schedule = _schedule()
    provider = SglangCollectiveProvider(schedule.binding, Kernels())
    completion = provider.execute(schedule.steps[0], "hidden")
    assert completion.converged_ranks == schedule.steps[0].participants
    assert completion.value == "all_reduce:hidden"
    assert calls == [("all_reduce", "hidden", "handle/tp", "hidden_states")]
