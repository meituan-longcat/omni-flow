"""Pure contracts for per-codec-group TP permutation placement."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.data_flow.global_params_memory_pool.remote_reshard import (
    DescriptorError,
    PermutationPlacement,
    PermutationPlacementDecisionV1,
    PermutationPlacementReason,
    ShardDescriptorV1,
    build_remote_reshard_plan,
    choose_permutation_placement,
)


HEADS = tuple(f"h{index}" for index in range(8))


def _layout(heads, *, dtype=torch.float32) -> LayoutMeta:
    return LayoutMeta(
        sub_names_list=[["value", "key"], ["layer1", "layer0"]],
        page_size=4,
        mid_shape=(2,),
        slice_names_list=[list(heads)],
        post_shape=(4,),
        dtype=dtype,
        first_n_token_for_dummy_output=0,
        sliding_window_size=-1,
        device="cpu",
    )


def _plan(source_heads, target_heads, *, dtype=torch.float32):
    return build_remote_reshard_plan(
        source_shards=tuple(
            ShardDescriptorV1.from_layout_meta(
                f"source-{index}", _layout(heads, dtype=dtype)
            )
            for index, heads in enumerate(source_heads)
        ),
        target_shards=tuple(
            ShardDescriptorV1.from_layout_meta(
                f"target-{index}", _layout(heads, dtype=dtype)
            )
            for index, heads in enumerate(target_heads)
        ),
    )


def _same_peer(plan):
    return {
        shard.endpoint_id: ("10.0.0.1", 18000)
        for shard in plan.source_shards
    }


def test_tp1_to_n_selects_sender_when_one_peer_has_larger_atom_coverage() -> None:
    plan = _plan(
        [HEADS],
        [HEADS[:4], HEADS[4:]],
    )

    decision = choose_permutation_placement(
        plan, source_endpoint_peers=_same_peer(plan)
    )

    assert plan.source_tp_degree == 1
    assert plan.target_tp_degree == 2
    assert decision.placement is PermutationPlacement.SENDER
    assert (
        decision.reason
        is PermutationPlacementReason.SOURCE_LARGER_SINGLE_PEER
    )
    # Four sub-name combinations times eight slice labels.
    assert decision.total_atoms == 32
    assert decision.source_max_atoms == 32
    assert decision.target_max_atoms == 16
    assert decision.source_peer_count == 1
    assert decision.selected_source_peer == "10.0.0.1:18000"


def test_tp2_to_4_selects_sender_only_when_all_sources_share_one_peer() -> None:
    plan = _plan(
        [HEADS[:4], HEADS[4:]],
        [HEADS[:2], HEADS[2:4], HEADS[4:6], HEADS[6:]],
    )

    same_peer = choose_permutation_placement(
        plan, source_endpoint_peers=_same_peer(plan)
    )
    multi_peer = choose_permutation_placement(
        plan,
        source_endpoint_peers={
            "source-0": ("10.0.0.1", 18000),
            "source-1": ("10.0.0.2", 18000),
        },
    )

    assert (plan.source_tp_degree, plan.target_tp_degree) == (2, 4)
    assert same_peer.placement is PermutationPlacement.SENDER
    assert same_peer.source_max_atoms == 16
    assert same_peer.target_max_atoms == 8
    assert multi_peer.placement is PermutationPlacement.RECEIVER
    assert (
        multi_peer.reason
        is PermutationPlacementReason.MULTI_PEER_SOURCE
    )
    assert multi_peer.source_peer_count == 2
    assert multi_peer.selected_source_peer == ""


def test_tp_n_to_1_and_equal_reorder_remain_receiver_side() -> None:
    gather = _plan(
        [HEADS[:4], HEADS[4:]],
        [HEADS],
    )
    reorder = _plan(
        [HEADS[:4], HEADS[4:]],
        [tuple(reversed(HEADS[:4])), tuple(reversed(HEADS[4:]))],
    )

    gather_decision = choose_permutation_placement(
        gather, source_endpoint_peers=_same_peer(gather)
    )
    reorder_decision = choose_permutation_placement(
        reorder, source_endpoint_peers=_same_peer(reorder)
    )

    assert gather_decision.placement is PermutationPlacement.RECEIVER
    assert gather_decision.reason is PermutationPlacementReason.TARGET_LARGER
    assert reorder.requires_reshard is True
    assert reorder_decision.placement is PermutationPlacement.RECEIVER
    assert (
        reorder_decision.reason
        is PermutationPlacementReason.EQUAL_COVERAGE_RECEIVER
    )


def test_missing_selected_source_peer_falls_back_to_receiver() -> None:
    plan = _plan([HEADS], [HEADS[:4], HEADS[4:]])

    decision = choose_permutation_placement(
        plan, source_endpoint_peers={}
    )

    assert decision.placement is PermutationPlacement.RECEIVER
    assert (
        decision.reason
        is PermutationPlacementReason.UNKNOWN_SOURCE_PEER
    )
    assert decision.source_peer_count == 0
    assert decision.selected_source_peer == ""


def test_exact_semantic_layout_keeps_direct_path_without_peer_lookup() -> None:
    plan = _plan([HEADS], [HEADS])

    decision = choose_permutation_placement(
        plan,
        # An invalid value must remain irrelevant for the exact direct path.
        source_endpoint_peers={"source-0": object()},
    )

    assert plan.requires_reshard is False
    assert decision.placement is PermutationPlacement.DIRECT
    assert decision.reason is PermutationPlacementReason.EXACT_DIRECT
    assert decision.wire_codec == PermutationPlacementDecisionV1.DIRECT_CODEC


def test_each_codec_group_receives_an_independent_stable_decision() -> None:
    float_plan = _plan(
        [HEADS], [HEADS[:4], HEADS[4:]], dtype=torch.float32
    )
    int_plan = _plan(
        [HEADS[:4], HEADS[4:]], [HEADS], dtype=torch.int32
    )

    float_decision = choose_permutation_placement(
        float_plan, source_endpoint_peers=_same_peer(float_plan)
    )
    int_decision = choose_permutation_placement(
        int_plan, source_endpoint_peers=_same_peer(int_plan)
    )

    assert float_decision.placement is PermutationPlacement.SENDER
    assert int_decision.placement is PermutationPlacement.RECEIVER
    assert float_decision.codec_group_id != int_decision.codec_group_id
    assert choose_permutation_placement(
        float_plan, source_endpoint_peers=_same_peer(float_plan)
    ).codec_group_id == float_decision.codec_group_id


def test_placement_wire_round_trip_is_strict_and_fail_closed() -> None:
    plan = _plan([HEADS], [HEADS[:4], HEADS[4:]])
    decision = choose_permutation_placement(
        plan, source_endpoint_peers=_same_peer(plan)
    )
    wire = decision.to_wire()

    assert PermutationPlacementDecisionV1.from_wire(wire) == decision

    missing = deepcopy(wire)
    missing.pop("placement")
    with pytest.raises(DescriptorError, match="missing=.*placement"):
        PermutationPlacementDecisionV1.from_wire(missing)

    unknown = {**wire, "sender_slot": 7}
    with pytest.raises(DescriptorError, match="unknown=.*sender_slot"):
        PermutationPlacementDecisionV1.from_wire(unknown)

    stale = {**wire, "version": 0}
    with pytest.raises(DescriptorError, match="unsupported.*version"):
        PermutationPlacementDecisionV1.from_wire(stale)

    inconsistent = {
        **wire,
        "source_peer_count": 0,
        "selected_source_peer": "",
    }
    with pytest.raises(DescriptorError, match="requires one selected"):
        PermutationPlacementDecisionV1.from_wire(inconsistent)

    wrong_codec = {**wire, "wire_codec": "DIRECT_COPY_V1"}
    with pytest.raises(DescriptorError, match="requires wire_codec"):
        PermutationPlacementDecisionV1.from_wire(wrong_codec)
