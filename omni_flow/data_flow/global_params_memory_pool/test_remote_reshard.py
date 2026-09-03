"""CPU-only contracts for semantic remote TP resharding."""

import itertools
from typing import Dict, Iterable, Mapping, Tuple

import pytest
import torch

from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.data_flow.global_params_memory_pool.remote_reshard import (
    CodecDescriptorV1,
    CoverageGapError,
    CoverageOverlapError,
    LogicalAtomV1,
    ReplicaUnavailableError,
    ReshardBatchPreparationError,
    ShardTensorKeyV1,
    TensorCodec,
    bind_canonical_buffer,
    execute_cpu_reshard,
    execute_reshard_batch,
    plan_from_layout_metas,
)


SUB = ("kv",)
TOKENS = 3
MID = (2,)
POST = (2,)


def _layout(heads: Iterable[str], *, device: str = "cpu") -> LayoutMeta:
    return LayoutMeta(
        sub_names_list=[[SUB[0]]],
        page_size=TOKENS,
        mid_shape=MID,
        slice_names_list=[list(heads)],
        post_shape=POST,
        dtype=torch.float32,
        first_n_token_for_dummy_output=0,
        sliding_window_size=-1,
        device=device,
    )


def _head_number(label: str) -> int:
    return int(label.removeprefix("h"))


def _semantic_block(label: str, *, bias: float = 0.0) -> torch.Tensor:
    values = torch.arange(
        TOKENS * MID[0] * POST[0], dtype=torch.float32
    ).reshape(TOKENS, *MID, *POST)
    return values + float(_head_number(label) * 1000) + bias


def _tensor(layout: LayoutMeta, *, bias: float = 0.0) -> torch.Tensor:
    codec = CodecDescriptorV1.l1_from_layout_meta(layout)
    tensor = torch.empty(codec.physical_shape, dtype=codec.torch_dtype)
    for index, label in enumerate(layout.slice_names_list[0]):
        tensor[:, :, index, :].copy_(_semantic_block(label, bias=bias))
    return tensor


def _source_tensors(
    layouts: Mapping[str, LayoutMeta], *, biases: Mapping[str, float] = None,
) -> Dict[ShardTensorKeyV1, torch.Tensor]:
    biases = biases or {}
    return {
        ShardTensorKeyV1(endpoint_id, SUB): _tensor(
            layout, bias=float(biases.get(endpoint_id, 0.0))
        )
        for endpoint_id, layout in layouts.items()
    }


def _assert_semantic_tensor(
    tensor: torch.Tensor,
    layout: LayoutMeta,
    *,
    bias: float = 0.0,
) -> None:
    for index, label in enumerate(layout.slice_names_list[0]):
        torch.testing.assert_close(
            tensor[:, :, index, :], _semantic_block(label, bias=bias)
        )


def _multi_sub_layout(
    heads: Iterable[str],
    *,
    sub_axes: Iterable[Iterable[str]],
) -> LayoutMeta:
    return LayoutMeta(
        sub_names_list=[list(axis) for axis in sub_axes],
        page_size=TOKENS,
        mid_shape=MID,
        slice_names_list=[list(heads)],
        post_shape=POST,
        dtype=torch.float32,
        first_n_token_for_dummy_output=0,
        sliding_window_size=-1,
        device="cpu",
    )


def _multi_sub_semantic_block(
    sub_labels: Tuple[str, ...], head_label: str,
) -> torch.Tensor:
    values = torch.arange(
        TOKENS * MID[0] * POST[0], dtype=torch.float32
    ).reshape(TOKENS, *MID, *POST)
    sub_offset = sum(
        (index + 1) * ord(char)
        for index, char in enumerate("/".join(sub_labels))
    )
    return values + float(sub_offset * 10 + _head_number(head_label) * 1000)


def _multi_sub_tensor(
    layout: LayoutMeta, sub_labels: Tuple[str, ...],
) -> torch.Tensor:
    codec = CodecDescriptorV1.l1_from_layout_meta(layout)
    tensor = torch.empty(codec.physical_shape, dtype=codec.torch_dtype)
    for index, head_label in enumerate(layout.slice_names_list[0]):
        tensor[:, :, index, :].copy_(
            _multi_sub_semantic_block(sub_labels, head_label)
        )
    return tensor


def _multi_sub_source_tensors(
    layouts: Mapping[str, LayoutMeta],
) -> Dict[ShardTensorKeyV1, torch.Tensor]:
    return {
        ShardTensorKeyV1(endpoint_id, tuple(sub_labels)): _multi_sub_tensor(
            layout, tuple(sub_labels)
        )
        for endpoint_id, layout in layouts.items()
        for sub_labels in itertools.product(*layout.sub_names_list)
    }


def _assert_multi_sub_tensor(
    tensor: torch.Tensor,
    layout: LayoutMeta,
    sub_labels: Tuple[str, ...],
) -> None:
    for index, head_label in enumerate(layout.slice_names_list[0]):
        torch.testing.assert_close(
            tensor[:, :, index, :],
            _multi_sub_semantic_block(sub_labels, head_label),
        )


def test_tp1_to_tp2_uses_labels_not_registration_or_local_index() -> None:
    source = {"src-all": _layout(["h2", "h0", "h3", "h1"])}
    target = {
        # Deliberately reverse endpoint order and use non-contiguous partitions.
        "dst-b": _layout(["h3", "h1"]),
        "dst-a": _layout(["h0", "h2"]),
    }
    plan = plan_from_layout_metas(source_layouts=source, target_layouts=target)

    assert plan.source_tp_degree == 1
    assert plan.target_tp_degree == 2
    assert plan.requires_reshard
    result = execute_cpu_reshard(plan, _source_tensors(source))

    for endpoint_id, layout in target.items():
        _assert_semantic_tensor(
            result.destinations[ShardTensorKeyV1(endpoint_id, SUB)], layout
        )
    assert plan.canonical_components[0].codec.codec is TensorCodec.UNIVERSAL_V1
    assert plan.canonical_components[0].codec.physical_shape == (
        4, 1, MID[0], TOKENS, POST[0]
    )


def test_tp2_to_tp1_gathers_disjoint_source_coverage() -> None:
    source = {
        "src-high": _layout(["h3", "h1"]),
        "src-low": _layout(["h0", "h2"]),
    }
    target = {"dst-all": _layout(["h1", "h2", "h0", "h3"])}
    plan = plan_from_layout_metas(source_layouts=source, target_layouts=target)

    assert plan.source_tp_degree == 2
    assert plan.target_tp_degree == 1
    result = execute_cpu_reshard(plan, _source_tensors(source))
    _assert_semantic_tensor(
        result.destinations[ShardTensorKeyV1("dst-all", SUB)], target["dst-all"]
    )


def test_same_tp_reorders_shards_and_labels_semantically() -> None:
    source = {
        "src-0": _layout(["h0", "h1"]),
        "src-1": _layout(["h2", "h3"]),
    }
    target = {
        "dst-1": _layout(["h3", "h2"]),
        "dst-0": _layout(["h1", "h0"]),
    }
    plan = plan_from_layout_metas(source_layouts=source, target_layouts=target)

    assert plan.source_tp_degree == plan.target_tp_degree == 2
    assert plan.requires_reshard
    result = execute_cpu_reshard(plan, _source_tensors(source))
    for endpoint_id, layout in target.items():
        _assert_semantic_tensor(
            result.destinations[ShardTensorKeyV1(endpoint_id, SUB)], layout
        )


@pytest.mark.parametrize(
    "reverse_direction", [False, True], ids=("tp1-to-tp2", "tp2-to-tp1")
)
def test_tp_reshard_permutes_multi_sub_blocks_and_head_atoms(
    reverse_direction: bool,
) -> None:
    """Sub blocks and their non-trivial inner TP blocks both use labels."""

    full = {
        "full": _multi_sub_layout(
            ["h2", "h0", "h3", "h1"],
            sub_axes=(("v", "k"), ("layer1", "layer0")),
        )
    }
    shards = {
        # Both sub-axis value order and endpoint/head order differ from full.
        "odd": _multi_sub_layout(
            ["h3", "h1"],
            sub_axes=(("k", "v"), ("layer0", "layer1")),
        ),
        "even": _multi_sub_layout(
            ["h0", "h2"],
            sub_axes=(("v", "k"), ("layer1", "layer0")),
        ),
    }
    source, target = (shards, full) if reverse_direction else (full, shards)
    plan = plan_from_layout_metas(source_layouts=source, target_layouts=target)

    assert plan.requires_reshard
    assert (plan.source_tp_degree, plan.target_tp_degree) == (
        (2, 1) if reverse_direction else (1, 2)
    )
    result = execute_cpu_reshard(plan, _multi_sub_source_tensors(source))

    for endpoint_id, layout in target.items():
        for sub_labels in itertools.product(*layout.sub_names_list):
            sub = tuple(sub_labels)
            _assert_multi_sub_tensor(
                result.destinations[ShardTensorKeyV1(endpoint_id, sub)],
                layout,
                sub,
            )


def test_requires_reshard_tracks_sub_axis_physical_permutation() -> None:
    source = {
        "src": _multi_sub_layout(
            ["h0", "h1"],
            sub_axes=(("v", "k"), ("layer1", "layer0")),
        )
    }
    target = {
        "dst": _multi_sub_layout(
            ["h0", "h1"],
            sub_axes=(("k", "v"), ("layer0", "layer1")),
        )
    }

    plan = plan_from_layout_metas(source_layouts=source, target_layouts=target)

    assert plan.requires_reshard
    result = execute_cpu_reshard(plan, _multi_sub_source_tensors(source))
    for sub_labels in itertools.product(*target["dst"].sub_names_list):
        sub = tuple(sub_labels)
        _assert_multi_sub_tensor(
            result.destinations[ShardTensorKeyV1("dst", sub)],
            target["dst"],
            sub,
        )


def test_replica_selection_is_explicit_and_not_sequence_rank() -> None:
    source = {
        "replica-a": _layout(["h0", "h1"], device="cpu:0"),
        "replica-b": _layout(["h0", "h1"], device="cpu:1"),
    }
    target = {"dst": _layout(["h1", "h0"])}
    plan = plan_from_layout_metas(
        source_layouts=source,
        target_layouts=target,
        preferred_source_endpoint_ids=("replica-b",),
    )

    assert plan.source_tp_degree == 1
    assert plan.replica_choices[0].selected == "replica-b"
    tensors = _source_tensors(
        source, biases={"replica-a": 10.0, "replica-b": 20.0}
    )
    result = execute_cpu_reshard(plan, tensors)
    _assert_semantic_tensor(
        result.destinations[ShardTensorKeyV1("dst", SUB)],
        target["dst"],
        bias=20.0,
    )

    with pytest.raises(ReplicaUnavailableError, match="no available source replica"):
        plan_from_layout_metas(
            source_layouts=source,
            target_layouts=target,
            available_source_endpoint_ids=set(),
        )


def test_coverage_gap_fails_before_tensor_execution() -> None:
    with pytest.raises(CoverageGapError, match="missing_source"):
        plan_from_layout_metas(
            source_layouts={"src": _layout(["h0", "h1"])},
            target_layouts={"dst": _layout(["h0", "h1", "h2"])},
        )


def test_partial_overlap_is_not_misclassified_as_replication() -> None:
    with pytest.raises(CoverageOverlapError, match="non-replica shards overlap"):
        plan_from_layout_metas(
            source_layouts={
                "src-a": _layout(["h0", "h1"]),
                "src-b": _layout(["h1", "h2"]),
            },
            target_layouts={"dst": _layout(["h0", "h1", "h2"])},
        )


def test_tp_roundtrip_and_external_canonical_buffer() -> None:
    full = {"full": _layout(["h3", "h0", "h2", "h1"])}
    halves = {
        "half-even": _layout(["h0", "h2"]),
        "half-odd": _layout(["h1", "h3"]),
    }
    split_plan = plan_from_layout_metas(
        source_layouts=full, target_layouts=halves
    )
    staging = torch.empty(split_plan.canonical_numel, dtype=torch.float32)
    views = bind_canonical_buffer(split_plan, staging)
    assert views[SUB].data_ptr() == staging.data_ptr()
    split = execute_cpu_reshard(
        split_plan, _source_tensors(full), canonical_buffer=staging
    )

    merge_plan = plan_from_layout_metas(
        source_layouts=halves,
        target_layouts={"restored": full["full"]},
    )
    merge_sources = {
        ShardTensorKeyV1(endpoint_id, SUB): split.destinations[
            ShardTensorKeyV1(endpoint_id, SUB)
        ]
        for endpoint_id in halves
    }
    merged = execute_cpu_reshard(merge_plan, merge_sources)
    torch.testing.assert_close(
        merged.destinations[ShardTensorKeyV1("restored", SUB)],
        _tensor(full["full"]),
    )


def test_execute_reshard_batch_preserves_each_page_semantics() -> None:
    source = {
        "src-high": _layout(["h3", "h1"]),
        "src-low": _layout(["h0", "h2"]),
    }
    target = {"dst": _layout(["h1", "h2", "h0", "h3"])}
    plan = plan_from_layout_metas(
        source_layouts=source, target_layouts=target
    )
    biases = (0.0, 100.0, 200.0)

    results = execute_reshard_batch(
        plans=(plan,) * len(biases),
        source_tensor_maps=tuple(
            _source_tensors(
                source,
                biases={endpoint_id: bias for endpoint_id in source},
            )
            for bias in biases
        ),
    )

    assert len(results) == len(biases)
    for result, bias in zip(results, biases):
        _assert_semantic_tensor(
            result.destinations[ShardTensorKeyV1("dst", SUB)],
            target["dst"],
            bias=bias,
        )


def test_execute_reshard_batch_preparation_failure_mutates_no_page() -> None:
    source = {
        "src-high": _layout(["h3", "h1"]),
        "src-low": _layout(["h0", "h2"]),
    }
    target = {"dst": _layout(["h1", "h2", "h0", "h3"])}
    plan = plan_from_layout_metas(
        source_layouts=source, target_layouts=target
    )
    good_sources = _source_tensors(source)
    bad_sources = dict(_source_tensors(source))
    bad_sources.pop(next(iter(bad_sources)))
    destination_key = ShardTensorKeyV1("dst", SUB)
    destinations = tuple(
        {destination_key: torch.zeros_like(_tensor(target["dst"]))}
        for _ in range(2)
    )

    with pytest.raises(ReshardBatchPreparationError):
        execute_reshard_batch(
            plans=(plan, plan),
            source_tensor_maps=(good_sources, bad_sources),
            destination_tensor_maps=destinations,
        )

    assert all(
        torch.count_nonzero(mapping[destination_key]).item() == 0
        for mapping in destinations
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_execute_reshard_batch_uses_foreach_for_cuda_pages(monkeypatch) -> None:
    source = {
        "src-high": _layout(["h3", "h1"], device="cuda:0"),
        "src-low": _layout(["h0", "h2"], device="cuda:0"),
    }
    target = {"dst": _layout(["h1", "h2", "h0", "h3"], device="cuda:0")}
    plan = plan_from_layout_metas(
        source_layouts=source, target_layouts=target
    )
    real_foreach_copy = torch._foreach_copy_
    batch_sizes = []

    def recording_foreach_copy(destinations, sources):
        batch_sizes.append(len(destinations))
        return real_foreach_copy(destinations, sources)

    monkeypatch.setattr(torch, "_foreach_copy_", recording_foreach_copy)
    pages = tuple(
        {
            key: tensor.cuda()
            for key, tensor in _source_tensors(
                source,
                biases={endpoint_id: bias for endpoint_id in source},
            ).items()
        }
        for bias in (0.0, 100.0, 200.0)
    )

    results = execute_reshard_batch(
        plans=(plan,) * len(pages),
        source_tensor_maps=pages,
    )

    # One foreach operator dispatch gathers all atoms from all pages and one
    # scatters them. PyTorch may still lower strided views to individual CUDA
    # copy kernels; this assertion covers grouping at the Python/operator edge.
    assert len(batch_sizes) == 2
    assert all(size > len(pages) for size in batch_sizes)
    for result, bias in zip(results, (0.0, 100.0, 200.0)):
        _assert_semantic_tensor(
            result.destinations[ShardTensorKeyV1("dst", SUB)].cpu(),
            _layout(["h1", "h2", "h0", "h3"]),
            bias=bias,
        )


def test_versioned_atom_and_codec_wire_roundtrip() -> None:
    atom = LogicalAtomV1(SUB, ("h7",))
    assert LogicalAtomV1.from_wire(atom.to_wire()) == atom

    l1 = CodecDescriptorV1.l1_from_layout_meta(_layout(["h7", "h3"]))
    assert CodecDescriptorV1.from_wire(l1.to_wire()) == l1
    universal = CodecDescriptorV1.universal_for_atoms(
        l1,
        (LogicalAtomV1(SUB, ("h3",)), LogicalAtomV1(SUB, ("h7",))),
    )
    assert CodecDescriptorV1.from_wire(universal.to_wire()) == universal
