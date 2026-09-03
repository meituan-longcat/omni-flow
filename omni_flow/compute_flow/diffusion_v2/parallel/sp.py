# SPDX-License-Identifier: Apache-2.0
"""Shared sequence-parallel attention implementations.

The public tensor convention is ``[batch, local_sequence, heads, head_dim]``.
Ulysses exchanges head shards for complete sequences. Ring keeps local query
and streams K/V shards through an online-softmax accumulator. Both return the
local sequence shard; callers choose whether the following layer is sharded or
replicated.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from .contracts import ParallelContractError, ShardRange
from .tp import shard_tensor


class SequenceParallelMode(str, Enum):
    ULYSSES = "ulysses"
    RING = "ring"
    ALL_GATHER = "all_gather"


def normalize_sp_mode(value: object) -> SequenceParallelMode:
    if isinstance(value, SequenceParallelMode):
        return value
    try:
        return SequenceParallelMode(str(value).strip().lower())
    except ValueError as exc:
        choices = ", ".join(item.value for item in SequenceParallelMode)
        raise ParallelContractError(
            f"sequence_parallel_mode must be one of: {choices}"
        ) from exc


def shard_sequence(tensor: object, shard: ShardRange, *, sequence_axis: int):
    return shard_tensor(tensor, shard, axis=sequence_axis)


def unpad_gathered_sequence(tensor: object, shard: ShardRange, *, sequence_axis: int):
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ParallelContractError("SP reference unpadding requires PyTorch") from exc
    if not isinstance(tensor, torch.Tensor):
        raise ParallelContractError("tensor must be a PyTorch tensor")
    if not isinstance(shard, ShardRange):
        raise ParallelContractError("shard must be ShardRange")
    if (
        isinstance(sequence_axis, bool)
        or not isinstance(sequence_axis, int)
        or not -tensor.ndim <= sequence_axis < tensor.ndim
    ):
        raise ParallelContractError("sequence_axis is outside tensor rank")
    sequence_axis %= tensor.ndim
    if tensor.shape[sequence_axis] != shard.padded_size:
        raise ParallelContractError("gathered sequence does not match padded_size")
    return tensor.narrow(sequence_axis, 0, shard.original_size)


def _require_tensors(query: Any, key: Any, value: Any) -> None:
    import torch

    if not all(
        isinstance(item, torch.Tensor) and item.ndim == 4
        for item in (query, key, value)
    ):
        raise ParallelContractError(
            "SP attention requires rank-4 PyTorch Q/K/V tensors"
        )
    if query.shape != key.shape or query.shape != value.shape:
        raise ParallelContractError("SP attention Q/K/V shapes must match")


def _validate_attention_contract(
    query: Any,
    key: Any,
    value: Any,
    *,
    partition: Any,
    context: Any,
    sequence_lengths: tuple[int, ...],
) -> None:
    _require_tensors(query, key, value)
    world_size = getattr(context, "world_size", None)
    rank = getattr(context, "rank", None)
    if (
        not bool(getattr(context, "enabled", False))
        or isinstance(world_size, bool)
        or not isinstance(world_size, int)
        or world_size < 2
        or isinstance(rank, bool)
        or not isinstance(rank, int)
        or not 0 <= rank < world_size
    ):
        raise ParallelContractError(
            "SP attention requires an enabled multi-rank process-group context"
        )
    lengths = tuple(getattr(partition, "lengths", ()))
    if len(lengths) != world_size or any(
        isinstance(length, bool) or not isinstance(length, int) or length <= 0
        for length in lengths
    ):
        raise ParallelContractError(
            "SP partition lengths must contain one positive integer per rank"
        )
    local_length = int(query.shape[1])
    start = sum(lengths[:rank])
    if (
        getattr(partition, "local_length", None) != local_length
        or lengths[rank] != local_length
        or getattr(partition, "start", None) != start
        or getattr(partition, "end", None) != start + local_length
        or getattr(partition, "padded_length", None) != max(lengths)
    ):
        raise ParallelContractError(
            "SP partition metadata does not match the local sequence shard"
        )
    document_lengths = tuple(sequence_lengths)
    if (
        not document_lengths
        or any(
            isinstance(length, bool) or not isinstance(length, int) or length <= 0
            for length in document_lengths
        )
        or sum(document_lengths) != sum(lengths)
    ):
        raise ParallelContractError(
            "sequence_lengths must exactly cover the global SP sequence"
        )


def _pad_sequence(value: Any, padded_length: int):
    import torch.nn.functional as F

    if value.shape[1] > padded_length:
        raise ParallelContractError("local sequence exceeds the SP padded length")
    return F.pad(value, (0, 0, 0, 0, 0, padded_length - value.shape[1]))


def _document_ids(sequence_lengths: tuple[int, ...], *, device: Any):
    import torch

    if not sequence_lengths or any(length <= 0 for length in sequence_lengths):
        raise ParallelContractError(
            "sequence_lengths must contain positive document lengths"
        )
    return torch.repeat_interleave(
        torch.arange(len(sequence_lengths), device=device, dtype=torch.long),
        torch.tensor(sequence_lengths, device=device, dtype=torch.long),
    )


def gather_sequence_shards(value: Any, *, partition: Any, context: Any):
    if not context.enabled:
        return value
    import torch
    import torch.distributed as dist

    padded = _pad_sequence(value, int(partition.padded_length))
    parts = [torch.empty_like(padded) for _ in range(context.world_size)]
    dist.all_gather(parts, padded.contiguous(), group=context.process_group)
    return torch.cat(
        tuple(item[:, :length] for item, length in zip(parts, partition.lengths)), dim=1
    )


def all_gather_kv_attention(
    query: Any,
    key: Any,
    value: Any,
    *,
    partition: Any,
    context: Any,
    sequence_lengths: tuple[int, ...],
):
    _validate_attention_contract(
        query,
        key,
        value,
        partition=partition,
        context=context,
        sequence_lengths=sequence_lengths,
    )
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    padded = int(partition.padded_length)
    combined = torch.stack((key, value), dim=0)
    combined = F.pad(combined, (0, 0, 0, 0, 0, padded - key.shape[1]))
    parts = [torch.empty_like(combined) for _ in range(context.world_size)]
    dist.all_gather(parts, combined.contiguous(), group=context.process_group)
    gathered = torch.cat(
        tuple(item[:, :, :length] for item, length in zip(parts, partition.lengths)),
        dim=2,
    )
    key, value = gathered[0], gathered[1]
    documents = _document_ids(sequence_lengths, device=query.device)
    mask = (documents[partition.start : partition.end, None] == documents[None, :])[
        None, None
    ]
    return F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=False,
    ).transpose(1, 2)


def _all_to_all(value: Any, context: Any):
    import torch
    import torch.distributed as dist

    output = torch.empty_like(value)
    dist.all_to_all_single(output, value.contiguous(), group=context.process_group)
    return output


def ulysses_attention(
    query: Any,
    key: Any,
    value: Any,
    *,
    partition: Any,
    context: Any,
    sequence_lengths: tuple[int, ...],
):
    _validate_attention_contract(
        query,
        key,
        value,
        partition=partition,
        context=context,
        sequence_lengths=sequence_lengths,
    )
    import torch
    import torch.nn.functional as F

    world = int(context.world_size)
    heads = int(query.shape[2])
    if heads % world:
        raise ParallelContractError(
            f"Ulysses requires local heads ({heads}) divisible by SP size ({world})"
        )
    padded = int(partition.padded_length)
    local_valid = int(partition.local_length)
    head_shard = heads // world

    def scatter_heads(item: Any):
        item = _pad_sequence(item, padded)
        outbound = (
            item.reshape(item.shape[0], padded, world, head_shard, item.shape[3])
            .permute(2, 0, 1, 3, 4)
            .contiguous()
        )
        inbound = _all_to_all(outbound, context)
        return inbound.permute(1, 0, 2, 3, 4).reshape(
            item.shape[0], world * padded, head_shard, item.shape[3]
        )

    q_global, k_global, v_global = (scatter_heads(item) for item in (query, key, value))
    documents = _document_ids(sequence_lengths, device=query.device)
    padded_documents = []
    offset = 0
    for length in partition.lengths:
        local = documents[offset : offset + length]
        padded_documents.append(F.pad(local, (0, padded - length), value=-1))
        offset += length
    document_ids = torch.cat(padded_documents)
    valid = document_ids >= 0
    mask = (
        (document_ids[:, None] == document_ids[None, :])
        & valid[:, None]
        & valid[None, :]
    )
    attended = F.scaled_dot_product_attention(
        q_global.transpose(1, 2),
        k_global.transpose(1, 2),
        v_global.transpose(1, 2),
        attn_mask=mask[None, None],
        dropout_p=0.0,
        is_causal=False,
    ).transpose(1, 2)
    outbound = (
        attended.reshape(
            attended.shape[0], world, padded, head_shard, attended.shape[3]
        )
        .permute(1, 0, 2, 3, 4)
        .contiguous()
    )
    inbound = _all_to_all(outbound, context)
    local = inbound.permute(1, 2, 0, 3, 4).reshape(
        attended.shape[0], padded, heads, attended.shape[3]
    )
    return local[:, :local_valid]


def _ring_exchange(value: Any, context: Any):
    import torch
    import torch.distributed as dist

    ranks = dist.get_process_group_ranks(context.process_group)
    next_rank = ranks[(context.rank + 1) % context.world_size]
    previous_rank = ranks[(context.rank - 1) % context.world_size]
    received = torch.empty_like(value)
    operations = [
        dist.P2POp(dist.isend, value.contiguous(), next_rank, context.process_group),
        dist.P2POp(dist.irecv, received, previous_rank, context.process_group),
    ]
    for request in dist.batch_isend_irecv(operations):
        request.wait()
    return received


def ring_attention(
    query: Any,
    key: Any,
    value: Any,
    *,
    partition: Any,
    context: Any,
    sequence_lengths: tuple[int, ...],
):
    _validate_attention_contract(
        query,
        key,
        value,
        partition=partition,
        context=context,
        sequence_lengths=sequence_lengths,
    )
    import torch
    import torch.nn.functional as F

    padded = int(partition.padded_length)
    local_valid = int(partition.local_length)
    query = _pad_sequence(query, padded)
    current_key = _pad_sequence(key, padded)
    current_value = _pad_sequence(value, padded)
    documents = _document_ids(sequence_lengths, device=query.device)
    local_documents = documents[partition.start : partition.end]
    current_documents = F.pad(local_documents, (0, padded - local_valid), value=-1)
    query_documents = current_documents
    scale = query.shape[-1] ** -0.5
    maximum = torch.full(
        (query.shape[0], query.shape[2], padded),
        -torch.inf,
        device=query.device,
        dtype=torch.float32,
    )
    denominator = torch.zeros_like(maximum)
    numerator = torch.zeros(
        (*maximum.shape, query.shape[-1]), device=query.device, dtype=torch.float32
    )
    for turn in range(context.world_size):
        scores = (
            torch.einsum("bqhd,bkhd->bhqk", query.float(), current_key.float()) * scale
        )
        allowed = (
            (query_documents[:, None] == current_documents[None, :])
            & (query_documents[:, None] >= 0)
            & (current_documents[None, :] >= 0)
        )
        scores = scores.masked_fill(~allowed[None, None], -torch.inf)
        block_max = scores.amax(dim=-1)
        new_max = torch.maximum(maximum, block_max)
        old_scale = torch.nan_to_num(torch.exp(maximum - new_max))
        probabilities = torch.nan_to_num(torch.exp(scores - new_max[..., None]))
        numerator = numerator * old_scale[..., None] + torch.einsum(
            "bhqk,bkhd->bhqd", probabilities, current_value.float()
        )
        denominator = denominator * old_scale + probabilities.sum(dim=-1)
        maximum = new_max
        if turn + 1 < context.world_size:
            current_key = _ring_exchange(current_key, context)
            current_value = _ring_exchange(current_value, context)
            current_documents = _ring_exchange(current_documents, context)
    result = (
        numerator / denominator.clamp_min(torch.finfo(torch.float32).tiny)[..., None]
    )
    return result.permute(0, 2, 1, 3).to(query.dtype)[:, :local_valid]


def sequence_parallel_attention(
    query: Any,
    key: Any,
    value: Any,
    *,
    mode: SequenceParallelMode | str,
    partition: Any,
    context: Any,
    sequence_lengths: tuple[int, ...],
):
    selected = normalize_sp_mode(mode)
    implementation = {
        SequenceParallelMode.ULYSSES: ulysses_attention,
        SequenceParallelMode.RING: ring_attention,
        SequenceParallelMode.ALL_GATHER: all_gather_kv_attention,
    }[selected]
    return implementation(
        query,
        key,
        value,
        partition=partition,
        context=context,
        sequence_lengths=sequence_lengths,
    )


__all__ = (
    "SequenceParallelMode",
    "all_gather_kv_attention",
    "gather_sequence_shards",
    "normalize_sp_mode",
    "ring_attention",
    "sequence_parallel_attention",
    "shard_sequence",
    "ulysses_attention",
    "unpad_gathered_sequence",
)
