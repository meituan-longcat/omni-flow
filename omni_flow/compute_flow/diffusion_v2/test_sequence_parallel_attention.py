from __future__ import annotations

import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.diffusion_v2.parallel.contracts import (
    ParallelContractError,
)
from omni_flow.compute_flow.diffusion_v2.parallel.sp import (
    sequence_parallel_attention,
)


def _worker(rank: int, init_path: str, output: object) -> None:
    import torch.distributed as dist

    from omni_flow.compute_flow.diffusion_v2.parallel.sp import (
        gather_sequence_shards,
        sequence_parallel_attention,
    )
    from omni_flow.compute_flow.utils.modeling.parallel import TensorParallelContext

    dist.init_process_group(
        "gloo", init_method=f"file://{init_path}", rank=rank, world_size=2
    )
    try:
        torch.manual_seed(123)
        query = torch.randn(1, 5, 4, 3)
        key = torch.randn(1, 5, 4, 3)
        value = torch.randn(1, 5, 4, 3)
        lengths = (3, 2)
        start = sum(lengths[:rank])
        stop = start + lengths[rank]
        partition = SimpleNamespace(
            start=start,
            end=stop,
            local_length=lengths[rank],
            padded_length=3,
            lengths=lengths,
        )
        context = TensorParallelContext(2, rank, dist.group.WORLD)
        results = {}
        for mode in ("ulysses", "ring"):
            local = sequence_parallel_attention(
                query[:, start:stop],
                key[:, start:stop],
                value[:, start:stop],
                mode=mode,
                partition=partition,
                context=context,
                sequence_lengths=(2, 3),
            )
            results[mode] = gather_sequence_shards(
                local, partition=partition, context=context
            )
        if rank == 0:
            documents = torch.tensor([0, 0, 1, 1, 1])
            mask = (documents[:, None] == documents[None, :])[None, None]
            reference = torch.nn.functional.scaled_dot_product_attention(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                attn_mask=mask,
            ).transpose(1, 2)
            output.put(
                tuple(
                    (mode, float((actual - reference).abs().max()))
                    for mode, actual in results.items()
                )
            )
    finally:
        dist.destroy_process_group()


def test_ulysses_and_ring_match_full_attention(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    output = context.Queue()
    init_path = str(tmp_path / "sp-init")
    processes = tuple(
        context.Process(target=_worker, args=(rank, init_path, output))
        for rank in range(2)
    )
    for process in processes:
        process.start()
    errors = dict(output.get(timeout=30))
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0
    assert errors["ulysses"] < 1e-5
    assert errors["ring"] < 1e-5


def test_sequence_parallel_attention_rejects_inconsistent_partition() -> None:
    tensor = torch.zeros((1, 2, 4, 3))
    partition = SimpleNamespace(
        start=0,
        end=2,
        local_length=2,
        padded_length=2,
        lengths=(2, 1),
    )
    context = SimpleNamespace(enabled=True, world_size=2, rank=0)

    with pytest.raises(ParallelContractError, match="exactly cover"):
        sequence_parallel_attention(
            tensor,
            tensor,
            tensor,
            mode="all_gather",
            partition=partition,
            context=context,
            sequence_lengths=(4,),
        )
