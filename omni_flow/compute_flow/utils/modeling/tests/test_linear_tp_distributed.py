"""Explicit layer partitions retain their owner's actual TP collectives."""
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F


def _check_partition(rank, rendezvous):
    from omni_flow.compute_flow.utils.modeling import (
        ColumnParallelLinear, RowParallelLinear, TensorParallelContext,
        load_parameter,
    )

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        context = TensorParallelContext.from_torch_distributed(dist.group.WORLD)
        inputs = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 7
        weight = torch.arange(32, dtype=torch.float32).reshape(8, 4) / 11
        bias = torch.arange(8, dtype=torch.float32) / 13
        column = ColumnParallelLinear(4, 8, context=context,
                                      output_parts=(4, 4), gather_output=True)
        load_parameter(column.weight, weight)
        load_parameter(column.bias, bias)
        torch.testing.assert_close(column(inputs), F.linear(inputs, weight, bias))

        row = RowParallelLinear(4, 8, context=context,
                                input_is_parallel=False, reduce_results=True)
        load_parameter(row.weight, weight)
        load_parameter(row.bias, bias)
        torch.testing.assert_close(row(inputs), F.linear(inputs, weight, bias))
    finally:
        dist.destroy_process_group()


def test_explicit_tp_partitions_match_unsharded_linear_without_srt_groups():
    with tempfile.TemporaryDirectory(prefix="omni-linear-tp-") as directory:
        rendezvous = (Path(directory) / "rendezvous").as_uri()
        mp.spawn(_check_partition, args=(rendezvous,), nprocs=2, join=True)
