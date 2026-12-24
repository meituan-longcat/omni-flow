# SPDX-License-Identifier: Apache-2.0
"""Tests for public rank-convergent request controls."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
import multiprocessing
from pathlib import Path

import pytest

from ..runtime.distributed import (
    DistributedConvergenceError,
    RankConvergentAbortVector,
)


def test_abort_vector_coalesces_rows_and_removes_aborted_row() -> None:
    flags = {"b": True}
    reductions: list[tuple[bool, ...]] = []
    lock = threading.Lock()

    def reduce(values: tuple[bool, ...]) -> tuple[bool, ...]:
        with lock:
            reductions.append(values)
        return values

    vector = RankConvergentAbortVector(
        ("a", "b", "c"),
        read_flag=lambda request_id: flags.get(request_id, False),
        reduce_flags=reduce,
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = tuple(pool.map(vector.requested, range(3)))
    assert first == (False, True, False)

    flags.clear()
    with ThreadPoolExecutor(max_workers=2) as pool:
        second = tuple(pool.map(vector.requested, (0, 2)))
    assert second == (False, False)
    assert reductions == [(False, True, False), (False, False, False)]


def test_abort_vector_propagates_reducer_failure_to_every_row() -> None:
    vector = RankConvergentAbortVector(
        ("a", "b"),
        read_flag=lambda _request_id: False,
        reduce_flags=lambda _values: (_ for _ in ()).throw(ValueError("collective")),
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = tuple(pool.submit(vector.requested, index) for index in range(2))
    for future in futures:
        with pytest.raises(DistributedConvergenceError, match="collective failed"):
            future.result()

def _abort_vector_worker(
    rank: int,
    init_path: str,
    output: multiprocessing.Queue,
) -> None:
    import torch
    import torch.distributed as dist

    from omni_flow.compute_flow.diffusion.runtime.distributed import (
        RankConvergentAbortVector,
        torch_max_reduce_abort_flags,
    )

    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_path}",
        rank=rank,
        world_size=2,
    )
    try:
        flags = {"a": False, "b": False}
        coordinator = RankConvergentAbortVector(
            ("a", "b"),
            read_flag=lambda request_id: flags[request_id],
            reduce_flags=lambda values: torch_max_reduce_abort_flags(
                values, device=torch.device("cpu")
            ),
        )
        observed = []
        active = [0, 1]
        for step in range(3):
            if rank == 0 and step == 1:
                flags["b"] = True
            dist.barrier()
            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                results = tuple(
                    pool.submit(coordinator.requested, index) for index in active
                )
                values = tuple(item.result(timeout=5) for item in results)
            observed.append(tuple(zip(active, values)))
            active = [index for index, aborted in zip(active, values) if not aborted]
        output.put((rank, tuple(observed)))
    finally:
        dist.destroy_process_group()


def test_distributed_abort_vector_removes_same_row_on_every_rank(
    tmp_path: Path,
) -> None:
    context = multiprocessing.get_context("spawn")
    output = context.Queue()
    init_path = str(tmp_path / "abort-vector-init")
    processes = tuple(
        context.Process(target=_abort_vector_worker, args=(rank, init_path, output))
        for rank in range(2)
    )
    for process in processes:
        process.start()
    results = tuple(output.get(timeout=30) for _ in processes)
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0
    assert results[0][1] == results[1][1]
    assert results[0][1] == (
        ((0, False), (1, False)),
        ((0, False), (1, True)),
        ((0, False),),
    )
