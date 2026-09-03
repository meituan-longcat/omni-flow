"""CPU stress contracts for the remote-copy TP mode matrix.

The executable benchmark may use CUDA/RDMA, while this suite keeps the same
semantic matrix runnable in presubmit.  It catches label/index permutation
regressions and fixed-staging lease leaks under concurrent mode execution.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading

import torch

from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta
from omni_flow.data_flow.global_params_memory_pool.remote_reshard import (
    CodecDescriptorV1,
    ShardTensorKeyV1,
    execute_cpu_reshard,
    plan_from_layout_metas,
)
from omni_flow.data_flow.global_params_memory_pool.remote_staging_buffer import (
    RemoteStagingBufferPool,
)


_SUB = ("kv",)
_HEADS = tuple(f"h{index}" for index in range(8))
_MODES = (
    (1, 1),
    (1, 2),
    (2, 1),
    (2, 2),
    (2, 4),
    (4, 2),
)


def _layout(heads: tuple[str, ...]) -> LayoutMeta:
    return LayoutMeta(
        sub_names_list=[["kv"]],
        page_size=2,
        mid_shape=(1,),
        slice_names_list=[list(heads)],
        post_shape=(2,),
        dtype=torch.float32,
        first_n_token_for_dummy_output=0,
        sliding_window_size=-1,
        device="cpu",
    )


def _partition(
    degree: int,
    *,
    prefix: str,
    rotate: int,
) -> dict[str, LayoutMeta]:
    # Round-robin ownership plus a per-shard reversal makes local physical
    # indices differ between both sides without changing semantic coverage.
    ordered = _HEADS[rotate:] + _HEADS[:rotate]
    return {
        f"{prefix}-{rank}": _layout(tuple(reversed(ordered[rank::degree])))
        for rank in range(degree)
    }


def _semantic_block(label: str) -> torch.Tensor:
    head = int(label.removeprefix("h"))
    return (
        torch.arange(4, dtype=torch.float32).reshape(2, 1, 2)
        + head * 1000
    )


def _source_tensor(layout: LayoutMeta) -> torch.Tensor:
    codec = CodecDescriptorV1.l1_from_layout_meta(layout)
    tensor = torch.empty(codec.physical_shape, dtype=codec.torch_dtype)
    for index, label in enumerate(layout.slice_names_list[0]):
        tensor[:, :, index, :].copy_(_semantic_block(label))
    return tensor


def _exercise_mode(source_tp: int, target_tp: int, iterations: int) -> int:
    source = _partition(source_tp, prefix="src", rotate=1)
    target = _partition(target_tp, prefix="dst", rotate=3)
    plan = plan_from_layout_metas(
        source_layouts=source,
        target_layouts=target,
    )
    tensors = {
        ShardTensorKeyV1(endpoint, _SUB): _source_tensor(layout)
        for endpoint, layout in source.items()
    }
    checks = 0
    for _ in range(iterations):
        result = execute_cpu_reshard(plan, tensors)
        for endpoint, layout in target.items():
            output = result.destinations[ShardTensorKeyV1(endpoint, _SUB)]
            for index, label in enumerate(layout.slice_names_list[0]):
                torch.testing.assert_close(
                    output[:, :, index, :], _semantic_block(label)
                )
                checks += 1
    return checks


def test_all_remote_tp_modes_preserve_semantics_when_run_concurrently() -> None:
    """TP scatter/gather/reorder modes can be stressed at the same time."""

    iterations = 12
    with ThreadPoolExecutor(max_workers=len(_MODES)) as executor:
        futures = {
            mode: executor.submit(_exercise_mode, *mode, iterations)
            for mode in _MODES
        }
        checks = {
            mode: future.result(timeout=15) for mode, future in futures.items()
        }

    assert set(checks) == set(_MODES)
    assert all(count == len(_HEADS) * iterations for count in checks.values())


def test_concurrent_tp_waves_release_every_fixed_staging_chunk() -> None:
    """All mode workers reuse one bounded arena without leaking a lease."""

    chunk_bytes = 4096
    pool = RemoteStagingBufferPool(
        total_bytes=12 * chunk_bytes,
        chunk_bytes=chunk_bytes,
        devices=["cpu"],
    )
    waves = 10
    rendezvous = threading.Barrier(len(_MODES))

    def worker(mode: tuple[int, int]) -> int:
        source_tp, target_tp = mode
        # Gathering modes exercise a two-chunk lease; the remaining modes use
        # one.  Twelve chunks allow an entire six-mode wave to coexist.
        nbytes = (2 if source_tp > target_tp else 1) * chunk_bytes
        completed = 0
        for _ in range(waves):
            lease = pool.reserve(nbytes, device="cpu", timeout=1)
            try:
                pool.mark_inflight(lease, kind="rdma")
                pool.mark_inflight(lease, kind="cuda")
                rendezvous.wait(timeout=2)
                pool.complete_inflight(lease, kind="rdma")
                pool.complete_inflight(lease, kind="cuda")
                completed += 1
            finally:
                if not lease.inflight_kinds:
                    pool.release(lease)
        return completed

    try:
        with ThreadPoolExecutor(max_workers=len(_MODES)) as executor:
            futures = [executor.submit(worker, mode) for mode in _MODES]
            assert [future.result(timeout=20) for future in futures] == [
                waves
            ] * len(_MODES)

        snapshot = pool.snapshot()["devices"]["cpu"]
        assert snapshot == {
            "total_chunks": 12,
            "free_chunks": 12,
            "leased_chunks": 0,
            "quarantined_chunks": 0,
        }
    finally:
        try:
            rendezvous.abort()
        except threading.BrokenBarrierError:
            pass
        pool.close()
