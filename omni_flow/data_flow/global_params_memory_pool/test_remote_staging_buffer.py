"""CPU contracts for the bounded REMOTE_COPY_TO staging-buffer pool.

The pool owns fixed-address backing allocations.  A reservation leases
contiguous chunks from those allocations; it must never allocate ad-hoc tensor
storage on the transfer hot path.  Tests use CPU buffers so the ownership and
completion state machine remains runnable without CUDA or an RDMA engine.
"""

import time

import pytest
import torch

from omni_flow.data_flow.global_params_memory_pool.remote_staging_buffer import (
    RemoteStagingBufferPool,
)


_CHUNK_BYTES = 4096


def _pool(chunk_count: int) -> RemoteStagingBufferPool:
    return RemoteStagingBufferPool(
        total_bytes=chunk_count * _CHUNK_BYTES,
        chunk_bytes=_CHUNK_BYTES,
        devices=["cpu"],
    )


def test_reserve_uses_preallocated_fixed_address_contiguous_chunks(
    monkeypatch,
) -> None:
    """Reservation only slices backing memory and never allocates hot-path storage."""

    pool = _pool(4)

    def forbidden_hot_path_allocation(*_args, **_kwargs):
        raise AssertionError("reserve allocated tensor storage after pool creation")

    # Construction above is the only point allowed to allocate tensor storage.
    monkeypatch.setattr(torch, "empty", forbidden_hot_path_allocation)
    lease = None
    try:
        lease = pool.reserve(
            2 * _CHUNK_BYTES - 17,
            device="cpu",
            timeout=0,
        )
        chunk_indices = tuple(lease.chunk_indices)
        assert len(chunk_indices) == 2
        assert chunk_indices == tuple(range(chunk_indices[0], chunk_indices[0] + 2))
        assert lease.nbytes == 2 * _CHUNK_BYTES - 17
        assert lease.capacity_bytes == 2 * _CHUNK_BYTES
        assert lease.device == "cpu"
        assert lease.address == lease.buffer.data_ptr()
        assert lease.buffer.numel() >= lease.nbytes
    finally:
        if lease is not None:
            pool.release(lease)
        pool.close()


def test_reserve_times_out_without_capacity() -> None:
    """A bounded pool waits only for the caller's budget when every chunk is held."""

    pool = _pool(1)
    lease = pool.reserve(_CHUNK_BYTES, device="cpu", timeout=0)
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="staging.*capacity|capacity.*staging"):
            pool.reserve(1, device="cpu", timeout=0.05)
        elapsed = time.monotonic() - started
        assert elapsed >= 0.04
        assert elapsed < 1.0
    finally:
        pool.release(lease)
        pool.close()


def test_generation_rejects_stale_lease_after_same_address_is_reused() -> None:
    """A delayed completion cannot release a new owner of the same chunk (ABA)."""

    pool = _pool(1)
    first = pool.reserve(1, device="cpu", timeout=0)
    first_address = first.address
    first_generation = first.generation
    pool.release(first)
    second = pool.reserve(1, device="cpu", timeout=0)
    try:
        assert second.address == first_address
        assert second.generation > first_generation

        with pytest.raises(RuntimeError, match="stale|generation|released"):
            pool.release(first)
        # The stale release must not make the second owner's chunk allocatable.
        with pytest.raises(TimeoutError):
            pool.reserve(1, device="cpu", timeout=0)
    finally:
        pool.release(second)
        pool.close()


@pytest.mark.parametrize("kind", ["rdma", "cuda"])
def test_inflight_copy_cannot_be_released_until_completion(kind: str) -> None:
    """Neither an RDMA nor a CUDA buffer is reusable before its completion fence."""

    pool = _pool(1)
    lease = pool.reserve(1, device="cpu", timeout=0)
    address = lease.address
    try:
        pool.mark_inflight(lease, kind=kind)
        with pytest.raises(RuntimeError, match="in.?flight|completion|fence"):
            pool.release(lease)
        with pytest.raises(TimeoutError):
            pool.reserve(1, device="cpu", timeout=0)

        pool.complete_inflight(lease, kind=kind)
        pool.release(lease)
        replacement = pool.reserve(1, device="cpu", timeout=0)
        try:
            assert replacement.address == address
            assert replacement.generation > lease.generation
        finally:
            pool.release(replacement)
    finally:
        pool.close()


def test_all_inflight_engines_must_complete_before_release() -> None:
    """Completing CUDA does not implicitly complete an outstanding RDMA operation."""

    pool = _pool(1)
    lease = pool.reserve(1, device="cpu", timeout=0)
    try:
        pool.mark_inflight(lease, kind="cuda")
        pool.mark_inflight(lease, kind="rdma")
        pool.complete_inflight(lease, kind="cuda")
        with pytest.raises(RuntimeError, match="rdma|in.?flight|completion"):
            pool.release(lease)
        pool.complete_inflight(lease, kind="rdma")
        pool.release(lease)
    finally:
        pool.close()


def test_quarantined_chunk_is_never_returned_to_normal_reservations() -> None:
    """Unknown completion retains its fixed buffer until explicit pool teardown."""

    pool = _pool(1)
    lease = pool.reserve(1, device="cpu", timeout=0)
    try:
        pool.mark_inflight(lease, kind="rdma")
        pool.quarantine(lease, reason="remote completion unknown")

        with pytest.raises(RuntimeError, match="quarantin"):
            pool.release(lease)
        with pytest.raises(TimeoutError):
            pool.reserve(1, device="cpu", timeout=0)
        snapshot = pool.snapshot()
        assert snapshot["devices"]["cpu"]["quarantined_chunks"] == 1
        assert snapshot["devices"]["cpu"]["free_chunks"] == 0
    finally:
        pool.close()


def test_completed_batch_waves_reuse_the_bounded_address_set() -> None:
    """Arbitrarily many waves reuse the same fixed chunks without pool growth."""

    pool = _pool(4)
    sizes = (_CHUNK_BYTES, 2 * _CHUNK_BYTES, _CHUNK_BYTES)
    first_wave = [
        pool.reserve(size, device="cpu", timeout=0) for size in sizes
    ]
    first_addresses = [lease.address for lease in first_wave]
    first_generations = [lease.generation for lease in first_wave]
    try:
        for lease in first_wave:
            pool.mark_inflight(lease, kind="rdma")
        for lease in first_wave:
            pool.complete_inflight(lease, kind="rdma")
            pool.release(lease)

        second_wave = [
            pool.reserve(size, device="cpu", timeout=0) for size in sizes
        ]
        try:
            assert [lease.address for lease in second_wave] == first_addresses
            assert all(
                current.generation > previous
                for current, previous in zip(second_wave, first_generations)
            )
            snapshot = pool.snapshot()
            assert snapshot["total_bytes"] == 4 * _CHUNK_BYTES
            assert snapshot["devices"]["cpu"]["leased_chunks"] == 4
        finally:
            for lease in second_wave:
                pool.release(lease)
    finally:
        pool.close()
