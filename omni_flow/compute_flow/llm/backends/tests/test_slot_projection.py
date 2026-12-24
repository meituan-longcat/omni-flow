"""Unit and micro-benchmark tests for shared page-slot projection."""
from __future__ import annotations

import time
import pytest
import torch

from omni_flow.compute_flow.llm.backends.slot_projection import (
    SlotProjector,
    physical_slot_base,
)


def _reference_expand_token_ranges(
    slot_tables, starts, ends, offsets, *, page_size, reserved_tokens, index_capacity
):
    indices = []
    for slots, start, end, offset in zip(slot_tables, starts, ends, offsets, strict=True):
        start, end = int(start), int(end)
        for position in range(start, end):
            slot = slots[position // page_size]
            base = physical_slot_base(slot, page_size, offset, reserved_tokens)
            index = base + position % page_size
            if not reserved_tokens <= index < index_capacity:
                raise ValueError("native slot references padding or lies outside physical pool")
            indices.append(index)
    return torch.tensor(indices, dtype=torch.int64)


@pytest.mark.parametrize("page_size", [1, 4, 16, 128])
@pytest.mark.parametrize(
    "ranges",
    [
        [(0, 0)],
        [(0, 1)],
        [(0, 13)],
        [(3, 6)],
        [(3, 19), (0, 8), (12, 12), (7, 8)],
        [(0, 256), (128, 384)],
    ],
)
def test_expand_token_ranges_matches_reference_exactly(page_size, ranges):
    projector = SlotProjector(page_size=page_size, device="cpu")
    max_end = max(end for _, end in ranges)
    pages_needed = max(2, (max_end + page_size - 1) // page_size + 2)
    slot_tables = [
        [1 + row * pages_needed + p * 2 for p in range(pages_needed)]
        for row in range(len(ranges))
    ]
    starts = [start for start, _ in ranges]
    ends = [end for _, end in ranges]
    offsets = [0] * len(ranges)
    capacity = (1 + len(ranges) * pages_needed * 3) * page_size

    actual = projector.expand_token_ranges(
        slot_tables,
        starts,
        ends,
        offsets,
        reserved_tokens=page_size,
        index_capacity=capacity,
    )
    expected = _reference_expand_token_ranges(
        slot_tables,
        starts,
        ends,
        offsets,
        page_size=page_size,
        reserved_tokens=page_size,
        index_capacity=capacity,
    )
    assert torch.equal(actual, expected)


def test_expand_token_ranges_rejects_out_of_bounds_and_invalid_inputs():
    projector = SlotProjector(page_size=4, device="cpu")
    with pytest.raises(ValueError, match="padding"):
        projector.expand_token_ranges([[0, 2]], [0], [6], [0], reserved_tokens=4, index_capacity=32)
    with pytest.raises(ValueError, match="outside"):
        projector.expand_token_ranges([[2, 8]], [0], [6], [0], reserved_tokens=4, index_capacity=32)
    with pytest.raises(RuntimeError, match="exhausted"):
        projector.expand_token_ranges([[2]], [0], [5], [0], reserved_tokens=4, index_capacity=32)
    with pytest.raises(ValueError, match="invalid external token range"):
        projector.expand_token_ranges([[2, 3]], [5], [4], [0], reserved_tokens=4, index_capacity=32)
    with pytest.raises(ValueError, match="offset"):
        projector.expand_token_ranges([[2, 3]], [0], [4], [True], reserved_tokens=4, index_capacity=32)


def test_expand_prefix_indices_and_window_mapping_vectorized():
    projector = SlotProjector(page_size=4, device="cpu")
    prefix = projector.expand_prefix_indices(
        [2, 5, 7], 6, offset=0, reserved_tokens=4, index_capacity=36
    )
    assert prefix.tolist() == [8, 9, 10, 11, 20, 21]

    src, dst = projector.expand_window_mapping(
        [[2, 5, 7, 9]],
        [[1, 3, 4, 6]],
        [8],
        [14],
        [0],
        window=8,
        reserved_tokens=4,
        full_physical_capacity=64,
        swa_physical_capacity=32,
    )
    assert src is not None and dst is not None
    assert src.tolist() == [8, 9, 10, 11, 20, 21, 22, 23, 28, 29, 30, 31, 36, 37, 38, 39]
    assert dst.tolist() == [4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18, 19, 24, 25, 26, 27]


def test_expand_window_mapping_boundary_and_exhausted_full_slots():
    projector = SlotProjector(page_size=4, device="cpu")
    # Insufficient full slots raises RuntimeError cleanly rather than IndexError
    with pytest.raises(RuntimeError, match="exhausted"):
        projector.expand_window_mapping(
            [[2, 5]],
            [[1, 3, 4]],
            [8],
            [12],
            [0],
            window=4,
            reserved_tokens=4,
            full_physical_capacity=64,
            swa_physical_capacity=32,
        )
    # Empty range produces (None, None)
    src, dst = projector.expand_window_mapping(
        [[2, 5]],
        [[1, 3]],
        [0],
        [0],
        [0],
        window=4,
        reserved_tokens=4,
        full_physical_capacity=64,
        swa_physical_capacity=32,
    )
    assert src is None and dst is None


def test_external_prefix_cache_delegates_to_request_cache_expand_prefix_slots():
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.backends.sglang.external_prefix_cache import (
        ExternalPrefixCache,
    )
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams

    calls = []
    projector = SlotProjector(page_size=4, device="cpu")

    class FakeRequestCache:
        def expand_prefix_slots(
            self,
            slots,
            prefix_len,
            *,
            offset=0,
            reserved_tokens=0,
            index_capacity=None,
            page_size=None,
            device=None,
        ):
            calls.append((tuple(slots), prefix_len, offset, reserved_tokens, index_capacity, page_size, str(device)))
            return projector.expand_prefix_indices(
                slots,
                prefix_len,
                offset=offset,
                reserved_tokens=reserved_tokens,
                index_capacity=index_capacity,
            )

    allocator = SimpleNamespace(
        device="cpu",
        page_size=4,
        reserved_tokens=4,
        index_token_capacity=64,
    )
    cache = ExternalPrefixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=allocator,
            page_size=4,
        ),
        FakeRequestCache(),
    )
    req = SimpleNamespace(
        prefix_len=6,
        input_extra_infos={"omni_flow": {"slots": [2, 5, 7], "prefix_len": 6, "slot_token_offset": 0}},
    )
    indices = cache.prefix_device_indices(req)
    assert indices.tolist() == [8, 9, 10, 11, 20, 21]
    assert calls == [((2, 5, 7), 6, 0, 4, 64, 4, "cpu")]

    bad_req = SimpleNamespace(
        prefix_len=8,
        input_extra_infos={"omni_flow": {"slots": [2, 5], "prefix_len": 6}},
    )
    with pytest.raises(ValueError, match="exceeds"):
        cache.prefix_device_indices(bad_req)


def test_project_block_table_for_tokenspeed_page_level():
    projector = SlotProjector(page_size=128, device="cpu")
    table = projector.project_block_table(
        [[3, 7, 11], [2, 9]], max_blocks=4, padding_slot=0, max_valid_slot=16
    )
    assert table.dtype == torch.int32
    assert table.tolist() == [[3, 7, 11, 0], [2, 9, 0, 0]]

    with pytest.raises(ValueError, match="padding"):
        projector.project_block_table([[0, 2]])
    with pytest.raises(ValueError, match="capacity"):
        projector.project_block_table([[1, 20]], max_valid_slot=16)
    with pytest.raises(ValueError, match="max_blocks"):
        projector.project_block_table([[1, 2, 3]], max_blocks=2)


def test_vectorized_expand_is_substantially_faster_than_per_token_loop():
    page_size = 128
    batch = 4
    seq_len = 4096
    pages = seq_len // page_size
    slot_tables = [[1 + r * pages + p for p in range(pages)] for r in range(batch)]
    starts = [0] * batch
    ends = [seq_len] * batch
    offsets = [0] * batch
    capacity = (1 + batch * pages + 10) * page_size

    projector = SlotProjector(page_size=page_size, device="cpu")
    # Warmup
    actual = projector.expand_token_ranges(
        slot_tables, starts, ends, offsets, reserved_tokens=page_size, index_capacity=capacity
    )
    expected = _reference_expand_token_ranges(
        slot_tables, starts, ends, offsets, page_size=page_size, reserved_tokens=page_size, index_capacity=capacity
    )
    assert torch.equal(actual, expected)

    rounds = 20
    t0 = time.perf_counter()
    for _ in range(rounds):
        _reference_expand_token_ranges(
            slot_tables, starts, ends, offsets, page_size=page_size, reserved_tokens=page_size, index_capacity=capacity
        )
    ref_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(rounds):
        projector.expand_token_ranges(
            slot_tables, starts, ends, offsets, reserved_tokens=page_size, index_capacity=capacity
        )
    vec_s = time.perf_counter() - t1
    assert vec_s * 5.0 < ref_s, f"expected >=5x speedup: ref={ref_s*1000:.2f}ms vec={vec_s*1000:.2f}ms"


def test_slot_projector_and_pinned_ring_multithreaded_isolation() -> None:
    from concurrent.futures import ThreadPoolExecutor
    import threading

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    page_size = 128
    projector = SlotProjector(page_size=page_size, device=device)
    workers = 8
    iterations = 400
    barrier = threading.Barrier(workers)

    def run_worker(worker_id: int) -> None:
        barrier.wait()
        for step in range(iterations):
            first_slot = (worker_id + 1) * 1000 + (step % 17) * 3 + 1
            second_slot = first_slot + 1
            actual = projector.expand_prefix_indices(
                (first_slot, second_slot), 241, offset=0, reserved_tokens=0
            )
            host = actual.cpu()
            expected_first = torch.arange(
                first_slot * page_size, (first_slot + 1) * page_size, dtype=torch.int64
            )
            expected_second = torch.arange(
                second_slot * page_size,
                second_slot * page_size + (241 - page_size),
                dtype=torch.int64,
            )
            expected = torch.cat((expected_first, expected_second))
            assert torch.equal(host, expected), (
                f"worker={worker_id} step={step} got first={int(host[0])} expected={int(expected[0])}"
            )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_worker, worker_id) for worker_id in range(workers)]
        for future in futures:
            future.result()
