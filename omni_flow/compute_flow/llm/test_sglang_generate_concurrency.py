"""Generate-level concurrency and KV-admission contracts.

These tests intentionally drive :meth:`SglangBackend.generate`, rather than
only testing allocation helpers.  The first regression deliberately models
the aligned 384-token DeepSeek workload that used to be serialized by the
removed compute-side prefix single-flight.  The fake also separates globally
published providers from local L1 residency so a remote/global hit cannot
accidentally bypass capacity admission in the test model.
"""

import asyncio
import json
import threading
from typing import Any, Dict, Iterable, List

from omni_flow.compute_flow.llm.sglang_backend import (
    _WeightedPageAdmission,
)
from omni_flow.compute_flow.llm.sglang_backend_test import (
    FakeEngine,
    FakeMemoryManager,
    PAGE_SIZE,
    make_backend,
    make_meta,
    make_output,
)
from omni_flow.compute_flow.utils.gen_page_ids import gen_page_ids


async def _collect_generate(backend, session_id: str, rid: str, params):
    return [
        frame
        async for frame in backend.generate(
            meta=make_meta(session_id, rid), input_params=dict(params),
        )
    ]


async def _wait_until(predicate, timeout: float = 2.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("condition did not become true before timeout")
        await asyncio.sleep(0.005)


class _ProviderAwareMemoryManager(FakeMemoryManager):
    """Keep global provider metadata independent from local fake L1 slots."""

    def __init__(self, page_size: int = PAGE_SIZE):
        super().__init__(page_size)
        self._provider_lock = threading.Lock()
        self._global_provider_pages = set()
        self.global_match_snapshots: List[Dict[str, Any]] = []
        self.allocation_local_snapshots: List[List[int]] = []

    def seed_global_provider(self, page_ids: Iterable[int]) -> None:
        with self._provider_lock:
            self._global_provider_pages.update(int(page_id) for page_id in page_ids)

    def match_global_page_prefix(self, name, query_page_ids):
        assert name == "kv_cache"
        query_page_ids = list(query_page_ids)
        with self._provider_lock:
            matched = 0
            for page_id in query_page_ids:
                if page_id not in self._global_provider_pages:
                    break
                matched += 1
            self.global_match_snapshots.append({
                "query": query_page_ids,
                "matched": matched,
            })
        return {
            "matched_count": matched,
            "matched_page_ids": query_page_ids[:matched],
            "candidate_invalid_at": (
                matched if matched < len(query_page_ids) else -1
            ),
        }

    def publish_global_params(
        self, name, session_id, req_id, page_ids, slots, prefix_len, end_len,
        retain_session_mapping=True,
    ):
        result = super().publish_global_params(
            name, session_id, req_id, page_ids, slots, prefix_len, end_len,
            retain_session_mapping=retain_session_mapping,
        )
        if name == "kv_cache":
            with self._provider_lock:
                self._global_provider_pages.update(
                    int(page_id) for page_id in page_ids
                )
        return result

    def allocate_page_intent(
        self, name, intent, *, req_id, session_id=None,
        blocking=False, timeout=None,
    ):
        # The blocking allocation is the authoritative residency join for a
        # global-provider hit.  Model REMOTE_COPY_TO immediately before bind,
        # after admission has already been acquired.
        assert blocking
        self.allocation_local_snapshots.append(sorted(self._kv_hit))
        with self._provider_lock:
            provider_pages = set(self._global_provider_pages)
        for page_id in intent.query_page_ids:
            if page_id not in provider_pages:
                break
            if page_id not in self._kv_hit:
                self.seed_kv_hit(page_id, self._alloc_slot())
        return super().allocate_page_intent(
            name, intent, req_id=req_id, session_id=session_id,
            blocking=blocking, timeout=timeout,
        )


class _FirstCallGateEngine:
    """Hold the first async_generate call while later calls remain runnable."""

    def __init__(self, outputs: List[Dict[str, Any]]):
        self._delegate = FakeEngine(outputs)
        self.tokenizer_manager = self._delegate.tokenizer_manager
        self.first_entered = asyncio.Event()
        self.allow_first = asyncio.Event()
        self.calls: List[str] = []

    async def async_generate(self, *args, **kwargs):
        rid = str(kwargs["rid"])
        self.calls.append(rid)
        if len(self.calls) == 1:
            self.first_entered.set()
            await self.allow_first.wait()
        return await self._delegate.async_generate(*args, **kwargs)


def _decode_params(prefill_len: int, max_new_tokens: int) -> Dict[str, Any]:
    return {
        "prefill_len": prefill_len,
        "max_new_tokens": max_new_tokens,
        "sampling_params": json.dumps({"max_new_tokens": max_new_tokens}),
    }


def test_aligned_duplicate_decode_requests_enter_engine_concurrently():
    """A cold private tail must not serialize equal prompts across sessions.

    Five of six 64-token pages are globally cached.  Both requests still need
    to compute the aligned sixth page and decode output.  The first engine call
    is held before it returns a stream; the second request must nevertheless
    enter the engine with the same 320/64 prefix split.  The removed
    PageFillRegistry used to block the second request here until the first had
    completed its entire decode.
    """

    async def scenario():
        history = list(range(1, 6 * PAGE_SIZE + 1))
        page_ids = gen_page_ids(history, PAGE_SIZE)
        assert len(page_ids) == 6
        mm = _ProviderAwareMemoryManager()
        mm.seed_global_provider(page_ids[:5])
        mm.seed_history("owner-session", history)
        mm.seed_history("follower-session", history)
        engine = _FirstCallGateEngine([
            make_output(
                [9001], prefill_len=len(history),
                completion_tokens=1, finish=True,
            ),
        ])
        backend = make_backend(mm, engine)
        params = _decode_params(len(history), max_new_tokens=128)

        owner = asyncio.create_task(_collect_generate(
            backend, "owner-session", "owner-rid", params,
        ))
        await asyncio.wait_for(engine.first_entered.wait(), timeout=1.0)

        follower = asyncio.create_task(_collect_generate(
            backend, "follower-session", "follower-rid", params,
        ))
        await _wait_until(lambda: len(engine.calls) == 2)
        assert engine.calls == ["owner-rid", "follower-rid"]
        assert [item["matched"] for item in mm.global_match_snapshots[:2]] == [5, 5]
        assert [item["timeout"] for item in mm.allocation_requests] == [10.0, 10.0]
        assert all(item["blocking"] for item in mm.allocation_requests)

        # The follower can finish while the first request is still held at the
        # engine boundary; this is the batching opportunity the old flight
        # erased in the real C16 workload.
        follower_result = await asyncio.wait_for(follower, timeout=2.0)
        assert follower_result
        assert not owner.done()

        engine.allow_first.set()
        owner_result = await asyncio.wait_for(owner, timeout=2.0)

        assert owner_result
        assert follower_result
        assert len(engine._delegate.calls) == 2
        for call in engine._delegate.calls:
            omni = call["input_extra_infos"]["omni_flow"]
            assert omni["prefix_len"] == 5 * PAGE_SIZE
            assert omni["extend_len"] == PAGE_SIZE
            assert omni["prefill_len"] == 6 * PAGE_SIZE

        owner_matched, owner_slots = mm._alloc_cache[
            ("kv_cache", "owner-rid", tuple(page_ids[:5]))
        ]
        follower_matched, follower_slots = mm._alloc_cache[
            ("kv_cache", "follower-rid", tuple(page_ids[:5]))
        ]
        assert owner_matched == follower_matched
        assert len(owner_matched) == 5
        assert len(owner_slots) == len(follower_slots) == 3
        assert set(owner_slots).isdisjoint(follower_slots)
        assert {item["req_id"] for item in mm.publishes} == {
            "owner-rid", "follower-rid",
        }
        assert all(item["page_ids"] == [page_ids[5]] for item in mm.publishes)
        assert all(
            (item["prefix_len"], item["end_len"])
            == (5 * PAGE_SIZE, 6 * PAGE_SIZE)
            for item in mm.publishes
        )
        assert len({item["slots"][0] for item in mm.publishes}) == 2
        admission = backend._kv_page_admission.snapshot()
        assert admission["queued_requests"] == 0
        assert admission["active_pages"] == 0
        assert admission["available_pages"] == admission["total_pages"]

    asyncio.run(scenario())


def test_generate_remote_warm_without_local_l1_still_obeys_capacity_gate():
    """Global/remote warmth must not be treated as a pinned local L1 slot."""

    async def scenario():
        # 63 prompt tokens + one sampled token conservatively reserve one page.
        history = list(range(1, PAGE_SIZE))
        page_ids = gen_page_ids(history, PAGE_SIZE)
        mm = _ProviderAwareMemoryManager()
        mm.seed_global_provider(page_ids)
        mm.seed_history("first-session", history)
        mm.seed_history("second-session", history)
        engine = _FirstCallGateEngine([
            make_output(
                [9010], prefill_len=len(history),
                completion_tokens=1, finish=True,
            ),
        ])
        backend = make_backend(mm, engine)
        backend._kv_page_admission = _WeightedPageAdmission(1)
        params = {
            "prefill_len": len(history),
            "max_new_tokens": 1,
            "sampling_params": json.dumps({"max_new_tokens": 1}),
        }

        first = asyncio.create_task(_collect_generate(
            backend, "first-session", "first-rid", params,
        ))
        await asyncio.wait_for(engine.first_entered.wait(), timeout=1.0)
        second = asyncio.create_task(_collect_generate(
            backend, "second-session", "second-rid", params,
        ))
        await _wait_until(
            lambda: backend._kv_page_admission.snapshot()["queued_requests"] == 1,
        )

        assert engine.calls == ["first-rid"]
        assert mm.allocation_local_snapshots == [[]], (
            "test precondition: the remote/global page was not locally resident "
            "when the first blocking allocation began"
        )
        assert len(mm.allocation_local_snapshots) == 1, (
            "the capacity-blocked request must not start remote composition"
        )
        assert mm.allocation_requests[0]["timeout"] == 10.0
        assert [item["matched"] for item in mm.global_match_snapshots[:2]] == [1, 1]
        assert backend._kv_page_admission.snapshot() == {
            "total_pages": 1,
            "available_pages": 0,
            "active_pages": 1,
            "queued_requests": 1,
        }

        engine.allow_first.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=2.0)
        assert engine.calls == ["first-rid", "second-rid"]
        assert backend._kv_page_admission.snapshot()["available_pages"] == 1
        assert len(mm.allocation_local_snapshots) == 2

    asyncio.run(scenario())
