"""Retraction must not mutate a request whose original KV row is still owned."""
from types import SimpleNamespace

import pytest

from sglang.srt.managers.schedule_batch import Req


def test_retraction_before_physical_row_release_preserves_request_state():
    request = SimpleNamespace(retraction_count=2, prefix_len=16,
        input_embeds=None, kv=SimpleNamespace(holds_kv=True, kv_committed_len=24,
                                            cache_protected_len=16))
    original_request = vars(request).copy()
    original_kv = vars(request.kv).copy()
    with pytest.raises(AssertionError, match='already released'):
        Req.reset_for_retract(request)
    assert vars(request) == original_request
    assert vars(request.kv) == original_kv


def test_retraction_after_row_release_advances_generation_and_resets_kv():
    from sglang.srt.managers.schedule_batch import ReqKvInfo
    kv = ReqKvInfo()
    kv.kv_committed_len = 24
    request = SimpleNamespace(retraction_count=2, prefix_len=16,
        input_embeds=None, kv=kv, is_retracted=False, routed_experts=None,
        reset_dllm_progress=lambda: None)
    Req.reset_for_retract(request)
    assert request.retraction_count == 3
    assert request.is_retracted
    assert request.prefix_len == 0
    assert request.kv.kv_committed_len == 0


@pytest.mark.parametrize('capacity', [1, 2, 3])
@pytest.mark.parametrize('consensus', [None, ['b', 'gone', 'c', 'b', 'a'], []])
def test_pp_resume_uses_consensus_order_across_different_local_queues(monkeypatch, capacity, consensus):
    from sglang.srt.disaggregation import decode
    from sglang.srt.managers.scheduler_components.request_list import IndexedReqList, ListKind

    monkeypatch.setattr(decode, 'ensure_mamba_capacity', lambda *args: True)
    monkeypatch.setattr(decode, 'get_disagg', lambda: SimpleNamespace(
        disaggregation_decode_retraction_backup='test-backup'))
    for local_order in [('a', 'b', 'c'), ('c', 'a', 'b')]:
        restored, allocated = [], []
        monkeypatch.setattr(decode, 'restore_kv_cache',
                            lambda req, *args: restored.append(req.rid))
        retracted_list = IndexedReqList(ListKind.PD_RETRACTED)
        dst_list = IndexedReqList(ListKind.WAITING)
        for rid in local_order:
            req = SimpleNamespace(rid=rid, is_retracted=True, owner_list=None, retracted_stain=0)
            retracted_list._join([req])
        queue = SimpleNamespace(
            retracted_queue=retracted_list,
            draft_kv_ring=None,
            scheduler=SimpleNamespace(enable_overlap=False),
            _uses_swa_reservation=lambda: False,
            _allocatable_token_budgets=lambda **kwargs: 100,
            req_to_token_pool=SimpleNamespace(available_size=lambda: capacity - len(allocated)),
            token_to_kv_pool_allocator=SimpleNamespace(state=None, prealloc_fits_assumes_reclaim=lambda: False),
            tree_cache=object(),
            _prealloc_required=lambda req: (1, 0),
            _pending_state_slots=lambda req: 0,
            _prealloc_demand=lambda *args, **kwargs: object(),
            _admit_preallocation=lambda *args, **kwargs: True,
            _pre_alloc=lambda req: allocated.append(req.rid),
        )
        # Duplicate and already-removed IDs must not allocate a row twice or
        # change the relative order of the remaining common participants.
        resumed = decode.DecodePreallocQueue.move_resumed(
            queue, dst_list, consensus)
        expected = (list(local_order) if consensus is None else ['b', 'c', 'a'] if consensus else [])[:capacity]
        assert [req.rid for req in resumed] == expected
        assert allocated == restored == expected
        assert all(not req.is_retracted for req in resumed)
        assert [req.rid for req in queue.retracted_queue] == [
            rid for rid in local_order if rid not in expected]
        assert all(req.is_retracted for req in queue.retracted_queue)
