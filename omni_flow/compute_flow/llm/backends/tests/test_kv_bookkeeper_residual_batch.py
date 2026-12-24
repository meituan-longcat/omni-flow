"""Residual arithmetic exercises the production Rust cursor and publication plan.

Physical submission, failed receipts and sparse payload IO are covered by
HistorySequenceTest's real-MM publication/sparse tests, not a Python publisher.
"""
import pytest
import torch
import omni_flow_data_flow_v2_native as native


def bookkeeping(**overrides):
    values = dict(last_hash_ids=list(range(11, 21)), last_page_id=7,
        unmatch_slots=[101, 102, 103, 104], next_unmatch_idx=1,
        kv_session_offset=8, _verified_kv_len=8, _expected_kv_end=18,
        _expected_history_end=49, prefill_hash_prefix_len=2,
        history_write_cursor=40, pending_history_hash=999)
    values.update(overrides)
    state = native.NativeGenerationBookkeeping()
    for name, value in values.items():
        state.set(name, value)
    return state


def snapshot(state):
    return {name: list(state.get(name)) if name in ('last_hash_ids', 'unmatch_slots') else state.get(name)
        for name in ('last_hash_ids', 'last_page_id', 'unmatch_slots', 'next_unmatch_idx',
                     'kv_session_offset', 'history_write_cursor', 'prefill_hash_prefix_len',
                     'pending_history_hash', '_expected_history_end', '_expected_kv_end')}


def residual(state, prefill=40, whole=False, finalized=True):
    policy = state.publication_plan(4, 0, whole, True, True, prefill)
    batch = policy.residual([], list(state.get('last_hash_ids')),
        state.get('prefill_hash_prefix_len'), 8, finalized, [],
        state.get('last_page_id'), list(state.get('unmatch_slots')),
        state.get('next_unmatch_idx'))
    return policy, batch


@pytest.mark.parametrize('input_end', [40, 43, 49])
def test_final_residual_preserves_all_output_rows_across_prefill_boundary(input_end):
    state = bookkeeping()
    before = snapshot(state)
    policy, (bounds, pages, slots, last) = residual(state, input_end)
    assert bounds == (0, 10, 10, 2, 8, 8)
    assert slots == [102, 103, 104]
    assert pages == native.derive_page_ids(list(range(11, 21)), 4, previous_page_id=7)
    ids = torch.cat((torch.arange(100, 108)[:, None], torch.tensor([[108]])))
    hidden = torch.cat((torch.arange(200, 216).reshape(8, 2), torch.tensor([[216, 217]])))
    assert ids.flatten().tolist() == list(range(100, 109))
    torch.testing.assert_close(hidden, torch.arange(200, 218).reshape(9, 2))
    transition = policy.transition(bounds, True, len(pages), 1, 0, 2, len(ids))
    assert transition == (18, 18, 49, 4, 10, 0, 0)
    assert snapshot(state) == before, 'projection must not commit before submission'
    _, kv, history, cursor, hashes, prepared, prefix = transition
    state.commit_residual(last, kv, history, cursor, hashes, prepared, prefix, True)
    assert state.get('last_hash_ids') == []
    assert state.get('last_page_id') == pages[-1]
    assert state.get('kv_session_offset') == 18
    assert state.get('history_write_cursor') == 49
    assert state.get('next_unmatch_idx') == 4
    assert state.get('pending_history_hash') is None


def test_final_residual_slot_preflight_fails_before_external_mutation():
    state = bookkeeping(unmatch_slots=[101, 102, 103])
    before = snapshot(state)
    with pytest.raises((ValueError, RuntimeError), match='slot overrun'):
        residual(state)
    assert snapshot(state) == before


@pytest.mark.parametrize('history_rows', [0, 8, 10])
def test_final_rejects_missing_or_extra_history_without_advancing_cursors(history_rows):
    state = bookkeeping()
    before = snapshot(state)
    policy, (bounds, pages, slots, last) = residual(state)
    with pytest.raises((ValueError, RuntimeError), match='history final publication incomplete'):
        policy.transition(bounds, True, len(pages), 1, 0, 2, history_rows)
    assert snapshot(state) == before


def test_prefill_only_publishes_materialized_partial_page():
    state = bookkeeping(_expected_kv_end=16)
    policy, (bounds, pages, slots, last) = residual(state, whole=True)
    assert bounds[2] == 8 and slots == [102, 103]
    assert len(pages) == 2
    assert policy.expected_lengths() == (49, 16)


@pytest.mark.parametrize('history,kv,match', [(48, 18, 'history'), (49, 17, 'KV'), (49, 18, None)])
def test_final_ack_check_uses_observed_total_not_only_submitted_cursor(history, kv, match):
    policy = native.NativePublicationPlan(page_size=4, lookahead=0, dependency_rows=0,
        whole_pages_only=False, history_enabled=True, kv_enabled=True, prefill_len=40,
        verified_kv=8, expected_history=49, expected_kv=18, submitted_history=49, submitted_kv=18)
    if match:
        with pytest.raises((ValueError, RuntimeError), match=f'{match} publication length mismatch'):
            policy.check_confirmed(history, kv)
    else:
        policy.check_confirmed(history, kv)


@pytest.mark.parametrize('rows', [[], [0], [3]])
def test_private_tail_tensor_failure_preserves_native_cursor(rows):
    state = bookkeeping(last_hash_ids=[5, 6, 7], pending_history_hash=8,
        history_write_cursor=5, kv_session_offset=4, _expected_history_end=8,
        _expected_kv_end=7, prefill_hash_prefix_len=1)
    policy = state.publication_plan(4, 0, False, True, True, 5)
    before = snapshot(state)
    if rows == [3]:
        assert state.can_retain_private_tail(policy, 6, rows)
        assert state.retain_private_tail(policy, 6, rows) == 1
        assert state.get('last_hash_ids') == [5, 6]
        assert state.get('history_write_cursor') == 5
        assert state.get('kv_session_offset') == 4
        assert state.get('pending_history_hash') is None
    else:
        assert not state.can_retain_private_tail(policy, 6, rows)
        with pytest.raises(RuntimeError):
            state.retain_private_tail(policy, 6, rows)
        assert snapshot(state) == before


@pytest.mark.parametrize('lookahead', [0, 1])
def test_decode_adaptation_failure_does_not_advance_hashes_or_model_rows(lookahead):
    state = bookkeeping()
    before = snapshot(state)
    with pytest.raises(ValueError):
        state.prepare_decode([21, 22], [0], lookahead)
    assert snapshot(state) == before
