"""Focused contracts for final residual KV/history batching."""

import threading
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.llm.sglang_backend import _KVBookkeeper
from omni_flow.compute_flow.utils.gen_page_ids import gen_page_id


class _RecordingMemoryManager:
    def __init__(self, *, fail_publish: bool = False, fail_append: bool = False):
        self.fail_publish = fail_publish
        self.fail_append = fail_append
        self.operations = []

    def publish_global_params(
        self, name, session_id, req_id, page_ids, slots,
        prefix_len, end_len, retain_session_mapping=True,
    ):
        self.operations.append((
            "publish",
            {
                "name": name,
                "session_id": session_id,
                "req_id": req_id,
                "page_ids": list(page_ids),
                "slots": list(slots),
                "prefix_len": prefix_len,
                "end_len": end_len,
                "retain_session_mapping": retain_session_mapping,
            },
        ))
        if self.fail_publish:
            raise RuntimeError("injected strict publish failure")
        return True

    def append_to_global_parameters(
        self, name, session_id, req_id, tensor, start_idx=None,
    ):
        copied = {
            key: value.clone() if isinstance(value, torch.Tensor) else list(value)
            for key, value in tensor.items()
        }
        self.operations.append((
            "append",
            {
                "name": name,
                "session_id": session_id,
                "req_id": req_id,
                "tensor": copied,
                "start_idx": start_idx,
            },
        ))
        if self.fail_append:
            raise RuntimeError("injected history append failure")
        return True


def _bookkeeper(mm: _RecordingMemoryManager) -> _KVBookkeeper:
    bk = object.__new__(_KVBookkeeper)
    bk.page_size = 4
    bk.mm = mm
    bk.be = SimpleNamespace(
        _complete_history_tensors=lambda tensor, _rows: dict(tensor),
    )
    bk.session_id = "session"
    bk.rid = "request"
    bk.enable_kv_publish = True
    bk.enable_history_append = True
    bk.unmatch_slots = [101, 102, 103, 104]
    bk.next_unmatch_idx = 1
    bk.last_hash_ids = list(range(11, 21))  # 4 + 4 + partial 2
    bk.last_page_id = 7
    bk.kv_session_offset = 8
    bk.prefill_hash_prefix_len = 2
    # Eight residual rows are materialized decode inputs.  The sampled tail is
    # intentionally separate and must join history without entering KV.
    bk.acc_tensor = {
        "ids": torch.arange(100, 108, dtype=torch.int64).view(8, 1),
        "hidden": torch.arange(200, 216, dtype=torch.float32).view(8, 2),
    }
    bk.pending_history_hash = 999
    bk.pending_history_tensor = {
        "ids": torch.tensor([[108]], dtype=torch.int64),
        "hidden": torch.tensor([[216.0, 217.0]]),
    }
    bk.history_write_cursor = 40
    bk._io_lock = threading.RLock()
    return bk


def _state(bk: _KVBookkeeper):
    return {
        "last_hash_ids": list(bk.last_hash_ids),
        "last_page_id": bk.last_page_id,
        "kv_session_offset": bk.kv_session_offset,
        "next_unmatch_idx": bk.next_unmatch_idx,
        "prefill_hash_prefix_len": bk.prefill_hash_prefix_len,
        "acc_tensor": {key: value.clone() for key, value in bk.acc_tensor.items()},
        "pending_history_hash": bk.pending_history_hash,
        "pending_history_tensor": {
            key: value.clone() for key, value in bk.pending_history_tensor.items()
        },
        "history_write_cursor": bk.history_write_cursor,
    }


def _assert_state_equal(bk: _KVBookkeeper, expected) -> None:
    assert bk.last_hash_ids == expected["last_hash_ids"]
    assert bk.last_page_id == expected["last_page_id"]
    assert bk.kv_session_offset == expected["kv_session_offset"]
    assert bk.next_unmatch_idx == expected["next_unmatch_idx"]
    assert bk.prefill_hash_prefix_len == expected["prefill_hash_prefix_len"]
    assert bk.pending_history_hash == expected["pending_history_hash"]
    assert bk.history_write_cursor == expected["history_write_cursor"]
    assert set(bk.acc_tensor) == set(expected["acc_tensor"])
    assert set(bk.pending_history_tensor) == set(
        expected["pending_history_tensor"]
    )
    for key, value in expected["acc_tensor"].items():
        assert torch.equal(bk.acc_tensor[key], value)
    for key, value in expected["pending_history_tensor"].items():
        assert torch.equal(bk.pending_history_tensor[key], value)


def test_final_residual_uses_one_strict_kv_batch_then_one_history_append():
    mm = _RecordingMemoryManager()
    bk = _bookkeeper(mm)

    bk.flush_residual()

    assert [kind for kind, _ in mm.operations] == ["publish", "append"]
    publish = mm.operations[0][1]
    chunks = [list(range(11, 15)), list(range(15, 19)), [19, 20]]
    expected_ids = []
    previous = 7
    for chunk in chunks:
        previous = gen_page_id(previous, chunk)
        expected_ids.append(previous)
    assert publish == {
        "name": "kv_cache",
        "session_id": "session",
        "req_id": "request",
        "page_ids": expected_ids,
        "slots": [102, 103, 104],
        "prefix_len": 8,
        "end_len": 18,
        "retain_session_mapping": False,
    }

    append = mm.operations[1][1]
    assert append["start_idx"] == 40
    assert append["tensor"]["ids"].flatten().tolist() == list(range(100, 109))
    assert append["tensor"]["hidden"].shape == (9, 2)

    assert bk.last_hash_ids == []
    assert bk.last_page_id == expected_ids[-1]
    assert bk.kv_session_offset == 18
    assert bk.next_unmatch_idx == 4
    assert bk.prefill_hash_prefix_len == 0
    assert all(value.shape[0] == 0 for value in bk.acc_tensor.values())
    assert bk.pending_history_hash is None
    assert bk.pending_history_tensor == {}
    assert bk.history_write_cursor == 49


@pytest.mark.parametrize("failure", ["publish", "append"])
def test_final_residual_failure_does_not_advance_any_cursor(failure):
    mm = _RecordingMemoryManager(
        fail_publish=failure == "publish",
        fail_append=failure == "append",
    )
    bk = _bookkeeper(mm)
    before = _state(bk)

    with pytest.raises(RuntimeError, match="injected"):
        bk.flush_residual()

    _assert_state_equal(bk, before)
    expected_order = ["publish"] if failure == "publish" else ["publish", "append"]
    assert [kind for kind, _ in mm.operations] == expected_order


def test_final_residual_slot_preflight_fails_before_external_mutation():
    mm = _RecordingMemoryManager()
    bk = _bookkeeper(mm)
    bk.unmatch_slots = [101, 102, 103]  # next index 1 leaves only two slots
    before = _state(bk)

    with pytest.raises(RuntimeError, match="KV slot overrun"):
        bk.flush_residual()

    assert mm.operations == []
    _assert_state_equal(bk, before)


def test_online_decode_drain_batches_all_ready_pages():
    mm = _RecordingMemoryManager()
    bk = _bookkeeper(mm)

    bk.drain_full_pages()

    assert [kind for kind, _ in mm.operations] == ["publish", "append"]
    first_publish = mm.operations[0][1]
    first_page_id = gen_page_id(7, list(range(11, 15)))
    second_page_id = gen_page_id(first_page_id, list(range(15, 19)))
    assert first_publish["page_ids"] == [first_page_id, second_page_id]
    assert first_publish["slots"] == [102, 103]
    assert (first_publish["prefix_len"], first_publish["end_len"]) == (8, 16)
    append = mm.operations[1][1]
    assert append["start_idx"] == 40
    assert append["tensor"]["ids"].flatten().tolist() == list(range(100, 106))
    assert bk.last_hash_ids == [19, 20]
    assert bk.last_page_id == second_page_id
    assert bk.kv_session_offset == 16
    assert bk.next_unmatch_idx == 3
    assert bk.prefill_hash_prefix_len == 0
    assert all(value.shape[0] == 2 for value in bk.acc_tensor.values())
    assert bk.pending_history_hash == 999
    assert bk.history_write_cursor == 46
