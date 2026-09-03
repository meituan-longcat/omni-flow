"""Cross-adapter contract for the shared ``history_info`` sequence.

This is intentionally a light in-process integration test.  It exercises the
real MemoryManagerClient facade and the smallest public/internal adapter seam
from preprocess, LLM, and diffusion without constructing either SGLang engine.

The important identity boundary is explicit throughout the scenario:

* preprocess mutates a session-addressed history sequence;
* its typed plan exposes opaque *storage* page IDs only for reading that
  sequence;
* LLM hashes the stored rows into independent content-addressed KV page IDs;
* diffusion reuses those KV content pages read-only and allocates a separate
  private scratch row, including when the immutable prefix ends mid-page.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch

from omni_flow.compute_flow.diffusion.sglang_backend import (
    DiffusionSglangBackend,
)
from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.compute_flow.preprocess.preprocess import PreprocessMixin
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_HASH_IDS_KEY,
    HISTORY_INPUT_IDS_KEY,
    gen_page_ids,
)
from omni_flow.data_flow.memory_manager_client import MemoryManagerClient
from omni_flow.data_flow.global_params_memory_pool.history_schema import (
    HistoryFieldSpec,
    PersistedHistorySchema,
)


_PAGE_SIZE = 4
_STORAGE_ID_BASE = 9_000_000_000_000_000_000


class _HistoryContractMemoryManager(MemoryManagerClient):
    """Stateful fake transport below the real typed client facade.

    Only transport and tensor reads are faked.  ``get_history_plan_strict``,
    ``read_history_snapshot``, ``append_to_global_parameters``, and
    ``allocate_page_intent`` are inherited unchanged from MemoryManagerClient.
    """

    def __init__(self) -> None:
        # append_to_global_parameters treats tensors outside this registry as
        # inline values, which is exactly what this process-local fake needs.
        self.local_mem_pool_dict: Dict[str, torch.Tensor] = {}
        self._rows: Dict[str, Dict[str, List[int]]] = {
            "conversation": {
                HISTORY_INPUT_IDS_KEY: [11, 12, 13, 14, 15, 90, 91],
                HISTORY_INPUT_HASH_IDS_KEY: [11, 12, 13, 14, 15, 90, 91],
            },
        }
        self._metadata: Dict[str, Dict[str, Any]] = {
            "conversation": {"producer": "preprocess"},
        }
        self.control_calls: List[Tuple[str, Dict[str, Any]]] = []
        self.history_reads: List[Dict[str, Any]] = []
        self.allocation_calls: List[Dict[str, Any]] = []
        self._content_slots: Dict[int, int] = {}
        self._next_private_slot = 1_000

    @staticmethod
    def _storage_page_id(page_index: int) -> int:
        return _STORAGE_ID_BASE + int(page_index)

    @staticmethod
    def _storage_page_index(storage_page_id: int) -> int:
        return int(storage_page_id) - _STORAGE_ID_BASE

    def _wire_history_plan(
        self,
        session_id: str,
        *,
        start_len: int = 0,
        end_len: int = -1,
    ) -> Mapping[str, Any]:
        session = self._rows.get(session_id)
        if session is None:
            return {"exists": False}
        total_len = len(session[HISTORY_INPUT_HASH_IDS_KEY])
        resolved_end = (
            total_len if end_len in (-1, None) else min(int(end_len), total_len)
        )
        resolved_start = max(0, min(int(start_len), resolved_end))
        first_page = resolved_start // _PAGE_SIZE
        end_page = math.ceil(resolved_end / _PAGE_SIZE)
        return {
            "exists": True,
            "page_size": _PAGE_SIZE,
            "total_len": total_len,
            "storage_page_ids": [
                self._storage_page_id(page_index)
                for page_index in range(first_page, end_page)
            ],
            "resolved_start_len": resolved_start,
            "resolved_end_len": resolved_end,
            "start_in_page": resolved_start % _PAGE_SIZE,
            "end_in_page": resolved_end % _PAGE_SIZE,
            "extra_metadata": dict(self._metadata.get(session_id, {})),
        }

    def _global_param_location_keys(self, _name: str) -> List[str]:
        return ["cpu"]

    def _send_request(
        self, method_name: str, http_timeout: float = 5.0, **kwargs
    ) -> Any:
        del http_timeout
        self.control_calls.append((method_name, dict(kwargs)))
        if method_name == "match_session_prefix":
            session_id = kwargs["session_id"]
            truncate_len = kwargs.get("truncate_len")
            if truncate_len is not None and session_id in self._rows:
                for values in self._rows[session_id].values():
                    del values[int(truncate_len) :]
            current_len = len(
                self._rows.get(session_id, {}).get(
                    HISTORY_INPUT_HASH_IDS_KEY,
                    (),
                )
            )
            return {"matched_len": current_len, "total_len": current_len}

        if method_name == "append_to_global_parameters":
            session_id = kwargs["session_id"]
            start_idx = int(kwargs.get("start_idx") or 0)
            fields = self._rows.setdefault(session_id, {})
            for name, allocation in kwargs["tensor_allocation_info_dict"].items():
                values = allocation.get("value")
                assert (
                    values is not None
                ), "contract fake expects facade to inline test tensors"
                target = fields.setdefault(name, [])
                del target[start_idx:]
                target.extend(int(value) for value in values)
            metadata = kwargs.get("session_metadata")
            if metadata is not None:
                namespace, value = metadata
                self._metadata.setdefault(session_id, {})[str(namespace)] = value
            return True

        if method_name == "release_tmp_cache":
            return True
        raise AssertionError(f"unexpected non-strict RPC: {method_name}")

    def _send_request_strict(
        self,
        method_name: str,
        http_timeout: float = 5.0,
        **kwargs,
    ) -> Any:
        del http_timeout
        if method_name == "match_session_prefix":
            session_id = kwargs["session_id"]
            old_len = len(
                self._rows.get(session_id, {}).get(
                    HISTORY_INPUT_HASH_IDS_KEY, ()
                )
            )
            truncate_len = kwargs.get("truncate_len")
            if truncate_len is not None and session_id in self._rows:
                for values in self._rows[session_id].values():
                    del values[int(truncate_len) :]
            current_len = len(
                self._rows.get(session_id, {}).get(
                    HISTORY_INPUT_HASH_IDS_KEY, ()
                )
            )
            page_count = math.ceil(current_len / _PAGE_SIZE) if current_len else 0
            return {
                "exists": session_id in self._rows,
                "page_size": _PAGE_SIZE if session_id in self._rows else 0,
                "total_len": current_len,
                "matched_count": page_count,
                "matched_page_ids": [
                    self._storage_page_id(index)
                    for index in range(page_count)
                ],
                "session_page_count": page_count,
                "truncated": current_len != old_len,
                "candidate_invalid_at": -1,
            }
        if method_name == "get_history_page_plan":
            return self._wire_history_plan(
                kwargs["session_id"],
                start_len=kwargs.get("start_len", 0),
                end_len=kwargs.get("end_len", -1),
            )

        if method_name == "alloc_global_params_by_page_ids":
            call = dict(kwargs)
            self.allocation_calls.append(call)
            content_page_ids = tuple(call["paged_hash_ids"])
            storage_page_ids = {
                self._storage_page_id(page_index) for page_index in range(32)
            }
            assert storage_page_ids.isdisjoint(
                content_page_ids
            ), "history storage page IDs must never enter the KV matcher"
            matched = []
            for page_id in content_page_ids:
                slot = self._content_slots.setdefault(
                    page_id,
                    40 + len(self._content_slots),
                )
                matched.append(slot)
            new = list(
                range(
                    self._next_private_slot,
                    self._next_private_slot + int(call["alloc_num"]),
                )
            )
            self._next_private_slot += len(new)
            return [matched, new]

        raise AssertionError(f"unexpected strict RPC: {method_name}")

    def get_global_params_strict(self, *args, blocking=True, timeout=None, **kwargs):
        del blocking, timeout
        return self.get_global_params(*args, **kwargs)

    def get_global_params(
        self,
        name,
        req_id: str,
        sub_names_list=None,
        session_id=None,
        page_ids=None,
        last_page_need_copy=True,
        start_len=None,
        end_len=None,
        tensor_buffer=None,
        tolist=False,
    ) -> Any:
        del last_page_need_copy, tensor_buffer, tolist
        assert name == "history_info"
        assert session_id is not None
        selected_fields = tuple(
            field for dimension in (sub_names_list or ()) for field in dimension
        )
        assert selected_fields
        assert page_ids, "typed history reads must use the resolved storage plan"
        first_page = self._storage_page_index(int(page_ids[0]))
        expected_page_ids = [
            self._storage_page_id(first_page + offset)
            for offset in range(len(page_ids))
        ]
        assert list(page_ids) == expected_page_ids
        page_window_start = first_page * _PAGE_SIZE
        absolute_start = page_window_start + int(start_len or 0)
        absolute_end = page_window_start + int(end_len) if end_len is not None else None
        values = {
            field: list(self._rows[session_id][field][absolute_start:absolute_end])
            for field in selected_fields
        }
        self.history_reads.append(
            {
                "req_id": req_id,
                "fields": selected_fields,
                "page_ids": tuple(page_ids),
                "absolute_range": (absolute_start, absolute_end),
            }
        )
        return values[selected_fields[0]] if len(values) == 1 else values


class _PreprocessHost(PreprocessMixin):
    def __init__(self, memory_manager: MemoryManagerClient) -> None:
        self.memory_manager = memory_manager
        self.history_input_ids_key = HISTORY_INPUT_IDS_KEY
        self.history_input_hash_ids_key = HISTORY_INPUT_HASH_IDS_KEY
        self.input_keys: Sequence[str] = ()
        self._emit_recompute_frame = False
        self.request_cache_input_defaults = {}
        self._history_schema = PersistedHistorySchema.from_specs((
            HistoryFieldSpec(HISTORY_INPUT_IDS_KEY, torch.int32, (1,)),
            HistoryFieldSpec(HISTORY_INPUT_HASH_IDS_KEY, torch.int32, (1,)),
        ))


def test_preprocess_llm_diffusion_inherit_history_without_aliasing_page_ids():
    mm = _HistoryContractMemoryManager()
    session_id = "conversation"

    # Preprocess first performs the existing truncate control action, then
    # obtains the authoritative typed plan.  It appends two new token rows at
    # that exact logical boundary through the real client facade.
    preprocess = _PreprocessHost(mm)
    truncated_plan, matched = preprocess._match_history_session(
        session_id,
        truncate_len=5,
    )
    assert truncated_plan is not None
    assert matched.total_len == 5
    assert truncated_plan.total_len == 5
    assert truncated_plan.storage_page_ids == (
        _STORAGE_ID_BASE,
        _STORAGE_ID_BASE + 1,
    )
    appended = preprocess._write_one_page(
        session_id=session_id,
        req_id="preprocess-rid",
        round_hash=0,
        prefix_len=truncated_plan.total_len,
        text_ids=torch.tensor([21, 22], dtype=torch.int32),
        emb=None,
        pad_token_id=None,
        input_params={},
        frame_index=0,
    )
    assert appended == 2

    final_plan = mm.get_history_plan_strict(
        session_id,
        start_len=0,
        end_len=7,
    )
    assert final_plan.total_len == 7
    assert final_plan.row_count == 7
    assert not hasattr(final_plan, "page_ids")
    assert mm._rows[session_id][HISTORY_INPUT_HASH_IDS_KEY] == [
        11,
        12,
        13,
        14,
        15,
        21,
        22,
    ]

    # The LLM reads that same typed history range.  Its return contains only
    # content-derived KV IDs; opaque session storage IDs stay inside the read
    # call and cannot be mistaken for cache identities.
    llm = SglangBackend.__new__(SglangBackend)
    llm.memory_manager = mm
    llm.server_args = SimpleNamespace(page_size=_PAGE_SIZE)
    llm.history_input_ids_key = HISTORY_INPUT_IDS_KEY
    llm.history_input_hash_ids_key = HISTORY_INPUT_HASH_IDS_KEY
    input_params: Dict[str, Any] = {}
    input_ids, hash_ids, kv_page_ids, remainder_hash_ids = (
        llm._get_history_kv_page_plan(
            session_id=session_id,
            rid="llm-rid",
            prefill_len=7,
            only_prefill=False,
            input_params=input_params,
        )
    )
    assert input_ids == [11, 12, 13, 14, 15, 21, 22]
    assert hash_ids == input_ids
    assert kv_page_ids == gen_page_ids(hash_ids, _PAGE_SIZE)
    assert remainder_hash_ids == [15, 21, 22]
    assert set(final_plan.storage_page_ids).isdisjoint(kv_page_ids)
    assert mm.history_reads[-1]["page_ids"] == final_plan.storage_page_ids
    assert input_params["history_extra_metadata"] == {
        "producer": "preprocess",
    }

    # Diffusion resolves the identical typed snapshot, then uses its content
    # chain as an immutable (including residual) prefix.  Its denoise query is
    # a separate private row: no residual COW and no session storage ID enters
    # the allocation request.
    snapshot = DiffusionSglangBackend._read_history_snapshot(
        mm,
        session_id=session_id,
        rid="diffusion-snapshot-rid",
        end_len=7,
        fields=(HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_HASH_IDS_KEY),
        tolist=True,
    )
    assert snapshot.values == {
        HISTORY_INPUT_IDS_KEY: input_ids,
        HISTORY_INPUT_HASH_IDS_KEY: hash_ids,
    }
    assert snapshot.extra_metadata == {"producer": "preprocess"}

    diffusion = DiffusionSglangBackend.__new__(DiffusionSglangBackend)
    diffusion.memory_manager = mm
    diffusion._has_history_info = True
    diffusion.history_input_hash_ids_key = HISTORY_INPUT_HASH_IDS_KEY
    prefix_locs, scratch_locs = diffusion._alloc_branch_prefix_and_scratch(
        session_id=session_id,
        scratch_rid="diffusion-scratch-rid",
        prefix_len=7,
        extend_len=5,
        page_size=_PAGE_SIZE,
        device="cpu",
    )

    allocation = mm.allocation_calls[-1]
    assert tuple(allocation["paged_hash_ids"]) == tuple(kv_page_ids)
    assert allocation["alloc_num"] == 2
    assert allocation["last_page_need_copy"] is False
    assert set(final_plan.storage_page_ids).isdisjoint(
        allocation["paged_hash_ids"],
    )
    assert prefix_locs.tolist() == [
        40 * _PAGE_SIZE + 0,
        40 * _PAGE_SIZE + 1,
        40 * _PAGE_SIZE + 2,
        40 * _PAGE_SIZE + 3,
        41 * _PAGE_SIZE + 0,
        41 * _PAGE_SIZE + 1,
        41 * _PAGE_SIZE + 2,
    ]
    assert scratch_locs.tolist() == [
        1_000 * _PAGE_SIZE + 0,
        1_000 * _PAGE_SIZE + 1,
        1_000 * _PAGE_SIZE + 2,
        1_000 * _PAGE_SIZE + 3,
        1_001 * _PAGE_SIZE + 0,
    ]
    assert set(prefix_locs.tolist()).isdisjoint(scratch_locs.tolist())
