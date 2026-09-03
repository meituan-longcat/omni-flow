from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.llm.sglang_backend import (
    SglangBackend,
    SglangBackendException,
    _GenerateLease,
)
from omni_flow.examples.personaplex.role_impl.moshi import PersonaPlexMoshiRole
from omni_flow.examples.personaplex.role_impl.protocol import AUDIO_CODES_KEY


class _MemoryManager:
    def __init__(self, admitted: asyncio.Event) -> None:
        self.admitted = admitted

    def get_real_tensor(self, value, **kwargs):
        del kwargs
        assert self.admitted.is_set(), "Moshi stateful work ran before admission"
        return value

    @staticmethod
    def wrap_output_for_return(value):
        return value


class _TestMoshiRole(PersonaPlexMoshiRole):
    def _history_length(self, session_id, *, truncate_len=None):
        del session_id, truncate_len
        assert self._test_admitted.is_set()
        self._test_prework_seen.set()
        return self._test_history_len


def _make_role(admitted: asyncio.Event, prework_seen: asyncio.Event):
    role = object.__new__(_TestMoshiRole)
    role.memory_manager = _MemoryManager(admitted)
    role._test_admitted = admitted
    role._test_prework_seen = prework_seen
    role._test_history_len = 1
    role._agent_delay = {}
    role._previous_user = {}
    role._pending_audio_rows = {}
    role._live_feedback_joined = {}
    role._conditioning = {}
    role._reset_required = set()
    role._decoder_reset_pending = set()
    role._generate_leases_lock = threading.RLock()
    role._defer_generate_admission_until_tmp_release = True
    lease = _GenerateLease(session_id="session", rid="rid")
    role._generate_leases = {"session": lease}
    return role, lease


def _input_params():
    return {
        "user_codes": torch.arange(8),
        "frame_sequence_no": 0,
        "operation": "frame",
        "requested_prefill": False,
        "generation_id": "generation",
        "session_final": False,
        "sampling_params": "{}",
        "input_extra_infos": "{}",
        "prefill_len": 1,
        "kv_prefix_len": 0,
        "actual_prefill": False,
    }


def test_moshi_keeps_base_lease_through_state_update_and_outer_yield(monkeypatch):
    async def scenario():
        admitted = asyncio.Event()
        prework_seen = asyncio.Event()
        base_finalized = asyncio.Event()
        role, lease = _make_role(admitted, prework_seen)
        role._test_history_len = 9
        native_inputs_seen = {}

        async def acquire(self, session_id, rid, dp_idx=0):
            del self
            assert (session_id, rid) == ("session", "rid")
            assert dp_idx == 0
            admitted.set()
            return lease

        async def base_admitted(self, meta, input_params, received_lease):
            del meta
            assert received_lease is lease
            native_inputs_seen.update(self.memory_manager.get_real_tensor(input_params))
            try:
                yield {
                    "output_text": "ok",
                    "output_tokens": [7],
                    AUDIO_CODES_KEY: torch.arange(8),
                    "history_input_embs": torch.zeros(1, 4),
                    "finish": True,
                }
            finally:
                base_finalized.set()

        monkeypatch.setattr(SglangBackend, "_acquire_generate_slot", acquire)
        monkeypatch.setattr(
            SglangBackend, "_generate_admitted", base_admitted
        )

        inputs = _input_params()
        inputs["prefill_len"] = 9
        inputs["kv_prefix_len"] = 8
        outer = role.generate(
            SimpleNamespace(session_id="session", gc_id="rid"), inputs
        )
        output = await outer.__anext__()

        assert output["output_text"] == "ok"
        assert native_inputs_seen["prefill_len"] == 9
        assert native_inputs_seen["kv_prefix_len"] == 8
        assert native_inputs_seen["max_new_tokens"] == 1
        assert prework_seen.is_set()
        assert role._previous_user["session"].tolist() == list(range(8))
        assert not base_finalized.is_set()
        assert not lease.backend_done
        assert not lease.backend_done_signal.done()

        await outer.aclose()

        assert base_finalized.is_set()
        assert lease.backend_done
        assert lease.backend_done_signal.done()
        assert "session" not in role._reset_required

    asyncio.run(scenario())


def test_moshi_initial_prefill_has_no_reusable_kv_prefix(monkeypatch):
    async def scenario():
        admitted = asyncio.Event()
        prework_seen = asyncio.Event()
        role, _ = _make_role(admitted, prework_seen)
        role._test_history_len = 0
        admitted.set()

        async def append_initial_prompt(self, meta, extra, prompt_token_ids):
            del self, meta, extra, prompt_token_ids
            return 37, 0

        monkeypatch.setattr(
            _TestMoshiRole, "_append_initial_prompt", append_initial_prompt
        )

        inputs = _input_params()
        inputs["requested_prefill"] = True
        outer = role.join_input(
            SimpleNamespace(session_id="session", gc_id="rid"), inputs
        )
        output = await outer.__anext__()
        await outer.aclose()

        assert output == {
            "prefill_len": 37,
            "kv_prefix_len": 0,
            "actual_prefill": True,
        }

    asyncio.run(scenario())


def test_moshi_rejects_base_stream_without_finish(monkeypatch):
    async def scenario():
        admitted = asyncio.Event()
        prework_seen = asyncio.Event()
        base_finalized = asyncio.Event()
        role, lease = _make_role(admitted, prework_seen)

        async def acquire(self, session_id, rid, dp_idx=0):
            del self, session_id, rid
            assert dp_idx == 0
            admitted.set()
            return lease

        async def base_admitted(self, meta, input_params, received_lease):
            del self, meta, input_params
            assert received_lease is lease
            try:
                yield {
                    AUDIO_CODES_KEY: torch.arange(8),
                    "output_text": "partial",
                }
            finally:
                base_finalized.set()

        monkeypatch.setattr(SglangBackend, "_acquire_generate_slot", acquire)
        monkeypatch.setattr(
            SglangBackend, "_generate_admitted", base_admitted
        )

        outer = role.generate(
            SimpleNamespace(session_id="session", gc_id="rid"), _input_params()
        )
        with pytest.raises(SglangBackendException) as captured:
            await outer.__anext__()

        error = captured.value
        assert error.status == "error"
        assert error.data["__backend_error_kind"] == "backend_internal"
        assert error.data["__backend_error_type"] == "RuntimeError"
        assert "without a finish frame" in error.data["__backend_msg"]
        assert isinstance(error.__cause__, RuntimeError)
        assert "without a finish frame" in str(error.__cause__)

        assert prework_seen.is_set()
        assert base_finalized.is_set()
        assert lease.backend_done
        assert "session" in role._reset_required

    asyncio.run(scenario())
