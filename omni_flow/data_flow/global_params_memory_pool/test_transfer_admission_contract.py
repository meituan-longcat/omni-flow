"""Narrow concurrency contracts for cross-tier transfer admission."""

import threading
from unittest import mock

from omni_flow.data_flow.global_params_memory_pool.slots_manager import (
    SlotsManager,
)


def test_fail_fast_zero_timeout_enters_when_offload_gate_is_free() -> None:
    """``timeout=0`` rejects contention, but must allow immediate progress."""

    manager = SlotsManager("offload-fail-fast", "l1", register_interval=0)
    calls = []

    def offload_impl(_manager, **kwargs):
        calls.append(kwargs)
        return [3], {}

    try:
        with mock.patch.object(SlotsManager, "_offload_impl", new=offload_impl):
            result = manager._offload(
                [], blocking=False, timeout=0.0, req_id="request",
            )
    finally:
        manager.stop()

    assert result == ([3], {})
    assert len(calls) == 1
    assert calls[0]["blocking"] is False
    assert calls[0]["timeout"] == 0.0


def test_nonblocking_zero_timeout_reaches_tier_planning() -> None:
    """A try-once request must not expire before inspecting its first tier."""

    manager = SlotsManager(
        "offload-plan-once", "l1", recomputable=True, register_interval=0,
    )

    class EmptyTier:
        page_id_to_slot = {}

        def match_and_evict(self, *_args, **kwargs):
            assert kwargs["blocking"] is False
            # No wall-clock deadline is required for a non-blocking attempt;
            # the tier's own gates still use ``blocking=False``.
            assert kwargs["timeout"] is None
            return [], {}, [], [], [], {}

    manager.storages = [EmptyTier()]
    try:
        result = manager._offload_impl(
            [], alloc_num=0, blocking=False, timeout=0.0, req_id="request",
        )
    finally:
        manager.stop()

    assert result == ([], {})


def test_offload_gate_is_released_when_the_active_transfer_raises() -> None:
    """A failed owner must wake the next offload without concurrent entry."""

    manager = SlotsManager(
        "offload-gate", "l1", register_interval=0, offload_timeout_s=1.0,
    )
    first_entered = threading.Event()
    allow_first_failure = threading.Event()
    second_call_started = threading.Event()
    second_impl_entered = threading.Event()
    call_lock = threading.Lock()
    call_count = 0
    outcomes = {}

    def offload_impl(_manager, **_kwargs):
        nonlocal call_count
        with call_lock:
            call_index = call_count
            call_count += 1
        if call_index == 0:
            first_entered.set()
            if not allow_first_failure.wait(timeout=2):
                raise TimeoutError("test did not release the first offload")
            raise RuntimeError("injected offload failure")
        second_impl_entered.set()
        return [9], {}

    def first_offload():
        try:
            manager._offload([], req_id="first")
        except BaseException as exc:
            outcomes["first_error"] = exc

    def second_offload():
        second_call_started.set()
        try:
            outcomes["second"] = manager._offload([], req_id="second")
        except BaseException as exc:
            outcomes["second_error"] = exc

    first = threading.Thread(target=first_offload)
    second = threading.Thread(target=second_offload)
    try:
        with mock.patch.object(SlotsManager, "_offload_impl", new=offload_impl):
            first.start()
            assert first_entered.wait(timeout=2)
            second.start()
            assert second_call_started.wait(timeout=2)
            entered_concurrently = second_impl_entered.wait(timeout=0.1)
            allow_first_failure.set()
            first.join(timeout=2)
            second.join(timeout=2)
    finally:
        allow_first_failure.set()
        first.join(timeout=2)
        second.join(timeout=2)
        manager.stop()

    assert not entered_concurrently, "two offloads entered the transfer body"
    assert not first.is_alive()
    assert not second.is_alive()
    assert isinstance(outcomes.get("first_error"), RuntimeError)
    assert "second_error" not in outcomes
    assert outcomes.get("second") == ([9], {})
    assert call_count == 2
