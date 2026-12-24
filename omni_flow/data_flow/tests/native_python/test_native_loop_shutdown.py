"""Physical close receipts on the actual native coroutine owner."""
import asyncio
import threading

import pytest
import test_native_client as harness


def capture_loop(monkeypatch):
    captured = []
    original = asyncio.new_event_loop

    def create():
        loop = original()
        captured.append(loop)
        return loop

    monkeypatch.setattr(asyncio, "new_event_loop", create)
    owner = harness.native.NativeAsyncLoop()
    assert len(captured) == 1
    return owner, captured[0]


def test_close_retries_original_thread_after_stop_notification_failure(monkeypatch):
    owner, loop = capture_loop(monkeypatch)
    original = loop.call_soon_threadsafe
    error = RuntimeError("injected stop notification failure")

    def fail(*args, **kwargs):
        raise error

    try:
        monkeypatch.setattr(loop, "call_soon_threadsafe", fail)
        with pytest.raises(RuntimeError) as caught:
            owner.close()
        assert caught.value is error
        assert not loop.is_closed()
    finally:
        monkeypatch.setattr(loop, "call_soon_threadsafe", original)
        owner.close()
    assert loop.is_closed()
    owner.close()


def test_concurrent_close_cannot_ack_before_original_join(monkeypatch):
    owner, loop = capture_loop(monkeypatch)
    original = loop.call_soon_threadsafe
    entered, release = threading.Event(), threading.Event()
    errors = []

    def block(*args, **kwargs):
        entered.set()
        if not release.wait(10):
            raise TimeoutError("test did not release original stop notification")
        return original(*args, **kwargs)

    def close():
        try:
            owner.close()
        except BaseException as error:
            errors.append(error)

    monkeypatch.setattr(loop, "call_soon_threadsafe", block)
    thread = threading.Thread(target=close)
    thread.start()
    try:
        assert entered.wait(10)
        with pytest.raises(TimeoutError, match="unconfirmed"):
            owner.close()
        assert not loop.is_closed()
    finally:
        release.set()
        thread.join(10)
        monkeypatch.setattr(loop, "call_soon_threadsafe", original)
        assert not thread.is_alive()
        owner.close()
    assert errors == []
    assert loop.is_closed()


def test_owner_loop_cannot_join_itself_and_remains_usable(monkeypatch):
    owner, loop = capture_loop(monkeypatch)

    async def attempt():
        with pytest.raises(RuntimeError, match="own thread"):
            owner.close()
        return threading.get_ident()

    try:
        worker = owner.submit(attempt()).wait()
        assert worker != threading.get_ident()
        assert not loop.is_closed()
        assert owner.submit(attempt()).wait() == worker
    finally:
        owner.close()
    assert loop.is_closed()
