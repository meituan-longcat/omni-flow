"""A synchronous compute host joins shared async IO without holding its GIL."""
import asyncio
import threading

import omni_flow_data_flow_v2_native as native
import pytest


def test_native_join_allows_python_continuations_and_propagates_failure():
    owner = native.NativeAsyncLoop()
    caller = threading.get_ident()
    async def complete():
        await asyncio.sleep(.01)
        assert threading.get_ident() != caller
        return 17
    async def fail():
        await asyncio.sleep(.01)
        raise ValueError("physical read failed")
    try:
        assert owner.submit(complete()).wait() == 17
        with pytest.raises(ValueError, match="physical read failed"):
            owner.submit(fail()).wait()
    finally:
        owner.close()


def test_native_join_rejects_owner_thread_wait():
    owner = native.NativeAsyncLoop()
    async def ready():
        return 1
    receipt = owner.submit(ready())
    receipt.wait()
    async def nested():
        with pytest.raises(RuntimeError, match="own thread"):
            receipt.wait()
    try:
        owner.submit(nested()).wait()
    finally:
        owner.close()
