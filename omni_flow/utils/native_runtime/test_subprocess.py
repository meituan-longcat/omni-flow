"""Native parent/child ports: real process and owner-loop integration."""
import asyncio
import sys

import pytest

native = pytest.importorskip("omni_flow_data_flow_v2_native")
from omni_flow.utils.native_runtime.asyncio import call_native

WORKER = r'''
import asyncio, os, sys
# Keep the protocol descriptor private before any model/logger writes stdout.
output = os.dup(1)
os.dup2(2, 1)
import omni_flow_data_flow_v2_native as native
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, call_native
async def main():
    dispatcher = CallbackDispatcher(asyncio.get_running_loop(), native.NativeDispatchPort, native.NativeCompletionPort)
    calls = 0
    async def compute(payload):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return str(calls).encode() + b':' + payload
    try:
        await call_native(native.serve_compute_async, native.NativeCompletionPort,
                          dispatch=dispatcher.port, callback=compute, input_fd=0, output_fd=output, max_frame_bytes=4096)
    finally:
        await dispatcher.close()
        os.close(output)
asyncio.run(main())
'''


def test_native_process_keeps_owner_loop_responsive_and_drains_cancelled_observer():
    async def check():
        child = native.NativeComputeProcess(sys.executable, ['-u', '-c', WORKER], 4, 4096)
        first = asyncio.create_task(call_native(child.exchange_async, native.NativeCompletionPort, payload=b'first'))
        # Let the native call accept before cancelling its Python observer.
        await asyncio.sleep(0.01)
        first.cancel()
        second = asyncio.create_task(call_native(child.exchange_async, native.NativeCompletionPort, payload=b'second'))
        heartbeats = 0
        while not second.done():
            heartbeats += 1
            await asyncio.sleep(0.005)
        assert await second == b'2:second'
        with pytest.raises(asyncio.CancelledError):
            await first
        assert heartbeats >= 5
        assert await call_native(child.close_async, native.NativeCompletionPort) == 0
    asyncio.run(check())


def test_forced_process_abort_reports_failure_without_replaying_work():
    async def check():
        child = native.NativeComputeProcess(sys.executable,
            ['-u', '-c', 'import time;time.sleep(60)'], 2, 4096)
        first = asyncio.create_task(call_native(child.exchange_async,
            native.NativeCompletionPort, payload=b'accepted'))
        await asyncio.sleep(0.01)
        status = await call_native(child.abort_async, native.NativeCompletionPort)
        assert status == -1
        with pytest.raises(RuntimeError):
            await first
        with pytest.raises(RuntimeError, match='closed'):
            await call_native(child.exchange_async, native.NativeCompletionPort, payload=b'late')
    asyncio.run(check())


def test_native_group_fans_out_and_keeps_rank_order():
    async def check():
        group = native.NativeComputeGroup(sys.executable,
            [['-u', '-c', WORKER], ['-u', '-c', WORKER]], 4, 4096,
            [b'init0', b'init1'])
        assert group.is_alive()
        first = asyncio.create_task(call_native(group.exchange_async,
            native.NativeCompletionPort, payloads=[b'a0', b'a1']))
        second = asyncio.create_task(call_native(group.exchange_async,
            native.NativeCompletionPort, payloads=[b'b0', b'b1']))
        assert await first == [b'2:a0', b'2:a1']
        assert await second == [b'3:b0', b'3:b1']
        assert await call_native(group.close_async, native.NativeCompletionPort) == [0, 0]
        assert not group.is_alive()
    asyncio.run(check())


def test_native_process_large_media_frame_preserves_payload_and_rejects_oversize():
    async def check():
        limit = native.DEFAULT_MAX_FRAME_BYTES
        worker = WORKER.replace('max_frame_bytes=4096',
                                'max_frame_bytes=native.DEFAULT_MAX_FRAME_BYTES')
        child = native.NativeComputeProcess(sys.executable, ['-u', '-c', worker], 1, limit)
        try:
            payload = bytes(range(251)) * (24 * 1024 * 1024 // 251)
            assert await call_native(child.exchange_async, native.NativeCompletionPort,
                                     payload=payload) == b'1:' + payload
            with pytest.raises(RuntimeError, match='frame exceeds limit'):
                await call_native(child.exchange_async, native.NativeCompletionPort,
                                  payload=b'x' * (limit + 1))
            assert await call_native(child.exchange_async, native.NativeCompletionPort,
                                     payload=b'next') == b'2:next'
        finally:
            assert await call_native(child.close_async, native.NativeCompletionPort) == 0
    asyncio.run(check())


def test_native_group_initialization_failure_reaps_collective_peers():
    with pytest.raises(RuntimeError):
        native.NativeComputeGroup(sys.executable,
            [['-u', '-c', 'import time;time.sleep(60)'],
             ['-u', '-c', 'import sys;sys.exit(4)']], 2, 4096,
            [b'init', b'init'])


def test_native_group_capacity_wait_keeps_loop_live_and_all_rank_waves_intact():
    async def check():
        group = native.NativeComputeGroup(sys.executable,
            [['-u', '-c', WORKER], ['-u', '-c', WORKER]], 2, 4096,
            [b'init0', b'init1'])
        try:
            calls = [asyncio.create_task(call_native(group.exchange_async,
                native.NativeCompletionPort,
                payloads=[f'{index}:0'.encode(), f'{index}:1'.encode()]))
                for index in range(12)]
            finished = asyncio.gather(*calls, return_exceptions=True)
            heartbeats = 0
            while not finished.done():
                heartbeats += 1
                await asyncio.sleep(0.005)
            replies = await finished
            assert not [reply for reply in replies if isinstance(reply, BaseException)], replies
            waves = set()
            for index, reply in enumerate(replies):
                left, right = [value.split(b':', 1) for value in reply]
                assert left[0] == right[0]
                assert [left[1], right[1]] == [f'{index}:0'.encode(), f'{index}:1'.encode()]
                waves.add(int(left[0]))
            assert waves == set(range(2, 14))
            assert heartbeats >= 5
        finally:
            assert await call_native(group.close_async, native.NativeCompletionPort) == [0, 0]
    asyncio.run(check())


def test_native_group_cancelled_capacity_observer_preserves_owned_wave(tmp_path):
    worker = WORKER.replace("return str(calls).encode() + b':' + payload",
        f"with open({str(tmp_path)!r} + '/' + str(os.getpid()), 'ab') as log: log.write(payload + b'\\n')\n        return str(calls).encode() + b':' + payload")
    async def check():
        group = native.NativeComputeGroup(sys.executable,
            [['-u', '-c', worker], ['-u', '-c', worker]], 1, 4096,
            [b'init0', b'init1'])
        try:
            first = asyncio.create_task(call_native(group.exchange_async,
                native.NativeCompletionPort, payloads=[b'first0', b'first1']))
            cancelled = asyncio.create_task(call_native(group.exchange_async,
                native.NativeCompletionPort, payloads=[b'cancel0', b'cancel1']))
            await asyncio.sleep(0.01)
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            assert await first == [b'2:first0', b'2:first1']
            # Observer cancellation must not discard an owned exchange,
            # even when its Python result is gone before admission.
            last = await call_native(group.exchange_async,
                native.NativeCompletionPort, payloads=[b'last0', b'last1'])
            assert [value.split(b':', 1)[1] for value in last] == [b'last0', b'last1']
            # Admission waiters need not be FIFO. Observe both worker receipts
            # before closing admission; close may reject an unadmitted waiter.
            async def cancelled_wave_completed():
                while sum(b'cancel' in path.read_bytes() for path in tmp_path.iterdir()) != 2:
                    await asyncio.sleep(0.005)
            await asyncio.wait_for(cancelled_wave_completed(), timeout=5)
        finally:
            assert await call_native(group.close_async, native.NativeCompletionPort) == [0, 0]
    asyncio.run(check())
    logs = list(tmp_path.iterdir())
    assert len(logs) == 2
    contents = [p.read_bytes().splitlines() for p in logs]
    assert sorted(sorted(lines) for lines in contents) == sorted([
        sorted([b'init0', b'first0', b'cancel0', b'last0']),
        sorted([b'init1', b'first1', b'cancel1', b'last1'])])
