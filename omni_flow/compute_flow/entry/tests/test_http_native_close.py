"""Actual HTTP owners retain callbacks and original dispatch until physical close."""
import asyncio
import threading

import aiohttp
import pytest

from omni_flow.compute_flow.entry.http_adapter import HttpServer, web


def test_cancelled_close_observers_wait_for_original_http_finally():
    async def scenario():
        entered, finalizing, release = (asyncio.Event() for _ in range(3))
        server = HttpServer('127.0.0.1', 0, loop=asyncio.get_running_loop())

        async def handler(request):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                finalizing.set()
                await release.wait()
            return web.json_response({'done': True})

        server.register_route('GET', '/held', handler)
        server.start()
        dispatch = server._dispatcher.port
        async with aiohttp.ClientSession() as client:
            request = asyncio.create_task(client.get(f'http://127.0.0.1:{server.get_actual_port()}/held'))
            await asyncio.wait_for(entered.wait(), 5)
            first = asyncio.create_task(server.aclose())
            second = asyncio.create_task(server.aclose())
            try:
                await asyncio.wait_for(finalizing.wait(), 5)
                first.cancel()
                await asyncio.sleep(0.02)
                first.cancel()
                assert not first.done() and not second.done()
                assert dispatch.fileno() >= 0
            finally:
                release.set()
                results = await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 5)
                await asyncio.gather(request, return_exceptions=True)
            assert isinstance(results[0], asyncio.CancelledError)
            assert results[1] is None
            assert dispatch.fileno() == -1
            await server.aclose()
    asyncio.run(scenario())


def test_http_callback_child_rejects_self_close_without_stopping_server():
    async def scenario():
        server = HttpServer('127.0.0.1', 0, loop=asyncio.get_running_loop())

        async def handler(request):
            with pytest.raises(RuntimeError, match='active callback'):
                await asyncio.create_task(server.aclose())
            return web.json_response({'alive': True})

        server.register_route('GET', '/self-close', handler)
        server.start()
        try:
            async with aiohttp.ClientSession() as client:
                for _ in range(2):
                    async with client.get(f'http://127.0.0.1:{server.get_actual_port()}/self-close') as response:
                        assert await response.json() == {'alive': True}
        finally:
            await server.aclose()
    asyncio.run(scenario())


def test_http_foreign_loop_close_uses_original_dispatch_owner():
    ready = threading.Event()
    holder = {}
    def owner_thread():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        server = HttpServer('127.0.0.1', 0, loop=loop)
        holder.update(loop=loop, server=server)
        loop.call_soon(server.start)
        loop.call_soon(ready.set)
        loop.run_forever()
        loop.close()
    thread = threading.Thread(target=owner_thread)
    thread.start()
    assert ready.wait(5)
    server = holder['server']
    dispatch = server._dispatcher.port
    try:
        asyncio.run(server.aclose())
        assert dispatch.fileno() == -1
        assert server._server is None
    finally:
        holder['loop'].call_soon_threadsafe(holder['loop'].stop)
        thread.join(5)
        assert not thread.is_alive()


def test_http_dispatch_unregister_failure_retains_owner_for_retry(monkeypatch):
    async def scenario():
        loop = asyncio.get_running_loop()
        server = HttpServer('127.0.0.1', 0, loop=loop)
        server.start()
        dispatch = server._dispatcher.port
        fd = dispatch.fileno()
        original = loop.remove_reader
        failures = []
        def unregister(value):
            result = original(value)
            if value == fd and not failures:
                failures.append(value)
                raise RuntimeError('actual HTTP unregister failure')
            return result
        monkeypatch.setattr(loop, 'remove_reader', unregister)
        with pytest.raises(RuntimeError, match='actual HTTP unregister failure'):
            await server.aclose()
        assert server._server is not None
        assert dispatch.fileno() == fd
        await server.aclose()
        assert dispatch.fileno() == -1
        assert server._server is None
    asyncio.run(scenario())
