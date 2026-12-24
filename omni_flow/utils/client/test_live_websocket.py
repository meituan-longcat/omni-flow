"""Live native WebSocket liveness, bounded backpressure and physical close fences."""
import asyncio
import base64
import contextlib
import hashlib

from aiohttp import web,WSMsgType
import pytest
from omni_flow.utils.client import http as client


@contextlib.asynccontextmanager
async def websocket_peer(*,overflow=False):
    closed=asyncio.Event()
    stats={'pongs':0,'opens':0}
    async def handler(request):
        ws=web.WebSocketResponse(autoping=False)
        await ws.prepare(request);stats['opens']+=1
        async def ping():
            while not ws.closed:
                await asyncio.sleep(.03)
                await ws.ping(b'peer-liveness')
        heartbeat=None
        try:
            for index in range(48 if overflow else 2): await ws.send_str(f'message-{index}')
            if not overflow: heartbeat=asyncio.create_task(ping())
            async for message in ws:
                if message.type==WSMsgType.PING: await ws.pong(message.data)
                elif message.type==WSMsgType.PONG: stats['pongs']+=1
        except (ConnectionError,RuntimeError): pass
        finally:
            if heartbeat is not None:
                heartbeat.cancel();await asyncio.gather(heartbeat,return_exceptions=True)
            closed.set()
        return ws
    app=web.Application();app.router.add_get('/ws',handler)
    runner=web.AppRunner(app);await runner.setup()
    site=web.TCPSite(runner,'127.0.0.1',0);await site.start()
    url=f'ws://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/ws'
    try: yield url,closed,stats
    finally: await runner.cleanup()


@pytest.mark.asyncio
async def test_slow_application_reader_keeps_native_ping_pong_running():
    async with websocket_peer() as (url,closed,stats), client.ClientSession() as session:
        async with session.ws_connect(url,heartbeat=.05) as ws:
            await asyncio.sleep(.3)
            assert stats['pongs']>=2
            assert (await anext(ws)).data=='message-0'
            assert (await anext(ws)).data=='message-1'
            assert not closed.is_set()
        await asyncio.wait_for(closed.wait(),2)


@pytest.mark.asyncio
async def test_slow_consumer_overflow_fails_explicitly_after_peer_close():
    async with websocket_peer(overflow=True) as (url,closed,_), client.ClientSession() as session:
        started = asyncio.get_running_loop().time()
        async with session.ws_connect(url,heartbeat=.05) as ws:
            await asyncio.wait_for(closed.wait(),2)
            assert asyncio.get_running_loop().time() - started >= .08
            count=0
            with pytest.raises(client.ClientTimeoutError,match='slow consumer: incoming backpressure timeout'):
                async with asyncio.timeout(2):
                    async for message in ws:
                        assert message.type==client.WSMsgType.TEXT
                        count+=1
            assert count<=32


@pytest.mark.asyncio
async def test_burst_beyond_queue_capacity_waits_for_consumer_without_dropping():
    async with websocket_peer(overflow=True) as (url, closed, _), client.ClientSession() as session:
        async with session.ws_connect(url, heartbeat=.05) as ws:
            # Let the peer fill the bounded queue before the Python reader runs.
            # This is a normal burst, shorter than the shared IO wait budget.
            await asyncio.sleep(.03)
            values = []
            async with asyncio.timeout(2):
                for _ in range(48):
                    values.append((await anext(ws)).data)
                    await asyncio.sleep(.001)
            assert values == [f'message-{index}' for index in range(48)]
            assert not closed.is_set()
        await asyncio.wait_for(closed.wait(), 2)


@contextlib.asynccontextmanager
async def unread_tcp_websocket():
    release,ready,closed=asyncio.Event(),asyncio.Event(),asyncio.Event()
    tasks=set()
    async def handler(reader,writer):
        task=asyncio.current_task();tasks.add(task)
        try:
            header=await reader.readuntil(b'\r\n\r\n')
            fields=dict(line.split(b':',1) for line in header.split(b'\r\n')[1:] if b':' in line)
            key=next(value.strip() for name,value in fields.items() if name.lower()==b'sec-websocket-key')
            accept=base64.b64encode(hashlib.sha1(key+b'258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest())
            writer.write(b'HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: '+accept+b'\r\n\r\n')
            await writer.drain();ready.set()
            # Keep the peer unread until the native write has failed/cancelled.
            # StreamReader will pause TCP input at its bounded high-water mark.
            await release.wait()
            while await reader.read(1024*1024): pass
        except (ConnectionError,asyncio.IncompleteReadError): pass
        finally:
            writer.close()
            with contextlib.suppress(ConnectionError): await writer.wait_closed()
            closed.set();tasks.discard(task)
    server=await asyncio.start_server(handler,'127.0.0.1',0)
    try: yield f'ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/ws',ready,release,closed
    finally:
        release.set();server.close();await server.wait_closed()
        for task in list(tasks): task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)


@pytest.mark.asyncio
async def test_blocked_write_has_heartbeat_deadline_and_joins_physical_socket():
    async with unread_tcp_websocket() as (url,ready,release,closed), client.ClientSession() as session:
        async with session.ws_connect(url,heartbeat=.05) as ws:
            await ready.wait()
            with pytest.raises(client.ClientTimeoutError):
                await asyncio.wait_for(ws.send_bytes(b'x'*(32*1024*1024)),2)
            release.set()
            # send failure itself has joined the owner; context exit is not
            # required to make the peer observe physical EOF.
            await asyncio.wait_for(closed.wait(),2)


@pytest.mark.asyncio
async def test_cancelled_blocked_write_keeps_close_fence_through_second_cancel():
    async with unread_tcp_websocket() as (url,ready,release,closed), client.ClientSession() as session:
        async def send():
            async with session.ws_connect(url,heartbeat=20) as ws:
                await ws.send_bytes(b'x'*(32*1024*1024))
        task=asyncio.create_task(send())
        await asyncio.wait_for(ready.wait(),2)
        await asyncio.sleep(.05)
        task.cancel();asyncio.get_running_loop().call_later(.001,task.cancel)
        with pytest.raises(asyncio.CancelledError): await asyncio.wait_for(task,2)
        release.set();await asyncio.wait_for(closed.wait(),2)


@pytest.mark.asyncio
async def test_shared_connector_serializes_websocket_startup_until_physical_close():
    async with websocket_peer() as (url,closed,stats), client.ClientSession(connector=client.TCPConnector(limit=1)) as session:
        first=session.ws_connect(url,heartbeat=.1)
        await first.__aenter__()
        second=session.ws_connect(url,heartbeat=.1)
        startup=asyncio.create_task(second.__aenter__())
        await asyncio.sleep(.05)
        assert not startup.done() and stats['opens']==1
        await first.close()
        await asyncio.wait_for(startup,2)
        assert stats['opens']==2 and (await anext(second)).data=='message-0'
        await second.close();await asyncio.wait_for(closed.wait(),2)


@pytest.mark.asyncio
async def test_cancelled_websocket_capacity_wait_does_not_steal_next_permit():
    async with websocket_peer() as (url,closed,stats), client.ClientSession(connector=client.TCPConnector(limit=1)) as session:
        first=session.ws_connect(url,heartbeat=.1)
        await first.__aenter__()
        queued=session.ws_connect(url,heartbeat=.1)
        startup=asyncio.create_task(queued.__aenter__())
        await asyncio.sleep(.05)
        assert not startup.done() and stats['opens']==1
        startup.cancel();asyncio.get_running_loop().call_later(.001,startup.cancel)
        with pytest.raises(asyncio.CancelledError): await asyncio.wait_for(startup,2)
        assert stats['opens']==1
        await first.close()
        async with session.ws_connect(url,heartbeat=.1) as successor:
            assert (await anext(successor)).data=='message-0'
        assert stats['opens']==2
        await asyncio.wait_for(closed.wait(),2)


@pytest.mark.asyncio
async def test_http_and_websocket_share_the_same_connector_capacity():
    release = asyncio.Event()
    opened = asyncio.Event()
    async def hold_http(request):
        response = web.StreamResponse(headers={'Content-Length': '1000000'})
        await response.prepare(request)
        await response.write(b'x')
        await release.wait()
        return response
    async def websocket(request):
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        opened.set()
        await socket.send_str('shared-pool')
        async for _ in socket: pass
        return socket
    app = web.Application()
    app.router.add_get('/hold', hold_http)
    app.router.add_get('/ws', websocket)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '127.0.0.1', 0)
    await site.start()
    authority = f'127.0.0.1:{site._server.sockets[0].getsockname()[1]}'
    try:
        async with client.ClientSession(connector=client.TCPConnector(limit=1)) as session:
            response = session.get(f'http://{authority}/hold')
            await response.__aenter__()
            socket = session.ws_connect(f'ws://{authority}/ws', heartbeat=.1)
            startup = asyncio.create_task(socket.__aenter__())
            await asyncio.sleep(.05)
            assert not startup.done() and not opened.is_set()
            await response.close()
            await asyncio.wait_for(startup, 2)
            assert (await anext(socket)).data == 'shared-pool'
            await socket.close()
    finally:
        release.set()
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["connect", "heartbeat"])
async def test_native_clock_range_is_rejected_before_websocket_open(field):
    timeout = client.ClientTimeout(connect=1e19) if field == "connect" else client.ClientTimeout()
    async with websocket_peer() as (url, closed, stats), client.ClientSession(timeout=timeout, connector=client.TCPConnector(limit=1)) as session:
        with pytest.raises(client.ClientConnectionError, match=r"native clock range|heartbeat is too large"):
            async with session.ws_connect(url, heartbeat=1e19 if field == "heartbeat" else .05):
                pytest.fail("invalid clock budget opened WebSocket")
        assert stats['opens'] == 0
        session.timeout = client.ClientTimeout()
        async with asyncio.timeout(2), session.ws_connect(url, heartbeat=.05) as ws:
            assert (await anext(ws)).data == 'message-0'
        await asyncio.wait_for(closed.wait(), 2)
        assert stats['opens'] == 1
