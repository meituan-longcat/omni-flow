"""Real sockets verify the live Rust client's lifecycle and wire semantics."""
import asyncio
import contextlib
import ssl
import subprocess

import pytest

from omni_flow.utils.client import http as native_http


@contextlib.asynccontextmanager
async def serve(handler, *, tls=None):
    tasks = set()
    async def connection(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        try:
            await handler(reader, writer)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, ssl.SSLError):
                pass
            tasks.discard(task)
    server = await asyncio.start_server(connection, '127.0.0.1', 0, ssl=tls)
    try:
        yield f'{"https" if tls else "http"}://127.0.0.1:{server.sockets[0].getsockname()[1]}'
    finally:
        server.close()
        await server.wait_closed()
        for task in list(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_incremental_bytes_timing_and_peer_drain():
    consumed = asyncio.Event()
    closed = asyncio.Event()
    async def handler(reader, writer):
        await reader.readuntil(b'\r\n\r\n')
        writer.write(b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n3\r\na\r\n\r\n')
        await writer.drain()
        await asyncio.wait_for(consumed.wait(), 2)
        writer.write(b'3\r\nb\r\n\r\n0\r\n\r\n')
        await writer.drain()
        await reader.read()
        closed.set()
    async with serve(handler) as url, native_http.ClientSession() as session:
        async with session.get(url) as response:
            chunks = response.content.iter_any()
            assert await anext(chunks) == b'a\r\n'
            assert response.started_ns > 0 and response.drained_ns is None
            consumed.set()
            assert b''.join([chunk async for chunk in chunks]) == b'b\r\n'
            assert response.drained_ns >= response.started_ns
            before = response.elapsed_ms
            await asyncio.sleep(.02)
            assert response.elapsed_ms == before
        await asyncio.wait_for(closed.wait(), 2)


@pytest.mark.asyncio
async def test_cancel_pending_read_joins_socket_and_releases_capacity():
    closed = asyncio.Event()
    ready = asyncio.Event()
    async def handler(reader, writer):
        await reader.readuntil(b'\r\n\r\n')
        writer.write(b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n')
        await writer.drain()
        ready.set()
        await reader.read()
        closed.set()
    async with serve(handler) as url, native_http.ClientSession(connector=native_http.TCPConnector(limit=1)) as session:
        async def consume():
            async with session.get(url) as response:
                await response.read()
        task = asyncio.create_task(consume())
        await ready.wait()
        await asyncio.sleep(.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(closed.wait(), 2)
        # The permit is released by the physical close fence, not GC.
        async with session.get(url, timeout=native_http.ClientTimeout(total=.5)) as response:
            assert response.status == 200


@pytest.mark.asyncio
async def test_total_timeout_and_full_non_success_body():
    async def handler(reader, writer):
        request = await reader.readuntil(b'\r\n\r\n')
        if b'/error ' in request:
            data = b'failure-' * 5000
            writer.write(b'HTTP/1.1 503 Unavailable\r\nContent-Length: '+str(len(data)).encode()+b'\r\n\r\n'+data)
            await writer.drain()
        else:
            await reader.read()
    async with serve(handler) as url, native_http.ClientSession() as session:
        async with session.get(url+'/error') as response:
            assert response.status == 503
            assert await response.read() == b'failure-' * 5000
        request = session.get(url+'/hang', timeout=native_http.ClientTimeout(total=.03))
        with pytest.raises(asyncio.TimeoutError):
            async with request:
                pass
        assert request.drained_ns >= request.started_ns > 0


@pytest.mark.asyncio
async def test_redirect_strips_cross_origin_credentials():
    captured = []
    async def target(reader, writer):
        captured.append(await reader.readuntil(b'\r\n\r\n'))
        writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok')
        await writer.drain()
    async with serve(target) as destination:
        async def redirect(reader, writer):
            await reader.readuntil(b'\r\n\r\n')
            writer.write(f'HTTP/1.1 302 Found\r\nLocation: {destination}\r\nContent-Length: 0\r\n\r\n'.encode())
            await writer.drain()
        async with serve(redirect) as url, native_http.ClientSession() as session:
            async with session.get(url, headers={'Authorization':'Bearer test-secret', 'Cookie':'secret=test'}) as response:
                assert await response.read() == b'ok'
            assert b'test-secret' not in captured[0] and b'secret=test' not in captured[0]
            async with session.get(url, allow_redirects=False) as response:
                assert response.status == 302


@pytest.mark.asyncio
async def test_https_certificate_validation_and_explicit_probe_override(tmp_path):
    cert, key = tmp_path/'cert.pem', tmp_path/'key.pem'
    subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-keyout',str(key),'-out',str(cert),'-days','1','-subj','/CN=localhost'],check=True,capture_output=True)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, key)
    async def handler(reader, writer):
        await reader.readuntil(b'\r\n\r\n')
        writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\ntls')
        await writer.drain()
    async with serve(handler, tls=tls) as url:
        async with native_http.ClientSession() as session:
            with pytest.raises(native_http.ClientError):
                async with session.get(url):
                    pass
        async with native_http.ClientSession(connector=native_http.TCPConnector(ssl=False)) as session:
            async with session.get(url) as response:
                assert await response.read() == b'tls'


@pytest.mark.asyncio
async def test_verified_tls_shared_by_live_http_batch_and_websocket(tmp_path, monkeypatch):
    from aiohttp import web
    from omni_flow.utils.client import batch as native_client
    cert, key = tmp_path/'ca.pem', tmp_path/'key.pem'
    subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-keyout',str(key),'-out',str(cert),
        '-days','1','-subj','/CN=localhost','-addext','subjectAltName=IP:127.0.0.1,DNS:localhost'],check=True,capture_output=True)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, key)
    async def http(request):
        return web.json_response({'text':'verified'})
    async def ws(request):
        peer = web.WebSocketResponse()
        await peer.prepare(request)
        async for message in peer:
            if message.type == web.WSMsgType.TEXT:
                await peer.send_str(message.data)
                break
        await peer.close()
        return peer
    app=web.Application()
    app.router.add_get('/http',http)
    app.router.add_post('/http',http)
    app.router.add_get('/ws',ws)
    runner=web.AppRunner(app)
    await runner.setup()
    site=web.TCPSite(runner,'127.0.0.1',0,ssl_context=tls)
    await site.start()
    port=site._server.sockets[0].getsockname()[1]
    try:
        # Trust the test CA explicitly, while retaining certificate and hostname checks.
        monkeypatch.setenv('SSL_CERT_FILE',str(cert))
        async with native_http.ClientSession() as session:
            async with session.get(f'https://127.0.0.1:{port}/http') as response:
                assert await response.json() == {'text':'verified'}
            async with session.ws_connect(f'wss://127.0.0.1:{port}/ws') as socket:
                await socket.send_str('verified-wss')
                message=await anext(socket)
                assert message.type==native_http.WSMsgType.TEXT and message.data=='verified-wss'
        report=await native_client.async_run_batch([dict(url=f'https://127.0.0.1:{port}/http',body=b'{}',framing='json',terminal=None)],[],
            concurrency=1,warmup_concurrency=1,timeout_s=3,directory=tmp_path/'batch')
        assert report['passed'] and len(report['requests'])==1
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_idle_total_expiry_closes_peer_and_releases_capacity():
    closed = asyncio.Event()
    async def handler(reader, writer):
        await reader.readuntil(b'\r\n\r\n')
        writer.write(b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n')
        await writer.drain()
        await reader.read()
        closed.set()
    async with serve(handler) as url, native_http.ClientSession(connector=native_http.TCPConnector(limit=1)) as session:
        async with session.get(url, timeout=native_http.ClientTimeout(total=.05)) as first:
            # No next/read/close call: the Rust lifetime owner must expire itself.
            await asyncio.wait_for(closed.wait(), 1)
            async with session.get(url, timeout=native_http.ClientTimeout(total=.5)) as second:
                assert second.status == 200
            assert first.drained_ns >= first.started_ns > 0
            with pytest.raises(native_http.ClientTimeoutError):
                await first.read()


@pytest.mark.asyncio
async def test_connect_budget_covers_native_capacity_wait():
    async def handler(reader, writer):
        await reader.readuntil(b'\r\n\r\n')
        writer.write(b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n')
        await writer.drain()
        await reader.read()
    async with serve(handler) as url, native_http.ClientSession(connector=native_http.TCPConnector(limit=1)) as session:
        async with session.get(url, timeout=native_http.ClientTimeout(total=None)):
            second = session.get(url, timeout=native_http.ClientTimeout(total=None, connect=.03))
            with pytest.raises(native_http.ClientTimeoutError):
                async with asyncio.timeout(.5), second:
                    pass
            assert second.drained_ns >= second.started_ns > 0


@pytest.mark.asyncio
async def test_closed_responses_release_bodies_and_owners_before_session_exit():
    import gc
    import weakref

    body = b'x' * 65536
    async def handler(reader, writer):
        await reader.readuntil(b'\r\n\r\n')
        writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: '+str(len(body)).encode()+b'\r\n\r\n'+body)
        await writer.drain()

    references = []
    async with serve(handler) as url, native_http.ClientSession() as session:
        for _ in range(12):
            async with session.get(url) as response:
                assert await response.read() == body
                references.append(weakref.ref(response))
            assert not session._responses
            del response
        gc.collect()
        assert all(reference() is None for reference in references)


@pytest.mark.asyncio
async def test_batch_never_reuses_plain_connection_for_https(tmp_path):
    from omni_flow.utils.client import batch
    requests = []
    async def handler(reader, writer):
        try:
            while True:
                header = await reader.readuntil(b'\r\n\r\n')
                requests.append(header)
                fields = {line.split(b':',1)[0].lower():line.split(b':',1)[1].strip() for line in header.split(b'\r\n') if b':' in line}
                await reader.readexactly(int(fields.get(b'content-length', b'0')))
                writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}')
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
    async with serve(handler) as url:
        report = await batch.async_run_batch([dict(url=value,body=b'{}',framing='json',terminal=None)
            for value in (url,url.replace('http://','https://'))],[],concurrency=1,warmup_concurrency=1,
            timeout_s=.2,directory=tmp_path/'batch')
        assert not report['passed']
        assert report['requests'][0]['error'] is None
        assert report['requests'][1]['error'] is not None
        assert len(requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["total", "connect", "sock_connect", "sock_read"])
@pytest.mark.parametrize("value", [1e308, 1e19])
async def test_out_of_range_native_timeout_is_an_error_and_pool_remains_reusable(field, value):
    seen = []
    async def handler(reader, writer):
        seen.append(await reader.readuntil(b"\r\n\r\n"))
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
        await writer.drain()
        await reader.read()
    # Actual binding/owned Future rejects parameters before IO. A subsequent
    # real request on the same capacity-one pool proves physical retirement.
    async with serve(handler) as url, native_http.ClientSession(connector=native_http.TCPConnector(limit=1)) as session:
        invalid = native_http.ClientTimeout(total=None, **{field: value}) if field != "total" else native_http.ClientTimeout(total=value)
        with pytest.raises(native_http.ClientConnectionError, match="native (duration|clock) range"):
            async with session.get(url, timeout=invalid):
                pytest.fail("invalid timeout entered response")
        assert not seen
        async with asyncio.timeout(2), session.get(url) as response:
            assert await response.read() == b"ok"
        assert len(seen) == 1
