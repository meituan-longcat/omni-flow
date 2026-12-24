"""Browser-stub/WebUI/native backend WebSocket forwarding and physical close."""
import asyncio
import threading
from types import SimpleNamespace

import aiohttp
from aiohttp import web, WSMsgType
import pytest

from omni_flow.deploy.webui import server


@pytest.fixture
def ws_backend(monkeypatch):
    def forbidden_client(*args, **kwargs):
        raise AssertionError('WebUI attempted Python WebSocket transport')
    monkeypatch.setattr(aiohttp, 'ClientSession', forbidden_client)
    loop=asyncio.new_event_loop();ready=threading.Event();closed=threading.Event()
    state=SimpleNamespace(received=[],opens=0,url='',runner=None)
    async def handler(request):
        ws=web.WebSocketResponse()
        await ws.prepare(request);state.opens+=1
        try:
            await ws.send_str('backend-ready')
            await ws.send_bytes(b'backend-binary')
            async for message in ws:
                if message.type==WSMsgType.TEXT:
                    state.received.append(('text',message.data))
                    if message.data=='backend-close':
                        await ws.close();break
                    await ws.send_str('echo:'+message.data)
                elif message.type==WSMsgType.BINARY:
                    state.received.append(('binary',message.data))
                    await ws.send_bytes(b'echo:'+message.data)
        finally:
            closed.set()
        return ws
    async def setup():
        app=web.Application();app.router.add_get('/realtime',handler)
        state.runner=web.AppRunner(app);await state.runner.setup()
        site=web.TCPSite(state.runner,'127.0.0.1',0);await site.start()
        state.url=f'ws://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/realtime'
    def run():
        asyncio.set_event_loop(loop);loop.run_until_complete(setup());ready.set();loop.run_forever()
    thread=threading.Thread(target=run);thread.start();assert ready.wait(5)
    try: yield state,closed
    finally:
        asyncio.run_coroutine_threadsafe(state.runner.cleanup(),loop).result(5)
        loop.call_soon_threadsafe(loop.stop);thread.join(5);loop.close()


class Browser:
    def __init__(self):
        self.query_params={'model':'fixture','session_id':'native-ws-session','client_id':'native-browser-client-0001'}
        self.incoming=asyncio.Queue();self.outgoing=[]
        self.changed=asyncio.Event();self.accepted=False;self.closed=False
    async def accept(self): self.accepted=True
    async def receive(self): return await self.incoming.get()
    async def send_text(self, value): self.outgoing.append(('text',value));self.changed.set()
    async def send_bytes(self, value): self.outgoing.append(('binary',value));self.changed.set()
    async def send_json(self, value): self.outgoing.append(('json',value));self.changed.set()
    async def close(self, **kwargs): self.closed=True
    async def wait_messages(self, count):
        async with asyncio.timeout(3):
            while len(self.outgoing)<count:
                self.changed.clear()
                if len(self.outgoing)<count: await self.changed.wait()


def route_to_backend(monkeypatch, state):
    async def target(model, query, *, client_namespace):
        assert model=='fixture' and client_namespace=='native-browser-client-0001'
        return state.url
    monkeypatch.setattr(server,'_realtime_proxy_target',target)


def test_proxy_forwards_text_and_binary_both_directions_then_joins_browser_disconnect(monkeypatch,ws_backend):
    state,closed=ws_backend;route_to_backend(monkeypatch,state)
    async def scenario():
        browser=Browser()
        await browser.incoming.put({'type':'websocket.receive','text':'from-browser'})
        await browser.incoming.put({'type':'websocket.receive','bytes':b'\0browser-binary'})
        task=asyncio.create_task(server.api_realtime(browser))
        await browser.wait_messages(4)
        assert set(browser.outgoing)=={('text','backend-ready'),('binary',b'backend-binary'),
            ('text','echo:from-browser'),('binary',b'echo:\0browser-binary')}
        await browser.incoming.put({'type':'websocket.disconnect'})
        await asyncio.wait_for(task,3)
        assert browser.accepted and browser.closed and closed.wait(1)
        assert state.received==[('text','from-browser'),('binary',b'\0browser-binary')]
    asyncio.run(scenario())
    assert state.opens==1


def test_backend_close_stops_browser_pump_and_closes_frontend(monkeypatch,ws_backend):
    state,closed=ws_backend;route_to_backend(monkeypatch,state)
    async def scenario():
        browser=Browser()
        await browser.incoming.put({'type':'websocket.receive','text':'backend-close'})
        await asyncio.wait_for(server.api_realtime(browser),3)
        assert browser.accepted and browser.closed and closed.wait(1)
        assert state.received==[('text','backend-close')]
    asyncio.run(scenario())


def test_asgi_cancellation_joins_native_ws_before_handler_finishes(monkeypatch,ws_backend):
    state,closed=ws_backend;route_to_backend(monkeypatch,state)
    async def scenario():
        browser=Browser();task=asyncio.create_task(server.api_realtime(browser))
        await browser.wait_messages(2)
        task.cancel()
        asyncio.get_running_loop().call_later(.001,task.cancel)
        with pytest.raises(asyncio.CancelledError): await asyncio.wait_for(task,3)
        assert browser.closed and closed.wait(1)
    asyncio.run(scenario())
