"""Python business adapters for the native Entry HTTP transport.

HTTP socket/framing/stream backpressure and cancellation are native. The web
facade retains business response APIs and can also run under aiohttp test apps;
it does not install an aiohttp server or a second Python IO loop.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime
import logging
from functools import partial
from types import SimpleNamespace

from aiohttp import web as aio_web, WSMessage, WSMsgType, MultipartReader, streams
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.http_context import current_http_exchange
from omni_flow.utils.native_runtime import asyncio as bridge

log = logging.getLogger(__name__)

async def _call(operation, *args, **kwargs):
    return await bridge.call_native(operation, native().NativeCompletionPort, *args, **kwargs)


class Request:
    def __init__(self, exchange):
        self._native_exchange = exchange
        self.method = exchange.method
        self.rel_url = URL(exchange.uri)
        self.path = self.rel_url.path
        self.path_qs = str(self.rel_url)
        self.query = self.rel_url.query
        self.headers = CIMultiDictProxy(CIMultiDict(exchange.headers))
        self.remote = exchange.remote
        self.transport = self
        self._body = None

    def is_closing(self):
        return self._native_exchange.closed

    def close(self):
        self._native_exchange.close()

    async def read(self):
        if self._body is None:
            self._body = self._native_exchange.body
        return self._body

    async def json(self, *, loads=json.loads):
        if loads is json.loads:
            if self._native_exchange.has_json:
                return self._native_exchange.parsed_json()
            return await _call(self._native_exchange.json)
        return loads(await self.read())

    async def text(self):
        return (await self.read()).decode('utf-8')

    async def multipart(self):
        # MIME is a business payload, not HTTP transfer framing. Bounded bytes
        # have already been received and validated by the Rust HTTP parser.
        protocol = SimpleNamespace(_reading_paused=False)
        protocol.pause_reading = lambda: setattr(protocol, '_reading_paused', True)
        protocol.resume_reading = lambda **_: setattr(protocol, '_reading_paused', False)
        reader = streams.StreamReader(protocol, 2**16)
        reader.feed_data(await self.read())
        reader.feed_eof()
        return MultipartReader(self.headers, reader)


class _NativeResponse:
    _exchange = None
    _native_finished = False

    @property
    def prepared(self):
        return self._exchange is not None or super().prepared

    async def prepare(self, request):
        exchange = getattr(request, '_native_exchange', None)
        if exchange is None:
            return await super().prepare(request)
        if self._exchange is None:
            headers = list(self.headers.items())
            for cookie in self.cookies.values():
                headers.append(('Set-Cookie', cookie.output(header='').strip()))
            if not self.keep_alive:
                # None means unspecified; only force-close when requested.
                if self.keep_alive is False:
                    headers.append(('Connection', 'close'))
            exchange.start(self.status, headers)
            self._exchange = exchange
            self._native_head_only = request.method == 'HEAD'
        return self

    async def write(self, data):
        if self._exchange is None:
            return await super().write(data)
        if self._native_finished:
            raise RuntimeError('write after EOF')
        if not self._native_head_only:
            data = bytes(data)
            if not self._exchange.try_write(data, False):
                await _call(self._exchange.write, data=data, eof=False)

    async def write_eof(self, data=b''):
        if self._exchange is None:
            return await super().write_eof(data)
        if self._native_finished:
            return
        # aiohttp Response keeps its body until EOF; StreamResponse subclasses
        # (including OpenAI) produce their own frames through write().
        body = getattr(self, 'body', None)
        if body and not self._native_head_only:
            if isinstance(body, (bytes, bytearray, memoryview)):
                await self.write(body)
            else:
                await body.write(self)
        tail = b'' if self._native_head_only else bytes(data)
        if not self._exchange.try_write(tail, True):
            await _call(self._exchange.write, data=tail, eof=True)
        self._native_finished = True
        self._eof_sent = True

    async def drain(self):
        if self._exchange is None:
            return await super().drain()
        # write already awaits the bounded native send channel.


class StreamResponse(_NativeResponse, aio_web.StreamResponse):
    pass


class Response(_NativeResponse, aio_web.Response):
    pass


_UNSET = object()


def json_response(data=_UNSET, *, text=None, body=None, status=200, reason=None,
                  headers=None, content_type='application/json', dumps=json.dumps):
    if data is not _UNSET:
        if text is not None or body is not None:
            raise ValueError('only one of data, text, or body may be supplied')
        text = dumps(data)
    return Response(text=text, body=body, status=status, reason=reason,
                    headers=headers, content_type=content_type)


class WebSocketResponse(aio_web.WebSocketResponse):
    _native_socket = None
    _native_close_code = None

    async def prepare(self, request):
        if not hasattr(request, '_native_exchange'):
            return await super().prepare(request)
        if self._native_socket is None:
            self._native_socket = await _call(request._native_exchange.websocket,
                max_size=self._max_msg_size, heartbeat=self._heartbeat)
        return self

    @property
    def prepared(self):
        return self._native_socket is not None or super().prepared

    @property
    def closed(self):
        return self._native_socket.closed if self._native_socket is not None else super().closed

    @property
    def close_code(self):
        return self._native_close_code if self._native_socket is not None else super().close_code

    async def send_str(self, data, compress=None):
        if self._native_socket is None:
            return await super().send_str(data, compress=compress)
        await _call(self._native_socket.send, kind=1, data=data.encode('utf-8'), code=0)

    async def send_bytes(self, data, compress=None):
        if self._native_socket is None:
            return await super().send_bytes(data, compress=compress)
        await _call(self._native_socket.send, kind=2, data=bytes(data), code=0)

    async def ping(self, message=b''):
        if self._native_socket is None:
            return await super().ping(message)
        await _call(self._native_socket.send, kind=9, data=message, code=0)

    async def pong(self, message=b''):
        if self._native_socket is None:
            return await super().pong(message)
        await _call(self._native_socket.send, kind=10, data=message, code=0)

    async def receive(self, timeout=None):
        if self._native_socket is None:
            return await super().receive(timeout)
        result = await _call(self._native_socket.receive, timeout=timeout)
        kind, data, code = result
        if kind in (8, 257):
            self._native_close_code = code
        return WSMessage(WSMsgType(kind), data.decode('utf-8') if kind == 1 else code if kind == 8 else data, '')

    async def close(self, *, code=1000, message=b'', drain=True):
        if self._native_socket is None:
            return await super().close(code=code, message=message, drain=drain)
        if self.closed:
            return False
        await _call(self._native_socket.send, kind=8, data=message, code=code)
        self._native_close_code = code
        return True

    async def write_eof(self):
        if self._native_socket is None:
            return await super().write_eof()
        await self.close()


class _Web:
    StreamResponse = StreamResponse
    Response = Response
    WebSocketResponse = WebSocketResponse
    Request = Request
    json_response = staticmethod(json_response)

    def __getattr__(self, name):
        return getattr(aio_web, name)


web = _Web()


from omni_flow.compute_flow.defaults import DEFAULT_HTTP_CLIENT_MAX_SIZE_BYTES


class HttpServer:
    DEFAULT_CLIENT_MAX_SIZE = DEFAULT_HTTP_CLIENT_MAX_SIZE_BYTES

    def __init__(self, host, port, *, loop, role_name='entry', client_max_size=DEFAULT_CLIENT_MAX_SIZE):
        self.host, self.port, self.loop = host, port, loop
        self.role_name, self.client_max_size = role_name, client_max_size
        self._routes = {}
        self._administrative_routes = {}
        self._native_inference_routes = False
        self.middlewares = []
        self.readiness_gate = None
        self._health_provider = None
        self._liveness_provider = None
        self._server = self._dispatcher = None
        self.actual_port = None
        self.register_administrative_route('GET', '/health', self._health)
        self.register_administrative_route('GET', '/ready', self._ready)
        self.register_administrative_route('GET', '/livez', self._livez)

    def set_health_provider(self, provider):
        self._health_provider = provider

    def set_liveness_provider(self, provider):
        self._liveness_provider = provider

    def _evaluate_health_snapshot(self, provider=None):
        provider = self._health_provider if provider is None else provider
        if not callable(provider):
            return {
                'status': 'ready',
                'alive': True,
                'healthy': True,
                'ready': True,
                'health_state': 'idle',
                'busy': False,
                'progress_seq': 0,
                'stall_seconds': 0.0,
                'health_detail': '',
            }
        try:
            snapshot = provider()
            if isinstance(snapshot, dict):
                return snapshot
            ok = bool(snapshot)
            return {'status': 'ready' if ok else 'unhealthy', 'alive': ok, 'healthy': ok, 'ready': ok, 'health_state': 'idle' if ok else 'fatal', 'busy': False, 'progress_seq': 0, 'stall_seconds': 0.0, 'health_detail': ''}
        except Exception as error:
            return {
                'status': 'unhealthy',
                'alive': False,
                'healthy': False,
                'ready': False,
                'health_state': 'fatal',
                'busy': False,
                'progress_seq': 0,
                'stall_seconds': 0.0,
                'health_detail': f'{type(error).__name__}: {error}',
            }

    async def _livez(self, request):
        provider = self._liveness_provider if callable(self._liveness_provider) else self._health_provider
        snapshot = self._evaluate_health_snapshot(provider=provider)
        alive = bool(snapshot.get('alive', True)) and bool(snapshot.get('healthy', True))
        payload = {
            'status': 'alive' if alive else 'unhealthy',
            'role': self.role_name,
            'role_status': snapshot.get('status', 'unknown'),
            'health_state': snapshot.get('health_state', 'idle' if alive else 'fatal'),
            'detail': str(snapshot.get('health_detail', '') or ''),
            'timestamp': datetime.now().isoformat(),
        }
        return json_response(payload, status=200 if alive else 503)

    async def _health(self, request):
        snapshot = self._evaluate_health_snapshot()
        healthy = bool(snapshot.get('healthy', True)) and bool(snapshot.get('alive', True))
        payload = {
            'status': 'healthy' if healthy else 'unhealthy',
            'role': self.role_name,
            'role_status': snapshot.get('status', 'unknown'),
            'health_state': snapshot.get('health_state', 'idle' if healthy else 'fatal'),
            'busy': bool(snapshot.get('busy', False)),
            'progress_seq': int(snapshot.get('progress_seq', 0) or 0),
            'stall_seconds': float(snapshot.get('stall_seconds', 0.0) or 0.0),
            'detail': str(snapshot.get('health_detail', '') or ''),
            'timestamp': datetime.now().isoformat(),
        }
        return json_response(payload, status=200 if healthy else 503)

    async def _ready(self, request):
        snapshot = self._evaluate_health_snapshot()
        ready = bool(snapshot.get('ready', False)) and bool(snapshot.get('healthy', True))
        payload = {
            'status': 'ready' if ready else 'not_ready',
            'role': self.role_name,
            'role_status': snapshot.get('status', 'unknown'),
            'health_state': snapshot.get('health_state', 'idle' if ready else 'fatal'),
            'busy': bool(snapshot.get('busy', False)),
            'detail': str(snapshot.get('health_detail', '') or ''),
            'timestamp': datetime.now().isoformat(),
        }
        if snapshot.get('service_version') is not None:
            payload['service_version'] = snapshot['service_version']
            payload['version_state'] = snapshot.get('version_state')
            payload['version_role_counts'] = snapshot.get('version_role_counts') or {}
            payload['version_missing_roles'] = snapshot.get('version_missing_roles') or []
        return json_response(payload, status=200 if ready else 503)

    @staticmethod
    def _require_native_inference_handler(method, path, handler):
        module = native()
        if isinstance(handler, module.RustImplementation) and handler.kind == 'http':
            handler.require_native_framework()
            return
        if isinstance(handler, module.NativeGraphHttpRoute) and handler.native_only:
            return
        raise TypeError(f'Entry inference route {method} {path} requires a typed native HTTP implementation')

    def require_native_inference_routes(self):
        """Startup-only contract for the Entry inference surface.

        The route's actual native binding supplies implementation evidence.
        Administrative registrations are explicit call sites, never path guesses.
        """
        if self._server is not None:
            raise RuntimeError('bind native inference contract before HTTP start')
        for (method, path), handler in self._routes.items():
            if self._administrative_routes.get((method, path)) is not handler:
                self._require_native_inference_handler(method, path, handler)
        self._native_inference_routes = True

    def _register_route(self, method, path, handler, *, administrative):
        if self._server is not None:
            raise RuntimeError('register routes before HTTP start')
        key = (method.upper(), path)
        if key in self._routes:
            raise ValueError(f'duplicate HTTP route: {key}')
        if self._native_inference_routes and not administrative:
            self._require_native_inference_handler(*key, handler)
        self._routes[key] = handler
        if administrative:
            self._administrative_routes[key] = handler

    def register_route(self, method, path, handler):
        self._register_route(method, path, handler, administrative=False)

    def register_administrative_route(self, method, path, handler):
        """Explicit health/catalog/WebUI/observability registration, not inference."""
        self._register_route(method, path, handler, administrative=True)

    async def _dispatch(self, handler, exchange):
        with bridge.completion_scope(native().NativeCompletionPort):
            exchange.enter_handler()
            request = Request(exchange)
            trace_token = current_http_exchange.set(exchange) if exchange.tracing else None
            try:
                try:
                    response = await handler(request)
                except aio_web.HTTPException as error:
                    response = Response(status=error.status, headers=error.headers, body=error.body)
                # Plain aiohttp responses are common in custom protocol adapters;
                # copy static responses only, never buffer a streamed response.
                if isinstance(response, aio_web.Response) and not isinstance(response, Response):
                    response = Response(status=response.status, headers=response.headers, body=response.body)
                if not isinstance(response, (_NativeResponse, WebSocketResponse)):
                    raise TypeError(f'unsupported HTTP response: {type(response).__name__}')
                await response.prepare(request)
                await response.write_eof()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception('HTTP adapter failed: %s %s', request.method, request.path)
                raise
            finally:
                if trace_token is not None:
                    current_http_exchange.reset(trace_token)

    def start(self):
        if self._server is not None:
            return
        routes = []
        if self._native_inference_routes and self.middlewares:
            raise TypeError('Entry native inference routes cannot use Python middleware')
        for (method, path), handler in self._routes.items():
            if self._native_inference_routes and self._administrative_routes.get((method, path)) is not handler:
                self._require_native_inference_handler(method, path, handler)
            if isinstance(handler, native().RustImplementation):
                if handler.kind != 'http':
                    raise TypeError('HTTP route requires a Rust http implementation')
                if self.middlewares:
                    raise TypeError('Rust HTTP routes require native middleware; Python middleware cannot be silently bypassed')
                routes.append((method, path, handler))
                continue
            if isinstance(handler, native().NativeGraphHttpRoute):
                if not self.middlewares:
                    routes.append((method, path, handler))
                    continue
                if handler.native_only:
                    raise TypeError(f'native-only HTTP route {method} {path} cannot use Python middleware or fallback')
                handler = handler.fallback
            for middleware in reversed(self.middlewares):
                handler = partial(middleware, handler=handler)
            routes.append((method, path, partial(self._dispatch, handler)))
        self._dispatcher = bridge.CallbackDispatcher(self.loop, native().NativeDispatchPort, native().NativeCompletionPort)
        try:
            self._server = native().NativeHttpServer(self.host, self.port,
                routes, self._dispatcher.port, self.client_max_size, self.readiness_gate)
        except BaseException:
            self._dispatcher._close()
            self._dispatcher = None
            raise
        self.actual_port = self._server.port

    def get_actual_port(self):
        return self.actual_port if self.actual_port is not None else self.port

    async def aclose(self):
        server, dispatcher = self._server, self._dispatcher
        if server is None:
            return
        await _call(server.close_owned_async, dispatcher=dispatcher.port,
                    owner_loop=self.loop)
        # Native owners serialize close and retain all physical work if an
        # observer is cancelled. Clear only this successfully closed instance.
        if self._server is server:
            self._server = self._dispatcher = None

    def stop(self):
        if self._server is None:
            return
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if current is self.loop:
            raise RuntimeError('await HttpServer.aclose() from its business loop')
        asyncio.run_coroutine_threadsafe(self.aclose(), self.loop).result()


_DEFAULT_WS_SEND_JSON = WebSocketResponse.send_json
_DEFAULT_WS_SEND_STR = WebSocketResponse.send_str
_DEFAULT_WS_CLOSED = WebSocketResponse.closed


def native_realtime_writer(websocket, session_id, max_pending):
    """Expose the native writer only for the actual default serialization path."""
    from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
    if not isinstance(websocket, WebSocketResponse) or websocket._native_socket is None:
        return None
    if (not is_default_hook(websocket.send_json, _DEFAULT_WS_SEND_JSON)
            or not is_default_hook(websocket.send_str, _DEFAULT_WS_SEND_STR)
            or getattr(type(websocket), 'closed', None) is not _DEFAULT_WS_CLOSED):
        return None
    return native().RealtimeJsonWriter(websocket._native_socket, session_id, max_pending)
