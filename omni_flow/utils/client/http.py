"""Thin application adapter for the shared Rust live HTTP/WebSocket client.

Python encodes inputs and decodes outputs. Socket IO, capacity, clocks, TLS,
timeouts, heartbeat and cancellation fences belong to the native client.
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
import importlib
import json as _json
import uuid
from urllib.parse import urlencode, urlsplit, urlunsplit

from omni_flow.utils.native_runtime.asyncio import completion_scope


class ClientError(RuntimeError):
    pass


class ClientConnectionError(ClientError):
    pass


class ClientTimeoutError(ClientConnectionError, asyncio.TimeoutError):
    pass


@dataclass(frozen=True)
class ClientTimeout:
    total: float | None = 300
    connect: float | None = None
    sock_connect: float | None = None
    sock_read: float | None = None


class TCPConnector:
    def __init__(self, *, limit=100, ssl=True):
        self.limit = limit
        self.verify_tls = ssl is not False
        self._pool = None

    def pool(self):
        if self._pool is None:
            self._pool = _native().NativeHttpPool(self.limit)
        return self._pool


def _native():
    module = importlib.import_module('omni_flow_client_native')
    if not hasattr(module, 'NativeHttpExchange'):
        raise RuntimeError('Install the OmniFlow native client binding: live Rust client is unavailable')
    return module


class Headers(Mapping):
    def __init__(self, values=()):
        self._values = {str(k).lower(): str(v) for k, v in dict(values).items()}

    def __getitem__(self, key):
        return self._values[key.lower()]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)


class FormData:
    """Offline multipart encoding; never performs IO."""
    def __init__(self):
        self._fields = []

    def add_field(self, name, value, *, filename=None, content_type=None):
        if not isinstance(value, (str, bytes, bytearray, memoryview)):
            raise TypeError('multipart fields must be prepared bytes or strings')
        self._fields.append((name, value, filename, content_type))

    def encode(self):
        boundary = uuid.uuid4().hex
        parts = []
        def quote(value):
            return str(value).replace('\r', '%0D').replace('\n', '%0A').replace('"', '%22')
        for name, value, filename, content_type in self._fields:
            header = f'--{boundary}\r\nContent-Disposition: form-data; name="{quote(name)}"'
            if filename is not None:
                header += f'; filename="{quote(filename)}"'
            if content_type is not None:
                if '\r' in content_type or '\n' in content_type:
                    raise ValueError('invalid multipart content type')
                header += f'\r\nContent-Type: {content_type}'
            parts.extend([header.encode() + b'\r\n\r\n', value.encode() if isinstance(value, str) else bytes(value), b'\r\n'])
        parts.append(f'--{boundary}--\r\n'.encode())
        return b''.join(parts), f'multipart/form-data; boundary={boundary}'


class _NativeOwner:
    async def _call(self, op, spec='', body=b''):
        native = _native()
        with completion_scope(native.NativeCompletionPort) as port:
            try:
                meta, data = await self._owner.call_async(op, spec, body, asyncio.get_running_loop(), port)
                return _json.loads(meta), data
            except RuntimeError as exc:
                if 'timeout' in str(exc).lower():
                    raise ClientTimeoutError(str(exc)) from exc
                raise ClientConnectionError(str(exc)) from exc

    async def close(self):
        # Keep the completion port alive through physical drain, even when an
        # ASGI task is cancelled repeatedly while unwinding its response.
        if self._closed:
            return
        task = asyncio.create_task(self._call('close'))
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
        task.result()
        self._closed = True
        session, self._session = self._session, None
        if session is not None:
            session._responses.remove(self)
        self._spec = None
        if hasattr(self, '_request_body'):
            self._request_body = None
        if cancelled:
            raise asyncio.CancelledError

    async def __aexit__(self, *exc):
        await self.close()


class Response(_NativeOwner):
    def __init__(self, session, method, url, *, json=None, data=None, headers=None,
                 params=None, allow_redirects=True, timeout=None):
        if session._closed:
            raise ClientError('client session is closed')
        self._owner = _native().NativeHttpExchange(session.connector.pool())
        self._closed = False
        self._session = session
        self._eof = False
        self._body = None
        self._buffer = bytearray()
        self.content = self
        self.status = 0
        self.headers = Headers()
        self.url = str(url)
        if params:
            parsed = urlsplit(self.url)
            query = '&'.join(filter(None, [parsed.query, urlencode(params, doseq=True)]))
            self.url = urlunsplit(parsed._replace(query=query))
        request_headers = dict(session.headers)
        request_headers.update(headers or {})
        if json is not None:
            if data is not None:
                raise ValueError('json and data are mutually exclusive')
            body = _json.dumps(json, ensure_ascii=False, allow_nan=False).encode()
            content_type = 'application/json'
        elif isinstance(data, FormData):
            body, content_type = data.encode()
        elif isinstance(data, Mapping):
            body, content_type = urlencode(data, doseq=True).encode(), 'application/x-www-form-urlencoded'
        elif data is None:
            body, content_type = b'', None
        elif isinstance(data, str):
            body, content_type = data.encode(), 'text/plain; charset=utf-8'
        else:
            body, content_type = bytes(data), 'application/octet-stream'
        if content_type and not any(k.lower() == 'content-type' for k in request_headers):
            request_headers['Content-Type'] = content_type
        # This client deliberately requests identity encoding; raw SSE/media
        # bytes retain their original framing and are not silently compressed.
        if not any(k.lower() == 'accept-encoding' for k in request_headers):
            request_headers['Accept-Encoding'] = 'identity'
        timeout = timeout or session.timeout
        self._spec = _json.dumps(dict(url=self.url, method=method, headers=request_headers,
            connect_timeout=timeout.connect, socket_timeout=timeout.sock_connect,
            read_timeout=timeout.sock_read, total_timeout=timeout.total,
            redirects=allow_redirects, verify_tls=session.connector.verify_tls))
        self._request_body = body
        session._responses.append(self)

    @property
    def started_ns(self):
        return self._owner.timing()[0] or None

    @property
    def drained_ns(self):
        return self._owner.timing()[1] or None

    @property
    def elapsed_ms(self):
        start, end = self._owner.timing()
        return (end - start) / 1e6 if start and end else None

    @property
    def content_type(self):
        return self.headers.get('content-type', 'application/octet-stream').split(';', 1)[0].strip().lower()

    async def __aenter__(self):
        try:
            meta, _ = await self._call('start', self._spec, self._request_body)
            self.status, self.headers, self.url = meta['status'], Headers(meta['headers']), meta['url']
            self._spec = self._request_body = None
            return self
        except BaseException:
            await self.close()
            raise

    async def _next(self):
        if self._eof:
            return b''
        meta, data = await self._call('read')
        self._eof = meta.get('eof', False)
        return data

    async def iter_any(self):
        if self._buffer:
            data = bytes(self._buffer)
            self._buffer.clear()
            yield data
        while not self._eof:
            data = await self._next()
            if data:
                yield data

    async def iter_chunked(self, size):
        if size <= 0:
            raise ValueError('chunk size must be positive')
        async for data in self.iter_any():
            for offset in range(0, len(data), size):
                yield data[offset:offset + size]

    def __aiter__(self):
        return self

    async def __anext__(self):
        while True:
            index = self._buffer.find(b'\n')
            if index >= 0:
                value = bytes(self._buffer[:index + 1])
                del self._buffer[:index + 1]
                return value
            if self._eof:
                if self._buffer:
                    value = bytes(self._buffer)
                    self._buffer.clear()
                    return value
                raise StopAsyncIteration
            self._buffer.extend(await self._next())

    async def read(self):
        if self._body is None:
            self._body = b''.join([chunk async for chunk in self.iter_any()])
        return self._body

    async def text(self, *, encoding=None, errors='strict'):
        if encoding is None:
            encoding = 'utf-8'
            for field in self.headers.get('content-type', '').split(';')[1:]:
                if field.strip().lower().startswith('charset='):
                    encoding = field.split('=', 1)[1].strip().strip('"')
        return (await self.read()).decode(encoding, errors)

    def raise_for_status(self):
        if self.status >= 400:
            raise ClientError(f"HTTP {self.status}")

    async def json(self, *, content_type=None):
        return _json.loads(await self.read())


class WSMsgType(IntEnum):
    TEXT = 1
    BINARY = 2
    CLOSE = 8
    CLOSED = 257
    ERROR = 258


@dataclass
class WSMessage:
    type: WSMsgType
    data: str | bytes | None


class WebSocket(_NativeOwner):
    def __init__(self, session, url, *, heartbeat=20.0, max_msg_size=24 * 1024 * 1024,
                 autoclose=True, autoping=True, headers=None):
        if not autoclose or not autoping:
            raise ValueError('Rust live WebSocket requires automatic control-frame handling')
        if session._closed:
            raise ClientError('client session is closed')
        self._owner = _native().NativeWebSocket(session.connector.pool())
        self._closed = False
        self._session = session
        request_headers = dict(session.headers)
        request_headers.update(headers or {})
        self._spec = _json.dumps(dict(url=str(url), connect_timeout=session.timeout.sock_connect or session.timeout.connect or 10,
                                     heartbeat=heartbeat, max_message_size=max_msg_size, headers=request_headers))
        session._responses.append(self)

    async def __aenter__(self):
        try:
            await self._call('start', self._spec)
            self._spec = None
            return self
        except BaseException:
            await self.close()
            raise

    async def send_str(self, value):
        await self._call('text', body=value.encode())

    async def send_bytes(self, value):
        await self._call('binary', body=bytes(value))

    def __aiter__(self):
        return self

    async def __anext__(self):
        meta, data = await self._call('read')
        if meta['type'] == 'close':
            raise StopAsyncIteration
        if meta['type'] == 'text':
            return WSMessage(WSMsgType.TEXT, data.decode())
        return WSMessage(WSMsgType.BINARY, data)


class ClientSession:
    def __init__(self, *, timeout=None, connector=None, headers=None):
        self.timeout = timeout or ClientTimeout()
        self.connector = connector or TCPConnector()
        self.headers = headers or {}
        self._responses = []
        self._closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self._closed = True
        first_error = None
        for response in list(reversed(self._responses)):
            try:
                await response.close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        self._responses.clear()
        if first_error is not None:
            raise first_error

    def request(self, method, url, **kwargs):
        return Response(self, method.upper(), url, **kwargs)

    def get(self, url, **kwargs):
        return self.request('GET', url, **kwargs)

    def post(self, url, **kwargs):
        return self.request('POST', url, **kwargs)

    def ws_connect(self, url, **kwargs):
        return WebSocket(self, url, **kwargs)
