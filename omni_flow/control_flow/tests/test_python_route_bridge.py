"""Native cache bridge preserves canonical installation and caller context."""
from test_python_roles import BLOCK_OLD, run_python


def test_direct_route_future_preserves_context_installation_and_overrides():
    run_python(BLOCK_OLD + '''
import asyncio, contextvars
from types import SimpleNamespace
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.transport import CanonicalRouteCache, Endpoint
from omni_flow.control_flow.sdk.transport_zmq import ZmqTransport, _loop_context

async def scenario():
    marker = contextvars.ContextVar('route_marker', default='missing')
    endpoint = Endpoint('worker','one','boot',ip='127.0.0.1',port=8123,dp_idx=0)
    winner = Endpoint('worker','winner','boot',ip='127.0.0.1',port=8124,dp_idx=0)
    calls=[]
    class Resolver:
        async def resolve_candidate(self, request, node, ordinal):
            calls.append(('resolve', marker.get()))
            await asyncio.sleep(0)
            return endpoint
    class Installer:
        async def install_route(self, request, route, candidate):
            calls.append(('install', marker.get()))
            return SimpleNamespace(cancelled=False, endpoint=winner)
    cache=CanonicalRouteCache(Resolver(),Installer())
    transport=ZmqTransport(object(),local_endpoint=endpoint,route_cache=cache)
    request=RequestKey('native-route','request')
    marker.set('origin')
    owner=_loop_context()
    marker.set('different')
    def resolve():
        return transport._boundary('resolve',{'request':request,'node':'worker.generate'},owner)
    a,b=resolve(),resolve()
    assert await asyncio.wrap_future(a)==winner.to_dict()
    assert await asyncio.wrap_future(b)==winner.to_dict()
    assert calls==[('resolve','origin'),('install','origin')],calls
    assert await asyncio.wrap_future(resolve())==winner.to_dict()
    assert len(calls)==2
    assert cache.peek(request,'worker.generate')==winner
    cache.cleanup_request(request)
    assert cache.peek(request,'worker.generate') is None
    async def override(*args): return endpoint
    cache.resolve=override
    assert await asyncio.wrap_future(resolve())==endpoint.to_dict()
    del cache.resolve
    class CustomCache(CanonicalRouteCache):
        async def resolve(self,*args): return endpoint
    transport.route_cache=CustomCache(Resolver(),Installer())
    assert await asyncio.wrap_future(resolve())==endpoint.to_dict()
    transport.route_cache=cache
    original=CanonicalRouteCache.resolve
    CanonicalRouteCache.resolve=override
    try:
        assert await asyncio.wrap_future(resolve())==endpoint.to_dict()
    finally:
        CanonicalRouteCache.resolve=original
asyncio.run(scenario())
''')


def test_direct_route_future_rejects_cancelled_install_and_retries_failure():
    run_python(BLOCK_OLD + '''
import asyncio
from types import SimpleNamespace
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.transport import CanonicalRouteCache, Endpoint
from omni_flow.control_flow.sdk.transport_zmq import ZmqTransport, _loop_context
async def scenario():
    endpoint=Endpoint('worker','one','boot',ip='127.0.0.1',port=8123,dp_idx=0)
    class Resolver:
        async def resolve_candidate(self,*args): return endpoint
    class Installer:
        cancelled=True
        async def install_route(self,*args):
            return SimpleNamespace(cancelled=self.cancelled,endpoint=endpoint)
    installer=Installer();cache=CanonicalRouteCache(Resolver(),installer)
    transport=ZmqTransport(object(),local_endpoint=endpoint,route_cache=cache)
    request=RequestKey('route-error','request')
    def resolve():
        return transport._boundary('resolve',{'request':request,'node':'worker.generate'},_loop_context())
    try:
        await asyncio.wrap_future(resolve())
    except RuntimeError as exc:
        assert 'cancelled' in str(exc),str(exc)
    else: raise AssertionError('cancelled install accepted')
    assert cache.peek(request,'worker.generate') is None
    installer.cancelled=False
    assert await asyncio.wrap_future(resolve())==endpoint.to_dict()
asyncio.run(scenario())
''')


def test_cancelled_route_observer_does_not_cancel_shared_installation():
    run_python(BLOCK_OLD + '''
import asyncio
from types import SimpleNamespace
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.transport import CanonicalRouteCache, Endpoint
from omni_flow.control_flow.sdk.transport_zmq import ZmqTransport, _loop_context
async def scenario():
    endpoint=Endpoint('worker','one','boot',ip='127.0.0.1',port=8123,dp_idx=0)
    entered=asyncio.Event();release=asyncio.Event();calls=[]
    class Resolver:
        async def resolve_candidate(self,*args):
            calls.append('resolve');entered.set();await release.wait();return endpoint
    class Installer:
        async def install_route(self,*args):
            calls.append('install');return SimpleNamespace(cancelled=False,endpoint=endpoint)
    cache=CanonicalRouteCache(Resolver(),Installer())
    transport=ZmqTransport(object(),local_endpoint=endpoint,route_cache=cache)
    request=RequestKey('route-cancel','request')
    def resolve():
        return transport._boundary('resolve',{'request':request,'node':'worker.generate'},_loop_context())
    owner=resolve();await entered.wait()
    peer=resolve();assert peer.cancel()
    release.set()
    assert await asyncio.wrap_future(owner)==endpoint.to_dict()
    assert calls==['resolve','install']
    assert await asyncio.wrap_future(resolve())==endpoint.to_dict()
asyncio.run(scenario())
''')
