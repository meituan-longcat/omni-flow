"""Startup admission must guard native routes without bypassing middleware."""
import asyncio
import pytest
import aiohttp
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.http_adapter import HttpServer


def test_readiness_gates_native_and_python_routes():
    async def scenario():
        runtime = native()
        server = HttpServer('127.0.0.1', 0, loop=asyncio.get_running_loop())
        gate = runtime.NativeHttpReadinessGate('X-Test-Startup', 'internal-test-token')
        server.readiness_gate = gate
        # Invalid profiler JSON is rejected before service discovery; no Redis traffic.
        registry = runtime.NativeServiceRegistry(dict(role_name='readiness-test', ip='127.0.0.1', port=1, dp_size=1, redis_url='redis://127.0.0.1:1'))
        handler = runtime.RustImplementation('core.observability.http', {'operation':'profiler'}, registry=registry)
        server.register_route('POST', '/native', handler)
        server.start()
        try:
            async with aiohttp.ClientSession() as client:
                base = f'http://127.0.0.1:{server.get_actual_port()}'
                # /livez bypasses ReadinessGate so K8s livenessProbe stays 200 during warmup/drain.
                async with client.get(base + '/livez') as response:
                    assert response.status == 200
                    assert (await response.json())['status'] == 'alive'
                for route, method, expected in [('/health', 'GET', 200), ('/native', 'POST', 400)]:
                    for headers in ({}, {'X-Test-Startup':'wrong'}):
                        async with client.request(method, base+route, headers=headers, data=b'bad-json') as response:
                            assert response.status == 503
                            assert response.headers['Retry-After'] == '1'
                            assert (await response.json())['status'] == 'warming_up'
                    async with client.request(method, base+route, headers={'x-test-startup':'internal-test-token'}, data=b'bad-json') as response:
                        assert response.status == expected
                    assert not gate.ready
                gate.ready = True
                for route, method, expected in [('/health', 'GET', 200), ('/native', 'POST', 400)]:
                    async with client.request(method, base+route, data=b'bad-json') as response:
                        assert response.status == expected
                gate.ready = False
                async with client.get(base+'/health') as response:
                    assert response.status == 503
                async with client.get(base+'/livez') as response:
                    assert response.status == 200
        finally:
            await server.aclose()
    asyncio.run(scenario())


@pytest.mark.parametrize('header,token', [('', 'token'), ('X-Test', ''), ('X-Test\ninvalid', 'token')])
def test_readiness_rejects_ambiguous_credentials(header, token):
    with pytest.raises(ValueError):
        native().NativeHttpReadinessGate(header, token)
