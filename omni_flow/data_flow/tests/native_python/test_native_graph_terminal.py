"""Actual request terminal owners, including unsuccessful canonical cancellation."""
import asyncio
import json

import pytest

import test_native_client as base
from test_native_prepared_outputs import configure, resources


@pytest.mark.parametrize('independent_release_error', [False, True])
def test_cancel_rpc_failure_does_not_wait_for_unsealed_compute(independent_release_error):
    from omni_flow.utils.native_runtime.asyncio import call_native, CallbackDispatcher
    with base.kv_fixture(configure=configure, metadata_mode='local') as (client, config):
        seen = []
        fault = [True]

        def reject(message):
            if (fault[0] and message.get('request', {}).get('operation') == 'cancel_request'):
                return dict(status='error', kind='invalid', message='injected canonical cancellation rejection')

        with base.rpc_barrier_proxy(config['socket'], seen.append, reply_override=reject, control=True) as endpoint:
            owner = base.native.Client(endpoint)
            sessions = base.native.NativeComputeSessions(owner, 60)
            state = base.native.NativeSequenceProviderState()
            state.set_compute_sessions(sessions)
            providers = base.native.NativeSequenceCleanup()
            providers.register(state, base.native.NativePublicationRegistry())
            cleanup = base.native.NativeRequestCleanup(resources(owner), providers)

            async def scenario():
                async def call(target, method, **kwargs):
                    return await call_native(getattr(target, method+'_async'), base.native.NativeCompletionPort, **kwargs)
                dispatcher = CallbackDispatcher(asyncio.get_running_loop(), base.native.NativeDispatchPort,
                                                base.native.NativeCompletionPort)
                try:
                    graph = await call(owner, 'begin_request', name='graph', session='session')
                    residency = await call(sessions, 'begin', session='session', gc='graph')
                    assert graph != residency
                    if independent_release_error:
                        async def dummy(*args, **kwargs):
                            return None
                        with pytest.raises(TypeError, match='Python prepare/release overrides are disabled'):
                            await call(cleanup, 'finish', name='graph', session='session',
                                cancel=True, prepare=(dummy, True), dispatcher=dispatcher.port)
                    pending = asyncio.create_task(call(cleanup,'finish', name='graph', session='session',
                        cancel=True))
                    done, _ = await asyncio.wait({pending}, timeout=1)
                    # Unblock a faulty terminal implementation before failing:
                    # observer cancellation alone cannot discard an owned fence.
                    if not done:
                        fault[0] = False
                        await call(sessions,'finish',session='session',gc='graph')
                    with pytest.raises(Exception, match='injected canonical cancellation rejection') as error:
                        await asyncio.wait_for(pending, 5)
                    assert done, 'canonical cancel failure entered an unsealed compute physical wait'
                    operations = [m.get('request',{}).get('operation') for m in seen]
                    assert operations.count('cancel_request') == 1, operations
                    # The very same failed request and active residency remain
                    # retryable; finish the original activation, then retry.
                    fault[0] = False
                    await call(sessions,'finish',session='session',gc='graph')
                    result = json.loads(await call(cleanup,'finish',name='graph',session='session',cancel=True))
                    assert result.get('released') is True or result.get('already_closed') is True, result
                    assert await call(sessions,'release',session='session',gc='graph',cancel=True) is False
                    assert base.call(owner,'health')['global_private_reserved_pages'] == 0
                finally:
                    await dispatcher.close()
                    await call(sessions,'close')
            try:
                asyncio.run(asyncio.wait_for(scenario(), 20))
            finally:
                owner.close()


def test_untyped_retirement_cannot_quiesce_or_send_opaque_rpc():
    import tempfile
    import threading
    import msgpack
    import zmq
    from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket
    from test_native_sequence_generate import query
    with base.kv_fixture(configure=configure,metadata_mode='local') as (client,_), tempfile.TemporaryDirectory() as directory:
        context=zmq.Context()
        socket=context.socket(zmq.DEALER)
        endpoint='ipc://'+directory+'/control'
        socket.bind(endpoint)
        rpc=NativeRpcSocket(base.native,socket)
        stop=threading.Event()
        seen=[]
        def peer_loop():
            peer=context.socket(zmq.DEALER)
            peer.connect(endpoint)
            try:
                while not stop.is_set():
                    if peer.poll(25):
                        correlation,payload=peer.recv_multipart()
                        seen.append(payload)
                        peer.send_multipart([correlation,msgpack.packb(['RpcReqOutput',None,None,True,''])])
            finally:
                peer.close(linger=0)
        thread=threading.Thread(target=peer_loop)
        thread.start()
        sessions=base.native.NativeComputeSessions(client,60)
        state=base.native.NativeSequenceProviderState()
        state.set_compute_sessions(sessions)
        providers=base.native.NativeSequenceCleanup()
        providers.register(state,base.native.NativePublicationRegistry())
        cleanup=base.native.NativeRequestCleanup(resources(client),providers)
        try:
            client.begin_request('graph','session')
            query(sessions,'begin',session='session',gc='graph')
            query(sessions,'add_retirement',session='session',gc='graph',
                retirement=base.native.NativeWriterRetirement(rpc._actor,b'opaque untyped drain'))
            query(sessions,'finish',session='session',gc='graph')
            with pytest.raises(Exception,match='non-retiring graph quiescence requires a typed writer binding'):
                query(cleanup,'finish',name='graph',session='session',cancel=False)
            assert seen == [],'unsupported quiesce executed an opaque retirement RPC'
            # Failed quiesce on an untyped writer quarantines that session rather
            # than succeeding silently, while explicit final release still
            # physically drains the declared opaque retirement RPC.
            with pytest.raises(base.native.NativeQuarantined,match='non-retiring graph quiescence requires a typed writer binding'):
                query(cleanup,'finish',name='graph',session='session',cancel=True)
            assert seen == [b'opaque untyped drain']
            assert base.call(client,'health')['global_private_reserved_pages'] == 0
        finally:
            query(sessions,'close')
            stop.set();thread.join(5)
            assert not thread.is_alive()
            rpc.close();context.term()
