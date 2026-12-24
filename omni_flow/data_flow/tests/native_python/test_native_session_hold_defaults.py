"""Role-default/graph/request precedence through real native KV generation.

Only the scheduler's numerical output is a fixture. Serving admission, owned
writers, scheduler IPC, native fences, retained prefix selection and release
all use the actual extension and private MM/Redis process.
"""
import asyncio
import json
import tempfile
import threading
from types import SimpleNamespace as NS

import msgpack
import pytest
import zmq

import test_native_client as base
from native_service_probe import calls
from test_native_sequence_generate import query
from test_native_prepared_outputs import configure


@pytest.mark.parametrize('policy,held', [
    ({'role': True}, True),
    ({'role': True, 'graph': False}, False),
    ({'role': True, 'graph': True, 'request': False}, False),
    ({'role': False, 'graph': True}, True),
    ({'role': True, 'graph': False, 'request': True}, True),
    ({'role': True, 'graph': None, 'request': None}, True),
    ({'role': False}, False),
    ({}, False),
])
def test_native_session_hold_precedence_and_repeated_prefix_reuse(policy, held, companion=False, cross_graph=False, continuity=False, continuity_restart=False, cancel_first=False, retain_decode=False):
    from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket
    from omni_flow.compute_flow.llm.backends.sglang.adapter import unpack_request_resources
    from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache
    from omni_flow.data_flow.client.forward.handoff import prepare_worker_steps
    from omni_flow.utils.native_runtime.calls import run_async

    def fixture_config(config):
        configure(config)
        if companion:
            config['metadata_domain'] = 'native-joint-scratch'
    with base.kv_fixture(configure=fixture_config) as (client, _), tempfile.TemporaryDirectory() as directory:
        context = zmq.Context()
        rpc_socket = context.socket(zmq.DEALER)
        rpc_socket.bind('inproc://held-default-control')
        rpc = NativeRpcSocket(base.native, rpc_socket)
        admission = base.native.NativeGenerateAdmission()
        admission.bind_transport('ipc://'+directory+'/in', 'ipc://'+directory+'/out', 4, True, 1)
        incoming, outgoing = context.socket(zmq.PULL), context.socket(zmq.PUSH)
        incoming.setsockopt(zmq.RCVTIMEO, 5000)
        incoming.connect('ipc://'+directory+'/in')
        outgoing.connect('ipc://'+directory+'/out')
        resources = client.resources(json.dumps(dict(model='fixture', revision='v1',
            devices={'cpu':dict(weight='cpu',tmp='prepared_outputs')})))
        serving = client.begin_request('serving', 'revision')
        query(client,'register_serving',request=serving,
              declaration_json=json.dumps(dict(revision='v1',participants=[0])))
        provider = None
        probe = None
        plans = []
        if companion:
            from native_callable_service import CallableService
            def plan(value):
                plans.append(value)
                prompt = value['prompt_ids'] if cancel_first else [40,41]
                return dict(version=1,plan=dict(input_ids=prompt,hash_ids=prompt,prefill_len=len(prompt),
                    max_new_tokens=value['max_new_tokens'],private_pages=1,sampling={},primary_extra={},sibling_extra={}))
            probe = CallableService(plan)
        config = dict(vocab_size=128,context_len=32,service='held-default',device='cpu',
            pp=1,tp=1,io_workers=1,output_fields=[],serving=[serving,1],allocation_chunk=8,
            kv_bindings={'0':dict(page_size=8,config=dict(resource='state',component='data',
                                                       pool='cpu',rank=None,components=[]))})
        if 'role' in policy:
            config['session_hold'] = policy['role']
        if companion:
            config['token_page_capacity'] = 16
            config['identity_fields'] = ['ids', 'hashes']
        registry = base.native.NativeSequenceProviderState()
        publications = base.native.NativePublicationRegistry()
        providers = base.native.NativeSequenceCleanup()
        providers.register(registry,publications)
        cleanup = base.native.NativeRequestCleanup(resources,providers)
        stop = threading.Event()
        rpc_errors, methods = [], []

        def worker_control():
            drain_ep, release_ep, _ = base.native.bind_session_management(client, 0, None)
            peer = context.socket(zmq.DEALER)
            peer.connect('inproc://held-default-control')
            try:
                while not stop.is_set():
                    if not peer.poll(50):
                        continue
                    correlation, body = peer.recv_multipart()
                    request = msgpack.unpackb(body,raw=False)
                    method, parameters = request[3:5]
                    methods.append(method)
                    try:
                        assert method in ('drain_session_writer','release_session_writer')
                        ep = drain_ep if method == 'drain_session_writer' else release_ep
                        completion = ep(**parameters)
                        query(completion, 'wait')
                        reply = ['RpcReqOutput',None,None,True,'']
                    except BaseException as error:
                        rpc_errors.append(error)
                        reply = ['RpcReqOutput',None,None,False,str(error)]
                    peer.send_multipart([correlation,msgpack.packb(reply)])
            finally:
                peer.close(linger=0)

        thread = None
        service = cancellation = None
        request = 'generation'
        last_gc = request
        numeric = client.begin_request(request,request)
        release = admission.release_service()

        def call(target, protocol, command, **body):
            return json.loads(calls(target,[json.dumps(dict(protocol=protocol,
                body=dict(command=command,**body))).encode()])[0])

        def release_session(gc_id=request):
            ticket = call(release,'omni.compute.release.v1','begin',session=request,request=gc_id)['ticket']
            result = call(release,'omni.compute.release.v1','complete',ticket=ticket)
            assert result == {'response':'completed'}

        try:
            service, cancellation = admission.history_generate_service(client,provider,registry,
                publications,resources,json.dumps(config),rpc._actor,
                companion_hook=probe.capsule if probe is not None else None)
            thread = threading.Thread(target=worker_control)
            thread.start()
            cache = object.__new__(RequestCache)
            cache.__dict__.update(tp_rank=0,tp_size=1,request_rank=0,page_size=8,run_device='cpu',
                _kv_pool_enabled=lambda:True,_get_extra_info=lambda info:info,
                params_manager=NS(_native_client=client,_resources=resources,
                    model_manifests={'kv_cache':{'components':[{'pool':'cpu'}]}}))
            pool_mapping = pool_view = None
            if cross_graph:
                import torch
                pool_mapping = client.map_pool(serving,client.next_id(),'cpu')
                pool_view = torch.utils.dlpack.from_dlpack(pool_mapping.dlpack('{"dtype":"u8","shape":[16,32]}'))
            observations, children = [], []
            rounds = ([10,11],) if companion else ([10,11],[10,11,3,12],[10,11,3,12,3,13])
            if cancel_first:
                rounds = ([10,11], [10,11,3,12], [10,11,3,12,3,14])
                client_step = None
            if cross_graph:
                rounds = ([10,11],[10,11,3,12],[10,11,3,12,5,13])
            if continuity:
                rounds = ([10,11],[10,11,3],[10,11,3,5])
            for number,ids in enumerate(rounds):
                sample = 3+number*2 if cross_graph else 3
                gc_id = request if not (cross_graph or cancel_first) or number == 0 else f'generation-{number}'
                last_gc = gc_id
                if (cross_graph or cancel_first) and number:
                    client.begin_request(gc_id,request)
                invocation = dict(request=dict(session_id=request,gc_id=gc_id),config={},user_meta={})
                if 'graph' in policy:
                    invocation['config']['session_hold'] = policy['graph']
                if 'request' in policy:
                    invocation['user_meta']['session_hold'] = policy['request']
                inputs = dict(input_ids=ids,max_new_tokens=4 if cancel_first and number == 0 else 1)
                if cancel_first and number:
                    inputs['request_step'] = client_step if number == 1 else 0
                if continuity:
                    inputs['input_extra_infos'] = json.dumps(dict(generation_sampling=dict(
                        kind='start' if number == 0 or (continuity_restart and number == 2) else 'continue',
                        scope='new-generation' if continuity_restart and number == 2 else 'business-generation')))
                if companion:
                    inputs['extend_len'] = len(ids)
                    inputs.pop('input_ids')
                    for name,dtype in [('ids','torch.int64'),('hashes','torch.uint64')]:
                        inputs[name] = dict(__omni_transport_adapter_v1__='omni.allocation-info/v1',
                            value=dict(shape=[len(ids),1],dtype=dtype,device='cpu',is_tensor=True,value=[[v] for v in ids]))
                opened = call(service,'omni.graph.forward.v2','open',
                    input=dict(kind='mapping',value=inputs),invocation=invocation)
                assert opened['response'] == 'opened',opened
                operation = opened['operation']
                for scheduled in range(2 if companion else 1):
                    try:
                        packet = msgpack.unpackb(incoming.recv(),raw=False)
                    except zmq.Again:
                        call(service,'omni.graph.forward.v2','cancel',operation=operation)
                        pytest.fail(str(call(service,'omni.graph.forward.v2','join',operation=operation)))
                    if cross_graph:
                        assert packet[1] == gc_id
                        assert list(__import__('struct').unpack('='+'q'*len(ids),packet[4].data[6:])) == ids
                    if continuity:
                        custom = [value for value in packet[8] if isinstance(value,dict)
                                  and 'omni_flow_sampling_history' in value]
                        assert len(custom) == 1, packet[8]
                        assert custom[0]['omni_flow_sampling_history'] == dict(
                            start=len(ids) if continuity_restart and number == 2 else 2,end=len(ids))
                        assert ids[2:] == [3,5][:number]
                        assert 'generation_sampling' not in packet[54]
                    flow = packet[54]['omni_flow']
                    unpack_request_resources(flow)
                    prompt_rows = flow['prefill_len'] if cancel_first else len(ids)
                    actual_held = flow.get('session_hold',False)
                    if packet[1] == gc_id:
                        observations.append((actual_held,flow['native_prefix_tokens']))
                    else:
                        children.append((packet[1],actual_held,flow['native_prefix_tokens']))
                    if actual_held:
                        worker_request = NS(input_extra_infos={'omni_flow':flow},output_extra_info={})
                        asyncio.run(run_async(prepare_worker_steps(cache,worker_request,flow),base.native))
                        if cross_graph:
                            import torch
                            first_guard = worker_request.native_request_accesses[0]['guard']
                            # Same numerical-pool access contract as the
                            # scheduler: current original guard authorizes slots.
                            view = pool_view[first_guard.slots[0]]
                            if number:
                                assert view[0].item() == 41+number, 'original private page content was lost'
                            view[0] = 42+number
                            del view
                        for span in worker_request.native_request_accesses:
                            end = min(prompt_rows,(span['first']+len(span['slots']))*8)
                            span['activation'].record_checkpoint(end,None)
                        retained_spans = list(worker_request.native_request_accesses)
                        # Join the original activation borrows/checkpoints;
                        # RequestCache no longer owns request cleanup.
                        for access in worker_request.native_activation_accesses:
                            access.record_completion()
                        async def close_worker_borrows():
                            from test_native_forward_handoff import native_call
                            from omni_flow.data_flow.client.forward.inputs import close_request_input_views_steps
                            row = dict(compute=[],
                                batches=[access._batch for access in worker_request.native_activation_accesses],
                                waits=[], activations=list(worker_request.native_worker_activations),
                                checkpoints=[], private=[], claims=[], capabilities=[], closes=[])
                            outcomes = await native_call(client,'finish_compute_borrows',rows=[row])
                            assert outcomes == [([],False,[])],outcomes
                            await run_async(close_request_input_views_steps(cache.params_manager,flow),base.native)
                        asyncio.run(close_worker_borrows())
                        # Per-activation close must not retire the real resident
                        # writer before the request-level session release.
                        assert retained_spans
                        for span in retained_spans:
                            guard = span['guard']
                            guard.bind_span(span['first'],8,list(guard.slots))
                        native_output = dict(worker_request.output_extra_info,native_held_end=prompt_rows)
                    else:
                        handoff = flow['native_forward_handoff']
                        guard = client.forward_worker_guard(handoff['authority'],handoff['ticket'],
                            handoff['capabilities'],['cpu'],rank=0,ordinal=0,host=True,
                            sequence_has_history=False,import_lease=True)
                        query(guard,'prepare')
                        if flow.get('native_publication_context') is not None:
                            first = int(handoff['first'])
                            guard.bind_completion_templates(first, handoff['completion_templates'])
                            pub_stop = (prompt_rows + 7) // 8
                            if (flow.get('native_publish_final_tail') or (cancel_first and number == 0)) and pub_stop > first:
                                _, descriptor, pub_slots = guard.completion_plan(first, pub_stop)
                                desc_obj = json.loads(descriptor)
                                ctx = flow['native_publication_context']
                                desc_obj['publication_context'] = dict(
                                    owner=ctx['owner'],
                                    request=ctx['request'],
                                    context=ctx['context'],
                                    lane=ctx['lanes'][0]['lane'],
                                )
                                descriptor = json.dumps(desc_obj)
                                guard.submit_publication_completion(descriptor, None)
                                query(guard, 'wait_completion')
                                query(guard, 'close')
                                native_output = dict(
                                    native_context_published_slots=list(pub_slots),
                                    native_retired_context_writers=[handoff['ticket']],
                                    native_sequence_end=prompt_rows,
                                )
                            else:
                                guard.record_completion(None)
                                query(guard, 'close')
                                native_output = dict(native_sequence_producer=handoff['ticket'],
                                    native_sequence_slots=flow['slots'],native_sequence_end=prompt_rows)
                        else:
                            guard.record_completion(None)
                            query(guard,'close')
                            native_output = dict(native_sequence_producer=handoff['ticket'],
                                native_sequence_slots=flow['slots'],native_sequence_end=prompt_rows)
                    response = [None]*52
                    response[:2] = ['BatchTokenIDOutput',[packet[1]]]
                    response[3] = [dict(type='length',length=1)]
                    response[4] = msgpack.ExtType(1,bytes([0,0,0,2,0xa1,105])+sample.to_bytes(4,'little'))
                    response[5] = [0, 1]
                    response[7],response[8] = [0],[1]
                    response[35],response[36] = [prompt_rows],[0]
                    response[51] = [native_output]
                    if cancel_first and number == 0 and packet[1] == gc_id:
                        primary_response = response.copy()
                        response[3] = [None]
                    outgoing.send(msgpack.packb(response))
                outputs = []
                was_cancelled = False
                while True:
                    frame = call(service,'omni.graph.forward.v2','next',operation=operation)
                    if frame['response'] == 'end':
                        break
                    assert frame['response'] == 'frame',frame
                    outputs.append(frame['fields'])
                    if cancel_first and number == 0:
                        call(service,'omni.graph.forward.v2','cancel',operation=operation)
                        call(service,'omni.graph.forward.v2','discard',operation=operation,sequence=frame['sequence'])
                        abort = msgpack.unpackb(incoming.recv(),raw=False)
                        assert abort[0] == 'AbortReq', abort
                        response = primary_response.copy()
                        response[3] = [dict(type='abort',message='user_cancel')]
                        response[51] = [{}]
                        outgoing.send(msgpack.packb(response))
                        joined=call(service,'omni.graph.forward.v2','join',operation=operation)
                        assert joined['response'] in ('joined', 'rejected') and joined['error'], joined
                        call(service,'omni.graph.forward.v2','retire',operation=operation)
                        done=call(cancellation,'omni.compute.cancel.v1','cancel',context=dict(request=dict(session_id=request,gc_id=gc_id),release_session=True))
                        assert done==dict(response='completed'),done
                        query(cleanup,'finish',name=gc_id,session=request,cancel=True)
                        query(client,'end_request_named',name=gc_id,session=request,cancel=True)
                        tokens=frame['fields']['output_tokens'][0]['value']['value']
                        steps=frame['fields']['step'][0]['value']['value']
                        assert len(steps) == 1,frame
                        step=steps[0]
                        client_step=step if retain_decode else step-len(tokens)
                        assert step == 2+len(tokens) and client_step in (2,3),frame
                        assert rpc_errors == []
                        release_session(gc_id)
                        was_cancelled = True
                        break
                    call(service,'omni.graph.forward.v2','ack',operation=operation,sequence=frame['sequence'])
                if was_cancelled:
                    continue
                assert call(service,'omni.graph.forward.v2','join',operation=operation) == dict(response='joined',error=None)
                assert call(service,'omni.graph.forward.v2','retire',operation=operation) == dict(response='accepted')
                assert any(f.get('output_tokens',[{}])[0].get('value',{}).get('value') == [sample] for f in outputs)
                if cross_graph:
                    emitted = [f['output_tokens'][0]['value']['value'] for f in outputs if 'output_tokens' in f]
                    assert emitted == [[sample]],emitted
                if (cross_graph or cancel_first) and number < len(rounds)-1:
                    # This exercises the same actual graph-terminal resource
                    # owner as the HTTP route, without cancelling the session.
                    terminal_method_start = len(methods)
                    terminal = json.loads(query(cleanup,'finish',name=gc_id,session=request,cancel=False))
                    assert terminal.get('released') is True,terminal
                    assert not held or 'drain_session_writer' in methods[terminal_method_start:]
                    assert 'release_session_writer' not in methods[terminal_method_start:]
                    release_session(gc_id)
            assert call(cancellation,'omni.compute.cancel.v1','cancel',
                context=dict(request=dict(session_id=request,gc_id=last_gc),release_session=True)) == dict(response='completed')
            release_session(last_gc)
            if continuity:
                # Cancellation dropped the original held Execution. A warm KV
                # hit cannot fabricate its former generation boundary.
                rejected = call(service,'omni.graph.forward.v2','open',input=dict(kind='mapping',value=dict(
                    input_ids=[10,11,3,5,7],max_new_tokens=1,input_extra_infos=json.dumps(dict(
                        generation_sampling=dict(kind='continue',scope='business-generation'))))),
                    invocation=dict(request=dict(session_id=request,gc_id=last_gc),config={},user_meta={}))
                assert rejected['response'] == 'opened', rejected
                rejected_op = rejected['operation']
                while True:
                    frame = call(service,'omni.graph.forward.v2','next',operation=rejected_op)
                    if frame['response'] == 'end':
                        break
                    assert frame['response'] == 'frame', frame
                    call(service,'omni.graph.forward.v2','ack',operation=rejected_op,sequence=frame['sequence'])
                rejected_join = call(service,'omni.graph.forward.v2','join',operation=rejected_op)
                assert rejected_join['response'] == 'joined' and rejected_join['error'], rejected_join
                assert 'sampling continuation' in rejected_join['error'], rejected_join
                assert incoming.poll(50) == 0, 'rejected Continue reached scheduler'
                call(service,'omni.graph.forward.v2','retire',operation=rejected_op)
                assert call(cancellation,'omni.compute.cancel.v1','cancel',context=dict(
                    request=dict(session_id=request,gc_id=last_gc),release_session=True)) == dict(response='completed')
                release_session(last_gc)
            assert [v[0] for v in observations] == [held]*len(rounds),observations
            if held and not cancel_first:
                assert [v[1] for v in observations] == ([0,2,3] if continuity else [0,2,4]),observations
                assert 'drain_session_writer' in methods and 'release_session_writer' in methods
            elif not held:
                assert 'release_session_writer' not in methods, (
                    f'explicit/default false unexpectedly retained a session writer: {methods}'
                )
            if companion:
                assert len(plans) == len(rounds)
                assert len(children) == len(rounds) and all(child[1:] == (False,0) for child in children),children
            assert rpc_errors == []
            assert registry.handles_snapshot() == {}
            query(resources,'release_tmp',request=numeric,streams_json='{}')
            query(client,'end_request_named',name=last_gc,session=request,cancel=False)
            pool_view = None
            pool_mapping = None
            query(client,'end_request_named',name='serving',session='revision',cancel=False)
            health = base.call(client,'health')
            assert health['global_private_reserved_pages'] == 0
            assert health['tmp_used_bytes'] == 0
        except BaseException:
            import traceback
            traceback.print_exc()
            raise
        finally:
            if cancellation is not None:
                try:
                    call(cancellation,'omni.compute.cancel.v1','cancel',
                        context=dict(request=dict(session_id=request,gc_id=last_gc),release_session=True))
                except BaseException:
                    import traceback
                    traceback.print_exc()
            query(admission,'close')
            if thread is not None:
                stop.set()
                thread.join(5)
                assert not thread.is_alive()
            rpc.close()
            incoming.close(linger=0)
            outgoing.close(linger=0)
            context.term()
            if probe is not None:
                # Drop real native imports before releasing the fixture's ABI
                # table. Its retain count proves no callback was abandoned.
                service = cancellation = admission = release = None
                import gc
                gc.collect()
                # Native imports drop off-GIL. A real final health query enters
                # the binding and flushes its deferred Python capsule decrefs.
                assert base.call(client,'health')['global_private_reserved_pages'] == 0
                probe.close()
                gc.collect()
                assert probe.references == 0


def test_private_companion_does_not_inherit_role_session_hold():
    # Main explicitly disables holding; the copied role default remains true.
    # Only the companion's native scratch contract can make its wire unheld.
    test_native_session_hold_precedence_and_repeated_prefix_reuse(
        {'role':True,'graph':False},False,companion=True)


def test_graph_terminal_drains_writer_and_reuses_partial_page_across_calls():
    test_native_session_hold_precedence_and_repeated_prefix_reuse(
        {'role':True},True,cross_graph=True)


def test_explicit_sampling_range_survives_real_held_graph_calls_and_cancel_fence():
    # Real Rust serving admission/held execution, scheduler IPC, MM and final
    # cancel/release. Each invocation keeps its original one-token budget.
    test_native_session_hold_precedence_and_repeated_prefix_reuse(
        {'role':True},True,cross_graph=True,continuity=True)


def test_explicit_new_sampling_generation_clears_prior_range_on_real_held_owner():
    test_native_session_hold_precedence_and_repeated_prefix_reuse(
        {'role':True},True,cross_graph=True,continuity=True,continuity_restart=True)


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("retain_decode", [False, True])
def test_native_cancel_publishes_completed_prefix_then_next_call_applies_client_step(held, retain_decode):
    test_native_session_hold_precedence_and_repeated_prefix_reuse(
        {"role": held}, held, companion=True, cancel_first=True, retain_decode=retain_decode)
