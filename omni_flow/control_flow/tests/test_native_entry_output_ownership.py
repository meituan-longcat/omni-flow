import sys
from pathlib import Path
import os
import pytest
from test_native_graph_export import SETUP
from test_python_roles import BLOCK_OLD,run_python

@pytest.mark.parametrize('bound',[False,True])
def test_native_cross_owner_output_uses_original_request(bound):
    run_python(BLOCK_OLD + SETUP + f"bound={bound!r}\n" + r'''
from tokenizers import Tokenizer,models,decoders
async def main(memory,tmp):
    from omni_flow.data_flow.client.manager import NativeDataFlowManager
    producer=NativeDataFlowManager(config=memory.config)
    role,registry=setup(memory,tmp)
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    try:
        # A distinct native producer owns this physical tensor. Entry must read
        # its descriptor through OutputBridge before acknowledging the result.
        await producer.begin_request_async('source','producer')
        tensor=await producer.create_output_async('tokens','source',(2,),torch.int64,'cpu',session_id='producer')
        tensor.copy_(torch.tensor([65,66],dtype=torch.int64))
        values=await producer.wrap_output_for_return_async({'value':tensor})
        descriptor=values['value'][0].to_dict()
        assert descriptor['source'] is not None and descriptor['value'] is None
        del tensor;gc.collect()
        tokenizer=Tokenizer(models.BPE(vocab={f'<0x{i:02X}>':i for i in range(256)},merges=[],byte_fallback=True))
        tokenizer.decoder=decoders.ByteFallback()
        ordinary=role._native_origin_plan('run')
        if bound: ordinary.configure_result(dict(decode_text=True,codecs=[dict(tokenizer_json=tokenizer.to_str(),
            token_ids_field='value',text_field='output_text')]),memory.native_output_service())
        exported=ordinary.native_only_export()
        server.register_route('POST','/graph',route(exported,memory));server.start()
        def forbidden(*args,**kwargs):raise AssertionError('Python graph orchestration used')
        role.start_graph_call=forbidden;role.graph_call_with_cancel=forbidden
        async with aiohttp.ClientSession() as client:
            async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/graph',json=dict(name='run',
                meta=dict(session_id='native-request',gc_id='native-call'),input_params=dict(
                    input_request=dict(messages=[]),value=[{'__omni_transport_adapter_v1__':'omni.tensor-meta/v1','value':descriptor}]))) as response:
                text=await response.text();assert response.status==200,text
                frames=[json.loads(line) for line in text.splitlines()]
                assert all(frame['kind']!='error' for frame in frames),frames
                assert any(isinstance(frame.get('data'),dict) and (frame['data'].get('output_text')=='AB' if bound else frame['data'].get('value')==[65,66]) for frame in frames),frames
                assert frames[-1]['kind']=='finish' and frames[-1].get('success',True),frames
        assert role._admission.active_request_count==role._resources.generation_count==role._gp_leases.active_count==0
        assert role._shutdown.admissions==0
        # Source ownership survives entry retirement; the reader did not release
        # the producer grant or create a replacement request/resource owner.
        assert producer.resolve_request('source','producer')
        await producer.finish_request_async('source','producer')
        assert (await memory.request_async('health'))['tmp_used_bytes']==0
    finally:
        await server.aclose();await role.stop_async();registry.stop();await producer.stop_async()
with tensor_memory() as memory,tempfile.TemporaryDirectory() as tmp:
    asyncio.run(asyncio.wait_for(main(memory,tmp),20))
''')

@pytest.mark.parametrize('empty',[False,True])
def test_real_mm_scoped_import_keeps_source_and_session_authority(empty):
    import asyncio,gc,json,struct
    import torch
    probe=Path(os.environ.get('OMNI_FLOW_SOURCE_DIR',Path(__file__).resolve().parents[3]))/'omni_flow/data_flow/tests/native_python'
    sys.path.insert(0,str(probe))
    import test_native_client as harness
    from test_native_resources import adapter
    from test_native_grants import configure
    from native_service_probe import calls
    def capacity(config):
        configure(config)
        config['tmp']['max_output_bytes']=2**20
        for pool in config['pools']:
            if pool['name']=='cpu':pool.update(slots=4,page_bytes=2**20)
    with harness.fixture(configure=capacity,metadata_mode='local') as (source_client,config):
        destination_client=harness.native.Client(config['socket'])
        source,destination=adapter(source_client),adapter(destination_client)
        async def scenario():
            source_id=source_client.begin_request('producer','source-session')
            destination_id=destination_client.begin_request('destination','destination-session')
            tensor=await source.create_output_async('values',source_id,(40000,2),torch.int64,'cpu')
            tensor.copy_(torch.arange(80000,dtype=torch.int64).reshape(40000,2))
            view=tensor[:0,1] if empty else tensor[:,1]
            expected=view.contiguous().numpy().tobytes()
            wire=(await source.wrap_output_for_return_async({'x':tensor[:,1]}))['x'][0].to_dict()
            if empty:
                # Preserve the real nonempty backing capability, with an empty
                # logical view. Wrapping an empty tensor itself is inline-only.
                wire['shape']=[0]
                wire['source']['view']['shape']=[0]
            del view;gc.collect()
            capsule=destination._resources.export_output_service()
            read=dict(field='x',index=0,allocation=wire,start=0,count=0 if empty else 1)
            # The old public read capability remains strict without a request.
            denied=calls(capsule,[json.dumps([read]).encode()])[0]
            assert denied[:6]==b'OMRO\x01\x01'
            assert b'cross-owner tensors require copy_output_to_input' in denied
            command=dict(version=1,operation='read_scoped',request='destination',
                         session='wrong-session',reads=[dict(read)])
            raw=calls(capsule,[json.dumps(command).encode()])[0]
            assert raw[:6]==b'OMRO\x01\x01',raw
            missing=json.loads(raw[6:])
            assert missing['status']=='error' and missing['kind'] in {'invalid','not_found','cancelled'},missing
            assert destination_client.resolve_request('destination','destination-session')==destination_id
            command['session']='destination-session'
            chunks=[]
            elements=0 if empty else 40000
            for start in range(0,elements,32768) if elements else [0]:
                window=dict(read,start=start,count=min(32768,elements-start))
                # Multiple fields share the same checked source in one native
                # transaction, while the service bounds physical read windows.
                reads=[window,dict(window,field='duplicate')]
                raw=calls(capsule,[json.dumps(dict(command,reads=reads)).encode()])[0]
                assert raw[:6]==b'OMRO\x01\x00',raw
                assert struct.unpack_from('<Q',raw,6)[0]==2
                length=struct.unpack_from('<Q',raw,14)[0]
                first=raw[22:22+length]
                second_length=struct.unpack_from('<Q',raw,22+length)[0]
                second=raw[30+length:]
                assert second_length==length and second==first
                chunks.append(first)
            assert b''.join(chunks)==expected
            # Reading or retiring Entry imports cannot retire the independent producer.
            assert source_client.resolve_request('producer','source-session')==source_id
            # Publishing a snapshot keeps the original producer writable until
            # final release; a read accessor must not steal its write access.
            with pytest.raises(harness.native.NativeBusy, match='still being written'):
                source.get_output('values',source_id,'cpu')
            assert tensor[3,1].item()==7
            # Only the unpublished column may be written: publication seals
            # the selected view by contract, without copying its storage.
            tensor[:,0]=123
            snapshot_read=dict(read,count=0 if empty else 4)
            raw=calls(capsule,[json.dumps(dict(command,reads=[snapshot_read])).encode()])[0]
            assert raw[:6]==b'OMRO\x01\x00',raw
            if not empty:
                assert struct.unpack_from('<4q',raw,22)==(1,3,5,7)
            del tensor;gc.collect()
            await source.release_tmp_cache_async(source_id)
            source_client.end_request_named('producer','source-session')
            assert harness.call(source_client,'health')['tmp_used_bytes']==0
            assert destination_client.resolve_request('destination','destination-session')==destination_id
            await destination.release_tmp_cache_async(destination_id)
            destination_client.end_request_named('destination','destination-session')
            # A released source is a known rejection. It cannot be turned into
            # a successful read or an uncertain transport failure.
            stale_id=destination_client.begin_request('stale-target','destination-session')
            stale_command=dict(command,request='stale-target')
            raw=calls(capsule,[json.dumps(stale_command).encode()])[0]
            assert raw[:6]==b'OMRO\x01\x01',raw
            stale=json.loads(raw[6:])
            assert stale['status']=='error' and stale['kind'] in {'stale','not_found','operation_failed'},stale
            await destination.release_tmp_cache_async(stale_id)
            destination_client.end_request_named('stale-target','destination-session')
            cancelled_id=destination_client.begin_request('cancelled-target','destination-session')
            destination_client.cancel_named_request('cancelled-target','destination-session')
            raw=calls(capsule,[json.dumps(dict(command,request='cancelled-target')).encode()])[0]
            assert raw[:6]==b'OMRO\x01\x01',raw
            cancelled=json.loads(raw[6:])
            assert cancelled['status']=='error' and cancelled['kind']=='cancelled',cancelled
            await destination.release_tmp_cache_async(cancelled_id)
            destination_client.end_request_named('cancelled-target','destination-session')
            assert harness.call(source_client,'health')['tmp_used_bytes']==0
            assert harness.call(source_client,'health')['transfer_quarantined_bytes']==0
        try:asyncio.run(asyncio.wait_for(scenario(),15))
        finally:
            source.close_resources();destination.close_resources();destination_client.close()


def test_scoped_terminal_reads_release_each_chunk_and_preserve_ordinary_grants():
    """A held request can consume more chunks than its MM has physical pages."""
    import asyncio,gc,json,struct
    import torch
    probe=Path(os.environ.get('OMNI_FLOW_SOURCE_DIR',Path(__file__).resolve().parents[3]))/'omni_flow/data_flow/tests/native_python'
    sys.path.insert(0,str(probe))
    import test_native_client as harness
    from test_native_resources import adapter
    from test_native_grants import configure
    from native_service_probe import calls
    def capacity(config):
        configure(config)
        for pool in config['pools']:
            if pool['name']=='cpu':pool.update(slots=2,page_bytes=256)
        config['tmp']['max_output_bytes']=512
    with harness.fixture(configure=capacity,metadata_mode='local') as (source_client,config):
        destination_client=harness.native.Client(config['socket'])
        source,destination=adapter(source_client),adapter(destination_client)
        # The ordinary producer shares the destination MM owner but uses a
        # different local view cache. Its descriptor is absent from the reader
        # cache until the mixed read, covering missing ordinary grant admission.
        ordinary=adapter(destination_client)
        async def scenario():
            source_id=source_client.begin_request('stream','producer')
            destination_id=destination_client.begin_request('stream','consumer')
            local=await ordinary.create_output_async('ordinary',destination_id,(32,),torch.int64,'cpu')
            local.fill_(17)
            own=(await ordinary.wrap_output_for_return_async({'own':local}))['own'][0].to_dict()
            for index in range(5):
                frame=await source.create_output_async(f'frame-{index}',source_id,(32,),torch.int64,'cpu')
                frame.fill_(index)
                descriptor=(await source.wrap_output_for_return_async({'frame':frame}))['frame'][0].to_dict()
                del frame;gc.collect()
                command=dict(version=1,operation='read_scoped',request='stream',session='consumer',reads=[
                    dict(field='ordinary',index=0,allocation=own,start=0,count=32),
                    dict(field='frame',index=0,allocation=descriptor,start=0,count=32)])
                raw=calls(destination._resources.export_output_service(),[json.dumps(command).encode()])[0]
                assert raw[:6]==b'OMRO\x01\x00',raw
                assert struct.unpack_from('<Q',raw,6)[0]==2
                offset=14;blocks=[]
                for _ in range(2):
                    length=struct.unpack_from('<Q',raw,offset)[0];offset+=8
                    blocks.append(raw[offset:offset+length]);offset+=length
                assert struct.unpack('<32q',blocks[0])==(17,)*32
                assert struct.unpack('<32q',blocks[1])==(index,)*32
                # Per-read cleanup must leave this ordinary producer and its
                # independent cached read grant available for later chunks.
                assert local[0].item()==17
                await source.release_tmp_cache_async(source_id)
                assert harness.call(source_client,'health')['tmp_used_bytes']==256
                assert destination_client.resolve_request('stream','consumer')==destination_id
            del local;gc.collect()
            await destination.release_tmp_cache_async(destination_id)
            await ordinary.release_tmp_cache_async(destination_id)
            destination_client.end_request_named('stream','consumer')
            source_client.end_request_named('stream','producer')
            health=harness.call(source_client,'health')
            assert health['tmp_used_bytes']==health['transfer_quarantined_bytes']==0
        try:asyncio.run(asyncio.wait_for(scenario(),15))
        finally:
            source.close_resources();destination.close_resources();ordinary.close_resources();destination_client.close()


def test_scoped_read_window_failure_retires_only_fresh_imports():
    import asyncio,gc,json
    import torch
    probe=Path(os.environ.get('OMNI_FLOW_SOURCE_DIR',Path(__file__).resolve().parents[3]))/'omni_flow/data_flow/tests/native_python'
    sys.path.insert(0,str(probe))
    import test_native_client as harness
    from test_native_resources import adapter
    from test_native_grants import configure
    from native_service_probe import calls
    with harness.fixture(configure=configure,metadata_mode='local') as (client,config):
        other=harness.native.Client(config['socket'])
        source,destination=adapter(client),adapter(other)
        async def scenario():
            source_id=client.begin_request('source','source-session')
            destination_id=other.begin_request('target','consumer-session')
            tensor=await source.create_output_async('values',source_id,(4,),torch.int64,'cpu')
            tensor.copy_(torch.arange(4,dtype=torch.int64))
            wire=(await source.wrap_output_for_return_async({'x':tensor}))['x'][0].to_dict()
            del tensor;gc.collect()
            command=dict(version=1,operation='read_scoped',request='target',session='consumer-session',
                reads=[dict(field='x',index=0,allocation=wire,start=4,count=1)])
            raw=calls(destination._resources.export_output_service(),[json.dumps(command).encode()])[0]
            assert raw[:6]==b'OMRO\x01\x01',raw
            error=json.loads(raw[6:])
            assert error['kind']=='invalid',error
            assert client.resolve_request('source','source-session')==source_id
            # The read failed after the real cross-owner import, so clearing
            # the producer exposes any omitted eager-retirement path.
            await source.release_tmp_cache_async(source_id)
            client.end_request_named('source','source-session')
            assert harness.call(client,'health')['tmp_used_bytes']==0
            assert other.resolve_request('target','consumer-session')==destination_id
            await destination.release_tmp_cache_async(destination_id)
            other.end_request_named('target','consumer-session')
        try:asyncio.run(asyncio.wait_for(scenario(),10))
        finally:source.close_resources();destination.close_resources();other.close()


@pytest.mark.parametrize('cancel_owner',[False,True])
def test_scoped_read_observer_abandonment_keeps_original_copy_and_retirement(cancel_owner):
    import asyncio,gc,json,queue,struct
    import torch
    probe=Path(os.environ.get('OMNI_FLOW_SOURCE_DIR',Path(__file__).resolve().parents[3]))/'omni_flow/data_flow/tests/native_python'
    sys.path.insert(0,str(probe))
    import test_native_client as harness
    from test_native_resources import adapter,Resources
    from test_native_grants import configure
    import native_service_probe as abi
    def capacity(config):
        configure(config)
        for pool in config['pools']:
            if pool['name']=='cpu':pool.update(slots=1,page_bytes=256)
        config['pools'].append(dict(name='consumer',slots=1,page_bytes=256,storage=dict(medium='host')))
        config['pool_domains']['consumer']='tmp'
        config['tmp']['max_output_bytes']=512
    with harness.fixture(configure=capacity,metadata_mode='local') as (client,config):
        other=harness.native.Client(config['socket'])
        source=adapter(client)
        destination=Resources(other,{'cpu':dict(weight='weights',tmp='consumer')},model='shared',revision='r1')
        async def scenario():
            source_id=client.begin_request('source','s')
            target_id=other.begin_request('consumer','s')
            occupied_id=other.begin_request('occupier','s')
            tensor=occupied=None
            token=None
            try:
                tensor=await source.create_output_async('values',source_id,(32,),torch.int64,'cpu')
                tensor.fill_(23)
                descriptor=(await source.wrap_output_for_return_async({'x':tensor}))['x'][0].to_dict()
                del tensor;gc.collect()
                occupied=await destination.create_output_async('occupied',occupied_id,(32,),torch.int64,'cpu')
                occupied.fill_(41)
                await destination.finish_output_async('occupied',occupied_id,'cpu')
                command=dict(version=1,operation='read_scoped',request='consumer',session='s',reads=[
                    dict(field='x',index=0,allocation=descriptor,start=0,count=32)])
                capsule=destination._resources.export_output_service()
                before=set(abi._pending)
                # This is an ABI observer deadline, not a synthetic completion or
                # cancellation of the accepted native copy. The original callback
                # stays registered until the physical owner actually responds.
                with pytest.raises(queue.Empty):
                    abi.calls(capsule,[json.dumps(command).encode()],timeout=.03)
                pending=set(abi._pending)-before
                assert len(pending)==1
                token=pending.pop();replies=abi._pending[token][0]
                def operations():
                    try:
                        return harness.call(other,'transfer',request=dict(operation='poll_request',
                            owner=harness.owner(other),request=target_id))['operations']
                    except harness.native.NativeNotFound:
                        return []
                for _ in range(2000):
                    rows=operations()
                    if any(row['status']['state']=='waiting_capacity' for row in rows):break
                    assert token in abi._pending, 'copy settled before reaching the required capacity wait'
                    await asyncio.sleep(.001)
                else:raise AssertionError('scoped copy did not enter the original MM capacity queue')
                assert token in abi._pending
                assert harness.call(client,'health')['tmp_used_bytes']==512
                del capsule;gc.collect()
                if cancel_owner:
                    other.cancel_named_request('consumer','s')
                else:
                    del occupied
                    await asyncio.sleep(0);gc.collect()
                    await destination.release_tmp_cache_async(occupied_id)
                for _ in range(3000):
                    if token not in abi._pending:break
                    await asyncio.sleep(.001)
                else:raise AssertionError('original native copy did not physically settle')
                _,status,raw=replies.get_nowait()
                assert status==0
                assert not any(row['status']['state']=='waiting_capacity' for row in operations())
                if cancel_owner:
                    assert raw[:6]==b'OMRO\x01\x01',raw
                    error=json.loads(raw[6:])
                    assert error['kind'] in {'cancelled','operation_failed'},error
                    # Cancelling this request cannot release the unrelated holder.
                    assert occupied[0].item()==41
                    del occupied;gc.collect()
                    await destination.release_tmp_cache_async(occupied_id)
                else:
                    assert raw[:6]==b'OMRO\x01\x00',raw
                    assert struct.unpack('<32q',raw[22:])==(23,)*32
                    assert other.resolve_request('consumer','s')==target_id
                assert client.resolve_request('source','s')==source_id
                # Import storage is gone before callback completion; only the
                # original producer remains once the unrelated holder retires.
                assert harness.call(client,'health')['tmp_used_bytes']==256
                await destination.release_tmp_cache_async(target_id)
                other.end_request_named('consumer','s')
                other.end_request_named('occupier','s')
                await source.release_tmp_cache_async(source_id)
                client.end_request_named('source','s')
                health=harness.call(client,'health')
                assert health['tmp_used_bytes']==health['transfer_quarantined_bytes']==0
            finally:
                primary=sys.exc_info()[1]
                tensor=occupied=None
                await asyncio.sleep(.01)
                gc.collect()
                failures=[]
                try:
                    if other.cleanup_request_id('consumer','s') is not None:
                        other.cancel_named_request('consumer','s')
                    if token is not None:
                        for _ in range(3000):
                            if token not in abi._pending:break
                            await asyncio.sleep(.001)
                        else:raise AssertionError('original scoped-read callback remained pending during fixture cleanup')
                except BaseException as error:failures.append(error)
                for resources,native_client,names in [(destination,other,['consumer','occupier']),(source,client,['source'])]:
                    for name in names:
                        try:
                            request=native_client.cleanup_request_id(name,'s')
                            if request is not None:
                                await resources.release_tmp_cache_async(request)
                                native_client.end_request_named(name,'s')
                        except BaseException as error:failures.append(error)
                if failures:
                    if primary is not None:
                        for error in failures:primary.add_note(f'fixture physical cleanup: {error}')
                    else:raise failures[0]
        try:asyncio.run(asyncio.wait_for(scenario(),15))
        finally:source.close_resources();destination.close_resources();other.close()
