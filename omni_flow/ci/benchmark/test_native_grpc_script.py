"""Real HTTP2 bidirectional RPCs against a CPU Triton protocol fixture."""
import concurrent.futures
import importlib.util
import json
import struct
import threading
import time

import grpc
import numpy as np
import pytest
from tritonclient.grpc import service_pb2 as pb, service_pb2_grpc as services
from omni_flow.utils.client import batch as native_client


@pytest.fixture
def grpc_endpoint():
    lock=threading.Lock()
    active={}
    calls=[]
    class Service(services.GRPCInferenceServiceServicer):
        def ModelStreamInfer(self,iterator,context):
            for request in iterator:
                if request.raw_input_contents:
                    stamp=int.from_bytes(request.raw_input_contents[0],'little')
                    assert abs(stamp-int(time.time()*1000))<2000, 'stale prepared timestamp reached server'
                op=request.parameters['op'].string_param
                sid=request.parameters['session'].string_param
                calls.append((sid,op,request.id))
                result=pb.ModelInferResponse(id=request.id)
                if op=='stop':
                    with lock:
                        event=active.get(sid)
                        if event: event.set()
                    message='Stop(Interrupt) completed: '+('cancelled_gc_ids=[request]' if event else 'no active graph call matched; cancelled_gc_ids=[]')
                    yield pb.ModelStreamInferResponse(error_message=message,infer_response=result)
                elif op=='end':
                    yield pb.ModelStreamInferResponse(error_message='End(Session finalization) acknowledged',infer_response=result)
                elif op=='end_fail':
                    yield pb.ModelStreamInferResponse(error_message='finalization failed',infer_response=result)
                elif op=='prefill':
                    event=threading.Event()
                    with lock: active[sid]=event
                    event.wait(.05)
                    with lock:
                        if active.get(sid) is event: active.pop(sid)
                    result.outputs.add(name='output_ids',datatype='UINT32',shape=[1,1])
                    result.raw_output_contents.append(np.array([0],dtype='<u4').tobytes())
                    yield pb.ModelStreamInferResponse(infer_response=result)
                elif op=='decode':
                    event=threading.Event()
                    with lock: active[sid]=event
                    for index in range(12):
                        if event.is_set(): break
                        result=pb.ModelInferResponse(id=request.id)
                        result.outputs.add(name='output_ids',datatype='UINT32',shape=[1,2])
                        result.raw_output_contents.append(np.array([index*2,index*2+1],dtype='<u4').tobytes())
                        yield pb.ModelStreamInferResponse(infer_response=result)
                        time.sleep(.01)
                    with lock:
                        if active.get(sid) is event: active.pop(sid)
                    yield pb.ModelStreamInferResponse(error_message='finish',infer_response=pb.ModelInferResponse(id=request.id))
    server=grpc.server(concurrent.futures.ThreadPoolExecutor(max_workers=16))
    services.add_GRPCInferenceServiceServicer_to_server(Service(),server)
    port=server.add_insecure_port('127.0.0.1:0')
    server.start()
    try:
        yield f'http://127.0.0.1:{port}/inference.GRPCInferenceService/ModelStreamInfer',calls
    finally:
        server.stop(1).wait(5)


def plan(directory,url,*,finalization_fail=False):
    directory.mkdir()
    def script(index,warmup=False):
        sid=f'{"warmup" if warmup else "requests"}-{index}'
        def packet(op,round_num,chunk=0,tail=False):
            rid=f'{sid}-{round_num}-{chunk}-{op}'
            r=pb.ModelInferRequest(model_name='cpu',id=rid)
            r.parameters['op'].string_param=op
            r.parameters['session'].string_param=sid
            r.inputs.add(name='clock',datatype='UINT64',shape=[1,1])
            r.raw_input_contents.append((1).to_bytes(8,'little'))
            body=r.SerializeToString()
            from omni_flow.ci.benchmark.triton_native import _protobuf_bytes_positions
            offset,size=_protobuf_bytes_positions(body,pb.ModelInferRequest.DESCRIPTOR.fields_by_name['raw_input_contents'].number)[0]
            assert size==8
            name=rid+'.body'
            (directory/name).write_bytes(b'\0'+struct.pack('>I',len(body))+body)
            return dict(id=rid,body_file=name,chunk=chunk,tail=tail,send_time_unix_ms_offsets=[offset+5])
        rounds=[]
        for i,stage in enumerate(['prefill','decode',None]):
            packets=[packet('prefill',i,chunk) for chunk in range(1 if stage=='prefill' else 2)]
            if stage!='prefill':packets.append(packet('decode',i,2,True))
            interrupt=None if stage is None else dict(stage=stage,delay_ms=1.,after_tokens=4,retry_deadline_s=.2,retry_ms=1.,stop=packet('stop',i))
            rounds.append(dict(packets=packets,interrupt=interrupt,recovery_target=0 if i==1 else 1 if i==2 else None))
        return dict(id=sid,rounds=rounds,end=packet('end_fail' if finalization_fail else 'end',3))
    return dict(version=1,url=url,concurrency=2,warmup_concurrency=1,timeout_s=2.,ack_timeout_s=1.,decode_start_timeout_s=1.,output_tensor='output_ids',
        terminal=['finish','stop','length'],interrupt_ack_prefix='Stop(Interrupt) completed',matched_ids_prefix='cancelled_gc_ids=[',
        no_active_message='no active graph call matched',end_ack_prefix='End(Session finalization) acknowledged',
        warmup=[script(0,True)],requests=[script(0),script(1)])


def test_native_grpc_interrupt_recovery_and_physical_end_ack(tmp_path,grpc_endpoint):
    url,calls=grpc_endpoint
    directory=tmp_path/'native'
    p=plan(directory,url)
    raw=native_client.run_native_plan(p,directory=directory,flag='--grpc-script')
    assert raw['passed'],raw
    assert len(raw['requests'])==2 and len(raw['warmup'])==1
    assert raw['warmup_drained_ns']<=raw['measured_started_ns']
    for c in raw['conversations']:
        assert [r['interrupt']['stage'] if r['interrupt'] else None for r in c['rounds']]==['prefill','decode',None]
        assert c['rounds'][1]['interrupt']['observed_tokens']>=4
        assert c['rounds'][2]['output_tokens']==24
        assert c['rounds'][2]['highest_acked_chunk']>=1
        assert c['end_confirmed_ns']>=c['rounds'][-1]['terminal_ns']
    for row in raw['requests']:
        assert row['start_ns']<row['terminal_ns']<=row['drained_ns']
    assert sum(op=='end' for _,op,_ in calls)==3

    if importlib.util.find_spec('omni_flow.examples.longcat_lion') is not None:
        from omni_flow.examples.longcat_lion.stream import request_interrupt_rollback_stress as stress
        from omni_flow.examples.longcat_lion.stream.native_interrupt import analyze
        args=stress.parse_args(['--concurrent-sessions','2','--total-sessions','2','--interrupt-rounds','2'])
        raw.update(not_started_request_count=0,warmup_not_started_count=0)
        class Tokenizer:
            def decode(self,ids,**kwargs): return 'decoded generated text'
        summary=analyze(args,raw,Tokenizer(),directory)
        assert summary['passed'],summary
        assert summary['counts']['requests_completed']==2
        assert summary['output_tokens']==56  # 24 recovered +4 interrupted per session
        assert summary['final_round_statistics']['final_round_output_tokens']['mean']==24
        for result in summary['native_client']['results']:
            from pathlib import Path
            value=json.loads((Path(result['request_dir'])/'request.json').read_text())
            assert value['ttft_ms']<value['final_round_ttft_ms']+value['e2e_ms']
            assert value['output_tokens']==28
            assert value['e2e_ms']==result['duration_ms']


def test_native_grpc_failed_finalization_blocks_formal_load(tmp_path,grpc_endpoint):
    url,calls=grpc_endpoint
    directory=tmp_path/'native'
    p=plan(directory,url,finalization_fail=True)
    raw=native_client.run_native_plan(p,directory=directory,flag='--grpc-script')
    assert not raw['passed']
    assert raw['requests']==[]
    assert raw['warmup'][0]['terminal_ns'] is None
    assert 'finalization' in raw['warmup'][0]['error']
    assert all(sid.startswith('warmup-') for sid,_,_ in calls)


def test_native_grpc_signal_drains_active_owner_and_stops_queued_admission(tmp_path,grpc_endpoint):
    import subprocess
    url,calls=grpc_endpoint
    directory=tmp_path/'native'
    p=plan(directory,url)
    p.update(warmup=[],concurrency=1)
    source=directory/'plan.json'
    output=directory/'events.json'
    source.write_text(json.dumps(p))
    process=subprocess.Popen([native_client.executable(),'--grpc-script',str(source),'--output',str(output)])
    deadline=time.monotonic()+5
    while not calls and process.poll() is None and time.monotonic()<deadline:
        time.sleep(.001)
    assert calls
    process.terminate()
    assert process.wait(timeout=5)==1
    raw=json.loads(output.read_text())
    assert raw['interrupted'] and not raw['passed']
    assert raw['requests'][0]['terminal_ns'] is not None  # END ACK after interruption
    assert any(op=='end' for _,op,_ in calls)
    # Admission order may differ across native tasks; only the admitted owner
    # may perform END, and no queued owner may start after the signal.
    first=calls[0][0]
    assert all(sid==first for sid,_,_ in calls)


def test_full_grpc_body_binds_native_send_time_without_mutating_template(tmp_path,grpc_endpoint):
    from omni_flow.ci.benchmark.triton_native import _protobuf_bytes_positions
    url,_=grpc_endpoint
    request=pb.ModelInferRequest(model_name='fixture',id='bind-clock')
    request.parameters['op'].string_param='end'
    request.parameters['session'].string_param='clock-owner'
    request.inputs.add(name='clock',datatype='UINT64',shape=[1,1])
    request.raw_input_contents.append((1).to_bytes(8,'little'))
    payload=request.SerializeToString()
    offset,size=_protobuf_bytes_positions(payload,pb.ModelInferRequest.DESCRIPTOR.fields_by_name['raw_input_contents'].number)[0]
    body=b'\0'+struct.pack('>I',len(payload))+payload
    spec=dict(url=url,body=body,headers={'content-type':'application/grpc','te':'trailers'},framing='grpc',
              terminal='End(Session finalization) acknowledged',send_time_unix_ms_offsets=[offset+5])
    raw=native_client.run_batch([spec],[],concurrency=1,warmup_concurrency=1,timeout_s=2,directory=tmp_path/'full')
    assert raw['passed'],raw
    stamp=int(raw['requests'][0]['protocol_metadata']['bound_send_time_unix_ms'])
    assert abs(stamp-int(time.time()*1000))<2000
    assert (tmp_path/'full/requests-000000.body').read_bytes()==body


def test_triton_input_codec_declares_slots_by_schema_not_byte_search():
    import tritonclient.grpc as client
    from omni_flow.ci.benchmark.triton_native import request_spec
    timestamp=client.InferInput('clock',[1,1],'UINT64')
    timestamp.set_data_from_numpy(np.array([[1]],dtype=np.uint64))
    spec=request_spec('127.0.0.1:1','fixture',[timestamp],[],'different-length-request-id',send_time_inputs=('clock',))
    offset,=spec['send_time_unix_ms_offsets']
    assert spec['body'][offset:offset+8]==(1).to_bytes(8,'little')
    with pytest.raises(ValueError,match='raw UINT64 scalar'):
        request_spec('127.0.0.1:1','fixture',[timestamp],[],'x',send_time_inputs=('missing',))
