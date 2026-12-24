"""Real native WebSocket IO: correlation, cursor feedback, pacing and drain."""
import asyncio
import base64
import json
import threading
import wave
from pathlib import Path
from argparse import Namespace

from aiohttp import web, WSMsgType
import numpy as np
import pytest
from omni_flow.utils.client import batch as native_client
from omni_flow.ci.benchmark import native_benchmark
from omni_flow.ci.runner import _validate_measured_client_report


@pytest.fixture
def websocket_endpoint():
    loop=asyncio.new_event_loop()
    ready=threading.Event()
    calls=[]
    port=[]
    async def handler(request):
        ws=web.WebSocketResponse()
        await ws.prepare(request)
        sid=request.query['session_id']
        gc='owner-'+sid
        await ws.send_json(dict(type='session.created',session_id=sid,gc_id=gc,sample_rate=24000,frame_samples=1920,input_frame_window=2))
        async for message in ws:
            if message.type!=WSMsgType.TEXT: break
            frame=json.loads(message.data)
            calls.append((sid,frame))
            if frame['type']=='session.close':
                await ws.send_json(dict(type='session.closed',gc_id=gc))
            elif frame['type']=='request':
                if request.query.get('stall'): await asyncio.sleep(1)
                body=frame['request']
                n=body['sampling_params']['max_new_tokens']
                step=body['step']+(512 if n==1 else n or 10)
                owner='bad-owner' if request.query.get('wrong_owner') else gc
                if request.query.get('bad_warmup') and n==1: n=0
                if n:
                    first=max(1,n//2)
                    await ws.send_json(dict(type='response.delta',gc_id=owner,sequence=frame['sequence'],data=dict(output_tokens=list(range(first)),output_text='a')))
                    await asyncio.sleep(.01)
                    if n>first:
                        await ws.send_json(dict(type='response.delta',gc_id=owner,sequence=frame['sequence'],data=dict(output_tokens=list(range(n-first)),output_text='b')))
                await ws.send_json(dict(type='response.delta',gc_id=owner,sequence=frame['sequence'],data=dict(step=[step],focus_probabilities=[.2],pitch_probabilities=[.8])))
                await ws.send_json(dict(type='response.done',gc_id=owner,sequence=frame['sequence']))
            elif frame['type']=='session.update':
                await ws.send_json(dict(type='session.updated'))
            elif frame['type']=='input_audio_buffer.append':
                await ws.send_json(dict(type='response.text.delta',text='hello'))
                await ws.send_json(dict(type='response.audio.delta',format='pcm_f32le',sample_rate=24000,audio=base64.b64encode(np.zeros(1920,dtype='<f4').tobytes()).decode()))
                await ws.send_json(dict(type='response.frame.done',operation='frame'))
            elif frame['type']=='input_audio_buffer.commit':
                await ws.send_json(dict(type='response.frame.done',operation='flush'))
        return ws
    app=web.Application()
    app.router.add_get('/realtime',handler)
    async def start():
        runner=web.AppRunner(app)
        await runner.setup()
        site=web.TCPSite(runner,'127.0.0.1',0)
        await site.start()
        port.append(site._server.sockets[0].getsockname()[1])
        ready.set()
        return runner
    runner=[]
    def serve():
        asyncio.set_event_loop(loop)
        runner.append(loop.run_until_complete(start()))
        loop.run_forever()
        loop.run_until_complete(runner[0].cleanup())
        loop.close()
    thread=threading.Thread(target=serve)
    thread.start()
    assert ready.wait(10)
    try:
        yield f'ws://127.0.0.1:{port[0]}/realtime',calls
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(10)
        assert not thread.is_alive()


def test_native_prefill_feedback_preserves_fresh_inputs_and_warmup(tmp_path,websocket_endpoint):
    import importlib.util
    if importlib.util.find_spec('omni_flow.examples.xiaomei_qwen3_omni') is None:
        pytest.skip('optional xiaomei_qwen3_omni example not present')
    from omni_flow.examples.xiaomei_qwen3_omni import benchmark_prefill
    from omni_flow.examples.xiaomei_qwen3_omni.native_benchmark import run
    url,calls=websocket_endpoint
    args=benchmark_prefill.parse_args(['--url',url,'--concurrency','2','--duration','1.2','--warmup-requests','2','--output',str(tmp_path/'prefill')])
    result=run(args,decode=False)
    assert result['passed'],result
    assert result['warmup']['completed']==2
    assert result['completed_per_session']==[3,2]
    assert result['completed']==5
    _validate_measured_client_report(result['native_client'])
    measured=[body['request'] for sid,body in calls if body['type']=='request' and not sid.endswith('--1')]
    assert sorted(b['step'] for b in measured)==[0,0,10,10,20]
    assert len({b['messages'][0]['content'][1]['audio_url']['url'] for b in measured})==5


def test_native_periodic_decode_and_batched_token_tpot(tmp_path,websocket_endpoint):
    import importlib.util
    if importlib.util.find_spec('omni_flow.examples.xiaomei_qwen3_omni') is None:
        pytest.skip('optional xiaomei_qwen3_omni example not present')
    from omni_flow.examples.xiaomei_qwen3_omni import benchmark_decode
    from omni_flow.examples.xiaomei_qwen3_omni.native_benchmark import run
    url,_=websocket_endpoint
    args=benchmark_decode.parse_args(['--url',url,'--concurrency','2','--interval','.1','--duration','.3','--tokens','4','--output',str(tmp_path/'decode')])
    result=run(args,decode=True)
    assert result['passed'],result
    assert result['warmup_success_count']==2
    assert result['counts']['completed']==6
    # First batch contains 2 tokens: divide the ~10ms gap by 2, not by 3.
    assert 3<result['tpot_ms']['mean']<20
    _validate_measured_client_report(result['native_client'])


@pytest.mark.parametrize('parameter',['bad_warmup=1','wrong_owner=1'])
def test_native_session_warmup_failure_blocks_measurement(tmp_path,websocket_endpoint,parameter):
    import importlib.util
    if importlib.util.find_spec('omni_flow.examples.xiaomei_qwen3_omni') is None:
        pytest.skip('optional xiaomei_qwen3_omni example not present')
    from omni_flow.examples.xiaomei_qwen3_omni import benchmark_decode
    from omni_flow.examples.xiaomei_qwen3_omni.native_benchmark import run
    url,calls=websocket_endpoint
    args=benchmark_decode.parse_args(['--url',url+'?'+parameter,'--concurrency','1','--interval','.1','--duration','.2','--timeout','1','--tokens','4','--output',str(tmp_path/'failed')])
    result=run(args,decode=True)
    assert not result['passed']
    assert result['counts']['sent']==0
    assert not any(b['type']=='request' and b['request']['sampling_params']['max_new_tokens']==4 for _,b in calls)


def test_native_credit_stream_has_fixed_request_ids_and_real_audio(tmp_path,websocket_endpoint):
    url,calls=websocket_endpoint
    wav=tmp_path/'input.wav'
    with wave.open(str(wav),'wb') as output:
        output.setparams((1,2,24000,0,'NONE','none'))
        output.writeframes(np.zeros(3840,dtype='<i2').tobytes())
    options=dict(argv=['bash','omni_flow/examples/personaplex/request.sh','--require-text','--result-json','{request_dir}/metrics.json'],
                 configured_environment=dict(INPUT_WAV=str(wav),OUTPUT_WAV='{request_dir}/reply.wav',TAIL_SECONDS='0',URL=url))
    args=Namespace(prepare='omni_flow.examples.personaplex.native_benchmark:prepare',client_options=options,
                   requests=3,concurrency=2,warmup=1,warmup_concurrency=1,request_timeout_s=5,
                   metric=['ttfa_ms=metrics.ttfa_ms','e2e_ms=metrics.e2e_ms','audio_chunk_count=audio_timing.chunk_count'],output=tmp_path/'performance.json')
    result=native_benchmark.run(args)
    assert result['passed'],result
    assert result['success_count']==3 and result['warmup_success_count']==1
    assert result['e2e_ms']['min']>=400  # 160ms paced input +250ms drain grace
    for row in result['results']+result['warmup_results']:
        path=Path(row['request_dir'])
        assert (path/'reply.wav').is_file() and (path/'metrics.json').is_file()
    _validate_measured_client_report(result)
    assert sum(b['type']=='input_audio_buffer.commit' for _,b in calls)==4


def test_native_websocket_timeout_closes_transport_before_report(tmp_path,websocket_endpoint):
    import time
    url,_=websocket_endpoint
    directory=tmp_path/'timeout'
    directory.mkdir()
    body=dict(type='request',sequence=1,request=dict(session_id='timeout',step=0,sampling_params={'max_new_tokens':4}))
    (directory/'call.json').write_text(json.dumps(body))
    session=dict(url=url+'?stall=1&session_id=timeout',measured=True,hello=dict(type='session.created',session_id='timeout'),
        flow=dict(kind='correlated',calls=[dict(body_file='call.json',expected_tokens=4,expected_cursor=4)],warmup=[],
                  duration_s=.1,interval_s=.1,offset_s=0.,open_loop=False,feedback=False,probability_pointers=[]))
    start=time.monotonic()
    raw=native_client.run_sessions([session],concurrency=1,warmup_concurrency=1,timeout_s=.04,directory=directory)
    assert time.monotonic()-start<1.
    assert not raw['passed'] and 'deadline' in raw['requests'][0]['error']
    assert raw['requests'][0]['drained_ns']>=raw['requests'][0]['start_ns']
