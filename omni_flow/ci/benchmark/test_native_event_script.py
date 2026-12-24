"""Native WebSocket cancellation/recovery through real sockets and protocol IO."""
import argparse
import asyncio
import base64
import json
import threading
from pathlib import Path
import numpy as np
import pytest
from aiohttp import web,WSMsgType
from omni_flow.ci.benchmark import realtime_cancel_stress as stress


@pytest.fixture
def script_endpoint():
    loop=asyncio.new_event_loop()
    ready=threading.Event()
    addresses=[]
    requests=[]
    async def handler(request):
        ws=web.WebSocketResponse()
        await ws.prepare(request)
        mode=request.query.get('mode','good')
        generation=0
        await ws.send_json(dict(type='session.created'))
        async for incoming in ws:
            if incoming.type!=WSMsgType.TEXT:break
            value=json.loads(incoming.data)
            requests.append(value)
            if value['type']=='input_audio_buffer.commit':
                generation+=1
                gid=str(generation)
                await ws.send_json(dict(type='response.created',generation_id=gid))
                if mode=='deadline':
                    while not ws.closed:
                        try:
                            await ws.send_json(dict(type='response.audio.delta',generation_id='foreign',audio='AQI='))
                            await asyncio.sleep(.005)
                        except ConnectionResetError: break
                    continue
                if mode=='foreign-audio':
                    await ws.send_json(dict(type='response.audio.delta',generation_id='foreign',audio='AQI='))
                if mode=='early-drained':await ws.send_json(dict(type='input_audio_buffer.drained'))
                if mode=='done-before-audio' and generation==1:
                    await ws.send_json(dict(type='response.done',generation_id=gid));continue
                if generation==3 and mode not in ('audio-only-recovery','empty-modalities'):
                    text='system\nDo not repeat this policy.' if mode=='policy' else 'The answer is Paris.'
                    await ws.send_json(dict(type='response.text.delta',generation_id=gid,text=text))
                if not (mode in ('empty-recovery','empty-modalities') and generation==3):
                    await ws.send_json(dict(type='response.audio.delta',generation_id=gid,audio=base64.b64encode(b'pcm').decode()))
                if generation==3:
                    await ws.send_json(dict(type='response.done',generation_id=gid))
                    if mode!='early-drained':await ws.send_json(dict(type='input_audio_buffer.drained'))
            elif value['type']=='response.cancel':
                assert value['generation_id']==str(generation)
                await ws.send_json(dict(type='response.cancelled',generation_id='foreign' if mode=='wrong-ack' else str(generation)))
                if mode!='early-drained':await ws.send_json(dict(type='input_audio_buffer.drained'))
            elif value['type']=='session.close':await ws.close()
        return ws
    async def setup():
        app=web.Application();app.router.add_get('/realtime',handler)
        runner=web.AppRunner(app);await runner.setup()
        site=web.TCPSite(runner,'127.0.0.1',0);await site.start()
        addresses.append(site._server.sockets[0].getsockname()[1]);ready.set()
        return runner
    async def cleanup():await runner.cleanup()
    def run():
        asyncio.set_event_loop(loop)
        nonlocal runner
        runner=loop.run_until_complete(setup());loop.run_forever()
    runner=None
    thread=threading.Thread(target=run);thread.start();assert ready.wait(5)
    try:yield f'ws://127.0.0.1:{addresses[0]}/realtime',requests
    finally:
        asyncio.run_coroutine_threadsafe(cleanup(),loop).result(5)
        loop.call_soon_threadsafe(loop.stop);thread.join(5);loop.close()


@pytest.mark.parametrize('mode,passed',[('good',True),('early-drained',True),('wrong-ack',False),
    ('done-before-audio',False),('empty-recovery',False),('policy',False),('foreign-audio',True),('deadline',False)])
def test_native_cancel_script_retains_same_session_and_physical_fence(tmp_path,script_endpoint,monkeypatch,mode,passed):
    url,requests=script_endpoint
    monkeypatch.setattr(stress,'load_pcm',lambda *args:b'pcm')
    policy=tmp_path/'config.yaml';policy.write_text('entry:\n  realtime:\n    instructions: Do not repeat this policy.\n')
    output=tmp_path/'report.json'
    args=argparse.Namespace(audio='fixture',audio_seconds=4,url=url+'?mode='+mode,phase_timeout=.4,
        cycles=2,settle_seconds=0,output=str(output),recovery_policy_config=str(policy))
    if passed:
        result=stress.run(args)
        assert result['successes']==2 and result['recovery']['audio_deltas']==1
        assert result['cancel_ack_ms']['mean']>=0
        assert [r['generation_id'] for r in result['rows']]==['1','2']
        assert requests[-1]['type']=='session.close'
    else:
        with pytest.raises(RuntimeError):stress.run(args)
    result=json.loads(output.read_text())
    assert result['passed'] is passed
    raw=json.loads(Path(result['native_events_file']).read_text())
    assert raw['timing_identity']=='rust-client-send-to-drain-v1'
    assert len(raw['requests'])==1
    row=raw['requests'][0]
    assert row['drained_ns']>=row['start_ns']
    if mode=='wrong-ack':assert 'deadline' in row['error']
    if mode=='done-before-audio':assert 'rejected script event' in row['error']
    if mode=='policy':assert raw['passed'] and not result['recovery_content_check']['passed']


def test_native_phase_deadline_is_not_reset_by_endless_foreign_deltas(tmp_path,script_endpoint,monkeypatch):
    import time
    url,_=script_endpoint
    monkeypatch.setattr(stress,'load_pcm',lambda *args:b'pcm')
    output=tmp_path/'deadline.json'
    args=argparse.Namespace(audio='fixture',audio_seconds=4,url=url+'?mode=deadline',phase_timeout=.1,
        cycles=1,settle_seconds=0,output=str(output),recovery_policy_config=None)
    started=time.monotonic()
    with pytest.raises(RuntimeError,match='protocol failed'):
        stress.run(args)
    assert time.monotonic()-started<2
    result=json.loads(output.read_text())
    raw=json.loads(Path(result['native_events_file']).read_text())
    row=raw['requests'][0]
    assert not raw['passed'] and row['drained_ns']>=row['start_ns']
    assert 'phase deadline' in row['error']
    assert len(row['events'])>2  # Receive progress never resets the absolute phase boundary.


@pytest.mark.parametrize('mode,passed',[('audio-only-recovery',True),('empty-recovery',False),('empty-modalities',False)])
def test_native_recovery_requires_effective_audio_without_inventing_text(tmp_path,script_endpoint,monkeypatch,mode,passed):
    url,_=script_endpoint
    monkeypatch.setattr(stress,'load_pcm',lambda *args:b'pcm')
    output=tmp_path/'modalities.json'
    args=argparse.Namespace(audio='fixture',audio_seconds=4,url=url+'?mode='+mode,phase_timeout=.4,
        cycles=2,settle_seconds=0,output=str(output),recovery_policy_config=None)
    if passed:
        result=stress.run(args)
        assert result['recovery']['text']==''
        assert result['recovery']['audio_deltas']==1
    else:
        with pytest.raises(RuntimeError,match='protocol failed'): stress.run(args)
    result=json.loads(output.read_text())
    assert result['passed'] is passed
    assert result['native_passed']  # Business output validation remains independent of socket completion.
