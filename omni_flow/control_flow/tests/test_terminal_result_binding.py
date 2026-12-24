"""Terminal metadata is materialized natively and exposed only at system finish."""
import pytest
from test_native_graph_origin import SETUP
from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.parametrize('prefix,unit', [('qwen3-asr-timestamps-json:', 'ms'), ('llama-asr-timestamps-json:', None)])
@pytest.mark.parametrize('mode', ['iterate', 'callback', 'http'])
@pytest.mark.parametrize('decode_text', [True, False])
def test_asr_terminal_metadata_uses_original_graph_owner(prefix, unit, mode, decode_text):
    run_python(BLOCK_OLD + SETUP + f'\nprefix={prefix!r};unit={unit!r};mode={mode!r};decode_text={decode_text!r}\n' + r'''
import tempfile,json,aiohttp
from pathlib import Path
from tokenizers import Tokenizer,models,decoders
from omni_flow.compute_flow.entry.http_adapter import HttpServer
async def main():
    tokenizer=Tokenizer(models.BPE(vocab={f'<0x{i:02X}>':i for i in range(256)},merges=[],byte_fallback=True));tokenizer.decoder=decoders.ByteFallback()
    timestamps=[{'content':'你好','start_time':0,'end_time':80}]
    finished=asyncio.Event()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'graph.py'
        path.write_text("from omni_flow.control_flow.sdk.graph import Role,Placeholder\nworker=Role()\nentry=Role()\ninput_request=Placeholder()\noutput_tokens,timestamps=worker.constant(inputs=[input_request])\nentry._graph_call(name='run',inputs=[input_request],wait_outputs=[output_tokens],finish_flags=[timestamps])\n")
        async def forward(self,meta,inputs):
            yield {'output_tokens':list('你好'.encode())}
            yield {'timestamps':prefix+json.dumps(timestamps,ensure_ascii=False)}
            await asyncio.sleep(.01)
            finished.set()
        role=await make_role(forward,str(path))
        plan=role._native_origin_plan('run')
        plan.configure_result(dict(decode_text=decode_text,codecs=[dict(tokenizer_json=tokenizer.to_str())],terminal_fields=[
            dict(name='timestamps',json_prefix=prefix,constants={} if unit is None else {'timestamp_unit':unit})]))
        try:
            inputs={'input_request':{'messages':[{'role':'user','content':'hello'}]}}
            if mode=='http':
                server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
                def forbidden(*args):raise AssertionError('Python terminal fallback')
                server.register_route('POST','/run',native().NativeGraphHttpRoute({'run':plan},
                    dict(role='worker',protocol='graph',models=[],input_fields=[],text_output='output_text',policies={},cancel_reasons=[],interrupt_name='interrupt',native_materialize=True),forbidden,forbidden,forbidden))
                server.start()
                try:
                    async with aiohttp.ClientSession() as session:
                        async with session.post(f'http://127.0.0.1:{server.get_actual_port()}/run',json=dict(name='run',meta={'session_id':'s'},input_params=inputs)) as response:
                            assert response.status==200,await response.text()
                            frames=[json.loads(line) for line in (await response.text()).splitlines()]
                    assert finished.is_set()
                    assert frames[-1]['kind']=='finish',frames
                    assert frames[-1]['data']['timestamps']==timestamps,frames
                    assert frames[-1]['data'].get('timestamp_unit')==unit
                finally:await server.aclose()
            else:
                frames=[]
                async def receive(frame):
                    if 'timestamps' in frame.wait_outputs_or:
                        assert frame.is_system_finish and finished.is_set()
                    frames.append(frame);return True
                if mode=='callback':
                    await role.graph_call_with_cancel('run','s',inputs,receive,gc_id='g',cancel_pre_call=False)
                else:
                    handle=await role.start_graph_call('run','s',inputs,gc_id='g',cancel_pre_call=False)
                    async for frame in handle:await receive(frame)
                    await handle.drain()
                assert all(frame.success for frame in frames),frames
                assert frames[-1].is_system_finish
                assert frames[-1].wait_outputs_or['timestamps']==timestamps,frames
                assert frames[-1].wait_outputs_or.get('timestamp_unit')==unit
            assert role._admission.active_request_count==0
        finally:await role.stop_async()
asyncio.run(main())
''')
