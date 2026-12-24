"""Native media only becomes visible after successful physical graph completion."""
import pytest
import os
from test_native_graph_origin import SETUP
from test_python_roles import BLOCK_OLD,run_python

@pytest.mark.parametrize('stream',[False,True])
@pytest.mark.parametrize('decode_text',[False,True])
@pytest.mark.parametrize('outcome',['success','error','timeout','media_error'])
def test_next_media_uses_native_io_and_system_finish(stream,outcome,decode_text):
    if outcome=="media_error" and os.geteuid()==0:
        pytest.skip("permission failure requires an unprivileged test process")
    run_python(BLOCK_OLD+SETUP+f'stream={stream!r};outcome={outcome!r};decode_text={decode_text!r}\n'+r'''
import json,tempfile,base64,aiohttp
from pathlib import Path
from tokenizers import Tokenizer,models,decoders
from omni_flow.compute_flow.entry.http_adapter import HttpServer
from omni_flow.examples.longcat_next.entry import _REQUEST_CONVERTER,Entry
async def main():
    ready=asyncio.Event();release=asyncio.Event();physical=asyncio.Event()
    with tempfile.TemporaryDirectory() as tmp:
        image=Path(tmp)/'out.png';audio=Path(tmp)/'out.wav'
        graph=Path(tmp)/'graph.py'
        graph.write_text("from omni_flow.control_flow.sdk.graph import Role,Placeholder\nworker=Role()\nentry=Role()\ninput_request=Placeholder()\noutput_tokens_i,output_text_i,image_file,audio_file=worker.constant(inputs=[input_request])\nentry._graph_call(name='send_request',inputs=[input_request],wait_outputs=[output_tokens_i,output_text_i],finish_flags_or=[[image_file],[audio_file]])\n")
        async def forward(self,meta,inputs):
            try:
                yield {'output_tokens_i':list(b'done'),'output_text_i':'done'}
                yield {'image_file':str(image)}
                yield {'audio_file':str(audio)}
                ready.set();await release.wait()
                if outcome=='error':raise RuntimeError('decoder failed')
                if outcome=='timeout':await asyncio.Future()
                # Files are only readable once the producer physically finishes.
                image.write_bytes(b'image-content');audio.write_bytes(b'audio-content')
                if outcome=='media_error':image.chmod(0)
            finally:physical.set()
        role=await make_role(forward,str(graph))
        plan=role._native_origin_plan('send_request')
        tokenizer=Tokenizer(models.BPE(vocab={f'<0x{i:02X}>':i for i in range(256)},merges=[],byte_fallback=True));tokenizer.decoder=decoders.ByteFallback()
        plan.configure_result(dict(decode_text=decode_text,codecs=[dict(tokenizer_json=tokenizer.to_str(),token_ids_field='output_tokens_i',text_field='output_text_i')],terminal_fields=Entry.OUTPUT_PROTOCOLS['send_request']['terminal_fields']))
        server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
        def forbidden(*args):raise AssertionError('Python converter/materializer/media fallback')
        server.register_route('POST','/chat',native().NativeGraphHttpRoute({'send_request':plan},dict(
            role='worker',protocol='prepared_chat',models=[],input_fields=[],text_output='output_text',policies={},cancel_reasons=[],interrupt_name='interrupt',native_materialize=True,
            media_file_types=Entry.GRAPH_HTTP_MEDIA_TYPES,graph_chat_options={'send_request':{'preformatted':decode_text}},chat_options=Entry._handle_openai_chat.chat_options),
            forbidden,forbidden,forbidden,_REQUEST_CONVERTER))
        server.start()
        try:
            async with aiohttp.ClientSession() as client:
                task=asyncio.create_task(client.post(f'http://127.0.0.1:{server.get_actual_port()}/chat',json=dict(model='longcat-next-chat',messages=[dict(role='user',content='hi')],stream=stream,timeout=.2 if outcome=='timeout' else 20)))
                await asyncio.wait_for(ready.wait(),3)
                if not stream:assert not task.done(),'HTTP finished on business finish'
                assert not physical.is_set()
                release.set();response=await task;text=await response.text()
                assert physical.is_set()
                if outcome=='success':
                    assert response.status==200,text
                    for raw,mime in [(b'image-content',Entry.GRAPH_HTTP_MEDIA_TYPES['png']),(b'audio-content',Entry.GRAPH_HTTP_MEDIA_TYPES['wav'])]:
                        url=f'data:{mime};base64,'+base64.b64encode(raw).decode()
                        assert text.count(url)==1,text
                    if stream:
                        frames=[json.loads(line[6:]) for line in text.splitlines() if line.startswith('data: {')]
                        assert sum(bool(f.get('choices') and f['choices'][0].get('finish_reason')) for f in frames)==1,frames
                    else:assert 'done' in text,text
                else:
                    assert 'data:image/' not in text and 'data:audio/' not in text,text
                    assert 'error' in text,text
                    if not stream:assert response.status==500,text
                assert role._admission.active_request_count==0
        finally:release.set();await server.aclose();await role.stop_async()
asyncio.run(main())
''')


@pytest.mark.parametrize('stream',[False,True])
@pytest.mark.parametrize('replay_value',[None,'omni_replay_v1:eyJ2ZXJzaW9uIjoxfQ'])
def test_next_native_http_emits_non_empty_replay_token_event(stream,replay_value):
    run_python(BLOCK_OLD+SETUP+f'stream={stream!r};replay_value={replay_value!r}\n'+r'''
import json,tempfile,aiohttp
from pathlib import Path
from tokenizers import Tokenizer,models,decoders
from omni_flow.compute_flow.entry.http_adapter import HttpServer
from omni_flow.examples.longcat_next.entry import _REQUEST_CONVERTER,Entry
async def main():
    with tempfile.TemporaryDirectory() as tmp:
        graph=Path(tmp)/'graph.py'
        graph.write_text(
            "from omni_flow.control_flow.sdk.graph import Role,Placeholder\n"
            "worker=Role()\nentry=Role()\ninput_request=Placeholder()\n"
            "output_tokens,output_text,replay_token,image_file,audio_file=worker.constant(inputs=[input_request])\n"
            "entry._graph_call(name='send_request',inputs=[input_request],wait_outputs_or=[[output_tokens,output_text],[replay_token]],finish_flags_or=[[image_file],[audio_file]])\n"
        )
        async def forward(self,meta,inputs):
            yield {'output_tokens':list(b'ok'),'output_text':'ok'}
            yield {'replay_token':replay_value}
            yield {'image_file':None}
            yield {'audio_file':None}
        role=await make_role(forward,str(graph))
        plan=role._native_origin_plan('send_request')
        tokenizer=Tokenizer(models.BPE(vocab={f'<0x{i:02X}>':i for i in range(256)},merges=[],byte_fallback=True));tokenizer.decoder=decoders.ByteFallback()
        plan.configure_result(dict(decode_text=False,codecs=[dict(tokenizer_json=tokenizer.to_str(),token_ids_field='output_tokens',text_field='output_text')],terminal_fields=Entry.OUTPUT_PROTOCOLS['send_request']['terminal_fields']))
        server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
        def forbidden(*args):raise AssertionError('Python fallback forbidden')
        server.register_route('POST','/chat',native().NativeGraphHttpRoute({'send_request':plan},dict(
            role='worker',protocol='prepared_chat',models=[],input_fields=[],text_output='output_text',policies={},cancel_reasons=[],interrupt_name='interrupt',native_materialize=True,
            media_file_types=Entry.GRAPH_HTTP_MEDIA_TYPES,graph_chat_options={'send_request':{'preformatted':False}},chat_options=Entry._handle_openai_chat.chat_options),
            forbidden,forbidden,forbidden,_REQUEST_CONVERTER))
        server.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/chat',json=dict(model='longcat-next-chat',messages=[dict(role='user',content='hi')],stream=stream)) as response:
                    assert response.status==200
                    body=await response.text()
                if stream:
                    frames=[json.loads(line[6:]) for line in body.splitlines() if line.startswith('data: {')]
                    parts=[]
                    for f in frames:
                        content=((f.get('choices') or [{}])[0].get('delta') or {}).get('content')
                        if isinstance(content,list):
                            parts.extend(content)
                else:
                    data=json.loads(body)
                    content=data['choices'][0]['message'].get('content')
                    parts=content if isinstance(content,list) else []
                replay_events=[ev for ev in parts if isinstance(ev,dict) and ev.get('type')=='omni_event' and ev.get('name')=='replay_token']
                if replay_value is None:
                    assert replay_events==[],parts
                else:
                    assert replay_events==[{'type':'omni_event','name':'replay_token','data':replay_value}],parts
        finally:
            await server.aclose();await role.stop_async()
asyncio.run(main())
''')
