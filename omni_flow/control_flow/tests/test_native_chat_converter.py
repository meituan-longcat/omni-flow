"""Full native request conversion uses the existing HTTP and graph owner."""
from test_native_graph_origin import SETUP
from test_python_roles import BLOCK_OLD, run_python


def test_native_converter_preserves_tools_grammar_and_declared_sampling():
    run_python(BLOCK_OLD + SETUP + r'''
import tempfile,json,aiohttp
from pathlib import Path
from omni_flow.compute_flow.entry.http_adapter import HttpServer
async def main():
    seen=[]
    async def forward(self,meta,inputs):
        seen.append(inputs['input_request'])
        yield {'output_text':'hello'}
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'graph.py'
        path.write_text("from omni_flow.control_flow.sdk.graph import Role,Placeholder\nworker=Role()\nentry=Role()\ninput_request=Placeholder()\noutput_text=worker.constant(inputs=[input_request])\nentry._graph_call(name='run',inputs=[input_request],wait_outputs=[output_text])\n")
        role=await make_role(forward,str(path))
        converter=native().RustImplementation('entry.chat_envelope',dict(graph='run',timeout=20,models=[dict(id='fixture',request_defaults={'sampling_params':{'max_new_tokens':32,'top_p':1.0}})]))
        def forbidden(*args):raise AssertionError('Python HTTP/converter fallback')
        server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
        server.register_route('POST','/chat',native().NativeGraphHttpRoute({'run':role._native_origin_plan('run')},
            dict(role='worker',protocol='prepared_chat',models=[],input_fields=[],text_output='output_text',policies={},cancel_reasons=[],interrupt_name='interrupt',native_materialize=True),
            forbidden,forbidden,forbidden,converter))
        server.start()
        try:
            async with aiohttp.ClientSession() as session:
                body=dict(model='fixture',messages=[dict(role='user',content='hi')],tools=[dict(type='function',function=dict(name='weather',parameters={'type':'object'}))],tool_choice='none',sampling_params={'temperature':0.3},response_format={'type':'json_object'})
                async with session.post(f'http://127.0.0.1:{server.get_actual_port()}/chat',json=body) as response:
                    assert response.status==200,await response.text()
                    result=await response.json()
                    assert result['choices'][0]['message']['content']=='hello',result
                assert len(seen)==1,seen
                sampling=seen[0]['sampling_params']
                assert sampling['max_new_tokens']==32 and sampling['top_p']==1.0 and sampling['temperature']==0.3,sampling
                assert isinstance(sampling['json_schema'],str),sampling
                assert seen[0]['messages']==body['messages']
                assert seen[0]['tools']==body['tools']
                assert role._admission.active_request_count==0
        finally:await server.aclose();await role.stop_async()
asyncio.run(main())
''')


def test_omni_http_converter_matches_graph_request_policy():
    run_python(BLOCK_OLD + r'''
from omni_flow.control_flow import native
# Normalization is tested in the native policy crate; rendering and wire
# projection below retain their independent reference checks.
normalize_chat_request=native().RustImplementation("qwen3_omni.normalize_request",{}).transform
converter=native().RustImplementation('qwen3_omni.chat_envelope',{'default_model':'declared'})
for extra in [dict(),dict(modalities=['text'],voice='Ethan'),dict(sampling_params={'max_new_tokens':0,'temperature':0.2}),dict(stream=True,step=3,input_extra_infos={'realtime':True}),dict(response_format={'type':'json_object'})]:
    body=dict(messages=[dict(role='user',content='hi')],metadata={'session_id':'session'},**extra)
    envelope=converter.transform(body)
    # The previous HTTP owner applied shared request normalization after the
    # model converter; compare that complete contract, including grammar.
    expected=native().prepare_chat_request(normalize_chat_request(body))["request"]
    assert envelope['input_params']['input_request']==expected,(envelope,expected)
    assert envelope['name']=='chat' and envelope['meta']=={'session_id':'session'}
    assert envelope['_openai']['model']=='declared'
''')
