"""Exercise the linked Entry parser through real native graph activation/ACK."""
import pytest
from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.parametrize('bad_media', [False, True])
def test_request_node_executes_without_python_business_callback(bad_media):
    run_python(BLOCK_OLD + f'bad_media={bad_media!r}\n' + r'''
import asyncio, json, tempfile
from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.tests.native_request_harness import tensor_memory,collect_tensor_results

async def main(memory):
    tokenizer=Tokenizer(models.WordLevel({'[UNK]':0,'hello':1,'assistant':2},unk_token='[UNK]'))
    tokenizer.pre_tokenizer=pre_tokenizers.Whitespace()
    binding=native().RustImplementation('entry.parse_text_request', dict(
        tokenizer_json=tokenizer.to_str(),chat_template='{{messages[0].content}} assistant',
        chat_templates={},special_tokens={},content_formats={'chat':'string'}),output_service=memory.native_output_service())
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'graph.py'
        path.write_text("from omni_flow.control_flow.sdk.graph import Role, Placeholder\nentry=Role()\ninput_request=Placeholder()\nfull_text_ids,sampling_params,request_step=entry.parse_request(inputs=[input_request],config={'join_mode':True})\nentry._graph_call(name='run',inputs=[input_request],wait_outputs=[full_text_ids,sampling_params,request_step])\n")
        class Entry(RoleImpl):
            parse_request=binding
        role=Entry('entry','',_test_mode=True,_compiled_plans={'g':GraphParser(str(path)).compile()},memory_manager=memory)
        role.start();role._ensure_engine('g');role._install_cancel_coordinator(asyncio.get_running_loop())
        request=dict(messages=[dict(role='user',content='hello')],max_tokens=3,step=11,regex='[a-z]+')
        if bad_media: request['messages'][0]['content']=[dict(type='image_url',image_url={'url':'fake'})]
        try:
            handle=await role.start_graph_call('run','s',{'input_request':request},gc_id='g',cancel_pre_call=False)
            frames,decoded=await collect_tensor_results(memory,handle)
            if bad_media:
                assert any(not frame.success for frame in frames),frames
            else:
                assert frames[-1].is_system_finish,frames
                assert all(frame.success for frame in frames),frames
                fields={}
                for frame,values in zip(frames,decoded):
                    from omni_flow.data_flow.client.types import AllocationInfo
                    for key,value in frame.wait_outputs_or.items():
                        value=values[key]
                        if isinstance(value,list) and len(value)==1: value=value[0]
                        fields[key]=value
                assert fields['full_text_ids']==[1,2],fields
                assert fields['request_step']==11,fields
                assert json.loads(fields['sampling_params'])['regex']=='[a-z]+'
            assert role._admission.active_request_count==0
        finally:
            await role.stop_async()
with tensor_memory() as memory:
    asyncio.run(main(memory))
''')


def test_streamed_parser_frames_do_not_accumulate_request_tmp_outputs():
    run_python(BLOCK_OLD + r'''
import asyncio, tempfile
from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.tests.native_request_harness import tensor_memory, collect_tensor_results

async def main(memory):
    tokenizer = Tokenizer(models.WordLevel({'[UNK]': 0, 'hello': 1}, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    binding = native().RustImplementation('entry.parse_text_request', dict(
        tokenizer_json=tokenizer.to_str(), chat_template='{{messages[0].content}}',
        chat_templates={}, special_tokens={}, content_formats={'chat': 'string'}),
        output_service=memory.native_output_service())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'graph.py'
        path.write_text("""
from omni_flow.control_flow.sdk.graph import Role, Placeholder
entry = Role()
start = Placeholder()
input_request = entry.receive(inputs=[start])
full_text_ids, request_step = entry.parse_request(inputs=[input_request], config={
    'join_mode': True, 'tensor_output_storage': 'inline',
})
entry._graph_call(name='run', inputs=[start], wait_outputs=[full_text_ids, request_step])
""")
        class Entry(RoleImpl):
            parse_request = binding

            async def receive(self, meta, inputs):
                for step in range(24):
                    yield {'input_request': {'messages': [{'role': 'user', 'content': 'hello'}],
                                       'step': step, 'max_tokens': 0}}

        role = Entry('entry', '', _test_mode=True,
                     _compiled_plans={'g': GraphParser(str(path)).compile()}, memory_manager=memory)
        role.start()
        role._ensure_engine('g')
        role._install_cancel_coordinator(asyncio.get_running_loop())
        try:
            handle = await role.start_graph_call('run', 'session', {'start': True},
                                                gc_id='stream', cancel_pre_call=False)
            frames, decoded = await collect_tensor_results(memory, handle, require_physical=False)
            assert all(frame.success for frame in frames), frames
            assert frames[-1].is_system_finish, frames
            for frame in frames[:-1]:
                if 'full_text_ids' in frame.wait_outputs_or:
                    tensor, = frame.wait_outputs_or['full_text_ids']
                    assert tensor.source is None and tensor.value == [1]
            outputs = [row for row in decoded if row]
            outputs.sort(key=lambda row: row['request_step'][0])
            assert outputs == [{'full_text_ids': [[1]], 'request_step': [step]}
                               for step in range(24)], outputs
        finally:
            await role.stop_async()

with tensor_memory(max_outputs=8) as memory:
    asyncio.run(main(memory))
''')


@pytest.mark.parametrize('storage', [None, 'inline'], ids=['default_request_tmp', 'explicit_inline'])
def test_random_dense_facet_uses_original_request_tmp_producer(storage):
    run_python(BLOCK_OLD + f'storage={storage!r}\n' + r'''
import asyncio, json, math, tempfile
from pathlib import Path
from tokenizers import Tokenizer, models
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.tests.native_request_harness import tensor_memory, collect_tensor_results

async def main(memory):
    tokenizer = Tokenizer(models.WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
    binding = native().RustImplementation('entry.parse_text_request', dict(
        tokenizer_json=tokenizer.to_str(), chat_template=None, chat_templates={},
        special_tokens={}, content_formats={}, random_dense_input=dict(
            dtype='bf16', width=5, max_rows=8, max_bytes=80, content_seed=17)),
        output_service=memory.native_output_service())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'graph.py'
        config = {'join_mode': True}
        if storage is not None:
            config['tensor_output_storage'] = storage
        path.write_text(
            "from omni_flow.control_flow.sdk.graph import Role, Placeholder\n"
            "entry = Role()\ninput_request = Placeholder()\n"
            "full_text_ids, pad_token_id, hash_id, ext_emb = entry.parse_request("
            f"inputs=[input_request], config={config!r})\n"
            "entry._graph_call(name='run', inputs=[input_request], "
            "wait_outputs=[full_text_ids, pad_token_id, hash_id, ext_emb])\n")
        class Entry(RoleImpl):
            parse_request = binding

        role = Entry('entry', '', _test_mode=True,
                     _compiled_plans={'g': GraphParser(str(path)).compile()}, memory_manager=memory)
        role.start()
        role._ensure_engine('g')
        role._install_cancel_coordinator(asyncio.get_running_loop())
        try:
            handle = await role.start_graph_call('run', 'session',
                {'input_request': {'input_ids': [9, 7, 4], 'step': 0, 'max_tokens': 0}},
                gc_id='dense', cancel_pre_call=False)
            frames, decoded = await collect_tensor_results(memory, handle,
                require_physical=storage is None)
            assert frames[-1].is_system_finish, frames
            assert all(frame.success for frame in frames), frames
            fields = {}
            metadata = {}
            for frame, values in zip(frames, decoded):
                for name, items in frame.wait_outputs_or.items():
                    item, = items
                    metadata[name] = item
                    value, = values[name]
                    fields[name] = value
            assert set(fields) == {'full_text_ids', 'pad_token_id', 'hash_id', 'ext_emb'}, fields
            for name in ['full_text_ids', 'pad_token_id', 'hash_id']:
                assert fields[name] == [9, 7, 4], (name, fields)
                assert metadata[name].shape == [3], (name, metadata[name])
                expected = 'torch.int64' if name == 'full_text_ids' else 'torch.int32'
                assert str(metadata[name].dtype) == expected, (name, metadata[name])
            assert metadata['ext_emb'].shape == [3, 5], metadata['ext_emb']
            assert str(metadata['ext_emb'].dtype) == 'torch.bfloat16', metadata['ext_emb']
            assert len(fields['ext_emb']) == 3 and all(len(row) == 5 for row in fields['ext_emb'])
            assert all(math.isfinite(v) and v != 0 for row in fields['ext_emb'] for v in row)
            for name, item in metadata.items():
                if storage is None or name == 'ext_emb':
                    assert item.source is not None and item.value is None, (name, item)
                else:
                    assert item.source is None and item.value == [9, 7, 4], (name, item)
            assert role._admission.active_request_count == 0
        finally:
            await role.stop_async()

with tensor_memory(max_outputs=8) as memory:
    # Role stop closes its injected manager/client. Keep an independent query
    # owner alive to observe MM state after the original graph/role has drained.
    # This owner never allocates or releases request resources.
    observer = type(memory._native_client)(memory._mm_ipc_path)
    try:
        asyncio.run(main(memory))
        health = json.loads(observer.call_json('{"method":"health"}'))
        assert health['tmp_used_bytes'] == 0, health
    finally:
        observer.close()
''')


def test_benchmark_fixed_tokens_publish_real_request_tmp():
    run_python(BLOCK_OLD + r'''
import asyncio, tempfile
from pathlib import Path
from tokenizers import Tokenizer, models
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.tests.native_request_harness import tensor_memory, collect_tensor_results

async def main(memory):
    tokenizer=Tokenizer(models.WordLevel({'[UNK]':0},unk_token='[UNK]'))
    binding=native().RustImplementation('entry.parse_text_request',dict(
        tokenizer_json=tokenizer.to_str(),chat_template="{{ raise_exception('must not tokenize') }}",
        chat_templates={},special_tokens={},content_formats={'chat':'string'}),
        output_service=memory.native_output_service())
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'graph.py'
        path.write_text("from omni_flow.control_flow.sdk.graph import Role, Placeholder\nentry=Role()\ninput_request=Placeholder()\nfull_text_ids,request_step=entry.parse_request(inputs=[input_request],config={'join_mode':True,'benchmark_fixed_token_tensor':{'tokens':64,'token_id':7}})\nentry._graph_call(name='run',inputs=[input_request],wait_outputs=[full_text_ids,request_step])\n")
        class Entry(RoleImpl):
            parse_request=binding
        role=Entry('entry','',_test_mode=True,_compiled_plans={'g':GraphParser(str(path)).compile()},memory_manager=memory)
        role.start();role._ensure_engine('g');role._install_cancel_coordinator(asyncio.get_running_loop())
        try:
            handle=await role.start_graph_call('run','s',{'input_request':dict(messages=[dict(role='user',content='real text')],max_tokens=256,step=9)},gc_id='g',cancel_pre_call=False)
            frames,decoded=await collect_tensor_results(memory,handle)
            if not hasattr(native(), 'benchmark_empty_service'):
                assert any(not f.success for f in frames), frames
                return
            assert frames[-1].is_system_finish and all(f.success for f in frames),frames
            values={k:v for row in decoded for k,v in row.items()}
            ids=values['full_text_ids']
            if len(ids)==1 and isinstance(ids[0],list): ids=ids[0]
            assert ids==[7]*64,values
            assert values['request_step'] in (9,[9]),values
            assert role._admission.active_request_count==0
        finally:
            await role.stop_async()
with tensor_memory() as memory:
    asyncio.run(main(memory))
''')
