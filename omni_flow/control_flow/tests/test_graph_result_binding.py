"""Result conversion attaches to the original graph call, without a graph node."""
import pytest
from test_python_roles import BLOCK_OLD, run_python
from test_native_graph_origin import SETUP


@pytest.mark.parametrize('mode', ['iterate', 'callback', 'wait'])
@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('tail_only', [False, True])
def test_graph_call_result_binding_and_raw_bypass(mode, enabled, tail_only):
    run_python(BLOCK_OLD + SETUP + f'\nmode={mode!r};enabled={enabled!r};tail_only={tail_only!r}\n' + r'''
import tempfile
from pathlib import Path
from tokenizers import Tokenizer, models, decoders
from omni_flow.data_flow.client.types import AllocationInfo

def plain(value):
    if isinstance(value,AllocationInfo): return value.value
    if isinstance(value,list):
        values=[plain(v) for v in value]
        return values[0] if len(values)==1 else values
    return value
async def main():
    tokenizer=Tokenizer(models.BPE(vocab={f'<0x{i:02X}>':i for i in range(256)},merges=[],byte_fallback=True))
    tokenizer.decoder=decoders.ByteFallback()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'graph.py'
        path.write_text("from omni_flow.control_flow.sdk.graph import Role,Placeholder\nworker=Role()\nentry=Role()\ninput_request=Placeholder()\noutput_tokens=worker.constant(inputs=[input_request])\nentry._graph_call(name='run',inputs=[input_request],wait_outputs=[output_tokens])\n")
        async def forward(self,meta,inputs):
            for token in ([0xE4] if tail_only else list('你好🙂'.encode())):
                yield {'output_tokens':[token]}
        role=await make_role(forward,str(path))
        plan=role._native_origin_plan('run')
        plan.configure_result(dict(decode_text=enabled,codecs=[dict(tokenizer_json=tokenizer.to_str())]))
        frames=[]
        try:
            inputs={'input_request':{'messages':[{'role':'user','content':'hello'}]}}
            if mode=='callback':
                async def callback(frame): frames.append(frame);return True
                await role.graph_call_with_cancel('run','s',inputs,callback,gc_id='g',cancel_pre_call=False)
            else:
                handle=await role.start_graph_call('run','s',inputs,gc_id='g',cancel_pre_call=False)
                frames.extend(await handle.wait() if mode=='wait' else [frame async for frame in handle])
                await handle.drain()
            assert frames[-1].is_system_finish,frames
            assert all(frame.success for frame in frames),frames
            if enabled:
                assert ''.join(plain(frame.wait_outputs_or.get('output_text')) or '' for frame in frames)==('�' if tail_only else '你好🙂'),frames
            else:
                assert not any('output_text' in frame.wait_outputs_or for frame in frames)
            assert role._admission.active_request_count==0
        finally:
            await role.stop_async()
asyncio.run(main())
''')


@pytest.mark.parametrize('failure', ['truncated', 'cancel', 'prefix_revision'])
def test_result_binding_failure_and_cancel_join_original_owner(failure):
    run_python(BLOCK_OLD + SETUP + f'\nfailure={failure!r}\n' + r'''
import tempfile, pytest
from pathlib import Path
from tokenizers import Tokenizer,models,decoders
async def main():
    tokenizer=Tokenizer(models.BPE(vocab={f'<0x{i:02X}>':i for i in range(256)},merges=[],byte_fallback=True))
    tokenizer.decoder=decoders.ByteFallback()
    exited=asyncio.Event()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'graph.py'
        path.write_text("from omni_flow.control_flow.sdk.graph import Role,Placeholder\nworker=Role()\nentry=Role()\ninput_request=Placeholder()\noutput_tokens=worker.constant(inputs=[input_request])\nentry._graph_call(name='run',inputs=[input_request],wait_outputs=[output_tokens])\n")
        async def forward(self,meta,inputs):
            try:
                raw=b'[{"name":"f","parameters":{"x":'
                if failure=='prefix_revision': raw='你好🙂'.encode()+bytes([0xE4])
                for token in raw: yield {'output_tokens':[token]}
                if failure=='cancel': await asyncio.Future()
            finally: exited.set()
        role=await make_role(forward,str(path))
        role._native_origin_plan('run').configure_result(dict(decode_text=True,codecs=[dict(tokenizer_json=tokenizer.to_str())]))
        request=dict(messages=[dict(role='user',content='hello')])
        if failure!='prefix_revision': request.update(tool_choice='required',tools=[dict(type='function',function=dict(name='f',parameters={'type':'object'}))])
        notifications=[]
        async def received(frame): return failure!='cancel'
        async def cancelled(): notifications.append('cancelled')
        try:
            operation=role.graph_call_with_cancel('run','s',{'input_request':request},received,on_cancel=cancelled,gc_id='g',cancel_pre_call=False)
            if failure=='cancel':
                await operation
                assert notifications==['cancelled']
            else:
                # A decoder that revises emitted text fails explicitly; do not
                # replace previously emitted valid content to hide the mismatch.
                with pytest.raises(Exception,match='invalid response tool call|final prefix changed'):
                    await operation
            await asyncio.wait_for(exited.wait(),3)
            assert role._admission.active_request_count==0
        finally: await role.stop_async()
asyncio.run(main())
''')


@pytest.mark.parametrize('tail', ['utf8', 'tool'])
def test_explicit_iterator_close_discards_decoder_tail_and_allows_drain(tail):
    run_python(BLOCK_OLD + SETUP + f'\ntail={tail!r}\n' + r'''
import tempfile
from pathlib import Path
from tokenizers import Tokenizer,models,decoders
async def main():
    tokenizer=Tokenizer(models.BPE(vocab={f'<0x{i:02X}>':i for i in range(256)},merges=[],byte_fallback=True))
    tokenizer.decoder=decoders.ByteFallback()
    proceed=asyncio.Event();exited=asyncio.Event()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'graph.py'
        path.write_text("from omni_flow.control_flow.sdk.graph import Role,Placeholder\nworker=Role()\nentry=Role()\ninput_request=Placeholder()\noutput_tokens=worker.constant(inputs=[input_request])\nentry._graph_call(name='run',inputs=[input_request],wait_outputs=[output_tokens])\n")
        async def forward(self,meta,inputs):
            try:
                yield {'output_tokens':[0xe4] if tail=='utf8' else list(b'[{"name":"f","parameters":{')}
                await proceed.wait()
                # Invalid UTF-8/tool suffix must not be parsed after abandonment.
                yield {'output_tokens':[255]}
            finally:exited.set()
        role=await make_role(forward,str(path))
        role._native_origin_plan('run').configure_result(dict(decode_text=True,codecs=[dict(tokenizer_json=tokenizer.to_str())]))
        request=dict(messages=[dict(role='user',content='hello')])
        if tail=='tool':request.update(tool_choice='required',tools=[dict(type='function',function=dict(name='f',parameters={'type':'object'}))])
        try:
            handle=await role.start_graph_call('run','s',{'input_request':request},gc_id='g',cancel_pre_call=False)
            iterator=handle.__aiter__()
            first=await anext(iterator)
            assert first.success
            assert handle._handle._native.result_decoder_active
            handle._handle._native.close_result_consumer()
            # Explicit native consumer close releases state before drain/GC.
            assert not handle._handle._native.result_decoder_active
            proceed.set()
            await iterator.aclose()
            frames=await handle.drain()
            # Original owner reports abandonment as consumer disconnection;
            # no successful flush or tool-truncation error may replace it.
            assert any(frame.error and 'result consumer disconnected' in frame.error for frame in frames),frames
            assert not frames[-1].wait_outputs_or,frames[-1]
            assert not handle._handle._native.result_decoder_active
            await asyncio.wait_for(exited.wait(),3)
            assert role._admission.active_request_count==0
        finally:
            proceed.set()
            if 'iterator' in locals():await iterator.aclose()
            await role.stop_async()
asyncio.run(main())
''')
