"""Correctness only: real default Entry + tmp + Python observer/fanout.

No timing output or performance claim. Reuses private MM fixture and its native
RPC barrier proxy. Injection is after real allocation/copy/producer completion,
while export's first borrow_tensors is pending, never a fake MM output source.
"""
import asyncio
from contextlib import asynccontextmanager
import gc
import json
from pathlib import Path
import tempfile
import threading
import unittest

import test_native_client as base


def configure(config):
    config['pools'].append(dict(name='parser_tmp',slots=512,page_bytes=4096,storage=dict(medium='host')))
    config.setdefault('pool_domains',{})['parser_tmp']='tmp'
    config['registration']['max_slots']=4096
    config['tmp'].update(capacity_bytes=2*1024**2,max_output_bytes=1024**2,max_owners=128,max_outputs_per_owner=32)


@asynccontextmanager
async def graph(memory, observed, fanout=False):
    from tokenizers import Tokenizer,models
    from omni_flow.control_flow import native
    from omni_flow.control_flow.sdk.graph import GraphParser
    from omni_flow.control_flow.sdk.role import RoleImpl
    from omni_flow.compute_flow.entry.http_adapter import HttpServer
    tokenizer=Tokenizer(models.WordLevel({'[UNK]':0,'hello':1},unk_token='[UNK]'))
    binding=native().RustImplementation('entry.parse_text_request',dict(tokenizer_json=tokenizer.to_str(),
        chat_template='{{messages[0].content}}',chat_templates={},special_tokens={},content_formats={'chat':'string'}),
        output_service=memory.native_output_service())
    class Entry(RoleImpl):
        parse_request=binding
        async def observe(self,meta,inputs):
            import torch
            from omni_flow.compute_flow.utils.resource_program import invoke_compute_async
            raw=inputs['full_text_ids'];items=raw if isinstance(raw,list) else [raw]
            assert all(v.source is not None and v.value is None for v in items),items
            values=await self.memory_manager.get_real_tensor_async(inputs)
            tensor=values['full_text_ids']
            def check():
                assert tensor.dtype==torch.int64 and tuple(tensor.shape)==(65536,)
                assert tensor.tolist()==[i%32768 for i in range(65536)]
            await invoke_compute_async(check)
            observed.append('readback')
            yield {'checked':1}
        async def mutate(self,meta,inputs):
            values=await self.memory_manager.get_real_tensor_async(inputs)
            request=values['input_request']
            assert request['input_ids'][0]==0
            request['input_ids'][0]=-1
            observed.append('mutated')
            yield {'mutated':True}
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'graph.py'
        path.write_text("from omni_flow.control_flow.sdk.graph import Role,Placeholder\nentry=Role()\ninput_request=Placeholder()\nfull_text_ids=entry.parse_request(inputs=[input_request],config={'join_mode':True})\nchecked=entry.observe(inputs=[full_text_ids])\n"+
            ("mutated=entry.mutate(inputs=[input_request])\n" if fanout else '')+
            "entry._graph_call(name='run',inputs=[input_request],wait_outputs=[checked"+(',mutated' if fanout else '')+"])\n")
        role=Entry('entry','',config={'max_running_requests':4},_test_mode=True,
            _compiled_plans={'g':GraphParser(str(path)).compile()},memory_manager=memory)
        role.start();role._ensure_engine('g');role._install_cancel_coordinator(asyncio.get_running_loop())
        server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop(),client_max_size=4*1024**2)
        route=native().NativeGraphHttpRoute({'run':role._native_origin_plan('run')},dict(role='entry',protocol='graph',
            models=[],input_fields=[],text_output='checked',policies={},cancel_reasons=['user_interrupt','user_cancel'],
            interrupt_name='interrupt',native_materialize=True,cancel_pre_call=False))
        server.register_route('POST','/run',route);server.start()
        try:yield role,f'http://127.0.0.1:{server.get_actual_port()}/run'
        finally:
            await asyncio.wait_for(server.aclose(),15)
            await asyncio.wait_for(role.stop_async(),15)
            assert role._admission.active_request_count==0


async def request(url,session):
    import aiohttp
    body=dict(name='run',meta=dict(session_id=session),input_params=dict(input_request=dict(
        input_ids=[i%32768 for i in range(65536)],sampling_params=dict(max_new_tokens=1))))
    async with aiohttp.ClientSession() as client:
        async with client.post(url,json=body) as response:
            assert response.status==200,await response.text()
            return [json.loads(line) for line in (await response.text()).splitlines()]


class EntrySharedParserTest(unittest.TestCase):
    def run_case(self,mode):
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        entered,allow=threading.Event(),threading.Event()
        observed=[];intercepted=[];retained_bytes=[]
        with base.fixture(configure=configure,metadata_mode='local') as (control,config):
            # The fixture's live control client itself owns a registered tmp
            # owner until fixture teardown. Verify this graph adds no owner.
            initial_health=base.call(control,'health')
            self.assertEqual(initial_health['tmp_used_bytes'],0)
            initial_owners=initial_health['tmp_active_owners']
            def before(message):
                req=message.get('request',{})
                if mode!='fanout' and message.get('method')=='tmp' and req.get('operation')=='borrow_tensors' and not intercepted:
                    intercepted.append(dict(req))
                    health=base.call(control,'health')
                    assert health['tmp_used_bytes']>=65536*8,health
                    retained_bytes.append(health['tmp_used_bytes'])
                    entered.set()
                    if mode=='cancel':assert allow.wait(10),'publication gate not released'
            def override(message):
                req=message.get('request',{})
                if mode=='export_failure' and intercepted and req==intercepted[0]:
                    # Earlier native create/write/finish succeeded in REAL MM;
                    # this export reader admission fails before any descriptor
                    # can escape to the downstream Python checker.
                    return dict(status='error',kind='invalid',message='injected parser export admission failure')
            with base.rpc_barrier_proxy(config['socket'],before,reply_override=override) as socket_path:
                memory=NativeDataFlowManager(config=dict(socket=socket_path,model='parser-boundary-test',revision='v1',
                    devices={'cpu':dict(weight='cpu',tmp='parser_tmp')}))
                async def exercise():
                    import aiohttp
                    async with graph(memory,observed,fanout=mode=='fanout') as (role,url):
                        pending=asyncio.create_task(request(url,mode))
                        cancel=None
                        try:
                            if mode=='cancel':
                                # Polling Event is test coordination only; never
                                # advances MM or substitutes an IO completion.
                                async def wait_entered():
                                    while not entered.is_set():await asyncio.sleep(.005)
                                await asyncio.wait_for(wait_entered(),5)
                                cancel=asyncio.create_task(role.cancel_session(mode,wait=True,timeout=10))
                                await asyncio.sleep(.05)
                                self.assertFalse(cancel.done(),'cancel ACK preceded accepted publication drain')
                                self.assertGreater(base.call(control,'health')['tmp_used_bytes'],0)
                                allow.set();await asyncio.wait_for(cancel,10)
                            try:frames=await asyncio.wait_for(pending,15)
                            except aiohttp.ClientError:
                                if mode!='cancel':raise
                                frames=[]  # Disconnect after checked physical cancel is allowed.
                            errors=[frame for frame in frames if frame.get('kind')=='error']
                            waits=[frame['data'] for frame in frames if frame.get('kind')=='wait']
                            if mode=='fanout':
                                self.assertFalse(errors,errors)
                                fields={k:v for frame in waits for k,v in frame.items()}
                                self.assertEqual(fields['checked'],1);self.assertIs(fields['mutated'],True)
                                self.assertCountEqual(observed,['readback','mutated'])
                                self.assertTrue(any(f.get('kind')=='finish' and f.get('data',{}).get('__system_finish__')==[] for f in frames),frames)
                            elif mode=='export_failure':
                                self.assertTrue(errors,frames)
                                self.assertIn('injected parser export admission failure',json.dumps(errors))
                                self.assertFalse(waits,frames);self.assertEqual(observed,[])
                            else:
                                self.assertEqual(observed,[],'cancelled publication reached business reader')
                        finally:
                            allow.set()
                            if cancel is not None and not cancel.done():await asyncio.wait_for(cancel,10)
                            if not pending.done():await asyncio.wait_for(pending,15)
                    self.assertEqual(role._admission.active_request_count,0)
                try:asyncio.run(asyncio.wait_for(exercise(),30))
                finally:
                    allow.set();asyncio.run(memory.stop_async());gc.collect()
                health=base.call(control,'health')
                self.assertEqual(health['tmp_active_owners'],initial_owners,health)
                for key in ('tmp_used_bytes','active_transfers','active_requests'):
                    if key in health:self.assertEqual(health[key],0,(key,health))
                if mode!='fanout':self.assertEqual(len(intercepted),1);self.assertTrue(retained_bytes)
    def test_real_tmp_publication_inflight_cancel_waits_for_fence(self):self.run_case('cancel')
    def test_real_tmp_completed_producer_then_export_failure_reclaims(self):self.run_case('export_failure')
    def test_real_default_parser_fanout_custom_mutation_preserves_tensor(self):self.run_case('fanout')


if __name__=='__main__':unittest.main()
