"""Real native-async MM regression gates; no runtime shim or fake grant."""
import os,sys,json,asyncio,gc,signal,subprocess,time,argparse,unittest,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_native_client as h
from test_native_grants import configure
from test_native_resources import adapter
from omni_flow.utils.native_runtime.asyncio import call_native
from omni_flow.data_flow.client.tmp import _view
import torch
results=[]
async def invoke(fn,**kw):return await call_native(fn,h.native.NativeCompletionPort,**kw)
def owned_mm_pid(config):
 matches=[]
 for p in Path('/proc').glob('[0-9]*'):
  try:
   status=(p/'status').read_text();ppid=int(next(x for x in status.splitlines() if x.startswith('PPid:')).split()[1]);args=(p/'cmdline').read_bytes().split(b'\0')
   if ppid==os.getpid() and args and Path(args[0].decode()).resolve()==Path(h.daemon_binary).resolve() and any(str(Path(config['socket']).parent).encode() in x for x in args):matches.append(int(p.name))
  except (FileNotFoundError,PermissionError,ValueError,StopIteration):pass
 assert len(matches)==1,matches
 return matches[0]
def queued_packet(pid,sock):
 text=subprocess.check_output(['ss','-x','-a','-n','-p'],text=True)
 return any(f'pid={pid},' in line and sock in line and len(line.split())>3 and line.split()[1]=='ESTAB' and int(line.split()[2])>0 for line in text.splitlines())

def run_case(label,exercise):
 with h.fixture(configure=configure,metadata_mode='local') as (client,config):
  resources=adapter(client)
  async def call(method,**kw):return json.loads(await invoke(client.call_json_async,request=json.dumps(dict(method=method,**kw))))
  async def main():
   req=await invoke(client.begin_request_async,name=label)
   async def make(name='source'):
    t=await resources.create_output_async(name,req,(8,),torch.int64,'cpu');t.copy_(torch.arange(11,19,dtype=torch.int64));wire=await resources.wrap_output_for_return_async({'x':t});del t;gc.collect()
    # Publication no longer eagerly acquires a read grant. These regressions
    # exercise an existing cached pin, so acquire it explicitly before changing
    # the canonical binding or stopping the MM during alias submission.
    src=wire['x'][0].source
    handle=await invoke(resources._resources.get_output_async,request=req,name=src['name'],device_name='cpu')
    tensor=_view(handle,src['view']);assert tensor.tolist()==list(range(11,19))
    del tensor,handle;gc.collect();return wire
   async def read(src):
    handle=await invoke(resources._resources.get_output_async,request=req,name=src['name'],device_name='cpu');t=_view(handle,src['view']);values=t.tolist();del t,handle;gc.collect();return values
   data=await exercise(client,resources,config,req,call,make,read)
   if not data.pop('closed',False):await resources.release_tmp_cache_async(req)
   await invoke(client.end_request_named_async,name=label,cancel=False)
   await resources.close_resources_async()
   health=await call('health');assert health['tmp_used_bytes']==health['global_private_quarantined_pages']==health['transfer_quarantined_bytes']==0
   results.append({'case':label,'passed':True,'result':data,'final_health':health})
  asyncio.run(asyncio.wait_for(main(),30))

async def independent(client,r,config,req,call,make,read):
 wire=await make();original=wire['x'][0].source
 # Two logical views of one physical source, with different element offsets.
 from omni_flow.data_flow.client.types import AllocationInfo
 a=wire['x'][0].to_dict();b=json.loads(json.dumps(a));b['shape']=[3];b['source']['view']['shape']=[3];b['source']['view']['offset']=16
 copied=await r.copy_output_to_input_async(req,None,{'x':[AllocationInfo.from_json(a),AllocationInfo.from_json(b)]},{'x':'cpu'},managed_cleanup=True)
 sources=[x.source for x in copied['x']];assert len({json.dumps(x['binding'],sort_keys=True) for x in sources})==2
 assert all(x['binding']!=original['binding'] and x['allocation']==original['allocation'] and x['name']!=original['name'] for x in sources)
 await call('tmp',request={'operation':'release_names','owner':h.owner(client),'request':req,'names':[original['name']]})
 assert await read(sources[0])==list(range(11,19));assert await read(sources[1])==[13,14,15]
 for src in sources:
  layout=await call('tmp',request={'operation':'read_tensor','owner':h.owner(client),'request':req,'name':src['name']});assert layout['binding']==src['binding']
 return {'independent_bindings':True,'subview_values':[13,14,15]}

async def withdrawn(client,r,config,req,call,make,read):
 wire=await make();src=wire['x'][0].source
 await call('tmp',request={'operation':'release_names','owner':h.owner(client),'request':req,'names':[src['name']]})
 assert await read(src)==list(range(11,19))
 try:await r.copy_output_to_input_async(req,None,wire,{'x':'cpu'},managed_cleanup=True)
 except RuntimeError as e:assert 'not found' in str(e).lower();return {'rejected':str(e)}
 raise AssertionError('withdrawn binding accepted')

async def close_busy(client,r,config,req,call,make,read):
 wire=await make();copied=await r.copy_output_to_input_async(req,None,{'x':[wire['x'][0],wire['x'][0]]},{'x':'cpu'},managed_cleanup=True)
 src=copied['x'][1].source;handle=await invoke(r._resources.get_output_async,request=req,name=src['name'],device_name='cpu');tensor=_view(handle,src['view']);del handle
 before=await call('health');fds_before=len(list(Path('/proc/self/fd').iterdir()))
 try:await r.close_resources_async()
 except RuntimeError as e:assert 'live views' in str(e);error=str(e)
 else:raise AssertionError('close accepted live alias view')
 after=await call('health');assert before['allocation_scheduler']['statuses']==after['allocation_scheduler']['statuses'];assert tensor.tolist()==list(range(11,19));fds_after=len(list(Path('/proc/self/fd').iterdir()));assert fds_after>=fds_before
 del tensor;gc.collect();await r.close_resources_async()
 return {'closed':True,'busy':error,'fd_before':fds_before,'fd_after_busy':fds_after,'status_unchanged':True}

async def cancelled(client,r,config,req,call,make,read):
 wire=await make();await invoke(client.cancel_request_async,request=req)
 try:await r.copy_output_to_input_async(req,None,wire,{'x':'cpu'},managed_cleanup=True)
 except RuntimeError as e:assert 'cancel' in str(e).lower() or 'stale' in str(e).lower();return {'rejected':str(e)}
 raise AssertionError('cancelled request accepted alias')

async def release_race(client,r,config,req,call,make,read):
 wire=await make();pid=owned_mm_pid(config);task=None;os.kill(pid,signal.SIGSTOP)
 try:
  task=asyncio.create_task(r.copy_output_to_input_async(req,None,wire,{'x':'cpu'},managed_cleanup=True))
  deadline=time.monotonic()+3
  while not queued_packet(pid,config['socket']):
   assert time.monotonic()<deadline,'alias packet never reached stopped owned MM';await asyncio.sleep(.005)
  try:await asyncio.wait_for(r.release_tmp_cache_async(req),1)
  except RuntimeError as e:assert 'live views' in str(e);busy=str(e)
  else:raise AssertionError('release passed active alias hold')
 finally:os.kill(pid,signal.SIGCONT)
 copied=await task;assert await read(copied['x'][0].source)==list(range(11,19))
 return {'deterministic_alias_packet_queued':True,'release_busy':busy}

async def rebound(client,r,config,req,call,make,read):
 import struct
 wire=await make();src=wire['x'][0].source
 await call('tmp',request={'operation':'release_names','owner':h.owner(client),'request':req,'names':[src['name']]})
 operation=(1<<62)+client.next_id()
 await call('tmp',request={'operation':'submit_tensor','owner':h.owner(client),'request':req,'operation_id':operation,'pool':'cpu','names':[src['name']],'specs':[src['spec']],'bytes':[list(struct.pack('<8q',*range(91,99)))]})
 receipt=json.loads(await invoke(client.operation(req,operation).result_async));assert receipt['state']=='tensor_ready'
 await call('tmp',request={'operation':'retire_operations','owner':h.owner(client),'request':req,'operations':[operation]})
 replacement=await call('tmp',request={'operation':'read_tensor','owner':h.owner(client),'request':req,'name':src['name']});assert replacement['binding']!=src['binding']
 assert await read(src)==list(range(11,19))
 try:await r.copy_output_to_input_async(req,None,wire,{'x':'cpu'},managed_cleanup=True)
 except RuntimeError as e:assert 'binding changed' in str(e);return {'rejected':str(e),'actual_binding_generation':replacement['binding']['generation']}
 raise AssertionError('rebound stale binding accepted')

async def unknown_reply_cancel(client,r,config,req,call,make,read):
 wire=await make();pid=owned_mm_pid(config);task=None;os.kill(pid,signal.SIGSTOP)
 try:
  task=asyncio.create_task(r.copy_output_to_input_async(req,None,wire,{'x':'cpu'},managed_cleanup=True))
  deadline=time.monotonic()+3
  while not queued_packet(pid,config['socket']):
   assert time.monotonic()<deadline;await asyncio.sleep(.005)
  task.cancel()
  try:await task
  except asyncio.CancelledError:pass
 finally:os.kill(pid,signal.SIGCONT)
 await invoke(client.cancel_request_async,request=req)
 deadline=time.monotonic()+5
 while True:
  try:await r.release_tmp_cache_async(req);break
  except RuntimeError as e:
   assert 'live views' in str(e) and time.monotonic()<deadline,str(e);await asyncio.sleep(.005)
 return {'submission_reply_unobserved':True,'original_numeric_request_cancelled':True,'physical_release_completed':True}

class NativeInputAliasTest(unittest.TestCase):
    def test_independent_alias_binding_and_subviews(self):
        run_case('independent-alias-and-subview',independent)
    def test_withdrawn_binding_is_not_replaced_by_cached_pin(self):
        run_case('withdraw-before-alias',withdrawn)
    def test_rebound_binding_is_not_replaced_by_cached_pin(self):
        run_case('rebound-original-binding',rebound)
    def test_close_checks_every_shared_access_view_before_finishing(self):
        run_case('close-busy-and-retry',close_busy)
    def test_cancelled_scope_cannot_acquire_an_alias(self):
        run_case('cancel-before-alias',cancelled)
    @unittest.skipUnless(sys.platform.startswith('linux') and shutil.which('ss'),'requires Linux private-MM stop and socket-queue observation')
    def test_release_during_confirmed_alias_hold(self):
        run_case('release-during-alias-hold',release_race)
    @unittest.skipUnless(sys.platform.startswith('linux') and shutil.which('ss'),'requires Linux private-MM stop and socket-queue observation')
    def test_unobserved_alias_reply_still_joins_original_scope(self):
        run_case('cancel-unobserved-alias-reply',unknown_reply_cancel)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--daemon',type=Path,required=True)
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    h.native=h.load_extension(args.library.resolve(strict=True))
    h.daemon_binary=args.daemon.resolve(strict=True)
    test=unittest.main(argv=[__file__],verbosity=2,exit=False)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(results,indent=2)+'\n')
    raise SystemExit(not test.result.wasSuccessful())
