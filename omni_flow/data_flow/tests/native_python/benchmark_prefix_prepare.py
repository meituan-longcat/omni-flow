"""Measure preparation, excluding request registration and lease cleanup.

Run the same script against each frozen extension/source pair with its matching
PYTHONPATH and daemon. C32, 64 warmup requests, then 256 measured cold requests.
The async policy callbacks check Context/owner-loop continuity. The MM
and Redis are real private processes, and all leases close before the next batch.
This local benchmark is not a substitute for model accuracy/performance CI.
"""
import sys,os,asyncio,time,json,statistics,contextvars,threading,math
from pathlib import Path
from types import SimpleNamespace
import argparse
parser = argparse.ArgumentParser(description="Real MM C32 prefix preparation, separate warmup and owned cleanup")
parser.add_argument('--library', type=Path, required=True)
parser.add_argument('--daemon', type=Path, required=True)
parser.add_argument('--business-extension', choices=('data', 'control'), default='data')
parser.add_argument('--concurrency', type=int, default=32)
parser.add_argument('--tokens', type=int, default=2)
parser.add_argument('--page-size', type=int, default=2)
parser.add_argument('--hooks', choices=('none', 'async'), default='async')
parser.add_argument('--business-driver', action=argparse.BooleanOptionalAction, default=True)
parser.add_argument('--warmup-batches', type=int, default=2)
parser.add_argument('--measured-batches', type=int, default=8)
args = parser.parse_args()
if min(args.concurrency,args.tokens,args.page_size,args.measured_batches)<=0 or args.warmup_batches<0:
 parser.error('invalid benchmark dimensions')
input_ids=tuple(range(1,args.tokens+1))
private_pages=math.ceil(args.tokens/args.page_size)
root = Path(__file__).resolve().parents[4]
b = args.library.resolve().parent
sys.path.insert(0,str(root/'omni_flow/data_flow/tests/native_python'))
import test_native_client as base
base.native=base.load_extension(args.library);base.daemon_binary=args.daemon
from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
from omni_flow.data_flow.client.protocol.sequence import SequenceIO,PrepareRequest
from omni_flow.utils.native_runtime.calls import run_async,adapter_call
from omni_flow.utils.native_runtime.asyncio import call_native
if args.business_extension == 'control':
 from omni_flow.control_flow import _native as outer
else:
 outer = base.native
marker=contextvars.ContextVar('prefix-bench')
rows=[]
def config(c):
 c['pools'][0]['slots']=max(128,2*args.concurrency*private_pages)
with base.kv_fixture(configure=config) as(client,_):
 provider=DataFlowV2Sequence(SimpleNamespace(parameter_name=lambda n:'resource:'+n,_native_client=client,resolve_request=client.resolve_request),dict(kv=dict(resource='state',component='data',pool='cpu',rank=dict(rank=0,component=0),components=[]),kv_page_size=args.page_size))
 io=SequenceIO(provider)
 async def batch(n):
  for i in range(args.concurrency):
   await call_native(client.begin_request_async,base.native.NativeCompletionPort,name=f'r{n}-{i}',session=f's{n}-{i}')
  async def one(i):
   marker.set(i);seen={}
   async def select(p):
    assert marker.get()==i;seen['thread']=threading.get_ident();marker.set((i,'selected'));return 0
   async def before(p):
    assert marker.get()==(i,'selected');assert seen['thread']==threading.get_ident()
   request=PrepareRequest(session_id=f's{n}-{i}',request_id=f'r{n}-{i}',history=False,input_ids=input_ids,hash_ids=input_ids,history_output_len=0,select_prefix=select if args.hooks=='async' else None,before_allocate=before if args.hooks=='async' else None)
   def program():
    start=time.perf_counter_ns()
    p=yield adapter_call(io,'prepare',request)
    elapsed=(time.perf_counter_ns()-start)/1e6
    return p,elapsed
   p,elapsed=await run_async(program(),outer,business_session=outer.NativeBusinessSession() if args.business_driver else None,business_steps=args.business_driver)
   assert len(p.assignment.private_slots)==private_pages
   await call_native(p.lease.close_async,base.native.NativeCompletionPort)
   if n>=args.warmup_batches:rows.append(elapsed)
  await asyncio.wait_for(asyncio.gather(*(one(i) for i in range(args.concurrency))),120)
  for i in range(args.concurrency):
   await call_native(client.end_request_named_async,base.native.NativeCompletionPort,name=f'r{n}-{i}',session=f's{n}-{i}')
 async def run():
  for n in range(args.warmup_batches+args.measured_batches):await batch(n)
 asyncio.run(run())
print(json.dumps(dict(concurrency=args.concurrency,tokens=args.tokens,page_size=args.page_size,hooks=args.hooks,business_driver=args.business_driver,samples=len(rows),mean_ms=statistics.mean(rows),median_ms=statistics.median(rows),p95_ms=sorted(rows)[int(len(rows)*.95)],raw_ms=rows)))
