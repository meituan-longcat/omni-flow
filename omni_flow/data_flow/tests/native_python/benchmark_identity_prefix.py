"""Resident MM prefix RPC: raw Python inputs versus real native snapshots.

Run both frozen SDK versions against the same daemon, with ABBA process order.
Each size/mode has one excluded warmup (trial=0) and two measured C128 batches.
Input capture is inside timing for raw inputs. Snapshot reuse starts from an
actual preceding prepare; its bootstrap/projection cost is recorded separately.
The CPU pool stores 32 bytes per logical 64-token page. No model inference,
allocation, eviction or copy is timed. Validation and sequential release are
outside the matching timer; release has its own reported window.

Example (set PYTHONPATH to the matching checkout):
  python benchmark_identity_prefix.py --library /abs/sdk.so \
      --daemon /abs/omni-data-flow-v2 --output /abs/result.json
"""
import argparse,asyncio,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'omni_flow/data_flow/tests/native_python')]
import test_native_client as base
from omni_flow.utils.native_runtime.asyncio import call_native
p=argparse.ArgumentParser();p.add_argument('--daemon',required=True);p.add_argument('--library',required=True);p.add_argument('--output',required=True);p.add_argument('--concurrency',type=int,default=128);a=p.parse_args()
if not 1 <= a.concurrency <= 512:
 p.error("concurrency must be between 1 and 512")
base.native=base.load_extension(Path(a.library));base.daemon_binary=Path(a.daemon)
report={'contract':'raw input versus preceding real SDK snapshot reused after request cleanup; resident CPU KV match via native Future and real RPC; 32 physical bytes/page; page size 64 tokens; seeded outside timer; no alloc/publish/copy/eviction; validation and cleanup separate','workloads':[]}
async def invoke(method,**kw):return await call_native(method,base.native.NativeCompletionPort,**kw)
for tokens in [16384,131072]:
 pages=tokens//64;ids=list(range(tokens));page_ids=base.native.derive_page_ids(ids,64)
 def configure(c):
  c['max_host_bytes']=2**31
  c['pools'][0]['slots']=pages+16
  c['registration']['max_slots']=pages+16
  c['global_reference_limit']=max(65536,pages*a.concurrency+4096)
  c['io_timeout_ms']=60000;c['workers']=4;c['transfers']['workers']=4
  c['transfers']['capacity']=512;c['transfers']['max_records']=8192
  c['sessions']=dict(max_sessions=1024,max_streams=64,max_pages_per_session=65536,max_retained_pages=1048576,max_publication_pages=65536,max_retained_bytes=2**30)
 with base.kv_fixture(configure=configure,metadata_mode='local',client_options=dict(data_connections=16,control_connections=2)) as (client,config):
  for page in page_ids:base.call(client,'initialize',resource='state',component='data',page_id=page,pool='cpu',bytes=[7]*32)
  kv=json.dumps(dict(resource='state',component='data',pool='cpu',rank=dict(rank=0,component=0),components=[]))
  bootstrap = client.begin_request('identity-bootstrap', 'identity-bootstrap')
  began = time.perf_counter()
  first = asyncio.run(invoke(client.kv_input_prepare_async, config_json=kv,
      request=bootstrap, input_ids=ids, hash_ids=[], page_size=64))
  matched_ms = (time.perf_counter()-began)*1000
  began = time.perf_counter(); reused = first.snapshot['input_ids']
  snapshot_ms = (time.perf_counter()-began)*1000
  client.end_request_named('identity-bootstrap', 'identity-bootstrap')
  result={'bootstrap_ms':matched_ms,'snapshot_ms':snapshot_ms,'reuse_type':type(reused).__name__,'tokens':tokens,'concurrency':a.concurrency,'config':config,'batches':[]};report['workloads'].append(result)
  async def run():
   for mode in ['tokens','reuse']:
    for trial in range(3):
     names=[f'{mode}-{trial}-{i}' for i in range(a.concurrency)]
     requests=[await invoke(client.begin_request_async,name=name,session=name) for name in names]
     gate=asyncio.Event();samples=[]
     async def query(request):
      await gate.wait();start=time.perf_counter()
      match=await invoke(client.kv_input_prepare_async,config_json=kv,request=request,
          input_ids=(ids if mode=='tokens' else reused),hash_ids=[],page_size=64)
      end=time.perf_counter();samples.append({'launch_ms':(start-epoch)*1000,'call_ms':(end-start)*1000,'completion_ms':(end-epoch)*1000});return match
     tasks=[asyncio.create_task(query(r)) for r in requests]
     epoch=time.perf_counter();gate.set();matches=await asyncio.gather(*tasks);wall=(time.perf_counter()-epoch)*1000
     for match in matches:
      snapshot=match.snapshot
      assert snapshot['kv_hit_len']==tokens,snapshot
      assert list(snapshot['content_page_ids'])==page_ids
     health=base.call(client,'health');assert health['global_held_references']==pages*a.concurrency,health
     assert health['global_private_reserved_pages']==0,health
     began=time.perf_counter()
     for name in names:await invoke(client.end_request_named_async,name=name,session=name)
     release=(time.perf_counter()-began)*1000
     assert base.call(client,'health')['global_held_references']==0
     result['batches'].append(dict(mode=mode,trial=trial,wall_ms=wall,release_ms=release,samples=samples))
     print(tokens,mode,trial,round(wall,3),flush=True)
  asyncio.run(run())
  Path(a.output).write_text(json.dumps(report,indent=2))
