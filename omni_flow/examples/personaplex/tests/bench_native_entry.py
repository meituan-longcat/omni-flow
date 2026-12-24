"""Local Entry-only benchmark; excludes inference and is not model CI."""
import asyncio, base64, collections, importlib.util, json, os, statistics, sys, time
from pathlib import Path
import argparse
parser = argparse.ArgumentParser(description="Compare legacy Python and native Entry with the same empty graph")
parser.add_argument("--legacy-entry", required=True, type=Path,
                    help="Legacy entry.py extracted from the baseline revision")
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
# Load the current installed native extension through the ordinary package.
# Use an isolated PYTHONPATH containing the matching candidate binary.
from omni_flow.examples.personaplex.tests.test_realtime_backpressure import NativeTestEntry
from omni_flow.compute_flow.entry.realtime import RealtimeSessionRegistry
from omni_flow.compute_flow.entry.http_adapter import HttpServer
import aiohttp
spec=importlib.util.spec_from_file_location('omni_flow.examples.personaplex._benchmark_legacy_entry',str(args.legacy_entry))
legacy=importlib.util.module_from_spec(spec);sys.modules[spec.name]=legacy;spec.loader.exec_module(legacy)
class LegacyEntry(legacy.PersonaPlexEntry):
    def __init__(self):
        NativeTestEntry.__init__(self)
        self._duplex_session_locks=collections.defaultdict(asyncio.Lock)
        self._realtime_sessions=RealtimeSessionRegistry()
        self.python_graph_calls=0
    frame=NativeTestEntry.frame
    async def graph_call_with_cancel(self,*args,**kwargs):
        self.python_graph_calls+=1
        return await super().graph_call_with_cancel(*args,**kwargs)
async def trial(kind, count):
    entry=(NativeTestEntry if kind=='native' else LegacyEntry)()
    async def complete(meta,inputs): pass
    entry.frame_body=complete
    entry.start();entry._install_cancel_coordinator(asyncio.get_running_loop())
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    route=entry._handle_realtime
    if kind=='native':
        async def forbidden(*args,**kwargs):raise AssertionError('Python graph orchestration called')
        entry.graph_call_with_cancel=entry.start_graph_call=entry.cancel_graph_call=forbidden
    server.register_route('GET','/v1/realtime',route);server.start()
    frame={'type':'input_audio_buffer.append','audio':base64.b64encode(bytes(1920*4)).decode()}
    durations=[]
    try:
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect(f'http://127.0.0.1:{server.get_actual_port()}/v1/realtime?session_id=bench') as ws:
                assert (await ws.receive_json())['type']=='session.created'
                for i in range(count+10):
                    start=time.perf_counter_ns();await ws.send_json(frame)
                    event=await asyncio.wait_for(ws.receive_json(),5)
                    assert event['type']=='response.frame.done',event
                    assert event['sequence_no']==i,event
                    elapsed=(time.perf_counter_ns()-start)/1e6
                    if i>=10:durations.append(elapsed)
    finally:
        await server.aclose();await entry.stop_async()
    return {'kind':kind,'requests':count,'warmup':10,'ms':durations,'mean_ms':statistics.mean(durations),
            'python_graph_calls':getattr(entry,'python_graph_calls',0),'engine_calls':entry.calls}
async def main():
    results=[]
    for repeat in range(4):
        for kind in (['legacy','native'] if repeat%2==0 else ['native','legacy']):
            result=await trial(kind,60);result['repeat']=repeat;results.append(result)
            print(json.dumps({k:v for k,v in result.items() if k!='ms'}),flush=True)
    path=args.output;path.write_text(json.dumps(results,indent=2))
if __name__=='__main__':asyncio.run(main())
