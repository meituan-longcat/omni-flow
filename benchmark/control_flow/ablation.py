"""Isolated lower-bound experiments, never production control-flow shortcuts.

local: native HTTP -> Python entry/generate -> native HTTP.
rpc-frame: add one real native RPC roundtrip per output, independent worker.
rpc-batch: one RPC returning all values; changes buffering, diagnostic only.
All graph checks, activation, MM, registry and resource hooks are absent here.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .benchmark import runtime_fingerprints


def write(path, value):
    path.write_text(json.dumps(value, indent=2))


async def serve(args):
    from omni_flow.control_flow import native
    from omni_flow.control_flow.sdk.protocol import SYSTEM_FINISH
    from omni_flow.control_flow.sdk.transport_zmq import ZmqServer
    from omni_flow.compute_flow.entry.http_adapter import HttpServer, web
    from omni_flow.utils.native_runtime.asyncio import call_native
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stopped.set)
    role = None
    counts = dict(requests=0, outputs=0, rpc_calls=0, active=0, completed=0)
    if args.worker:
        server = ZmqServer('127.0.0.1', 0, role_name='ablation-worker')
        async def rpc(body):
            counts['rpc_calls'] += 1
            count = body['count']
            if type(count) is not int or not 1 <= count <= 4096:
                raise ValueError('invalid output count')
            return list(range(count)) if body['batch'] else body['index']
        server.register_route('/generate', rpc)
        server.start()
        ready = dict(pid=os.getpid(), port=server.get_actual_port(), ipc_path=server.ipc_path)
    else:
        server = HttpServer('127.0.0.1', 0, loop=loop)
        remote = json.loads(Path(args.worker_info).read_text()) if args.worker_info else None
        async def rpc(index, count, batch):
            counts['rpc_calls'] += 1
            return await call_native(native().native_rpc_call_async, native().NativeCompletionPort,
                endpoint=(f'tcp://127.0.0.1:{remote["port"]}' if args.layer.endswith('-tcp') else 'ipc://' + remote['ipc_path']), path='/generate',
                payload=dict(index=index, count=count, batch=batch), timeout_ms=60000)
        if args.layer.startswith('graph-local'):
            from omni_flow.control_flow.sdk.graph import GraphParser
            from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
            class GraphWorker(RoleImpl):
                async def generate(self, meta, inputs):
                    for value in range(inputs['request']):
                        yield {'value': value}
                async def relay(self, meta, inputs):
                    return {'value': inputs['value']}
            graph_file = 'graph_activation.py' if args.layer == 'graph-local-hop' else 'graph_streaming.py'
            plan = GraphParser(str(Path(__file__).with_name(graph_file))).compile()
            role = GraphWorker('worker', '', config={'max_running_requests': 64}, _test_mode=True,
                _compiled_plans={'g': plan}, memory_manager=NullMemoryManager())
            role.start()
            role._ensure_engine('g')
            role._install_cancel_coordinator(loop)
        async def generate(count, session_id):
            if role is not None:
                handle = await role.start_graph_call('run', session_id, {'request': count},
                    gc_id='g', cancel_pre_call=False)
                try:
                    async for frame in handle:
                        if not frame.success:
                            raise RuntimeError(str(frame))
                        if frame.wait_outputs_or:
                            yield frame.wait_outputs_or['value']
                finally:
                    await handle.drain()
            elif args.layer == 'rpc-batch':
                for value in await rpc(0, count, True):
                    yield value
            else:
                for index in range(count):
                    yield await rpc(index, count, False) if remote else index
        async def entry(request):
            counts['requests'] += 1
            counts['active'] += 1
            try:
                body = await request.json()
                count = body['input_params']['request']
                if type(count) is not int or not 1 <= count <= 4096:
                    raise ValueError('invalid output count')
                response = web.StreamResponse(headers={'Content-Type': 'application/x-ndjson'})
                await response.prepare(request)
                async for value in generate(count, body['meta']['session_id']):
                    await response.write((json.dumps(dict(kind='wait', data={'value': value})) + '\n').encode())
                    counts['outputs'] += 1
                    if args.layer == 'local-cooperative':
                        await asyncio.sleep(0)
                await response.write((json.dumps(dict(kind='finish', data={SYSTEM_FINISH: []})) + '\n').encode())
                counts['completed'] += 1
                return response
            finally:
                counts['active'] -= 1
        if args.layer in ('graph-local-native', 'graph-local-hop'):
            def forbidden(*args):raise AssertionError('unexpected business fallback')
            # Generic non-Entry compatibility fixture: Python adapter is intentional,
            # and is not evidence for the strict Entry inference contract.
            entry = native().NativeGraphHttpRoute({'run': role._native_origin_plan('run')},
                dict(role='worker',protocol='graph',models=[],input_fields=[],text_output='value',
                     policies={},cancel_reasons=[],interrupt_name='interrupt'),
                lambda fields: fields, forbidden, forbidden)
        server.register_route('POST', '/benchmark/request', entry)
        server.start()
        ready = dict(pid=os.getpid(), port=server.get_actual_port())
    write(args.ready, {**ready, 'layer': args.layer, 'runtime': runtime_fingerprints(),
                       'cpu_affinity': sorted(os.sched_getaffinity(0))})
    try:
        await stopped.wait()
    finally:
        if args.worker:
            server.stop()
        else:
            await server.aclose()
        if role is not None:
            try:
                counts['graph_snapshot'] = role._ensure_engine('g')._native.snapshot()
                counts['graph_active'] = role._admission.active_request_count
                assert counts['graph_active'] == 0 and counts['graph_snapshot']['contexts'] == 0
            finally:
                await role.stop_async()
        write(args.ready.with_suffix('.closed.json'), counts)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    children = []
    state = dict(success=False, timed_complete=False, drain_complete=False, cleanup_complete=False)
    write(args.output/'run-result.json', state)
    def start(worker=False, worker_info=None):
        ready = args.output/('worker.ready.json' if worker else 'entry.ready.json')
        cmd = [sys.executable, '-m', __package__+'.ablation', '--serve', '--layer', args.layer,
               '--ready', str(ready)]
        if worker:cmd.append('--worker')
        if worker_info:cmd += ['--worker-info', str(worker_info)]
        log = (args.output/('worker.log' if worker else 'entry.log')).open('w')
        child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        children.append((child, ready, log))
        deadline = time.monotonic()+60
        while not ready.exists():
            if child.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError('ablation service startup failed; see '+str(log.name))
            time.sleep(.05)
        return ready
    try:
        remote = start(worker=True) if args.layer.startswith('rpc-') else None
        entry = start(worker_info=remote)
        before = {p.stem:json.loads(p.read_text()) for _,p,_ in children}
        write(args.output/'services-before.json', before)
        write(args.output/'environment.json', dict(layer=args.layer, disabled=[
            *(['control_flow', 'graph', 'activation'] if not args.layer.startswith('graph-local') else []),
            'MM', 'registry', 'physical_resource_hooks'],
            rpc_semantics='one invocation per frame' if args.layer.startswith('rpc-frame') else args.layer,
            args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}))
        cmd = [sys.executable, '-m', __package__+'.benchmark', '--client', '--url',
               'http://127.0.0.1:'+str(json.loads(entry.read_text())['port']),
               '--output', str(args.output), '--stream-items', '128', '--client-shards', str(args.client_shards), '--concurrency',
               *map(str,args.concurrency), '--requests','256','--warmup','32','--repeats','3','--timeout','60']
        with (args.output/'client.log').open('w') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        state['timed_complete'] = True
    finally:
        closed = {}
        for child,ready,log in reversed(children):
            if child.poll() is None:child.terminate()
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill();child.wait()
            log.close()
            path = ready.with_suffix('.closed.json')
            closed[ready.stem] = dict(exit_code=child.returncode, counts=json.loads(path.read_text()) if path.exists() else None)
        write(args.output/'services-after.json', closed)
        state['cleanup_complete'] = all(v['exit_code']==0 and v['counts'] is not None for v in closed.values())
        state['drain_complete'] = state['cleanup_complete'] and all(v['counts']['active']==0 for v in closed.values())
        state['success'] = all(state[k] for k in ('timed_complete','cleanup_complete','drain_complete'))
        write(args.output/'run-result.json', state)
        if not state['success']:raise RuntimeError('ablation failed or did not drain')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layer', choices=['local','local-cooperative','rpc-frame','rpc-batch','rpc-frame-tcp','graph-local','graph-local-native','graph-local-hop'], required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--client-shards', type=int,default=1)
    parser.add_argument('--concurrency', type=int,nargs='+',default=[32])
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--worker-info')
    parser.add_argument('--ready', type=Path)
    args=parser.parse_args()
    if args.serve:asyncio.run(serve(args))
    else:
        if args.client_shards < 1 or any(c < 1 or c > 256 or c % args.client_shards for c in args.concurrency) or 32 % args.client_shards or 256 % args.client_shards:
            parser.error('positive concurrency <=256, concurrency/warmup32/requests256 divisible by client-shards required')
        if args.output is None:parser.error('--output is required')
        args.output=args.output.resolve()
        run(args)


if __name__ == '__main__':main()
