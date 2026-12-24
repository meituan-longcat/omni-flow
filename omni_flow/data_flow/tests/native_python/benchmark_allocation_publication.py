"""Private native KV allocate -> usable -> write -> publish receipt -> retire.

One or two independent, real MMs on THIS physical host. This does not benchmark
cross-MM allocation or network transfer. --transport cross-mm fails explicitly
until the managed allocation/remote owner path is connected. Warmup and payload
verification are separate windows; publication completion joins original fences.
Use a frozen matching extension/daemon/source bundle. No model baseline changes.
"""
import argparse
import asyncio
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import time

base = None  # Bind only the explicitly supplied extension after CLI validation.
from omni_flow.utils.native_runtime.asyncio import call_native
from omni_flow.utils.native_runtime.calls import business_call, run_async


async def invoke(target, method, **kw):
    return await call_native(getattr(target, method + '_async'), base.native.NativeCompletionPort, **kw)


def aggregate(samples):
    rows = [sample for sample in samples if not sample['warmup']]
    output = {}
    for key in ('request_admission_ms', 'allocation_ms', 'producer_prepare_ms', 'payload_write_ms', 'publication_plan_ms', 'publication_submit_ms',
                'publication_submit_to_receipt_ms', 'verify_ms', 'retire_ms', 'total_ms'):
        values = sorted(row[key] for row in rows)
        if values:
            output[key] = dict(count=len(values), mean=statistics.mean(values),
                p50=values[int((len(values)-1)*.50)], p95=values[int((len(values)-1)*.95)],
                p99=values[int((len(values)-1)*.99)])
    return output


async def measure(client, mapping, args, index, result):
    import torch
    kv = dict(resource='state', component='data', pool='cpu', rank=None,
              components=[dict(component='data', pool='cpu', rank=dict(rank=0, component=0))])
    owner = dict(zip(('epoch', 'id'), client.owner))
    serial = 0
    # Startup payload creation is outside every measured request.
    payload = torch.arange(args.bytes, dtype=torch.int64).remainder(251).to(torch.uint8)
    async def rpc(method, **kw):
        return json.loads(await invoke(client, 'call_json', request=json.dumps(dict(method=method, **kw))))
    async def begin(name):
        return await invoke(client, 'begin_request', name=name, session=name)
    async def end(name, cancel=False):
        return await invoke(client, 'end_request_named', name=name, session=name, cancel=cancel)
    async def allocation(request, reads=(), pages=1):
        return await invoke(client, 'kv_sequence_prepare', config_json=json.dumps(kv), request=request,
            intent_json=json.dumps(dict(read_page_ids=list(reads), cow_source_page_id=None, private_pages=pages)))
    async def copy_payload(slots, payload):
        def compute():
            view = torch.utils.dlpack.from_dlpack(mapping.dlpack(json.dumps(dict(dtype='u8', shape=[args.slots, args.bytes]))))
            for slot in slots:
                view[slot].copy_(payload)
        def program():
            yield business_call(compute)
        await run_async(program(), base.native)

    async def sample(kind, trial, warmup, seed=None):
        nonlocal serial
        serial += 1
        name = f'alloc-pub-{index}-{serial}'
        page = 10000 + serial
        blocker = lease = producer_owner = worker = None
        blocker_name = name + '-blocker'
        request = pending = None
        completed = False
        capacity_wait_seen = hold_ns = 0
        started = time.perf_counter_ns()
        try:
            if kind == 'pressure':
                held_request = await begin(blocker_name)
                blocker = await allocation(held_request, pages=args.slots)
            started = time.perf_counter_ns()
            request = await begin(name)
            allocation_started = time.perf_counter_ns()
            pending = asyncio.create_task(allocation(request, [seed] if kind == 'hot' else []))
            if blocker is not None:
                # Observe the real allocator ledger, not an assumed timer wait.
                async def wait_capacity():
                    while True:
                        if pending.done():
                            await pending
                            raise AssertionError('pressure allocation completed while all slots were held')
                        try:
                            rows = (await rpc('transfer', request=dict(operation='poll_request',
                                owner=owner, request=request)))['operations']
                        except base.native.NativeNotFound:
                            rows = []
                        if any(row['status']['state'] == 'waiting_capacity' for row in rows):
                            return time.perf_counter_ns()
                        await asyncio.sleep(.001)
                capacity_wait_seen = await asyncio.wait_for(wait_capacity(), args.timeout)
                await asyncio.sleep(args.pressure_hold_ms / 1000)
                released = time.perf_counter_ns()
                await invoke(blocker, 'close')
                blocker = None
                await end(blocker_name)
                hold_ns = released - capacity_wait_seen
            lease = await asyncio.wait_for(pending, args.timeout)
            allocation_ready = time.perf_counter_ns()
            summary = json.loads(lease.summary_json)
            slots = summary['assignment']['private_slots']
            assert len(slots) == 1, summary
            if kind == 'hot':
                assert len(summary['assignment']['read_slots']) == 1, summary
            producer_owner = client.forward_producer_guard(lease, slots, 'cpu')
            await invoke(producer_owner, 'prepare')
            worker = client.forward_worker_guard(lease.export_forward(), producer_owner.ticket_json,
                producer_owner.capabilities_json, ['cpu'], rank=0, ordinal=0,
                host=True, sequence_has_history=False, import_lease=True)
            await invoke(worker, 'prepare')
            prepared = time.perf_counter_ns()
            await copy_payload(slots, payload)
            written = time.perf_counter_ns()
            proof, descriptor = worker.publication.plan(slots, None, worker.producer.operation)
            submit_started = time.perf_counter_ns()
            publication = worker.publication.publish_prefill(2, 0, 2, [proof], slots, [page])
            submitted = time.perf_counter_ns()
            worker.submit_publication_completion(descriptor, None)
            worker.record_completion(None)
            await invoke(worker, 'wait_completion')
            receipt = await asyncio.wait_for(invoke(publication, 'result', timeout=None), args.timeout)
            published = time.perf_counter_ns()
            parsed = json.loads(receipt)
            assert parsed['state'] == 'native_produced' and parsed['page_count'] > 0, parsed
            read = await rpc('read', resource='state', component='data', page_id=page, pool='cpu')
            assert read['bytes'] == payload.tolist()
            verified = time.perf_counter_ns()
            private = await invoke(worker.producer, 'finish_private')
            await invoke(private, 'result', timeout=None)
            await invoke(worker, 'close'); worker = None
            await invoke(producer_owner, 'close'); producer_owner = None
            await invoke(lease, 'close'); lease = None
            await end(name)
            retired = time.perf_counter_ns()
            completed = True
            return dict(mm=index, workload=kind, trial=trial, warmup=warmup, request=request,
                owner=owner, allocation_operation=summary['operation'], page=page,
                producer_operation=json.loads(descriptor)['producer_operation'], receipt=parsed,
                bytes=args.bytes, read_pages=int(kind == 'hot'), private_pages=1,
                request_admission_ms=(allocation_started-started)/1e6,
                allocation_ms=(allocation_ready-allocation_started)/1e6,
                producer_prepare_ms=(prepared-allocation_ready)/1e6, payload_write_ms=(written-prepared)/1e6,
                publication_plan_ms=(submit_started-written)/1e6,
                publication_submit_ms=(submitted-submit_started)/1e6,
                publication_submit_to_receipt_ms=(published-submit_started)/1e6,
                verify_ms=(verified-published)/1e6, retire_ms=(retired-verified)/1e6,
                total_ms=(retired-started)/1e6, capacity_wait_observed=bool(capacity_wait_seen),
                blocker_hold_ms=hold_ns/1e6, payload_sha256=hashlib.sha256(bytes(read['bytes'])).hexdigest())
        except Exception as error:
            result.setdefault('errors', []).append(dict(request=request, name=name, owner=owner,
                workload=kind, trial=trial, warmup=warmup, complete=False,
                error=f'{type(error).__name__}: {error}'))
            raise
        finally:
            if not completed and request is not None:
                # Cancellation intent first; native owners still join real IO.
                await rpc('transfer', request=dict(operation='cancel_request', owner=owner, request=request))
            if worker is not None:
                worker.record_completion(None)
                await invoke(worker, 'wait_completion')
                await invoke(worker, 'close')
            if producer_owner is not None:
                await invoke(producer_owner, 'close')
            if lease is not None:
                await invoke(lease, 'close')
            if blocker is not None:
                await invoke(blocker, 'close')
                await end(blocker_name, cancel=True)
            if not completed and request is not None:
                await end(name, cancel=True)
            if pending is not None:
                await asyncio.gather(pending, return_exceptions=True)

    records = result.setdefault('samples', [])
    for trial in range(args.trials):
        for kind in args.workloads:
            seed = None
            if kind == 'hot':
                seed = (await sample('cold', trial, True))['page']
            for number in range(args.warmup + args.samples):
                try:
                    records.append(await sample(kind, trial, number < args.warmup, seed))
                except Exception as error:
                    result['failed_sample'] = dict(workload=kind, trial=trial, sample=number,
                        error=f'{type(error).__name__}: {error}', complete=False)
                    raise
    health = await rpc('health')
    assert health['global_private_quarantined_pages'] == 0, health
    assert health['global_private_reserved_pages'] == 0, health
    result.update(health=health,
        summaries={kind: aggregate([row for row in records if row['workload'] == kind]) for kind in args.workloads})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mm-count', type=int, choices=[1, 2], default=1)
    parser.add_argument('--transport', choices=['independent-local', 'cross-mm'], default='independent-local')
    parser.add_argument('--workloads', nargs='+', choices=['cold', 'hot', 'pressure'], default=['cold', 'hot', 'pressure'])
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--warmup', type=int, default=4)
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--slots', type=int, default=16)
    parser.add_argument('--bytes', type=int, default=32)
    parser.add_argument('--pressure-hold-ms', type=float, default=10)
    parser.add_argument('--timeout', type=float, default=30)
    args = parser.parse_args()
    if args.transport == 'cross-mm':
        parser.error('cross-MM managed allocation/remote-owner driver is not connected; no cross-machine result can be reported')
    if min(args.samples, args.trials) < 1 or args.warmup < 0 or not 2 <= args.slots <= 4096 or not 1 <= args.bytes <= 65536 or args.slots * args.bytes > 64 * 1024**2 or args.pressure_hold_ms < 0 or args.timeout <= 0:
        parser.error('invalid sample, capacity, payload or timeout bounds')
    global base
    # The shared test helper supports installed-test auto binding. Suppress
    # that path here: explicit CLI binaries must not preload an older bundle.
    previous_daemon = os.environ.pop('OMNI_FLOW_V2_DAEMON', None)
    try:
        import test_native_client as base
    finally:
        if previous_daemon is not None:
            os.environ['OMNI_FLOW_V2_DAEMON'] = previous_daemon
    base.native = base.load_extension(args.library.resolve())
    base.daemon_binary = args.daemon.resolve()
    report = dict(qualification='raw_measurement_not_model_ci', topology='single-physical-host', transport=args.transport, independent_mm_count=args.mm_count,
        cross_mm_transfer_measured=False, hostname=socket.gethostname(), uid=os.getuid(), pid=os.getpid(),
        binaries={str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in (args.library, args.daemon)},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        arguments={key:str(value) if isinstance(value, Path) else value for key,value in vars(args).items()}, results=[])
    provenance = args.library.resolve().parent / 'provenance.json'
    if provenance.is_file():
        report['bundle_provenance'] = json.loads(provenance.read_text())
    with ExitStack() as stack:
        fixtures = []
        for index in range(args.mm_count):
            def configure(config, index=index):
                config['endpoint'] = f'allocation-publication-{index}'
                config['pools'][0].update(slots=args.slots, page_bytes=args.bytes)
            client, config = stack.enter_context(base.kv_fixture(configure=configure))
            # One startup mapping; requests still acquire original producers.
            registration = client.begin_request('benchmark-map', 'benchmark-map')
            mapping = client.map_pool(registration, client.next_id(), 'cpu', 0)
            fixtures.append((client, config, mapping))
        try:
            report['results'] = [dict(mm=index, samples=[]) for index in range(len(fixtures))]
            async def run():
                return await asyncio.gather(*(measure(client, mapping, args, index, report['results'][index])
                    for index, (client, _, mapping) in enumerate(fixtures)))
            asyncio.run(run())
        except Exception as error:
            report['error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            for client, config, mapping in fixtures:
                mapping.close()
                client.end_request_named('benchmark-map', 'benchmark-map')
                report.setdefault('configs', []).append(config)
                report.setdefault('daemon_logs', []).append((Path(config['socket']).parent / 'mm.log').read_text())
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
