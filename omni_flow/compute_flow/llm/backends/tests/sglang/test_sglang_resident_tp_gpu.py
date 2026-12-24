"""Actual two-rank SGLang resident GPU compute with one native cold/warm owner."""
from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
import argparse
import asyncio
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

from omni_flow.compute_flow.llm.backends.tests.native_mm_fixture import client as h


def worker(args):
    import torch
    import torch.distributed as dist
    from omni_flow.compute_flow.llm.backends.sglang.runtime import bootstrap_bundled_sglang
    bootstrap_bundled_sglang('omni_flow.compute_flow.llm.backends.sglang.layer_provider',
                            request_cache_class='ResidentModelResources')
    from omni_flow.compute_flow.llm.backends.sglang.layer_provider import SrtLayerProvider
    from omni_flow.compute_flow.llm.resident_forward_spec import ForwardSpec
    from omni_flow.compute_flow.llm.backends.sglang.forward_batch import _build_forward_batch, _write_req_to_token
    from omni_flow.compute_flow.utils.resource_program import invoke_compute_async
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
    from omni_flow.data_flow.client.allocation import PageAllocationIntent
    from omni_flow.utils.native_runtime.asyncio import call_native
    provider = SrtLayerProvider(dict(model_path=args.model, load_format='dummy',
        dtype='bfloat16', attention_backend='triton', tp_size=2, page_size=1,
        max_total_tokens=32, max_running_requests=2, context_length=32,
        disable_cuda_graph=True, disable_piecewise_cuda_graph=True,
        enable_omni_kv_cache=True, skip_tokenizer_init=True),
        rank=args.rank, rendezvous=args.rendezvous)
    manager = provider.resources.params_manager
    client = manager._native_client
    device = provider.device

    async def call(owner, operation, **kwargs):
        return await call_native(getattr(owner, operation + '_async'),
                                 h.native.NativeCompletionPort, **kwargs)

    def broadcast(value):
        values = [value]
        dist.broadcast_object_list(values, src=0, group=provider.tp_group.cpu_group)
        return values[0]

    def barrier():
        dist.barrier(group=provider.tp_group.cpu_group)

    async def scenario():
        manifests = await manager.discover_model_async('kv_cache')
        kv, _, _ = KvResourceProjection.kv_config_from_manifests(manifests)
        sequence = DataFlowV2Sequence(manager, dict(kv=kv, kv_page_size=1), resource_projection=KvResourceProjection)
        baseline = None
        for warm in (False, True):
            name = 'tp-warm' if warm else 'tp-cold'
            prepared = parent = None
            descriptor = None
            if args.rank == 0:
                client.begin_request(name, name)
                prepared = await sequence.prepare_async(PrepareRequest(name, name,
                    history=False, kv=True, purpose='diffusion', extend_len=3,
                    allocation_intent=PageAllocationIntent((93001, 93002) if warm else (),
                                                          None, 1 if warm else 3),
                    history_output_len=0))
                assert prepared.prefix_len == (2 if warm else 0)
                lease = prepared.lease
                pools = [row['pool'] for row in kv['components']]
                slots = json.loads(lease.local_binding_json(pools[0]))['slots']
                parent = client.forward_producer_guard(lease, slots[2:] if warm else slots, pools[0])
                await call(parent, 'prepare')
                descriptor = dict(authority=lease.export_forward(), ticket=parent.ticket_json,
                    capabilities=parent.capabilities_json, pools=pools,
                    pools_by_rank={str(rank): [row['pool'] for row in kv['components']
                        if row['rank']['rank'] == rank] for rank in range(2)})
            descriptor = await invoke_compute_async(broadcast, (descriptor,))
            access = client.forward_worker_guard(descriptor['authority'], descriptor['ticket'],
                descriptor['capabilities'], descriptor['pools_by_rank'][str(args.rank)], rank=args.rank, ordinal=args.rank,
                host=False, sequence_has_history=False, import_lease=True)
            await call(access, 'prepare')
            rows = json.loads(access.prepared_component_slots)['components']
            assert rows and all(row['rank'] == args.rank for row in rows), rows
            local_slots = rows[0]['slots']
            assert len(local_slots) == 3 and all(row['slots'] == local_slots for row in rows)
            if warm:
                assert all(row['slot_access'] == ['read', 'read', 'write'] for row in rows)

            def compute():
                prefix = 2 if warm else 0
                spec = ForwardSpec(input_ids_meta={}, output_meta={}, slot_ids_meta={},
                    prefix_slot_ids_meta={} if warm else None,
                    forward_mode='extend', batch_size=1, seq_lens=[3],
                    extend_seq_lens=[3-prefix], extend_prefix_lens=[prefix],
                    req_pool_indices=[0], rid=name)
                batch = _build_forward_batch(spec,
                    torch.tensor([3] if warm else [1, 2, 3], device=device),
                    torch.tensor(local_slots[prefix:], device=device), provider, device)
                if warm:
                    _write_req_to_token(spec, batch, torch.tensor(local_slots[:2], device=device), provider)
                try:
                    hidden = provider.forward(batch).hidden_states
                    assert torch.isfinite(hidden).all()
                    return hidden.detach().cpu()
                finally:
                    access.record_completion(torch.cuda.current_stream().cuda_stream)
            result = await invoke_compute_async(compute, ())
            if warm:
                torch.testing.assert_close(result, baseline[-1:], rtol=0.02, atol=0.02)
            else:
                baseline = result
            await call(access, 'wait_completion')
            await invoke_compute_async(barrier, ())
            if args.rank == 0 and not warm:
                receipt = lease.publish_complete_queued([access.producer], slots, [93001, 93002, 93003])
                await call(receipt, 'result', timeout=None)
            await invoke_compute_async(barrier, ())
            if warm:
                # Exercise a deterministically late peer after the shared
                # producer's first terminal observer has completed.
                async def finish_private():
                    if not args.request_cache_cleanup:
                        await call(access, 'finish_private')
                        return
                    from types import SimpleNamespace
                    from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache
                    cache = SimpleNamespace(params_manager=manager,
                        _get_extra_info=RequestCache._get_extra_info)
                    req = SimpleNamespace(native_forward_started=True,
                        native_request_tail=False, native_forward_guard=access,
                        native_request_access=dict(producer=access.producer,
                            guard=access, publishable=True), input_extra_infos=None)
                    await RequestCache.close_native_request_async(cache, req)
                    assert req.native_request_access is None
                if args.rank == 0:
                    await finish_private()
                await invoke_compute_async(barrier, ())
                if args.rank == 1:
                    await finish_private()
            await call(access, 'close')
            await invoke_compute_async(barrier, ())
            if args.rank == 0:
                await call(parent, 'close')
                cap = json.loads(descriptor['capabilities'])[0]
                async def retired_proof(operation):
                    wire = dict(method='transfer', request=dict(
                        operation='private_native_producer_retired', owner=cap['owner'],
                        request=cap['request'], producer_operation=operation))
                    return json.loads(await call(client, 'call_json', request=json.dumps(wire)))
                if warm:
                    assert (await retired_proof(cap['operation']))['retired'] is True
                else:
                    try:
                        await retired_proof(cap['operation'])
                    except Exception as error:
                        assert 'not a private producer' in str(error), error
                    else:
                        raise AssertionError('published producer accepted as private completion')
                try:
                    await retired_proof(cap['operation'] + 1000000)
                except Exception as error:
                    assert 'private receipt operation' in str(error), error
                else:
                    raise AssertionError('unknown operation accepted as private completion')
                await sequence.close_prepared_async(prepared)
                await call(client, 'end_request_named', name=name, session=name)
            await invoke_compute_async(barrier, ())
            print('ACTUAL_SG_TP_RESIDENT', args.rank, name, tuple(result.shape), flush=True)
    # Destroying NCCL after only one rank failed can wait forever for its
    # peer. Let the parent fail-fast fixture terminate the other process.
    asyncio.run(scenario())
    dist.destroy_process_group()


def main(args):
    from transformers import Qwen3Config
    def configure(config):
        config['metadata_domain'] = 'sg-tp-resident'
        # Each device pool reserves four pinned MiB lanes, in addition to
        # the fixture's tmp/weight/session Host budgets. Declare both ranks.
        config['max_host_bytes'] = 128 * 1024**2
        config['pools'].append(dict(name='gpu1', slots=16, page_bytes=32,
                                   storage=dict(medium='device', ordinal=1)))
        config['registration'].update(max_pools=128, max_device_bytes=128 * 1024**2)
    with h.fixture(device=True, configure=configure) as (_, config), tempfile.TemporaryDirectory(prefix='sg-tp-model-') as model:
        Qwen3Config(hidden_size=128, intermediate_size=256, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=args.kv_heads, head_dim=64, vocab_size=128,
            max_position_embeddings=64, architectures=['Qwen3ForCausalLM']).save_pretrained(model)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            rendezvous = f'tcp://127.0.0.1:{sock.getsockname()[1]}'
        env = dict(os.environ)
        env['OMNI_FLOW_V2_CLIENT_CONFIG_JSON'] = json.dumps(dict(socket=config['socket'],
            model='resident-tp', revision='r1', devices={'cpu': {'tmp':'cpu','weight':'cpu'},
                'cuda:0': {'tmp':'gpu','weight':'gpu'}, 'cuda:1': {'tmp':'gpu1','weight':'gpu1'}}))
        env['PYTHONUNBUFFERED'] = '1'
        import sys
        processes = []
        try:
            for rank in range(2):
                processes.append(subprocess.Popen([sys.executable, __file__, '--library', str(args.library),
                    '--daemon', str(args.daemon), '--rank', str(rank), '--model', model,
                    '--rendezvous', rendezvous] +
                    (['--request-cache-cleanup'] if args.request_cache_cleanup else []), env=env))
            deadline = time.monotonic() + 180
            while any(process.poll() is None for process in processes):
                codes = [process.poll() for process in processes]
                if any(code not in (None, 0) for code in codes):
                    raise RuntimeError(f'resident TP peer failed: {codes}')
                if time.monotonic() >= deadline:
                    raise TimeoutError('resident TP GPU validation exceeded 180 seconds')
                time.sleep(0.05)
            assert [process.returncode for process in processes] == [0, 0]
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    parser.add_argument('--rank', type=int)
    parser.add_argument('--kv-heads', type=int, choices=(1, 2), default=2)
    parser.add_argument('--request-cache-cleanup', action='store_true')
    parser.add_argument('--model')
    parser.add_argument('--rendezvous')
    args = parser.parse_args()
    h.native = h.load_extension(args.library)
    h.daemon_binary = args.daemon
    worker(args) if args.rank is not None else main(args)
