"""Real SGLang provider startup and GPU forward under native MM ownership.

Run in its own process with --library and --daemon. Uses a tiny generated model
with the actual dummy-weight loader; validates integration and finite outputs,
not checkpoint accuracy. No network model download or mocked engine/pools.
"""
from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
import argparse
import os
import json
import tempfile
from pathlib import Path
from omni_flow.compute_flow.llm.backends.tests.native_mm_fixture import client as h

def run():

    def config(c):
        c['metadata_domain'] = 'resident-startup-smoke'
        c['registration']['max_pools'] = 64
        c['registration']['max_device_bytes'] = 64 * 1024 ** 2
    with h.fixture(device=True, configure=config) as (client, c), tempfile.TemporaryDirectory(prefix='sg-resident-model-') as d:
        from transformers import Qwen3Config
        Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1, head_dim=64, vocab_size=128, max_position_embeddings=64).save_pretrained(d)
        raw = json.loads((Path(d) / 'config.json').read_text())
        raw['architectures'] = ['Qwen3ForCausalLM']
        (Path(d) / 'config.json').write_text(json.dumps(raw))
        os.environ['OMNI_FLOW_V2_CLIENT_CONFIG_JSON'] = json.dumps(dict(socket=c['socket'], model='resident-smoke', revision='r1', devices={'cpu': {'tmp': 'cpu', 'weight': 'cpu'}, 'cuda:0': {'tmp': 'gpu', 'weight': 'gpu'}}))
        from omni_flow.compute_flow.llm.backends.sglang.runtime import bootstrap_bundled_sglang
        bootstrap_bundled_sglang('omni_flow.compute_flow.llm.backends.sglang.layer_provider', request_cache_class='ResidentModelResources')
        from omni_flow.compute_flow.llm.backends.sglang.layer_provider import SrtLayerProvider
        import socket
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        provider = SrtLayerProvider(dict(model_path=d, load_format='dummy', dtype='bfloat16', attention_backend='triton', page_size=1, max_total_tokens=32, max_running_requests=2, context_length=32, disable_cuda_graph=True, disable_piecewise_cuda_graph=True, enable_omni_kv_cache=1, enable_request_cache=0, skip_tokenizer_init=True), rank=0, rendezvous=f'tcp://127.0.0.1:{port}')
        print('ACTUAL_PROVIDER_READY', type(provider.model), provider.max_total_num_tokens)
        private_row = provider.req_to_token_pool.req_to_token[0].clone()
        assert provider.external_padding_token > 0
        import torch, asyncio
        from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
        from omni_flow.utils.native_runtime.asyncio import call_native
        from omni_flow.compute_flow.utils.resource_program import invoke_compute_async
        from omni_flow.compute_flow.llm.resident_forward_spec import ForwardSpec
        from omni_flow.compute_flow.llm.backends.sglang.forward_batch import _build_forward_batch, _write_req_to_token

        async def call(owner, operation, **kw):
            return await call_native(getattr(owner, operation + '_async'), h.native.NativeCompletionPort, **kw)

        async def forward():
            client = provider.resources.params_manager._native_client
            manifests = await provider.resources.params_manager.discover_model_async('kv_cache')
            kv, _, _ = KvResourceProjection.kv_config_from_manifests(manifests)
            client.begin_request('gpu-forward', 'gpu-forward')
            from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
            from omni_flow.data_flow.client.allocation import PageAllocationIntent
            sequence = DataFlowV2Sequence(provider.resources.params_manager, dict(kv=kv, kv_page_size=1), resource_projection=KvResourceProjection)
            prepared = await sequence.prepare_async(PrepareRequest('gpu-forward', 'gpu-forward', history=False, kv=True, purpose='diffusion', extend_len=3, allocation_intent=PageAllocationIntent((), None, 3), history_output_len=0))
            lease = prepared.lease
            pools = [r['pool'] for r in kv['components']]
            slots = json.loads(lease.local_binding_json(pools[0]))['slots']
            producer = client.forward_producer_guard(lease, slots, pools[0])
            await call(producer, 'prepare')
            worker = client.forward_worker_guard(lease.export_forward(), producer.ticket_json, producer.capabilities_json, pools, rank=0, ordinal=0, host=False, sequence_has_history=False, import_lease=True)
            await call(worker, 'prepare')

            def compute():
                spec = ForwardSpec(input_ids_meta={}, output_meta={}, slot_ids_meta={}, forward_mode='extend', batch_size=1, seq_lens=[3], extend_seq_lens=[3], extend_prefix_lens=[0], req_pool_indices=[0], rid='gpu-forward')
                batch = _build_forward_batch(spec, torch.tensor([1, 2, 3], device='cuda:0'), torch.tensor(slots, device='cuda:0', dtype=torch.int64), provider, 'cuda:0')
                result = provider.forward(batch)
                hidden = result.hidden_states
                assert hidden.shape == (3, 64), hidden.shape
                assert torch.isfinite(hidden).all()
                baseline = hidden.detach().clone()
                # The same authorized forward retains all three slots. Exercise
                # prefix reads after a shorter prefill without a second owner.
                first = ForwardSpec(input_ids_meta={}, output_meta={}, slot_ids_meta={},
                    forward_mode='extend', batch_size=1, seq_lens=[2],
                    extend_seq_lens=[2], extend_prefix_lens=[0], req_pool_indices=[0],
                    rid='gpu-forward')
                tail = ForwardSpec(input_ids_meta={}, output_meta={}, slot_ids_meta={}, prefix_slot_ids_meta={},
                    forward_mode='extend', batch_size=1, seq_lens=[3],
                    extend_seq_lens=[1], extend_prefix_lens=[2], req_pool_indices=[0],
                    rid='gpu-forward')
                provider.forward(_build_forward_batch(first,
                    torch.tensor([1, 2], device='cuda:0'),
                    torch.tensor(slots[:2], device='cuda:0'), provider, 'cuda:0'))
                last_batch = _build_forward_batch(tail,
                    torch.tensor([3], device='cuda:0'),
                    torch.tensor(slots[2:], device='cuda:0'), provider, 'cuda:0')
                _write_req_to_token(tail, last_batch,
                    torch.tensor(slots[:2], device='cuda:0'), provider)
                last = provider.forward(last_batch).hidden_states
                torch.testing.assert_close(last, baseline[-1:], rtol=0.02, atol=0.02)
                return baseline.cpu()
            def fenced_compute():
                try:
                    return compute()
                finally:
                    worker.record_completion(torch.cuda.current_stream().cuda_stream)
            published = False
            try:
                result = await invoke_compute_async(fenced_compute, ())
                # Publish through the original native KV owner only after its
                # actual CUDA consumer event is recorded. Completion remains a
                # native Future, not a Python worker around blocking MM IO.
                await call(worker, 'wait_completion')
                receipt = lease.publish_complete_queued([worker.producer], slots,
                    [91001, 91002, 91003])
                await call(receipt, 'result', timeout=None)
                published = True
            finally:
                if not published:
                    await call(worker, 'finish_private')
                await call(worker, 'close')
                await call(producer, 'close')
                await sequence.close_prepared_async(prepared)
                await call(client, 'end_request_named', name='gpu-forward', session='gpu-forward')
            print('ACTUAL_GPU_FORWARD_FINITE', tuple(result.shape))

            async def warm_forward(warm_name, *, fail_after_compute=False):
                client.begin_request(warm_name, warm_name)
                warm = await sequence.prepare_async(PrepareRequest(warm_name, warm_name,
                    history=False, kv=True, purpose='diffusion', extend_len=3,
                    allocation_intent=PageAllocationIntent((91001, 91002), None, 1),
                    history_output_len=0))
                assert warm.kv_hit_len == warm.prefix_len == 2
                warm_lease = warm.lease
                binding = json.loads(warm_lease.local_binding_json(pools[0]))
                warm_slots = binding['slots']
                assert len(warm_slots) == 3, binding
                assert warm_slots[:2] == slots[:2], (warm_slots, slots)
                warm_producer = client.forward_producer_guard(warm_lease, warm_slots[2:], pools[0])
                await call(warm_producer, 'prepare')
                warm_worker = client.forward_worker_guard(warm_lease.export_forward(),
                    warm_producer.ticket_json, warm_producer.capabilities_json, pools,
                    rank=0, ordinal=0, host=False, sequence_has_history=False, import_lease=True)
                await call(warm_worker, 'prepare')

                def compute_warm():
                    spec = ForwardSpec(input_ids_meta={}, output_meta={}, slot_ids_meta={},
                        prefix_slot_ids_meta={}, forward_mode='extend', batch_size=1,
                        seq_lens=[3], extend_seq_lens=[1], extend_prefix_lens=[2],
                        req_pool_indices=[0], rid=warm_name)
                    batch = _build_forward_batch(spec, torch.tensor([3], device='cuda:0'),
                        torch.tensor(warm_slots[2:], device='cuda:0'), provider, 'cuda:0')
                    _write_req_to_token(spec, batch,
                        torch.tensor(warm_slots[:2], device='cuda:0'), provider)
                    try:
                        hidden = provider.forward(batch).hidden_states
                        if fail_after_compute:
                            raise RuntimeError('injected failure after CUDA forward')
                        torch.testing.assert_close(hidden.cpu(), result[-1:], rtol=0.02, atol=0.02)
                        return hidden.shape
                    finally:
                        warm_worker.record_completion(torch.cuda.current_stream().cuda_stream)
                try:
                    shape = await invoke_compute_async(compute_warm, ())
                    assert not fail_after_compute, 'injected compute failure was swallowed'
                except RuntimeError as error:
                    if not fail_after_compute or str(error) != 'injected failure after CUDA forward':
                        raise
                    shape = ()
                finally:
                    await call(warm_worker, 'finish_private')
                    await call(warm_worker, 'close')
                    await call(warm_producer, 'close')
                    await sequence.close_prepared_async(warm)
                    await call(client, 'end_request_named', name=warm_name, session=warm_name)
                print('ACTUAL_NATIVE_WARM_PREFIX_DRAIN', warm_name, tuple(shape), warm.prefix_len)
            await warm_forward('gpu-warm')
            await warm_forward('gpu-failed', fail_after_compute=True)
            await warm_forward('gpu-recovered')

        asyncio.run(forward())
        torch.cuda.synchronize()
        assert torch.equal(provider.req_to_token_pool.req_to_token[0], private_row)
        print("ACTUAL_RESIDENT_PRIVATE_REQUEST_ROW_PRESERVED", flush=True)
        torch.distributed.destroy_process_group()
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    h.native = h.load_extension(args.library)
    h.daemon_binary = args.daemon
    run()
