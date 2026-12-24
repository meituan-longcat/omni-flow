"""Actual shared LlmBackend.generate over native MM and a tiny SGLang model.

Only graph discovery/HTTP serving are replaced by a declared test binding.
Startup, sequence preparation, generate and terminal publication are production.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import socket
import signal
import sys
import tempfile
from contextlib import ExitStack, asynccontextmanager

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / 'omni_flow/data_flow/tests/native_python'))
import test_native_client as harness


@asynccontextmanager
async def validation_history_views(backend, meta):
    """Read through the original resident lease or a published snapshot.

    A held writer may have a newer local history than the published master.
    Pair a native session inspection instead of preparing a competing writer.
    This changes validation only; generation and its publication policy remain
    identical for resident and restored comparisons.
    """
    from omni_flow.utils.native_runtime.asyncio import call_native
    from omni_flow.data_flow.client.sequence.history import resolve_history_views_async
    from omni_flow.data_flow.client.protocol.sequence import history_views_async, sequence_io
    manager = backend.memory_manager
    sessions = None
    entered = False
    views = {}
    try:
        if backend.config.get("session_hold", False):
            sessions = sequence_io(backend).provider._state.compute_sessions
            assert sessions is not None, "held validation needs the original session owner"
            await call_native(sessions.begin_async, harness.native.NativeCompletionPort,
                              session=meta.session_id, gc=meta.gc_id)
            entered = True
            lease = sessions.held_sequence(meta.session_id, meta.gc_id)
            assert lease is not None, "held validation must not rebuild a published cursor"
            descriptor = json.loads(await call_native(lease.export_history_async,
                harness.native.NativeCompletionPort))
            views = await resolve_history_views_async(manager._native_client, descriptor, lease=lease)
        else:
            views = await history_views_async(backend, meta.session_id, meta.gc_id,
                metadata={"kv_content_lookahead": backend._engine_adapter.kv_content_lookahead})
        yield views
    finally:
        views.clear()
        if entered:
            await call_native(sessions.finish_async, harness.native.NativeCompletionPort,
                              session=meta.session_id, gc=meta.gc_id)


async def native_graph_generate(backend, meta, inputs):
    """Probe the installed native binding through the production graph owner.

    This is a test graph declaration and result decoder, not a generate wrapper
    registered as a Python business callback. Closing the iterator cancels and
    drains the original Rust graph call before the fixture releases MM storage.
    """
    # Test-owned tensors must cross the same MM transport boundary as role outputs.
    # Raw torch objects are opaque to a native graph; do not teach Control Flow
    # a model-specific tensor conversion or reintroduce a Python generate callback.
    import torch
    tensor_inputs = {name: value for name, value in inputs.items() if isinstance(value, torch.Tensor)}
    if tensor_inputs:
        from omni_flow.utils.native_runtime.calls import invoke_business
        import omni_flow_data_flow_v2_native as native
        memory = backend.memory_manager
        targets = await memory.create_outputs_async([dict(
            param_name=f'probe-input:{name}', req_id=meta.gc_id, session_id=meta.session_id,
            shape=list(value.shape), dtype=value.dtype, device=value.device)
            for name, value in tensor_inputs.items()])
        def copy_inputs():
            for target, source in zip(targets, tensor_inputs.values()):
                target.copy_(source)
        try:
            await invoke_business(native, copy_inputs)
            inputs = dict(inputs, **await memory.wrap_output_for_return_async(dict(zip(tensor_inputs, targets))))
        finally:
            targets.clear()
    from omni_flow.control_flow.sdk.execution import ControlFlowEngine
    from omni_flow.control_flow.sdk.graph import (
        compile_graph, Dependency, StructuredGraph, GraphCallNode, InterfaceNode)
    from omni_flow.control_flow.sdk.protocol import RequestKey, SYSTEM_FINISH
    root = GraphCallNode(role=backend.name, call_name='probe', inputs_or=[[
        Dependency(source=f'Placeholder(name="{name}")', local_name=f'Placeholder(name="{name}")')
        for name in inputs]])
    generate = InterfaceNode(role=backend.name, interface_name='generate',
        config=dict(getattr(meta, 'config_from_graph', {}) or {}), inputs_or=[[
        Dependency(source=root.full_name, source_output=name, local_name=name)
        for name in inputs]])
    exports = {'prefill_len', 'kv_prefix_len', 'max_new_tokens', 'hidden_states'}
    for setting in ('request_metadata_output_fields', 'completion_metadata_output_fields'):
        exports.update(backend.config.get(setting, {}).values())
    for setting in ('completion_page_ids_output_field',):
        if backend.config.get(setting):
            exports.add(backend.config[setting])
    root.wait_outputs_or = [
        [Dependency(source=generate.full_name, source_output='output_tokens', local_name='output_tokens')],
        [Dependency(source=generate.full_name, source_output=name, local_name=name)
         for name in ('full_output_tokens', 'finish')],
    ] + [[Dependency(source=generate.full_name, source_output=name, local_name=name)]
         for name in sorted(exports)]
    plan = compile_graph(StructuredGraph(roles=[backend.name],
        graph_call_nodes={root.full_name: root}, interface_nodes={generate.full_name: generate},
        all_nodes=[root, generate]))
    engine = ControlFlowEngine(plan, forwards={generate.full_name: backend.generate},
                               local_role=backend.name)
    engine.boundary.configure_memory(backend.memory_manager)
    handle = None
    terminal = False
    completion = {}
    observed = {}
    try:
        handle = await engine.start_graph_call(RequestKey(meta.session_id, meta.gc_id),
                                               'probe', inputs, user_meta=meta.user_meta)
        async for event in handle:
            if event.success is False:
                raise RuntimeError(f'native graph generation failed: {event.error}')
            if event.data:
                if isinstance(event.data.get("error_msg"), str):
                    raise RuntimeError(f'native graph generation failed: {event.data["error_msg"]}')
                frame = {}
                for name, packets in event.data.items():
                    if name == SYSTEM_FINISH:
                        continue
                    if len(packets) != 1:
                        raise AssertionError(f'expected one graph result for {name}: {packets}')
                    frame[name] = packets[0].value
                if frame.get('finish'):
                    completion.update(frame)
                elif 'output_tokens' in frame:
                    yield frame
                else:
                    observed.update(frame)
            if event.success is True:
                terminal = True
        if not terminal:
            raise AssertionError('native graph ended without successful physical completion')
        if not completion.get('finish'):
            raise AssertionError('native generation omitted its business finish output')
        yield dict(observed, **completion)
    finally:
        try:
            if handle is not None and not terminal:
                await handle.request_cancel('validation consumer closed')
                await handle.drain()
        finally:
            await engine.close()


def assert_generate_idle(backend, meta):
    """The original owner must admit a successor in the same session."""
    admission = backend._engine_adapter.generate_admission
    ticket = admission.try_acquire(meta.session_id, meta.gc_id + ":drain-check")
    assert ticket is not None, 'generate admission remained occupied after physical drain'
    admission.release(ticket)


async def read_checkpoint_values(client, storage, *, session, request_name, end, hash_ids):
    """Read the durable checkpoint with native IO and its original read grants."""
    import torch
    import omni_flow_data_flow_v2_native as native
    from omni_flow.data_flow.client.resources import _FROM_NATIVE
    from omni_flow.utils.native_runtime.asyncio import call_native
    async def call(owner, operation, **kwargs):
        return await call_native(getattr(owner, operation + '_async'), native.NativeCompletionPort, **kwargs)
    request = await call(client, 'begin_request', name=request_name, session=session)
    completed = False
    try:
        query = dict(parameter=storage['parameter'], name=session, chain=storage['chain'],
            max_end=end, hash_ids=[str(value) for value in hash_ids],
            members=[dict(key=field['key'], kind='checkpoint', optional=False) for field in storage['fields']],
            other=[])
        restored = json.loads(await call(client, 'prepare_checkpoint_restore', request=request,
            query_json=json.dumps(query), fields_json=json.dumps(storage['fields'])))
        assert restored['end'] == end, restored
        expected = {(field['key']['rank'], field['key']['field']) for field in storage['fields']}
        assert {(field['key']['rank'], field['key']['field']) for field in restored['fields']} == expected
        capabilities = list({json.dumps(field['capability'], sort_keys=True): field['capability']
                             for field in restored['fields']}.values())
        wire = json.dumps(capabilities)
        await call(client, 'prepare_workspace_grants', capabilities=wire, ordinal=0,
                   host=True, stream=0, read_only=True)
        values = {}
        try:
            for field in restored['fields']:
                target = torch.empty(field['spec']['shape'], dtype=_FROM_NATIVE[field['spec']['dtype']])
                claim = client.claim_workspace_grant(json.dumps(field['capability']), ordinal=0,
                    host=True, stream=0, read_only=True)
                try:
                    segments = [(part['index'], part['offset'], part['bytes']) for part in field['segments']]
                    await call(claim.grant, 'copy_segments_to_tensors', bindings=[(target, segments, None)])
                    values[(field['key']['rank'], field['key']['field'])] = target
                finally:
                    claim.finish()
        finally:
            await call(client, 'finish_workspace_grants', capabilities=wire)
        bad = [
            (key, tuple(value.shape), str(value.dtype), bool(torch.isfinite(value).all()), int(torch.count_nonzero(value)))
            for key, value in values.items()
            if not (torch.isfinite(value).all() and torch.count_nonzero(value))
        ]
        assert values and not bad, f'checkpoint contains empty or nonfinite state: {bad[:16]}'
        completed = True
        return values
    finally:
        await call(client, 'finish_request_named', name=request_name, session=session, cancel=not completed)


def decode_checkpoint_record_fields(manifest_data, record):
    """Decode both legacy inline `fields` and compacted `descriptors` + `field_indices` records."""
    if 'fields' in record:
        return record['fields']
    if 'field_indices' in record:
        descriptors = manifest_data.get('descriptors')
        if not isinstance(descriptors, list):
            raise ValueError('compacted checkpoint manifest missing descriptors table')
        return [[descriptors[idx] for idx in group] for group in record['field_indices']]
    return []


def pressure_restore_evidence(snapshot, *, storage, session, prefix, page_ids, kv_parameter, page_size):
    """Join actual scheduler reuse with the pre-revisit durable manifest."""
    from omni_flow.data_flow.client.metadata_testing import decode_identity
    manifests = []
    for key, record in snapshot.items():
        if key.startswith('dfv2:') and ':checkpoint:' in key and record['kind'] == 'string':
            identity = decode_identity(key.split(':checkpoint:', 1)[1])
            if identity[0] == storage['parameter'] and identity[1] == session:
                manifests.append(json.loads(record['value']))
    assert prefix > 0 and len(manifests) == 1, (prefix, manifests)
    manifest_data = manifests[0]['data']
    records = [record for record in manifest_data['records'] if record['end'] == prefix]
    fields = decode_checkpoint_record_fields(manifest_data, records[0]) if len(records) == 1 else []
    assert len(records) == 1 and fields, 'actual cached prefix has no pre-revisit checkpoint'
    count = (prefix + page_size - 1) // page_size
    assert len(page_ids) >= count, 'cached KV page identity coverage is incomplete'
    return dict(prefix=prefix, checkpoint_end=records[0]['end'], kv_parameter=kv_parameter,
                kv_page_ids=page_ids[:count])


async def cancel_native_generate(backend, meta):
    from omni_flow.control_flow import native
    from omni_flow.control_flow.sdk.protocol import RequestKey
    from omni_flow.control_flow.sdk.role_lifecycle import InterfaceCancelContext, HookOutcome
    from omni_flow.utils.native_runtime.asyncio import call_native_owned
    outcome = await call_native_owned(backend.cancel_generate.cancel_async, native().NativeCompletionPort,
        context=InterfaceCancelContext(RequestKey(meta.session_id, meta.gc_id),
            'probe-cancel', 'validation cancellation', backend.name, 'generate', release_session=True))
    if outcome.outcome != HookOutcome.SUCCEEDED:
        raise RuntimeError(f'native cancellation failed: {outcome.detail}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', required=True)
    parser.add_argument('--daemon', required=True)
    parser.add_argument('--engine', choices=('sglang',), default='sglang')
    parser.add_argument('--serving-gate', action='store_true')
    parser.add_argument('--serving-admission', action='store_true',
        help='register native serving admission and verify final drain without draining between concurrent requests')
    parser.add_argument('--native-pd-cancel', action='store_true', help='cancel P after bootstrap without D, then verify fresh P/D admission')
    parser.add_argument('--native-pd-landing-cancel', action='store_true', help='test-only cancel original D request after all actual landing submit ACKs')
    parser.add_argument('--native-pd-graph', action='store_true', help='run native P/D through the actual Rust Graph')
    parser.add_argument('--native-pd-reference', action='store_true', help='compare P/D with the same checkpoint in a fused native engine')
    parser.add_argument('--native-pd', action='store_true', help='actual native P/D roles with a 65-token frozen source')
    parser.add_argument('--prompt-tokens', type=int, default=65, help='explicit workload length; fixture must declare matching context and capacity')
    parser.add_argument('--tp-size', type=int, choices=(1, 2), default=1)
    parser.add_argument('--dp-size', type=int, choices=(1, 2), default=1)
    parser.add_argument('--ep-size', type=int, choices=(1, 2), default=1)
    parser.add_argument('--embedding-only', action='store_true')
    parser.add_argument('--skip-embedding', action='store_true', help='isolate generation checks; does not validate embedding RPC')
    parser.add_argument('--history', action='store_true')
    parser.add_argument('--multi-turn', action='store_true',
                        help='continue each turn with full accumulated prompt+output input_ids without history_info')
    parser.add_argument('--token-history', action='store_true',
                        help='persist only token IDs/hashes; exercise ordinary token MTP with history')
    parser.add_argument('--enable-cuda-graph', action='store_true',
                        help='exercise actual SGLang CUDA graph capture/replay with small batch sizes')
    parser.add_argument('--cuda-graph-batch-sizes', type=int, nargs='+', default=[1, 2, 4],
                        help='explicit capture buckets; gaps exercise padded replay')
    parser.add_argument('--disable-overlap-schedule', action='store_true',
                        help='exercise synchronous SGLang sample/input handoff')
    parser.add_argument('--zero-budget-final', action='store_true', help='explicit zero-budget family after cancellation')
    parser.add_argument('--pd-engine-boundary', choices=('coexist', 'restart'), help='use independent P/D engines with same native model identity')
    parser.add_argument('--shared-pd', action='store_true', help='exercise shared prefill then history-driven decode')
    parser.add_argument('--session-hold', action='store_true', help='retain parent business route and generation policy; child branches remain transient')
    parser.add_argument('--strict-history', action='store_true', help='validate strict metadata leases instead of default matching')
    parser.add_argument('--forward-only', action='store_true')
    parser.add_argument('--samples', type=int, choices=(1, 2), default=1)
    parser.add_argument('--capacity-exhaustion', action='store_true', help='retain native sample outputs in a small pool and verify family capacity failure drains')
    parser.add_argument('--model-fixture', help='module exposing build_checkpoint and engine_kwargs')
    parser.add_argument('--generation-tokens', type=int, default=2, help='ordinary generation budget for repeated cold/warm probes')
    parser.add_argument('--checkpoint-stride', type=int, default=0, help='exercise configured interval state capture')
    parser.add_argument('--bounded-checkpoints', action='store_true',
        help='exercise native bounded staging and completion notifications')
    parser.add_argument('--checkpoint-pages', type=int, default=None,
        help='explicit primary slots per checkpoint field for capacity pressure')
    parser.add_argument('--checkpoint-arena', type=json.loads,
        help='explicit shared checkpoint arena JSON: block_bytes, alignment, blocks')
    parser.add_argument('--checkpoint-file-tier', action='store_true',
        help='use the shared File tier for checkpoint eviction and reload')
    parser.add_argument('--kv-capacity-tokens', type=int,
        help='explicit engine KV capacity, overriding the fixture capacity')
    parser.add_argument('--kv-file-tier', action='store_true',
        help='enable the shared File tier for full KV pages')
    parser.add_argument('--kv-pressure-requests', type=int, default=0,
        help='run distinct cold prefixes then revisit the first prefix')
    parser.add_argument('--kv-pressure-idle-seconds', type=float, default=0,
        help='explicit idle window between sequential probes for background tier validation')
    parser.add_argument('--kv-pressure-concurrency', type=int, default=1,
        help='simultaneous independent prefix probes; final revisit remains ordered')
    parser.add_argument('--kv-pressure-sessions', action='store_true',
        help='keep independent checkpoint manifests during the distinct-prefix probe')
    parser.add_argument('--require-pressure-restore', action='store_true',
        help='require the final pressure revisit to reuse a native checkpoint/KV prefix')
    parser.add_argument('--verify-state-capture', action='store_true',
        help='require terminal checkpoint receipts and identical saved bytes for two cold repeated requests')
    parser.add_argument('--moe-backend', help='explicit native MoE plan for this validation run')
    parser.add_argument('--graph-controls', action='store_true', help='send sampling controls as native graph singleton packets')
    parser.add_argument('--grammar', action='store_true', help='compile a real regex grammar and check cold/hot token output')
    parser.add_argument('--grammar-custom-sampling', action='store_true', help='exercise a real model sampling hook before grammar masking')
    parser.add_argument('--grammar-feedback', action='store_true', help='check native sampled tensor feedback and next decode input with grammar')
    args = parser.parse_args()
    if args.token_history:
        args.history = True
    print('VALIDATION_WORKLOAD', json.dumps(vars(args), sort_keys=True), flush=True)
    if any(value < 1 for value in args.cuda_graph_batch_sizes):
        parser.error('CUDA graph batch sizes must be positive')
    if args.kv_pressure_idle_seconds < 0 or (args.kv_pressure_idle_seconds and args.kv_pressure_concurrency != 1):
        parser.error('pressure idle windows require non-negative time and sequential probes')
    if args.require_pressure_restore and args.kv_pressure_requests <= 0:
        parser.error('--require-pressure-restore requires a pressure workload')
    if args.kv_capacity_tokens is not None and args.kv_capacity_tokens <= 0:
        parser.error('kv-capacity-tokens must be positive')
    if (not 1 <= args.kv_pressure_concurrency <= 16 or
            (args.kv_pressure_concurrency > 1 and (not args.kv_pressure_sessions
             or args.serving_gate or args.kv_pressure_concurrency > args.kv_pressure_requests))):
        parser.error('concurrent pressure requires independent sessions and 2..16 probes without serving drain')
    if args.token_history:
        if args.samples != 1 or args.shared_pd:
            parser.error('--token-history currently tests single-sample generation only')
    if args.shared_pd and not args.history:
        parser.error('shared-pd requires history')
    if args.kv_pressure_sessions and not args.kv_pressure_requests:
        parser.error('kv-pressure-sessions requires kv-pressure-requests')
    if args.kv_pressure_requests and (not 2 <= args.kv_pressure_requests <= 32
            or args.history or args.shared_pd or args.native_pd or args.grammar
            or args.samples != 1 or args.verify_state_capture):
        parser.error('KV pressure requires 2..32 ordinary single-sample prefixes without state-byte comparison')
    if (args.native_pd or args.native_pd_graph or args.native_pd_reference
            or args.native_pd_cancel or args.native_pd_landing_cancel
            or args.dp_size != 1 or args.ep_size != 1):
        parser.error('this SGLang probe does not implement native PD, DP or EP')
    if args.prompt_tokens <= 0:
        parser.error('prompt-tokens must be positive')
    world_size = args.tp_size
    if world_size > 2:
        parser.error('this fixture supports at most two physical GPUs')
    if args.grammar_feedback and not args.grammar_custom_sampling:
        parser.error('grammar-feedback requires grammar-custom-sampling')
    if args.grammar_custom_sampling and not args.grammar:
        parser.error('grammar-custom-sampling requires grammar')
    if args.grammar and (args.model_fixture or args.forward_only or args.shared_pd or args.samples != 1 or args.capacity_exhaustion):
        parser.error('grammar verification requires the ordinary single-sample tiny model')
    if args.pd_engine_boundary and not args.shared_pd:
        parser.error('pd-engine-boundary requires shared-pd')
    if args.zero_budget_final and (not args.history or args.samples != 2):
        parser.error('zero-budget-final requires history and samples=2')
    if args.capacity_exhaustion and args.samples != 2:
        parser.error('capacity exhaustion requires --samples 2')
    if args.samples > 1 and args.forward_only:
        parser.error('forward-only does not sample multiple completions')
    if args.history and args.forward_only:
        parser.error('forward-only currently requires a cold request without history')
    if args.verify_state_capture and (args.engine != 'sglang' or args.history
            or args.samples != 1 or args.native_pd or args.shared_pd or args.forward_only):
        parser.error('state-capture verification requires sequential cold SGLang generation')
    def worker_failure(signum, frame):
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        raise RuntimeError('Serving worker failed; see preceding worker traceback')
    signal.signal(signal.SIGUSR1, worker_failure)
    os.environ['OMNI_FLOW_LLM_ENGINE'] = args.engine
    harness.native = harness.load_extension(args.library)
    harness.daemon_binary = args.daemon
    from transformers import Qwen3Config, Qwen3ForCausalLM
    import torch
    from omni_flow.compute_flow.llm.llm_backend import LlmBackend
    from omni_flow.control_flow.sdk.role import RequestMeta
    from omni_flow.data_flow.client.manager import NativeDataFlowManager

    class BoundBackend(LlmBackend):
        def _bound_global_parameter_metadata(self):
            names = ['kv_cache', 'history_info'] if args.history else ['kv_cache']
            return dict(names=names, equivalents={name: name for name in names})

    def configure(config):
        config['metadata_domain'] = 'shared-backend-test'

        if args.strict_history:
            config['matching'] = dict()
        config['max_host_bytes'] = 128 * 1024**2
        config['registration']['max_pools'] = 32
        config['registration']['max_device_bytes'] = 64 * 1024**2
        config['pools'].append(dict(name='workspace', slots=3 if args.capacity_exhaustion else 64, page_bytes=65536,
                                   storage=dict(medium='host')))
        config.setdefault('pool_domains', {})['workspace'] = 'tmp'
        if args.capacity_exhaustion:
            config['tmp']['max_output_bytes'] = 4 * 65536
        for rank in range(world_size):
            config['pools'].append(dict(name=f'weights{rank}', slots=256, page_bytes=65536,
                                       storage=dict(medium='device', ordinal=rank)))
            config.setdefault('pool_domains', {})[f'weights{rank}'] = 'weight'
        if world_size == 2:
            config['pools'].append(dict(name='gpu1', slots=16, page_bytes=32,
                                       storage=dict(medium='device', ordinal=1)))
        if fixture is not None and hasattr(fixture, 'configure_native'):
            fixture.configure_native(config)
        if args.engine == 'sglang' and fixture is not None and hasattr(fixture, 'configure_sglang_native'):
            fixture.configure_sglang_native(config)
        if args.kv_file_tier:
            # Canonical tier pages need explicit Host staging when restoring
            # to TP shards. Keep its allocation quantum independent of the
            # larger business workspace pages, within the transfer budget.
            staging_page_bytes = 4096
            staging_bytes = min(config['transfers']['max_active_bytes'], 16 * 1024**2)
            staging_slots = staging_bytes // staging_page_bytes
            config['pools'].append(dict(name='materialization', slots=staging_slots,
                page_bytes=staging_page_bytes, storage=dict(medium='host')))
            config['pool_domains']['materialization'] = 'tmp'
            config['local_staging_pool'] = 'materialization'

    with tempfile.TemporaryDirectory(prefix='ts-shared-backend-') as directory:
        model = Path(directory) / 'model'
        import importlib
        fixture = None if args.model_fixture is None else importlib.import_module(args.model_fixture)
        if fixture is not None:
            expected_embeddings = fixture.build_checkpoint(model, args.tp_size)
            if expected_embeddings is None and (not args.skip_embedding or (args.history and not args.token_history) or args.shared_pd):
                parser.error('this fixture supplies no reference embeddings; use --skip-embedding without history/PD')
        else:
            model_config = Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                num_attention_heads=args.tp_size, num_key_value_heads=args.tp_size,
                head_dim=64, vocab_size=257 if args.grammar else 128, max_position_embeddings=128,
                architectures=['Qwen3ForCausalLM'])
            if args.grammar:
                from tokenizers import Tokenizer, models, pre_tokenizers, decoders
                from transformers import PreTrainedTokenizerFast
                vocabulary = {'<eos>': 0, **{char: index + 1 for index, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}}
                tokenizer = Tokenizer(models.BPE(vocab=vocabulary, merges=[], unk_token='<eos>'))
                tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
                tokenizer.decoder = decoders.ByteLevel()
                PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token='<eos>',
                    bos_token='<eos>', unk_token='<eos>', pad_token='<eos>').save_pretrained(model)
                model_config.eos_token_id = model_config.bos_token_id = model_config.pad_token_id = 0
            torch.manual_seed(7)
            checkpoint = Qwen3ForCausalLM(model_config)
            checkpoint.save_pretrained(model)
            expected_embeddings = checkpoint.get_input_embeddings().weight.detach().to(torch.bfloat16).clone()
            del checkpoint
        native_dir = Path(directory) / 'native'
        native_dir.mkdir()
        (native_dir / 'omni_flow_data_flow_v2_native.so').symlink_to(Path(args.library).resolve())
        sys.path.insert(0, str(native_dir))
        with harness.fixture(device=True, configure=configure) as (control_client, server), ExitStack() as test_scopes:
            landing_fault = None
            if args.native_pd_landing_cancel:
                from omni_flow.compute_flow.llm.backends.tests.native_pd_landing_fault import LandingCancellation
                landing_fault = LandingCancellation(harness, control_client, args.tp_size)
                server = dict(server, socket=test_scopes.enter_context(harness.rpc_barrier_proxy(
                    server['socket'], lambda request: None, after_response=landing_fault.after_response)))
            devices = {f'cuda:{rank}': dict(weight=f'weights{rank}',
                tmp='gpu' if rank == 0 else 'gpu1') for rank in range(world_size)}
            devices['cpu'] = dict(weight='cpu', tmp='workspace')
            manager = NativeDataFlowManager(config=dict(socket=server['socket'],
                model='shared-backend', revision='r1', devices=devices))
            if args.checkpoint_file_tier:
                (Path(directory) / 'state-tier').mkdir()
                ckpt_ratio = 16
                if args.require_pressure_restore and args.checkpoint_stride > 0 and args.checkpoint_pages:
                    per_request_ckpts = max(1, (args.prompt_tokens + args.generation_tokens) // args.checkpoint_stride)
                    needed_file_pages = args.kv_pressure_requests * per_request_ckpts + args.checkpoint_pages
                    ckpt_ratio = max(ckpt_ratio, (needed_file_pages + args.checkpoint_pages - 1) // args.checkpoint_pages)
                manager.config['global_param_tiers'] = dict(sequence_checkpoint=[dict(
                    storage=dict(medium='file', directory=str(Path(directory) / 'state-tier'),
                                 volume='checkpoint-pressure', durability='buffered'),
                    ratio=ckpt_ratio, high_percent=75, low_percent=25)])
                manager.config['watermark_batch_pages'] = 1
            if args.kv_file_tier:
                (Path(directory) / 'kv-tier').mkdir()
                # TP offload first assembles canonical head planes on CPU;
                # their subsequent File tier keeps the same global lifecycle.
                kv_tiers = ([dict(storage=dict(medium='host'), ratio=1,
                                  high_percent=75, low_percent=25)]
                            if args.tp_size > 1 else [])
                kv_tiers.append(dict(
                    storage=dict(medium='file', directory=str(Path(directory) / 'kv-tier'),
                                 volume='kv-pressure', durability='buffered'),
                    ratio=16, high_percent=75, low_percent=25))
                manager.config.setdefault('global_param_tiers', {})['kv_cache'] = kv_tiers
                manager.config['watermark_batch_pages'] = 1
            manager.configure_model_layout(args.tp_size, [[str(head) for head in range(args.tp_size)]])
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
            config = dict(freeze_gc_on_start=False, session_hold=args.session_hold, backend_params=dict(
                model_path=str(model), tp_size=args.tp_size, dp_size=args.dp_size, page_size=64,
                load_format='safetensors', dtype='bfloat16', skip_tokenizer_init=not args.grammar,
                grammar_backend='xgrammar' if args.grammar else 'none',
                request_cache_config=dict(
                    request_cache_name_dtype_dim=[], request_cache_input_names=[],
                    request_cache_output_names=[], request_cache_server_output_names=[]),
                enable_return_hidden_states=args.forward_only or args.capacity_exhaustion,
                enforce_eager=True, disable_autotune=True,
                # Coexisting owners retain one native padding parent each;
                # declare room for both plus the actual PD working set.
                max_total_tokens=512 if args.pd_engine_boundary == 'coexist' or args.native_pd else 256,
                retraction_snapshot_ratio=0, max_num_seqs=2, max_model_len=128,
                chunked_prefill_size=64 if args.forward_only else 128, max_prefill_tokens=128, port=port,
                gpu_memory_utilization=0.1))
            config['request_metadata_output_fields'] = {
                'usage.cached_tokens': 'cache_prefix',
            }
            config['completion_page_ids_output_field'] = 'input_page_ids'
            config['sequence_checkpoint_stride'] = args.checkpoint_stride
            config['sequence_checkpoint_bounded_staging'] = args.bounded_checkpoints
            if args.checkpoint_arena is not None:
                config['sequence_checkpoint_storage_arena'] = args.checkpoint_arena
            if args.token_history:
                config['backend_params']['request_cache_config']['history_store_embeddings'] = False
            elif args.history:
                # This workload verifies embedding payloads for generated rows,
                # so declare that output explicitly. Production history schemas
                # may intentionally omit reconstructible decode embeddings.
                config['backend_params']['request_cache_config']['request_cache_output_names'].append(
                    'input_embs')
            if args.checkpoint_pages is not None:
                config['sequence_checkpoint_storage_pages'] = args.checkpoint_pages
            if args.dp_size > 1:
                with socket.socket() as rendezvous_socket:
                    rendezvous_socket.bind(('127.0.0.1', 0))
                    rendezvous_port = rendezvous_socket.getsockname()[1]
                config['backend_params']['dist_init_addr'] = f'127.0.0.1:{rendezvous_port}'
            if args.engine == 'sglang':
                if args.grammar or args.forward_only or args.samples != 1:
                    parser.error('SGLang shared fixture currently covers ordinary retained generation')
                config['backend_params'] = dict(model_path=str(model), tp_size=args.tp_size,
                    dp_size=1, page_size=1, load_format='safetensors', dtype='bfloat16',
                    skip_tokenizer_init=True, attention_backend='triton', max_total_tokens=256,
                    max_running_requests=4, context_length=128, chunked_prefill_size=args.checkpoint_stride or 128,
                    max_prefill_tokens=128, disable_cuda_graph=True,
                    disable_overlap_schedule=args.disable_overlap_schedule,
                    disable_piecewise_cuda_graph=True, enable_omni_kv_cache=1,
                    enable_request_cache=1, stream_interval=1, port=port,
                    request_cache_config=config['backend_params']['request_cache_config'])
            if fixture is not None:
                if args.engine == 'sglang':
                    if not hasattr(fixture, 'sglang_engine_kwargs'):
                        parser.error('SGLang model fixture must declare sglang_engine_kwargs')
                    config['backend_params'].update(fixture.sglang_engine_kwargs(args.tp_size))
                else:
                    config['backend_params'].update(fixture.engine_kwargs(args.tp_size))
            if args.enable_cuda_graph:
                if args.engine != 'sglang':
                    parser.error('--enable-cuda-graph requires SGLang')
                config['backend_params'].update(disable_cuda_graph=False, cuda_graph_bs=args.cuda_graph_batch_sizes)
            if args.moe_backend is not None:
                config['backend_params']['moe_backend'] = args.moe_backend
            if args.kv_capacity_tokens is not None:
                config['backend_params']['max_total_tokens'] = args.kv_capacity_tokens
            import copy
            engine_config_template = copy.deepcopy(config)
            backend = BoundBackend('decoder', '', config, memory_manager=manager, _test_mode=True)
            if args.engine == 'sglang' and fixture is not None and hasattr(fixture, 'validate_sglang_startup'):
                fixture.validate_sglang_startup(backend._engine_adapter)
            participants = backend._engine_adapter.serving_participants()
            assert len(participants) == world_size, participants
            assert backend._engine_adapter.serving_bundle_keys() == (['target', 'draft']
                if config['backend_params'].get('speculative_algorithm') else ['engine'])
            print('SHARED_BACKEND_WORKER_IDENTITIES_PASS', participants, flush=True)
            if args.serving_gate or args.serving_admission:
                # Exercise the production startup binding captured by Rust;
                # replacing it here would validate a different serving owner.
                assert backend._serving_binding is not None
                print('SHARED_BACKEND_SERVING_GATE_READY', backend._serving_binding, flush=True)
            retained_registry = None
            additional_engines = []
            if args.session_hold:
                from omni_flow.control_flow import native as control_native
                retained_registry = control_native().NativeServiceRegistry(dict(role_name='decoder',
                    ip='127.0.0.1', port=port, dp_size=1,
                    redis_url=harness.fixture_redis_url(server)))
                backend.server_register = retained_registry
            # This fixture calls the public generate API directly, without an
            # outer graph's deferred temporary-buffer-release callback.
            backend._defer_generate_admission_until_tmp_release = args.samples > 1
            async def exercise():
                diagnostic_delay = float(os.environ.get('OMNI_FLOW_TEST_ASYNC_DUMP_SECONDS', '0'))
                if diagnostic_delay > 0:
                    def dump_waits():
                        for task in asyncio.all_tasks():
                            value = task.get_coro()
                            seen = set()
                            while value is not None and id(value) not in seen:
                                seen.add(id(value))
                                frame = getattr(value, 'cr_frame', getattr(value, 'gi_frame', None))
                                if frame is not None:
                                    call = frame.f_locals.get('call')
                                    print('ASYNC_WAIT', task.get_name(), frame.f_code.co_filename,
                                          frame.f_lineno, frame.f_code.co_name,
                                          getattr(call, 'name', ''), flush=True)
                                value = getattr(value, 'cr_await', getattr(value, 'gi_yieldfrom', None))
                        asyncio.get_running_loop().call_later(diagnostic_delay, dump_waits)
                    asyncio.get_running_loop().call_later(diagnostic_delay, dump_waits)
                from omni_flow.utils.native_runtime.asyncio import call_native
                backend._business_loop = asyncio.get_running_loop()
                backend._ensure_native_lifecycle()
                if not args.skip_embedding:
                    await manager.begin_request_async('embedding', 'embedding-session')
                    owned = real = None
                    try:
                        from omni_flow.utils.native_runtime.asyncio import call_native_owned
                        from omni_flow.data_flow.client.tmp import external_output_sources
                        adapter = backend._engine_adapter
                        serving = backend._serving_binding
                        reply = await call_native_owned(
                            adapter.generate_admission.embedding_outputs_async,
                            harness.native.NativeCompletionPort, resources=manager._resources,
                            request_json=json.dumps(dict(
                                rid="embedding", request=manager._resource_request("embedding", "embedding-session"),
                                rows=[[1, 2], [3]], aux={}, declaration=None,
                                serving=(serving.request, serving.epoch) if serving else None,
                                replicas=adapter.data_parallel_size)))
                        result = json.loads(reply)
                        owned = external_output_sources(result["logical_names"], result["device"], result["sources"])
                        real = await backend._call_memory_manager('get_real_tensor', owned)
                        assert real['input_ids'].tolist() == [1, 2, 3]
                        assert real['input_ids_offset'].tolist() == [0, 2, 3]
                        torch.testing.assert_close(real['embs'], expected_embeddings[[1, 2, 3]], rtol=0, atol=0)
                        print('SHARED_BACKEND_EMBEDDING_PASS', flush=True)
                    finally:
                        owned = real = None
                        await manager.release_tmp_cache_async('embedding', 'embedding-session')
                        from omni_flow.utils.native_runtime.asyncio import call_native
                        await call_native(manager._native_client.finish_request_named_async,
                            harness.native.NativeCompletionPort, name='embedding',
                            session='embedding-session', cancel=True)
                if args.embedding_only:
                    if args.serving_gate or args.serving_admission:
                        from omni_flow.utils.native_runtime.asyncio import call_native
                        status = json.loads(await call_native(manager._native_client.serving_status_async,
                            harness.native.NativeCompletionPort, request=backend._serving_binding.request))
                        assert status['active_activations'] == 0, status
                        print('SHARED_BACKEND_EMBEDDING_SERVING_DRAIN_PASS', status, flush=True)
                    return
                prompt = [1 + index % 8 for index in range(args.prompt_tokens)]
                if args.capacity_exhaustion:
                    meta = RequestMeta(session_id='capacity-session', gc_id='capacity',
                        dp_room=0, meta={}, user_meta={}, config_from_graph={})
                    await manager.begin_request_async(meta.gc_id, meta.session_id)
                    held = frame = iterator = None
                    completed = 0
                    failed = False
                    try:
                        async with asyncio.timeout(30):
                            iterator = native_graph_generate(backend, meta, dict(input_ids=prompt,
                                    sampling_params=json.dumps(dict(max_new_tokens=2, n=2,
                                        temperature=0, ignore_eos=True))))
                            async for frame in iterator:
                                if frame.get('sample_index') == 1:
                                    child = json.loads(manager._native_client.request_children(
                                        meta.gc_id, meta.session_id))[1]
                                    await manager.create_output_async('second-sample-output',
                                        child['name'], (65536,), torch.uint8, 'cpu',
                                        session_id=child['session'])
                                if frame.get('sample_finish'):
                                    completed += 1
                                    if completed == 1:
                                        # This is a real native output retained by the caller
                                        # under the original first child, not a second owner.
                                        child = json.loads(manager._native_client.request_children(
                                            meta.gc_id, meta.session_id))[0]
                                        held = await manager.create_output_async('caller-retained',
                                            child['name'], (196608,), torch.uint8, 'cpu',
                                            session_id=child['session'])
                    except Exception as error:
                        if 'request family retains' not in str(error):
                            raise
                        failed = True
                    finally:
                        from omni_flow.utils.native_runtime.callbacks import close_async_iterator
                        if iterator is not None:
                            await close_async_iterator(iterator, native=harness.native)
                        held = frame = iterator = None
                        from omni_flow.control_flow.sdk.protocol import RequestKey
                        await backend._perform_request_resource_release(RequestKey(meta.session_id, meta.gc_id))
                        await call_native(manager._native_client.finish_request_named_async,
                            harness.native.NativeCompletionPort, name=meta.gc_id,
                            session=meta.session_id, cancel=True)
                    assert failed and completed == 1, (failed, completed)
                    assert_generate_idle(backend, meta)
                    assert harness.call(manager._native_client, 'health')['tmp_used_bytes'] == 0
                    print('PASS actual shared backend native family capacity failure and physical drain', flush=True)
                    return
                if args.forward_only:
                    meta = RequestMeta(session_id='direct-session', gc_id='direct-forward',
                        dp_room=0, meta={}, user_meta={}, config_from_graph={})
                    await manager.begin_request_async(meta.gc_id, meta.session_id)
                    frames = hidden = parts = None
                    try:
                        frames = [frame async for frame in native_graph_generate(backend, meta, dict(
                            input_ids=prompt, forward_only=True))]
                        assert frames[-1].get('finish') is True, frames
                        assert frames[-1]['output_ids'] == [], frames
                        parts = frames[-1]['hidden_states']
                        hidden = torch.cat(parts) if isinstance(parts, list) else parts
                        assert hidden.shape == (len(prompt), 64), hidden.shape
                        assert hidden.dtype == torch.bfloat16 and bool(torch.isfinite(hidden).all())
                        print('SHARED_BACKEND_FORWARD_ONLY', tuple(hidden.shape), flush=True)
                    finally:
                        frames = hidden = parts = None
                        from omni_flow.control_flow.sdk.protocol import RequestKey
                        # Match framework cleanup: join history cursors and release Tmp before retirement.
                        await backend._perform_request_resource_release(RequestKey(meta.session_id, meta.gc_id))
                        assert_generate_idle(backend, meta)
                        await backend._finalize_request_resources(RequestKey(meta.session_id, meta.gc_id), False)
                        await call_native(manager._native_client.finish_request_named_async,
                            harness.native.NativeCompletionPort, name=meta.gc_id,
                            session=meta.session_id, cancel=True)
                    print('PASS actual shared LlmBackend.forward_only/native hidden outputs', flush=True)
                    return
                if args.history and args.samples > 1:
                    seed_meta = RequestMeta(session_id='repeat-session', gc_id='seed-parent',
                        dp_room=0, meta={}, user_meta={}, config_from_graph={})
                    await manager.begin_request_async(seed_meta.gc_id, seed_meta.session_id)
                    seed_frames = None
                    try:
                        from omni_flow.data_flow.client.sequence.identity import (
                            SEQUENCE_INPUT_IDS_KEY, SEQUENCE_INPUT_HASH_IDS_KEY, SEQUENCE_INPUT_EMBS_KEY)
                        ids = torch.tensor(prompt, dtype=torch.int32)[:, None]
                        await backend._publish_input_rows_async(seed_meta.session_id, seed_meta.gc_id,
                            {SEQUENCE_INPUT_IDS_KEY: ids, SEQUENCE_INPUT_HASH_IDS_KEY: ids.clone(),
                             SEQUENCE_INPUT_EMBS_KEY: expected_embeddings[prompt]}, 0)
                        seed_frames = [frame async for frame in native_graph_generate(backend, seed_meta, dict(input_ids=prompt,
                            sampling_params=json.dumps(dict(max_new_tokens=2, temperature=0, ignore_eos=True))))]
                        assert seed_frames[-1]['finish']
                    finally:
                        seed_frames = None
                        from omni_flow.control_flow.sdk.protocol import RequestKey
                        await backend._perform_request_resource_release(RequestKey(seed_meta.session_id, seed_meta.gc_id))
                        await call_native(manager._native_client.finish_request_named_async,
                            harness.native.NativeCompletionPort, name=seed_meta.gc_id,
                            session=seed_meta.session_id, cancel=False)
                if args.shared_pd:
                    assert args.history and args.samples == 1 and not args.session_hold
                    from omni_flow.data_flow.client.sequence.identity import (
                        SEQUENCE_INPUT_IDS_KEY, SEQUENCE_INPUT_HASH_IDS_KEY, SEQUENCE_INPUT_EMBS_KEY)
                    from omni_flow.control_flow.sdk.protocol import RequestKey
                    stages = []
                    decode_backend = decode_manager = None
                    for prefill in (True, False):
                        meta = RequestMeta(session_id='pd-session', gc_id='pd-prefill' if prefill else 'pd-decode',
                            dp_room=0, meta={}, user_meta={}, config_from_graph={'as_llm_prefill': prefill})
                        active_backend, active_manager = backend, manager
                        if not prefill and args.pd_engine_boundary:
                            import copy
                            if args.pd_engine_boundary == 'restart':
                                await backend._engine_adapter.close()
                            def create_decoder():
                                # Both clients describe the same canonical pools and tiers.
                                # Preserve storage geometry when the engine process restarts.
                                decoder_manager = NativeDataFlowManager(config=copy.deepcopy(manager.config))
                                decoder_manager.configure_model_layout(args.tp_size,
                                    [[str(head) for head in range(args.tp_size)]])
                                decoder_config = copy.deepcopy(engine_config_template)
                                with socket.socket() as decoder_socket:
                                    decoder_socket.bind(('127.0.0.1', 0))
                                    decoder_config['backend_params']['port'] = decoder_socket.getsockname()[1]
                                decoder = BoundBackend('decoder', '', decoder_config,
                                    memory_manager=decoder_manager, _test_mode=True)
                                return decoder, decoder_manager
                            from omni_flow.compute_flow.utils.resource_program import invoke_compute_async
                            decode_backend, decode_manager = await invoke_compute_async(create_decoder)
                            additional_engines.append(decode_backend._engine_adapter)
                            decode_backend._business_loop = asyncio.get_running_loop()
                            decode_backend._ensure_native_lifecycle()
                            active_backend, active_manager = decode_backend, decode_manager
                        await active_manager.begin_request_async(meta.gc_id, meta.session_id)
                        try:
                            if prefill:
                                ids = torch.tensor(prompt, dtype=torch.int32)[:, None]
                                await backend._publish_input_rows_async(meta.session_id, meta.gc_id,
                                    {SEQUENCE_INPUT_IDS_KEY: ids, SEQUENCE_INPUT_HASH_IDS_KEY: ids.clone(),
                                     SEQUENCE_INPUT_EMBS_KEY: expected_embeddings[prompt]}, 0)
                            options = dict(temperature=0, ignore_eos=True)
                            if prefill:
                                options['max_new_tokens'] = 3
                            frames = [frame async for frame in native_graph_generate(active_backend, meta,
                                {'sampling_params': json.dumps(options)})]
                            assert frames and frames[-1]['finish'], frames
                            stages.append(frames)
                            print('SHARED_PD_STAGE', prefill, frames, flush=True)
                        finally:
                            await active_backend._perform_request_resource_release(RequestKey(meta.session_id, meta.gc_id))
                            await call_native(active_manager._native_client.finish_request_named_async,
                                harness.native.NativeCompletionPort, name=meta.gc_id,
                                session=meta.session_id, cancel=False)
                    prefill_tokens = sum((frame.get('output_tokens', []) for frame in stages[0]), [])
                    assert len(prefill_tokens) == 1, stages
                    assert len(stages[1][-1]['full_output_tokens']) == 2, stages
                    if decode_backend is not None:
                        await decode_backend._engine_adapter.close()
                    print('PASS shared prefill/history/decode remaining budget', args.pd_engine_boundary, flush=True)
                    return
                results = []
                captured_values = []
                continued_prompt = list(prompt)
                probe_count = args.kv_pressure_requests + 1 if args.kv_pressure_requests else 2
                async def run_probe(index):
                    if args.kv_pressure_requests and index == args.kv_pressure_requests:
                        save_native_diagnostics('before-revisit')
                    probe_session = (f'pressure-{index % args.kv_pressure_requests}'
                        if args.kv_pressure_sessions else 'repeat-session')
                    meta = RequestMeta(session_id=probe_session, gc_id=f'call-{index}',
                        dp_room=index % args.dp_size, meta={}, user_meta={}, config_from_graph={})
                    await manager.begin_request_async(meta.gc_id, meta.session_id)
                    completed = False
                    try:
                        probe_prompt = list(continued_prompt) if args.multi_turn else list(prompt)
                        if args.kv_pressure_requests and index < args.kv_pressure_requests:
                            # A different first token prevents a shared prefix;
                            # the final request revisits the original content.
                            probe_prompt[0] = (probe_prompt[0] + index) % 128
                        inputs = dict(input_ids=probe_prompt,
                            sampling_params=json.dumps(dict(max_new_tokens=args.generation_tokens, n=args.samples, temperature=0, ignore_eos=True)))
                        if args.grammar:
                            inputs['sampling_params'] = json.dumps(dict(max_new_tokens=2,
                                temperature=0, regex='ab'))
                        if args.graph_controls:
                            inputs['sampling_params'] = [inputs['sampling_params']]
                        if args.history and args.samples == 1 and index == 0:
                            from omni_flow.data_flow.client.sequence.identity import (
                                SEQUENCE_INPUT_IDS_KEY, SEQUENCE_INPUT_HASH_IDS_KEY, SEQUENCE_INPUT_EMBS_KEY)
                            ids = torch.tensor(prompt, dtype=torch.int32)[:, None]
                            # Native generate owns staging/publication of current history rows.
                            # Supply declared columns, not the removed Python join aliases.
                            inputs.pop('input_ids')
                            inputs.update({SEQUENCE_INPUT_IDS_KEY: ids, SEQUENCE_INPUT_HASH_IDS_KEY: ids.clone(),
                                           'extend_len': len(prompt)})
                            if not args.token_history:
                                inputs[SEQUENCE_INPUT_EMBS_KEY] = expected_embeddings[prompt]
                        elif args.history:
                            # The next activation reads its committed input and
                            # sampled tail from the same native session snapshot.
                            inputs.pop('input_ids')
                        frames = [frame async for frame in native_graph_generate(backend, meta, inputs)]
                        completed = bool(frames and frames[-1].get("finish"))
                        if args.verify_state_capture:
                            expected_end = len(probe_prompt) + len(frames[-1]['full_output_tokens']) - 1
                            # Validate the durable master's exact endpoint and
                            # every rank/field below; bounded staging need not
                            # export a worker-local terminal receipt to the graph.
                            values = await read_checkpoint_values(manager._native_client,
                                backend._state_checkpoint_storage, session=meta.session_id,
                                request_name=meta.gc_id + ':checkpoint-check', end=expected_end,
                                hash_ids=probe_prompt + frames[-1]['full_output_tokens'])
                            if captured_values:
                                assert values.keys() == captured_values[0].keys()
                                if results and results[0][-1]['full_output_tokens'] != frames[-1]['full_output_tokens']:
                                    print('SHARED_BACKEND_TOKENS_DIVERGED',
                                          'probe0=', results[0][-1]['full_output_tokens'][:24],
                                          'probe1=', frames[-1]['full_output_tokens'][:24], flush=True)
                                for key, value in values.items():
                                    torch.testing.assert_close(value, captured_values[0][key], rtol=0, atol=0, msg=f'checkpoint field mismatch for {key}')
                            captured_values.append(values)
                            print('SHARED_BACKEND_STATE_BYTES_VERIFIED',
                                  sum(value.numel() * value.element_size() for value in values.values()), flush=True)

                        if args.history and args.samples == 1:
                            async with validation_history_views(backend, meta) as stored:
                                saved_ids = saved_hashes = sampled_ids = saved_embeddings = None
                                try:
                                    def dense_rows(value):
                                        return value if isinstance(value, torch.Tensor) else torch.cat(tuple(value), dim=0)
                                    saved_ids = dense_rows(stored['sequence_input_ids']).reshape(-1)
                                    saved_hashes = dense_rows(stored['sequence_hash_ids']).reshape(-1)
                                    sampled_ids = torch.tensor(frames[-1]['full_output_tokens'], dtype=torch.int32)
                                    torch.testing.assert_close(saved_ids[-len(sampled_ids):].cpu(), sampled_ids)
                                    torch.testing.assert_close(saved_hashes.cpu(), saved_ids.cpu())
                                    if args.token_history:
                                        assert 'input_embs' not in stored, stored.keys()
                                    else:
                                        saved_embeddings = dense_rows(stored['input_embs'])
                                        torch.testing.assert_close(saved_embeddings.cpu(), expected_embeddings[saved_ids.long().cpu()], rtol=0, atol=0)
                                    print('SHARED_BACKEND_HISTORY_VALUES_PASS', index, len(saved_ids), flush=True)
                                finally:
                                    saved_ids = saved_hashes = sampled_ids = saved_embeddings = None
                        if args.samples > 1:
                            assert len(frames[-1]['samples']) == args.samples, frames
                            assert {frame['sample_index'] for frame in frames} == set(range(args.samples))
                            assert sum(bool(frame.get('finish')) for frame in frames) == 1
                            assert all(len(sample['full_output_tokens']) == args.generation_tokens for sample in frames[-1]['samples'])
                    finally:
                        from omni_flow.utils.native_runtime.asyncio import call_native
                        from omni_flow.control_flow.sdk.protocol import RequestKey
                        # Match framework cleanup: join history cursors and release Tmp before retirement.
                        await backend._perform_request_resource_release(RequestKey(meta.session_id, meta.gc_id))
                        assert_generate_idle(backend, meta)
                        await backend._finalize_request_resources(RequestKey(meta.session_id, meta.gc_id), False)
                        await call_native(manager._native_client.finish_request_named_async,
                            harness.native.NativeCompletionPort, name=meta.gc_id,
                            session=meta.session_id, cancel=not completed)
                    print('SHARED_BACKEND_RESULT', index, frames, flush=True)
                    if args.serving_gate:
                        update = manager._native_client.reserve_operation_ids(1)
                        binding = backend._serving_binding
                        closed = json.loads(await call_native(manager._native_client.begin_serving_drain_async,
                            harness.native.NativeCompletionPort, request=binding.request,
                            epoch=binding.epoch, update_operation=update))
                        assert closed['drained'] and not closed['admission_open'], closed
                        await call_native(manager._native_client.abort_serving_drain_async,
                            harness.native.NativeCompletionPort, request=binding.request,
                            epoch=binding.epoch, update_operation=update)
                        print('SHARED_BACKEND_ACTIVATION_DRAIN_PASS', index, flush=True)
                    assert frames[-1].get('finish') is True, frames
                    assert len(frames[-1]['full_output_tokens']) == args.generation_tokens, frames
                    if args.multi_turn:
                        continued_prompt.extend(frames[-1]['full_output_tokens'])
                    if args.grammar:
                        assert frames[-1]['full_output_tokens'] == [vocabulary['a'], vocabulary['b']], frames
                        print('SHARED_BACKEND_GRAMMAR_PASS', index, flush=True)
                    return frames
                if args.kv_pressure_concurrency > 1:
                    limit = asyncio.Semaphore(args.kv_pressure_concurrency)
                    async def admitted_probe(index):
                        async with limit:
                            return await run_probe(index)
                    # Drain every request even if one fails; otherwise teardown
                    # could race an admitted request's native physical fence.
                    concurrent = await asyncio.gather(*(admitted_probe(index)
                        for index in range(probe_count - 1)), return_exceptions=True)
                    for result in concurrent:
                        if isinstance(result, BaseException):
                            raise result
                    results.extend(concurrent)
                    results.append(await run_probe(probe_count - 1))
                    print('SHARED_BACKEND_CONCURRENT_PRESSURE_PASS',
                          args.kv_pressure_concurrency, flush=True)
                else:
                    for index in range(probe_count):
                        if index and args.kv_pressure_idle_seconds:
                            await asyncio.sleep(args.kv_pressure_idle_seconds)
                        results.append(await run_probe(index))
                if (not args.history and not args.multi_turn) or args.samples > 1:
                    assert results[0][-1]['full_output_tokens'] == results[-1][-1]['full_output_tokens'], results
                if args.kv_pressure_requests:
                    print('SHARED_BACKEND_DISTINCT_PREFIX_OUTPUT_PASS', args.kv_pressure_requests,
                          'capacity_tokens', args.kv_capacity_tokens, flush=True)
                if args.require_pressure_restore:
                    assert args.kv_pressure_requests > 0, 'restore assertion requires pressure workload'
                    snapshot_path = Path(os.environ['OMNI_FLOW_TEST_DIAGNOSTICS_DIR']) / 'before-revisit/metadata.json'
                    final = results[-1][-1]
                    evidence = pressure_restore_evidence(json.loads(snapshot_path.read_text()),
                        storage=backend._state_checkpoint_storage, session='pressure-0',
                        prefix=final['cache_prefix'], page_ids=json.loads(final['input_page_ids']),
                        kv_parameter=manager.parameter_name('kv_cache'), page_size=backend.kv_page_size)
                    print('SHARED_BACKEND_PRESSURE_RESTORE_CONFIRMED', evidence, flush=True)
                if args.verify_state_capture:
                    assert len(captured_values) == 2, len(captured_values)
                    print('SHARED_BACKEND_STATE_CAPTURE_REQUIRED_PASS', flush=True)

                meta = RequestMeta(session_id='repeat-session', gc_id='call-cancel',
                    dp_room=0, meta={}, user_meta={}, config_from_graph={})
                await manager.begin_request_async(meta.gc_id, meta.session_id)
                cancel_inputs = dict(sampling_params=json.dumps(
                    dict(max_new_tokens=32, n=args.samples, temperature=0, ignore_eos=True)))
                if args.grammar:
                    cancel_inputs['sampling_params'] = json.dumps(dict(max_new_tokens=32,
                        temperature=0, regex='a{64}'))
                if args.graph_controls:
                    cancel_inputs['sampling_params'] = [cancel_inputs['sampling_params']]
                if not args.history:
                    cancel_inputs['input_ids'] = list(continued_prompt) if args.multi_turn else prompt
                iterator = native_graph_generate(backend, meta, cancel_inputs)
                def probe_phase(phase, **details):
                    # Bounded test observations separate first-output waiting
                    # from cancellation and physical cleanup; never a drain ACK.
                    print('SHARED_BACKEND_PROBE_PHASE', json.dumps(dict(
                        phase=phase, gc=meta.gc_id, session=meta.session_id,
                        is_completion_proof=False, **details)), flush=True)
                async def close_probe_iterator(observer):
                    probe_phase('aclose_begin', observer=observer)
                    await iterator.aclose()
                    probe_phase('aclose_returned', observer=observer)
                try:
                    probe_phase('first_anext_begin')
                    first = await iterator.__anext__()
                    probe_phase('first_anext_returned')
                    assert not first.get('finish'), first
                    if args.samples > 1:
                        probe_phase('explicit_cancel_begin')
                        await cancel_native_generate(backend, meta)
                        probe_phase('explicit_cancel_returned')
                    await close_probe_iterator('consumer')
                    print('SHARED_BACKEND_CANCEL_DRAINED', flush=True)
                finally:
                    await close_probe_iterator('finally')
                    probe_phase('cleanup_begin')
                    from omni_flow.control_flow.sdk.protocol import RequestKey
                    # Match framework cleanup: join history cursors and release Tmp before retirement.
                    await backend._perform_request_resource_release(RequestKey(meta.session_id, meta.gc_id))
                    assert_generate_idle(backend, meta)
                    await call_native(manager._native_client.finish_request_named_async,
                        harness.native.NativeCompletionPort, name=meta.gc_id,
                        session=meta.session_id, cancel=True)
                    probe_phase('cleanup_returned')
                if args.history:
                    meta = RequestMeta(session_id='repeat-session', gc_id='after-cancel',
                        dp_room=0, meta={}, user_meta={}, config_from_graph={})
                    await manager.begin_request_async(meta.gc_id, meta.session_id)
                    try:
                        recovery_sampling = dict(n=args.samples, temperature=0, ignore_eos=True)
                        if args.zero_budget_final:
                            recovery_sampling['max_new_tokens'] = 0
                        else:
                            # Bound this recovery probe explicitly. Held sessions
                            # otherwise inherit the preceding 32-token declaration.
                            recovery_sampling['max_new_tokens'] = 2
                        frames = [frame async for frame in native_graph_generate(backend, meta, dict(
                            sampling_params=json.dumps(recovery_sampling)))]
                        assert frames[-1].get('finish') is True, frames
                        assert len(frames[-1]['full_output_tokens']) == (0 if args.zero_budget_final else 2), frames
                        if args.zero_budget_final:
                            assert all(sample['full_output_tokens'] == [] for sample in frames[-1]['samples']), frames
                        print('SHARED_BACKEND_HISTORY_AFTER_CANCEL', frames, flush=True)
                    finally:
                        from omni_flow.control_flow.sdk.protocol import RequestKey
                        # Match framework cleanup: join history cursors and release Tmp before retirement.
                        await backend._perform_request_resource_release(RequestKey(meta.session_id, meta.gc_id))
                        assert_generate_idle(backend, meta)
                        await backend._finalize_request_resources(RequestKey(meta.session_id, meta.gc_id), False)
                        await call_native(manager._native_client.finish_request_named_async,
                            harness.native.NativeCompletionPort, name=meta.gc_id,
                            session=meta.session_id, cancel=True)
                if args.session_hold:
                    await cancel_native_generate(backend, RequestMeta(session_id='repeat-session',
                        gc_id='after-cancel', dp_room=0, meta={}, user_meta={}, config_from_graph={}))
                if args.serving_gate or args.serving_admission:
                    status = json.loads(await call_native(manager._native_client.serving_status_async,
                        harness.native.NativeCompletionPort, request=backend._serving_binding.request))
                    assert status['active_activations'] == 0, status
                    print('SHARED_BACKEND_SERVING_DRAIN_PASS', status, flush=True)
                print('PASS actual shared LlmBackend.generate/native MM', args.engine, flush=True)
            def save_native_diagnostics(stage):
                diagnostic_dir = os.environ.get('OMNI_FLOW_TEST_DIAGNOSTICS_DIR')
                if diagnostic_dir:
                    import redis
                    destination = Path(diagnostic_dir) / stage
                    destination.mkdir(parents=True, exist_ok=True)
                    (destination / 'health.json').write_text(control_client.call_json('{"method":"health"}'))
                    metadata = redis.Redis.from_url(harness.fixture_redis_url(server), decode_responses=False)
                    def _decode_text(raw):
                        if isinstance(raw, bytes):
                            try:
                                return raw.decode('utf-8')
                            except UnicodeDecodeError:
                                return raw.decode('latin1')
                        return raw
                    records = {}
                    for raw_key in metadata.scan_iter():
                        key = _decode_text(raw_key)
                        kind = _decode_text(metadata.type(raw_key))
                        if kind == 'string':
                            value = _decode_text(metadata.get(raw_key))
                        elif kind == 'hash':
                            raw_map = metadata.hgetall(raw_key)
                            if ':gb:' in key:
                                value = {k.decode('latin1'): v.decode('latin1') for k, v in raw_map.items()}
                            else:
                                value = {_decode_text(k): _decode_text(v) for k, v in raw_map.items()}
                        elif kind == 'set':
                            value = sorted(_decode_text(member) for member in metadata.smembers(raw_key))
                        elif kind == 'zset':
                            value = [(_decode_text(member), score) for member, score in metadata.zrange(raw_key, 0, -1, withscores=True)]
                        else: value = None
                        records[key] = dict(kind=kind, value=value)
                    (destination / 'metadata.json').write_text(json.dumps(records, indent=2))

            try:
                asyncio.run(exercise())
            except BaseException:
                import traceback
                traceback.print_exc()
                sys.stderr.flush()
                sys.stdout.flush()
                try:
                    save_native_diagnostics('failure')
                except Exception as diagnostic_error:
                    print('NATIVE_DIAGNOSTIC_FAILED', repr(diagnostic_error), file=sys.stderr)
                provider = manager._sequence_provider
                if provider is not None:
                    # Startup layout descriptions only: no grants, tensor
                    # contents or request-owned capabilities are exported.
                    print('SHARED_BACKEND_SEQUENCE_GEOMETRY', json.dumps(dict(
                        config=provider.config,
                        replicas=provider._kv_replica_manifests), default=str), flush=True)
                raise
            finally:
                try:
                    for additional_engine in additional_engines:
                        asyncio.run(additional_engine.close())
                finally:
                    asyncio.run(backend._engine_adapter.close())
                if retained_registry is not None:
                    retained_registry.stop()


if __name__ == '__main__':
    main()
