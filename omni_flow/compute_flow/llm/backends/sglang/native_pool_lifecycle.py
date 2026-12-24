"""Seal registered target/auxiliary pools through their original native owner."""


def finalize_model_pools(cache, target_runner):
    if not cache.enable_omni_kv_cache or getattr(cache, '_native_bundle_sealed', False):
        return
    views = getattr(cache, '_native_draft_views', ())
    for view in views:
        if view.content_lookahead is None:
            raise ValueError('auxiliary runner did not declare its content dependency')
        runner = view.model_runner
        draft_state = getattr(runner.req_to_token_pool, 'mamba_pool', None)
        target_state = getattr(target_runner.req_to_token_pool, 'mamba_pool', None)
        if ((draft_state is not None and draft_state is not target_state)
                or getattr(view, '_native_window_checkpoint_views', {})):
            # The registered fields carry explicit successor dependencies in
            # the native checkpoint schema before any request can be admitted.
            view.configure_accepted_state_materialization()
        materialized = getattr(view, 'accepted_state_materialization', False)
        allowed = {'full'}
        if materialized:
            allowed.add(view.resource_group_id('linear_state', 'state_slots'))
            allowed.update(entry['group'] for entry in getattr(view, '_native_window_checkpoint_views', {}).values())
        if any(group not in allowed for group, _ in view._native_padding_views):
            raise ValueError('auxiliary state/window pools require independent request coordinates '
                             'and accepted checkpoint materialization before sealing')
        if (runner.req_to_token_pool is not target_runner.req_to_token_pool
                and (not materialized or runner.req_to_token_pool.req_to_token is not target_runner.req_to_token_pool.req_to_token)):
            raise ValueError('external auxiliary runner must share the admitted request index space')
        cache._native_padding_views.extend(view._native_padding_views)
    cache.seal_model_pools()
    from omni_flow.compute_flow.llm.backends.sglang.padding import install_private_padding
    install_private_padding(target_runner)
    for view in views:
        view.model_runner.external_padding_token = target_runner.external_padding_token
        view.model_runner.external_padding_groups = target_runner.external_padding_groups
    _bind_staged_transfer_schedule(cache, target_runner)
    cache._native_bundle_sealed = True


def _bind_staged_transfer_schedule(cache, target_runner):
    """Bind an optional direction-gated stage schedule & layer-ready hook on SGLang KV pools."""
    import json
    raw_cfg = getattr(getattr(cache, 'server_args', None), 'request_cache_config', None)
    cfg = {}
    if isinstance(raw_cfg, str) and raw_cfg.strip():
        try:
            cfg = json.loads(raw_cfg)
        except Exception:
            cfg = {}
    elif isinstance(raw_cfg, dict):
        cfg = raw_cfg
    from omni_flow.compute_flow.llm.staged_transfer import (
        StageProgressEmitter,
        StagedTransferPolicy,
        build_stage_schedule_from_sglang_layers,
    )
    policy = StagedTransferPolicy.from_config(cfg)
    if not policy.enabled:
        return
    pool = getattr(target_runner, 'token_to_kv_pool', None)
    if pool is None:
        return
    full_pool = getattr(pool, 'full_kv_pool', pool)
    layer_ids = getattr(full_pool, 'external_layer_ids', None)
    if not layer_ids:
        start_layer = int(getattr(full_pool, 'start_layer', 0) or 0)
        layer_num = int(getattr(full_pool, 'layer_num', 0) or 0)
        if layer_num <= 0:
            return
        layer_ids = list(range(start_layer, start_layer + layer_num))
    # Derive exact registered field names, parameter, revision, and schema from
    # the sealed `model_manifests['kv_cache']` so compact staged wave component
    # names match Data Flow MM's canonical PageIdentity 1:1 (e.g. `["kv_buffer","0"]`
    # for MLA, `["k_buffer","0"]`/`["v_buffer","0"]` for MHA, or FP4 scale planes).
    params_manager = getattr(cache, 'params_manager', None)
    manifests = getattr(params_manager, 'model_manifests', None) if params_manager is not None else None
    kv_manifest = manifests.get('kv_cache') if isinstance(manifests, dict) else None
    if isinstance(kv_manifest, list) and kv_manifest:
        kv_manifest = kv_manifest[0]
    manifest_resource = kv_manifest.get('resource') if isinstance(kv_manifest, dict) else None
    if isinstance(manifest_resource, dict):
        parameter = str(manifest_resource.get('parameter') or params_manager.parameter_name('kv_cache'))
        revision = str(manifest_resource.get('revision') or getattr(cache, 'revision', None) or 'default')
        schema = str(manifest_resource.get('schema') or 'native-paged-v2')
    else:
        parameter = params_manager.parameter_name('kv_cache') if params_manager is not None and hasattr(params_manager, 'parameter_name') else 'kv_cache'
        revision = str(getattr(cache, 'revision', None) or 'default')
        schema = 'native-paged-v2'
    registered_fields = []
    if isinstance(kv_manifest, dict):
        for item in kv_manifest.get('components') or ():
            rg = item.get('resource_group') or {}
            if rg.get('kind') != 'token_pages':
                continue
            raw_comp = item.get('component', '')
            try:
                parsed = json.loads(raw_comp)
            except Exception:
                parsed = None
            if isinstance(parsed, list) and len(parsed) >= 2 and parsed[0] not in registered_fields:
                registered_fields.append(str(parsed[0]))
    if registered_fields:
        field_names = tuple(registered_fields)
    else:
        field_names = (
            ('kv_buffer',)
            if hasattr(full_pool, 'kv_buffer') and not hasattr(full_pool, 'k_buffer')
            else ('k_buffer', 'v_buffer')
        )
    terminal_components = sorted(getattr(cache, '_native_window_checkpoint_views', {}).keys())
    schedule = build_stage_schedule_from_sglang_layers(
        parameter=parameter,
        revision=revision,
        layer_ids=layer_ids,
        field_names=field_names,
        terminal_only_components=terminal_components,
        layer_stride=policy.layer_stride,
    )
    sorted_layers = sorted(set(int(lid) for lid in layer_ids))
    # Models with KV-shared upper layers (e.g. `num_kv_shared_layers > 0`) still
    # register all full-attention layer buffers in the pool, but only layers
    # below `num_hidden_layers - num_kv_shared_layers` actually write KV during
    # forward (`set_kv_buffer`). Exclude non-writing KV-shared layers from the
    # emitter step count so streaming stages trigger immediately when the last
    # writing layer finishes instead of waiting for terminal flush.
    hf_text_cfg = getattr(getattr(target_runner, 'model_config', None), 'hf_text_config', None)
    num_kv_shared = int(getattr(hf_text_cfg, 'num_kv_shared_layers', 0) or 0)
    num_hidden = int(getattr(hf_text_cfg, 'num_hidden_layers', 0) or 0)
    if num_kv_shared > 0 and num_hidden > num_kv_shared:
        first_shared = num_hidden - num_kv_shared
        writing_layers = [lid for lid in sorted_layers if lid < first_shared]
        if writing_layers:
            sorted_layers = writing_layers
    layer_to_step = {lid: idx for idx, lid in enumerate(sorted_layers)}
    # SWAKVPool.set_kv_buffer forwards `layer=None, layer_id_override=local_idx`
    # (0..len(sorted_layers)-1) into `full_kv_pool`, whereas MHATokenToKVPool
    # and HybridLinearKVPool pass global layer IDs. Detect SWAKVPool wrappers
    # generically via their `swa_kv_pool` / `layers_mapping` attributes so local
    # pool indices resolve directly to the exact full-attention step index.
    if full_pool is not pool and (
        hasattr(pool, 'swa_kv_pool') or hasattr(pool, 'layers_mapping')
    ):
        full_sorted = sorted(set(int(lid) for lid in layer_ids))
        local_index_by_global = {lid: idx for idx, lid in enumerate(full_sorted)}
        layer_to_step = {local_index_by_global[lid]: step for step, lid in enumerate(sorted_layers) if lid in local_index_by_global}
    emitter = StageProgressEmitter(
        total_steps=len(sorted_layers),
        layer_stride=policy.layer_stride,
        layer_to_step=layer_to_step,
    )
    cache._stage_schedule = schedule
    cache._stage_emitter = emitter
    cache._stage_schema = schema
    cache._stage_parameter = parameter
    cache._stage_revision = revision
    native_client = getattr(getattr(cache, 'params_manager', None), '_native_client', None)
    if native_client is not None and hasattr(native_client, 'submit_staged_preload_wave_compact'):
        run_device = getattr(cache, 'run_device', None)
        cuda_ordinal = None
        mm_device_ordinal = None
        if run_device is not None:
            try:
                import torch
                from omni_flow.compute_flow.utils.device import resolve_device_ordinal
                dev = torch.device(run_device)
                if dev.type != 'cpu':
                    cuda_ordinal = resolve_device_ordinal(dev)
                    mm_ordinals = getattr(params_manager, '_mm_ordinals', None)
                    if isinstance(mm_ordinals, dict) and cuda_ordinal in mm_ordinals:
                        mm_device_ordinal = int(mm_ordinals[cuda_ordinal])
                    else:
                        mm_device_ordinal = cuda_ordinal
            except Exception:
                cuda_ordinal = None
                mm_device_ordinal = None

        def _dispatch_sglang_wave(wave):
            req_id = int(wave.get('request_id') or getattr(cache, '_active_staged_request_id', 0) or 0)
            if req_id <= 0:
                return
            owner = wave.get('owner') or getattr(cache, '_active_staged_owner', None)
            cuda_stream = None
            if cuda_ordinal is not None and not bool(wave.get('abort', False)):
                try:
                    from omni_flow.compute_flow.utils.device import resolve_stream_ptr
                    cuda_stream = resolve_stream_ptr(device=run_device)
                except Exception:
                    cuda_stream = None
            native_client.submit_staged_preload_wave_compact(
                request=req_id,
                stream_id=int(wave['stream_id']),
                stage_id=int(wave['stage_id']),
                total_stages=int(wave['total_stages']),
                parameter=str(wave.get('parameter') or parameter),
                revision=str(wave.get('revision') or revision),
                schema=str(wave.get('schema') or schema),
                components=[str(c) for c in wave.get('components', ())],
                page_ids=[int(p) for p in wave.get('page_ids', ())],
                commit=bool(wave.get('commit', False)),
                abort=bool(wave.get('abort', False)),
                owner=owner,
                cuda_ordinal=cuda_ordinal,
                cuda_stream=cuda_stream,
                mm_device_ordinal=mm_device_ordinal,
                page_offset=wave.get('page_offset'),
                page_valid_tokens=wave.get('page_valid_tokens'),
            )
        cache._stage_wave_dispatcher = _dispatch_sglang_wave
    register_hook = getattr(full_pool, 'register_layer_ready_hook', None)
    if callable(register_hook):
        register_hook(emitter.on_layer_written)
