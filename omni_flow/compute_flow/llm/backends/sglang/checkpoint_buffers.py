"""Backend tensor projections for acquired linear and sliding-window resources.

No resource ownership or storage policy lives here. The original native grant
supplies slots; these functions only validate and project actual engine views.
"""


def _windows(cache):
    return getattr(cache, '_native_window_checkpoint_views', {})


def bind_numerical_layout(cache, *, include_auxiliary=True):
    """Startup-only binding of actual model tensor planes.

    Request selection, slot validation, capture policy and MM copies belong to
    the native batch. This declaration contains numerical storage only and is
    installed after the model pools and independent auxiliary views are sealed.
    """
    import torch
    import omni_flow_data_flow_v2_native as native
    from .state_checkpoint import _linear_checkpoint_entries

    def planes(view):
        namespace = getattr(view, 'namespace', None)
        if namespace is not None and not getattr(view, 'accepted_state_materialization', False):
            return []
        qualify = (lambda name: f'{namespace}.{name}') if namespace is not None else (lambda name: name)
        result = []
        pool = getattr(view.model_runner.req_to_token_pool, 'mamba_pool', None)
        if pool is not None:
            group = pool.external_state_resource_group
            result.extend((qualify(name), group, None, tensor)
                          for name, tensor in _linear_checkpoint_entries(pool).items())
        result.extend((qualify(name), entry['group'],
                       (entry['window'], entry['page_size']), entry['tensor'])
                      for name, entry in _windows(view).items())
        for auxiliary in (getattr(view, '_native_draft_views', ()) if include_auxiliary else ()):
            if getattr(auxiliary, 'accepted_state_materialization', False):
                result.extend(planes(auxiliary))
        return result

    device = torch.device(cache.run_device)
    from omni_flow.compute_flow.utils.device import resolve_stream_ptr
    stream = resolve_stream_ptr(device=device) if device.type != 'cpu' else None
    layout = native.NativeNumericalLayout(planes(cache), stream)
    if include_auxiliary:
        cache._native_numerical_layout = layout
    return layout


def schema(cache):
    from omni_flow.data_flow.client.resources import _spec
    from .state_checkpoint import linear_checkpoint_schema
    pool = getattr(cache.model_runner.req_to_token_pool, 'mamba_pool', None)
    result = linear_checkpoint_schema(pool) if pool is not None else {}
    for name, entry in _windows(cache).items():
        tensor, window = entry['tensor'], entry['window']
        if name in result or type(window) is not int or window <= 0:
            raise ValueError('invalid window checkpoint field')
        result[name] = _spec((window, *tensor.shape[1:]), tensor.dtype)
    namespace = getattr(cache, 'namespace', None)
    if namespace is not None:
        result = {f'{namespace}.{name}': value for name, value in result.items()}
    for view in getattr(cache, '_native_draft_views', ()):
        if getattr(view, 'accepted_state_materialization', False):
            auxiliary = schema(view)
            if result.keys() & auxiliary.keys():
                raise ValueError('auxiliary checkpoint namespace collides with target')
            result.update(auxiliary)
    return result


def partitions(cache):
    """Backend-declared semantic slices, including independently owned auxiliaries."""
    from omni_flow.compute_flow.llm.distributed_hybrid_layout import (
        should_publish_component_kind,
    )
    pool = getattr(cache.model_runner.req_to_token_pool, 'mamba_pool', None)
    result = {}
    strategy = getattr(cache, '_parallel_strategy', None)
    linear_is_owner = should_publish_component_kind(strategy, 'linear_state')
    if pool is not None:
        from .state_checkpoint import linear_checkpoint_schema
        for name in linear_checkpoint_schema(pool):
            _, _, kind, ordinal = name.split('.')
            partition = getattr(pool, 'external_checkpoint_partitions', {}).get((kind, int(ordinal)))
            if partition is not None:
                part = dict(partition)
                if not linear_is_owner:
                    part['replicated'] = True
                result[name] = part
    swa_is_owner = should_publish_component_kind(strategy, 'sliding_window')
    for name, entry in _windows(cache).items():
        heads = entry.get('heads')
        total_heads = entry.get('total_heads')
        if (
            isinstance(heads, list)
            and heads
            and type(total_heads) is int
            and total_heads > 0
            and len(heads) == int(entry['tensor'].shape[1])
        ):
            ranges = []
            for head in heads:
                if ranges and ranges[-1]['start'] + ranges[-1]['length'] == head:
                    ranges[-1]['length'] += 1
                else:
                    ranges.append(dict(start=int(head), length=1))
            part = dict(axis=1, full_size=total_heads, ranges=ranges)
            if entry.get('replicated', False) or not swa_is_owner:
                part['replicated'] = True
            result[name] = part
    if hasattr(cache, 'namespace'):
        return {f'{cache.namespace}.{name}': value for name, value in result.items()}
    for view in getattr(cache, '_native_draft_views', ()):
        if getattr(view, 'accepted_state_materialization', False):
            result.update(partitions(view))
    return result


def bind_verifier_layout(cache):
    """Startup-only exact recurrent intermediates; pool resize must rebind."""
    import torch
    import omni_flow_data_flow_v2_native as native
    from .state_checkpoint import linear_checkpoint_schema
    pool = getattr(cache.model_runner.req_to_token_pool, 'mamba_pool', None)
    if pool is None:
        return None
    declared = linear_checkpoint_schema(pool)
    state = pool.mamba_cache
    temporal = state.intermediate_ssm
    convolution = state.intermediate_conv_window
    if temporal is None or convolution is None:
        raise ValueError('verify checkpoint requires actual materialized intermediate states')
    planes = []
    covered = set()
    for index, layer in enumerate(pool.mamba_layer_ids):
        name = f'layer.{layer}.temporal.0'
        if name in declared:
            planes.append((name, temporal[index]))
            covered.add(name)
        for ordinal, tensor in enumerate(convolution):
            name = f'layer.{layer}.conv.{ordinal}'
            if name in declared:
                planes.append((name, tensor[index]))
                covered.add(name)
    occurrences = {}
    sibling_fields = set()
    for sibling in getattr(pool, '_slot_siblings', ()):
        iter_transfer = getattr(sibling, 'iter_transfer_state_entries', None)
        if callable(iter_transfer):
            sibling_occ = {}
            for field, _tensor, _, layer_id in iter_transfer():
                key = (layer_id, field)
                ordinal = sibling_occ.get(key, 0)
                sibling_occ[key] = ordinal + 1
                sibling_fields.add(f'layer.{layer_id}.{field}.{ordinal}')
        iter_verify = getattr(sibling, 'iter_verify_intermediate_entries', None)
        if callable(iter_verify):
            for field, tensor, layer_id in iter_verify():
                key = (layer_id, field)
                ordinal = occurrences.get(key, 0)
                occurrences[key] = ordinal + 1
                name = f'layer.{layer_id}.{field}.{ordinal}'
                if name in declared:
                    planes.append((name, tensor))
                    covered.add(name)
    # Core Mamba/GDN fields must always be covered by per-step verifier
    # intermediates; slot-indexed siblings that expose per-step intermediates
    # are included above, while ring siblings without per-step intermediates
    # remain supplied by target_layout.sources() during commit_verified_owned.
    core_declared = set(declared) - sibling_fields
    if not core_declared.issubset(covered):
        raise ValueError('verifier intermediates must cover all declared recurrent fields')
    device = torch.device(cache.run_device)
    from omni_flow.compute_flow.utils.device import resolve_stream_ptr
    stream = resolve_stream_ptr(device=device) if device.type != 'cpu' else None
    return native.NativeVerifierLayout(planes, reserved_tail_rows=1, stream=stream)
