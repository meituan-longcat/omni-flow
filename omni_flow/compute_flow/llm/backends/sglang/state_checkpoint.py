"""Borrow committed slot views; MM must own copies, fences and publication.

Call after the backend commits accepted tokens to the slot. Keep that slot
owned until the native copy receipt succeeds; creating these views is no fence.
"""
from dataclasses import fields


def _linear_checkpoint_entries(pool):
    from sglang.srt.mem_cache.memory_pool import MambaPool

    if not isinstance(pool, MambaPool):
        raise TypeError('linear checkpoint requires a native MambaPool')
    state = pool.mamba_cache
    if any(field.name.startswith('replayssm_') and getattr(state, field.name) is not None
           for field in fields(state)):
        raise ValueError('replay state requires materialization before checkpoint capture')
    result, occurrences = {}, {}
    for field, tensor, _, layer_id in pool._iter_transfer_state_entries():
        if tensor.ndim < 1 or tensor.shape[0] <= pool.size:
            raise ValueError('checkpoint state does not cover the declared slots')
        key = (layer_id, field)
        ordinal = occurrences.get(key, 0)
        occurrences[key] = ordinal + 1
        planes = pool.checkpoint_state_layers.get(field)
        if planes is not None and layer_id not in planes[ordinal]:
            continue
        result[f'layer.{layer_id}.{field}.{ordinal}'] = tensor
    if not result:
        raise ValueError('checkpoint has no transferable state')
    return result


def linear_checkpoint_schema(pool):
    """Startup-only schema of one minimal state, independent of slot capacity.

    Inspect actual transfer tensors without exporting a slot view or copying
    data. Controller admission can consume this serializable field declaration;
    runtime capture rechecks the same schema against its actual source views.
    """
    from omni_flow.data_flow.client.resources import _spec
    return {name: _spec(tensor.shape[1:], tensor.dtype)
            for name, tensor in _linear_checkpoint_entries(pool).items()}


def checkpoint_output_plan(workers, participants):
    """Project immutable startup schemas onto this request's ordered workers."""
    from omni_flow.data_flow.client.resources import _FROM_NATIVE
    by_id = {row['participant']: row for row in workers}
    if len(by_id) != len(workers) or len(set(participants)) != len(participants):
        raise ValueError('checkpoint workers must be distinct')
    if not participants or any(member not in by_id for member in participants):
        raise ValueError('checkpoint request worker coverage is incomplete')
    fields, producers, names = [], {}, []
    field_lookahead = {}
    field_contiguous_bytes = {}
    field_partitions = {}
    for rank, participant in enumerate(participants):
        local = {}
        schema = by_id[participant].get('state_checkpoint_fields', {})
        lookahead = by_id[participant].get('state_checkpoint_field_lookahead', {})
        contiguous = by_id[participant].get('state_checkpoint_field_contiguous_bytes', {})
        partitions = by_id[participant].get('state_checkpoint_field_partitions', {})
        if set(partitions) - set(schema):
            raise ValueError('checkpoint partitions reference unknown fields')
        if set(contiguous) - set(schema):
            raise ValueError('checkpoint contiguous units reference unknown fields')
        if set(lookahead) - set(schema) or any(type(value) is not int or value < 0 or value > 1_048_576 for value in lookahead.values()):
            raise ValueError('invalid checkpoint field lookahead')
        for name, spec in schema.items():
            shape = spec['shape']
            if (not isinstance(name, str) or not name or len(name) > 128
                    or spec['dtype'] not in _FROM_NATIVE or not shape
                    or any(type(size) is not int or size <= 0 for size in shape)):
                raise ValueError('invalid checkpoint startup field schema')
            output = f'checkpoint:{rank}:{name}'
            fields.append((output, _FROM_NATIVE[spec['dtype']], tuple(shape)))
            producers[output] = (rank,)
            local[output] = name
            field_lookahead[output] = lookahead.get(name, 0)
            if name in partitions:
                field_partitions[output] = partitions[name]
            if name in contiguous:
                import torch
                from math import prod
                unit = contiguous[name]
                element = torch.empty((), dtype=_FROM_NATIVE[spec['dtype']]).element_size()
                if type(unit) is not int or unit <= 0 or unit % element or prod(shape) * element % unit:
                    raise ValueError('invalid checkpoint contiguous unit')
                field_contiguous_bytes[output] = unit
        if schema:
            import torch
            output = f'checkpoint:{rank}:__endpoint__'
            fields.append((output, torch.int64, (2,)))
            producers[output] = (rank,)
            local[output] = '__endpoint__'
        names.append(local)
    return dict(fields=fields, producers=producers, names_by_rank=names, field_lookahead=field_lookahead,
                field_contiguous_bytes=field_contiguous_bytes, field_partitions=field_partitions)
