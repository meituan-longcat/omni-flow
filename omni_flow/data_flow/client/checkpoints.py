"""Tensor/schema adaptation for native sequence checkpoint storage.

The daemon owns retention, source leases, allocation, transfer, publication and
cleanup. These helpers only project backend tensors and await native operations.
"""
import json

from omni_flow.data_flow.client.resources import _DTYPES
from omni_flow.utils.native_runtime.asyncio import call_native


def register_storage(manager, declaration, *, pages, arena=None):
    if type(pages) is not int or pages <= 0:
        raise ValueError('sequence_checkpoint_storage_pages must be a positive integer')
    fields = {name: (dtype, shape) for name, dtype, shape in declaration['fields']}
    columns = []
    for rank, names in enumerate(declaration['names_by_rank']):
        for output, name in names.items():
            if name == '__endpoint__':
                continue
            dtype, shape = fields[output]
            columns.append(dict(key=dict(field=name, rank=rank), dtype={'float8_e4m3fn': 'f8_e4m3fn', 'float8_e5m2': 'f8_e5m2'}.get(_DTYPES[dtype], _DTYPES[dtype]), shape=list(shape)))
            partition = declaration.get('field_partitions', {}).get(output)
            if partition is not None:
                columns[-1]['partition'] = partition
            unit = declaration.get('field_contiguous_bytes', {}).get(output)
            if unit is not None and arena is not None:
                if type(unit) is not int or unit <= 0:
                    raise ValueError('invalid checkpoint contiguous unit')
                columns[-1]['contiguous_bytes'] = unit
            lookahead = declaration.get('field_lookahead', {}).get(output, 0)
            if type(lookahead) is not int or not 0 <= lookahead <= 1_048_576:
                raise ValueError('invalid checkpoint field lookahead')
            if lookahead:
                columns[-1]['lookahead'] = lookahead
    if not columns:
        return None
    parameter = manager.parameter_name('sequence_checkpoint')
    schema = dict(parameter=parameter, revision=manager.revision, pages=pages, fields=columns,
        tiers=manager._parameter_tiers(parameter),
        watermark_enabled=manager.config.get('watermark_enabled', True),
        watermark_batch_pages=manager.config.get('watermark_batch_pages', 32))
    if arena is not None:
        if not isinstance(arena, dict):
            raise TypeError('sequence_checkpoint_storage_arena must be an object')
        schema['arena'] = dict(arena)
    request = manager.begin_request('native-checkpoint-schema')
    try:
        return json.loads(manager._native_client.register_checkpoint_storage(request, json.dumps(schema)))
    finally:
        manager.finish_request('native-checkpoint-schema')


async def finish_capture_buffers(manager, request, session, tensors, declaration):
    """Join every rank's original producer before reading completion headers."""
    import omni_flow_data_flow_v2_native as native
    # Each rank's fields share one original output allocation.
    names = [next(iter(names)) for names in declaration['names_by_rank'] if names]
    from omni_flow.data_flow.client.resources import DataFlowV2Resources
    from omni_flow.utils.native_runtime.hook_adapters import is_default_hook, explicit_async_adapter
    callback = explicit_async_adapter(manager, DataFlowV2Resources, "finish_output")
    if callback is None:
        raise TypeError("checkpoint completion requires an explicit async finish_output override")
    if is_default_hook(callback, DataFlowV2Resources.finish_output_async):
        await call_native(manager._resources.finish_outputs_async, native.NativeCompletionPort,
            request=manager._resource_request(request, session), names=names)
    else:
        from omni_flow.utils.native_runtime.calls import native_callback_call, run_async
        def steps():
            yield native_callback_call(native, "complete_callbacks", callback=callback,
                arguments=[(name, request, 'cpu', session) for name in names], async_callbacks=True)
        await run_async(steps(), native)


def capture_sources(tensors, declaration, storage, *, end, row):
    """Require the same physically written endpoint on every participating rank."""
    selected = {}
    for rank, names in enumerate(declaration['names_by_rank']):
        if not names:
            continue
        headers = [output for output, name in names.items() if name == '__endpoint__']
        if len(headers) != 1 or tensors[headers[0]][row].tolist() != [end, row]:
            raise ValueError('checkpoint rank lacks the exact completed endpoint')
        for output, name in names.items():
            if name != '__endpoint__':
                selected[(rank, name)] = tensors[output][row]
    expected = [(field['key']['rank'], field['key']['field']) for field in storage['fields']]
    if set(selected) != set(expected):
        raise ValueError('checkpoint capture does not cover the registered restore schema')
    return [(selected[key], None) for key in expected]


async def submit_publication(manager, request, session, storage, *, writes, policy,
                             accepted_end, hash_ids, expected, predecessor=None):
    import omni_flow_data_flow_v2_native as native
    numeric = manager._resource_request(request, session)
    publication = dict(parameter=storage['parameter'], name=session, chain=storage['chain'],
        writes=writes, policy=policy, accepted_end=accepted_end,
        hash_ids=[str(value) for value in hash_ids], expected=expected, predecessor=predecessor)
    return json.loads(await call_native(manager._native_client.submit_checkpoint_publication_async,
        native.NativeCompletionPort, request=numeric, publication_json=json.dumps(publication)))


async def wait_publication(manager, request, session, submission):
    import omni_flow_data_flow_v2_native as native
    return json.loads(await call_native(manager._native_client.wait_checkpoint_publication_async,
        native.NativeCompletionPort, request=manager._resource_request(request, session),
        operation=submission['operation']))


def queue_capture(manager, request, session, storage, sources, *, end, stride, hash_ids):
    """Submit immutable completed sources to the existing native publication lane."""
    provider = manager.sequence_provider
    dependency_end = end + max((field.get('lookahead', 0) for field in storage['fields']), default=0)
    publication = dict(parameter=storage['parameter'], name=session, chain=storage['chain'],
        writes=[], policy=dict(kind='interval_checkpoints', stride=stride or (2**64 - 1), save_terminal=True),
        accepted_end=end, hash_ids=[str(value) for value in hash_ids[:dependency_end]], expected=None, predecessor=None)
    future = provider._native_publications.publish_checkpoint(
        str(request), session, manager._native_client, manager._resource_request(request, session),
        json.dumps(storage['fields']), json.dumps(publication), sources)
    provider._track_future((str(request), session), future)
    return future


async def staging_command(manager, descriptor=None, **command):
    """Thin adapter to the original native request's row-borrowing contract."""
    import omni_flow_data_flow_v2_native as native
    if descriptor is not None:
        command.update(owner=descriptor['owner'], request=descriptor['request'], stream=descriptor['stream'])
    return json.loads(await call_native(manager._native_client.checkpoint_staging_async,
        native.NativeCompletionPort, command_json=json.dumps(command)))


def source_segments(field, byte_offset, byte_count):
    """Project a logical field window onto its acquired physical segments.

    SWA restore may target several ring slices; each slice keeps its logical
    byte offset even when a storage block cuts through that slice. Native copy
    validates all bounds and aliases before writing any destination.
    """
    if any(type(value) is not int or value < 0 for value in (byte_offset, byte_count)):
        raise ValueError('invalid checkpoint source window')
    if byte_count == 0 or byte_offset + byte_count > field['bytes']:
        raise ValueError('checkpoint source window exceeds payload')
    segments = field.get('segments')
    if segments is None:
        segments = [dict(index=field['index'], offset=field['offset'], bytes=field['bytes'])]
    result, position = [], 0
    stop = byte_offset + byte_count
    for segment in segments:
        index, offset, size = (segment[key] for key in ('index', 'offset', 'bytes'))
        if any(type(value) is not int or value < 0 for value in (index, offset, size)) or size == 0:
            raise ValueError('invalid checkpoint source segment')
        left, right = max(position, byte_offset), min(position + size, stop)
        if left < right:
            result.append((index, offset + left - position, right - left))
        position += size
    if position != field['bytes'] or sum(item[2] for item in result) != byte_count:
        raise ValueError('checkpoint segments do not cover payload')
    return result
