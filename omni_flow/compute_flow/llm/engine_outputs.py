"""Serving-engine auxiliary outputs in request-owned, preallocated buffers.

Only row descriptors cross engine IPC. The shared output allocation/grant
protocol owns mapping, cancellation and physical drain; this module adds no
resource registry. Each field is append-only and written by the publisher rank.
"""
import inspect
import weakref

import torch

from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_EMBS_KEY,
    SEQUENCE_INPUT_HASH_IDS_KEY,
)

_EMBEDDING_GETTER_TAKES_IDS: "weakref.WeakKeyDictionary[type, bool]" = weakref.WeakKeyDictionary()


def append_output(info, field, value, *, source_start=None):
    state = info["native_auxiliary_outputs"]
    target = state["output_tensors"][field]
    shape = tuple(value.shape)
    rows = value.unsqueeze(0) if value.ndim == target.ndim - 1 else value
    cursor = state["frontiers"].get(field, 0)
    start = cursor if source_start is None else source_start - state.get("origins", {}).get(field, 0)
    end = start + len(rows)
    if (rows.ndim != target.ndim or rows.shape[1:] != target.shape[1:]
            or rows.dtype != target.dtype or end > len(target)):
        raise ValueError(f"engine output {field!r} exceeds its declared layout/budget")
    if start > cursor:
        raise ValueError("engine output has an unwritten gap")
    if end <= cursor:
        return None  # Retraction recompute must not overwrite a published view.
    skip = cursor - start
    if skip:
        rows = rows[skip:]
        shape = tuple(rows.shape)
    start = cursor
    writer = state.get("writers", {}).get(field, 0)
    if state["rank"] == writer:
        # GPU -> CPU copy is blocking: returning is the completed write fence.
        # Other TP participants keep their grants but never write these bytes.
        target[start:end].copy_(rows, non_blocking=False)
    state["frontiers"][field] = end
    return dict(field=field, start=start, end=end, shape=shape)


def resolve_outputs(packets, tensors, field, *, start=0):
    """Resolve completed ranges only; no MM lookup or tensor-data decoding."""
    target = tensors[field]
    result = []
    cursor = start
    for packet in packets:
        start, end = packet["start"], packet["end"]
        shape = tuple(packet["shape"])
        if (packet["field"] != field or type(start) is not int or type(end) is not int
                or start != cursor or not start < end <= len(target)):
            raise ValueError("engine output notification has invalid field/range")
        view = target[start:end]
        if shape != tuple(view.shape) and not (len(view) == 1 and shape == tuple(view.shape[1:])):
            raise ValueError("engine output notification has invalid shape")
        completed = view.reshape(shape)
        completed.__data_flow_v2_completed_rows__ = (target, start, end)
        result.append(completed)
        cursor = end
    return result


def completed_output_window(parts, start, length):
    """Borrow a contiguous, completed range from a prepared output buffer.

    The native completed-output exporter pins the exact range for downstream
    readers. This projection neither closes the writer nor publishes unwritten
    rows. Unmanaged/custom outputs do not have this capability.
    """
    if not parts:
        return None
    spans = [getattr(part, "__data_flow_v2_completed_rows__", None) for part in parts]
    if any(span is None for span in spans):
        return None
    target, begin, cursor = spans[0]
    for owner, left, right in spans[1:]:
        if owner is not target or left != cursor:
            raise ValueError("completed output ranges must be contiguous under one owner")
        cursor = right
    if start < 0 or length < 0 or start + length > cursor - begin:
        raise ValueError("completed output window exceeds published rows")
    view = target[begin + start:begin + start + length]
    view.__data_flow_v2_completed_output__ = True
    return view


async def prepare_outputs(manager, request, session, fields, rows, participants, *, field_producers=None):
    from omni_flow.data_flow.client.forward.stream import prepare_output_tensors_steps
    from omni_flow.utils.native_runtime.calls import run_async
    import omni_flow_data_flow_v2_native as native
    from omni_flow.data_flow.client.forward.stream import PreparedOutputTensors
    allocated = await run_async(prepare_output_tensors_steps(
        manager, request, session,
        [(f"engine_output:{name}", dtype, shape) for name, dtype, shape in fields],
        rows, participants, field_producers=field_producers), native)
    names = {f"engine_output:{name}": name for name, _, _ in fields}
    return PreparedOutputTensors(
        {names[name]: tensor for name, tensor in allocated.items()},
        [{names[name]: field for name, field in rank.items()}
         for rank in allocated.allocations_by_rank])


def complete_standard_sample_outputs(model, tokens, required, provided):
    """Return missing standard fields; preserve all model-authored semantics."""
    missing = (set(required) & {SEQUENCE_INPUT_HASH_IDS_KEY, SEQUENCE_INPUT_EMBS_KEY}) - set(provided)
    if not missing:
        return {}
    if tokens.ndim != 1:
        raise ValueError('standard history outputs require one-dimensional sampled token rows')
    values = {}
    if SEQUENCE_INPUT_HASH_IDS_KEY in missing:
        shape, dtype = required[SEQUENCE_INPUT_HASH_IDS_KEY]
        if shape != (1,) or dtype not in (torch.int32, torch.int64):
            raise ValueError('history hash IDs require an integer scalar row')
        values[SEQUENCE_INPUT_HASH_IDS_KEY] = (tokens.to(dtype) & 0x7fffffff)[:, None]
    if SEQUENCE_INPUT_EMBS_KEY in missing:
        values[SEQUENCE_INPUT_EMBS_KEY] = model_input_embeddings(model, tokens)
    for name, value in values.items():
        shape, dtype = required[name]
        if tuple(value.shape[1:]) != shape or value.dtype != dtype:
            raise ValueError(f'standard history output {name} differs from registered schema')
    return values


def model_input_embeddings(model, input_ids):
    getter = getattr(model, 'get_input_embeddings', None)
    if not callable(getter):
        raise ValueError('model does not expose input embeddings')
    model_cls = type(model)
    use_cache = 'get_input_embeddings' not in getattr(model, '__dict__', ())
    takes_ids = _EMBEDDING_GETTER_TAKES_IDS.get(model_cls) if use_cache else None
    if takes_ids is None:
        signature = inspect.signature(getter)
        try:
            signature.bind()
            takes_ids = False
        except TypeError:
            signature.bind(input_ids)
            takes_ids = True
        if use_cache:
            try:
                _EMBEDDING_GETTER_TAKES_IDS[model_cls] = takes_ids
            except TypeError:
                pass
    if takes_ids:
        return getter(input_ids)
    layer = getter()
    if not callable(layer):
        raise TypeError('zero-argument embedding getter must return a callable layer')
    return layer(input_ids)
