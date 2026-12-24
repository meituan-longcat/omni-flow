"""Copy an absolute input range, preferring current rows over CPU history."""

from omni_flow.compute_flow.utils.resource_program import resource_program
from omni_flow.utils.native_runtime.calls import adapter_call

import torch
from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class ZeroInput:
    """A current-input hole to fill at its destination, without a host tensor."""

    shape: tuple

    def copy_to(self, target):
        if target.numel() != prod(self.shape):
            raise ValueError("zero input has an incompatible destination shape")
        target.zero_()

def input_segments(inputs, input_start_len, name, start, length, *, skip_omitted=False, defer_zeros=False):
    """Slice compute views using logical offsets; never concatenate history.

    Segmented values declare zero-default holes inside their logical extent.
    History overlays use skip_omitted to leave destination holes untouched.
    Missing values/outside extents remain None, so genuine missing history
    still fails instead of being silently replaced by zeros.
    Destination-aware consumers can defer zero filling; history omissions
    still take precedence and produce no writes.
    """
    if start < 0 or length < 0 or input_start_len < 0:
        raise ValueError("request input range must be non-negative")
    value = inputs.get(name)
    end = start + length
    cuts = {start, end}
    segmented = isinstance(value, dict) and "segments" in value
    if segmented:
        rows = value["rows"]
        if type(rows) is not int or rows < 0:
            raise ValueError("segmented input requires nonnegative logical rows")
        segments = []
        previous = 0
        for item in sorted(value["segments"], key=lambda item: item["offset"]):
            offset, tensor = item["offset"], item["tensor"]
            if type(offset) is not int or offset < previous or offset + len(tensor) > rows:
                raise ValueError("overlapping or out-of-range input segments")
            previous = offset + len(tensor)
            segments.append((input_start_len + offset, tensor))
        bounds = [input_start_len, input_start_len + rows]
        bounds.extend(bound for offset, tensor in segments for bound in (offset, offset + len(tensor)))
        cuts.update(bound for bound in bounds if start < bound < end)
    else:
        rows = len(value) if value is not None else 0
        segments = [(input_start_len, value)] if value is not None else []
        cuts.update(bound for bound in (input_start_len, input_start_len + rows) if start < bound < end)
    bounds = sorted(cuts)
    for left, right in zip(bounds, bounds[1:]):
        direct = next((tensor[left-offset:right-offset] for offset, tensor in segments
                       if offset <= left and right <= offset + len(tensor)), None)
        if direct is None and segmented and input_start_len <= left and right <= input_start_len + rows:
            if skip_omitted:
                continue
            shape = (right-left, *value["post_shape"])
            if defer_zeros:
                direct = ZeroInput(shape)
            else:
                dtype = getattr(torch, value["dtype"].removeprefix("torch."))
                direct = torch.zeros(shape, dtype=dtype)
        yield left, right, direct


@resource_program
def materialize_condition_inputs(
    memory_manager, *, values, field_map, end, device, session_id, req_id,
):
    """Resolve condition tensors and metadata strictly from direct graph inputs."""
    del memory_manager, session_id, req_id
    start = int(values.get("input_start_len", 0))
    if start != 0:
        raise ValueError("direct condition materialization requires input_start_len == 0")
    result = {}
    for _history_name, input_name in field_map.items():
        current = values.get(input_name)
        if current is None:
            raise ValueError(f"condition input {input_name!r} is missing from direct graph inputs")
        if isinstance(current, dict) and "segments" in current:
            if current["rows"] != end:
                raise ValueError(f"condition input {input_name!r} must cover [0, {end})")
            dtype = getattr(torch, current["dtype"].removeprefix("torch."))
            target = torch.empty((end, *current["post_shape"]), dtype=dtype, device=device)
            for left, right, tensor in input_segments(
                {input_name: current}, 0, input_name, 0, end, defer_zeros=True,
            ):
                if isinstance(tensor, ZeroInput):
                    tensor.copy_to(target[left:right])
                else:
                    target[left:right].copy_(tensor)
            result[input_name] = target
        else:
            tensor = current if isinstance(current, torch.Tensor) else torch.as_tensor(current)
            if tensor.ndim == 0 or len(tensor) != end:
                raise ValueError(f"condition input {input_name!r} must cover [0, {end})")
            result[input_name] = tensor.to(device=device).clone()
    raw_meta = values.get("history_extra_metadata")
    if isinstance(raw_meta, str):
        import json
        raw_meta = json.loads(raw_meta)
    result["history_extra_metadata"] = dict(raw_meta) if isinstance(raw_meta, dict) else {}
    if False:
        yield  # keep generator contract for @resource_program
    return result


materialize_condition_inputs_async = materialize_condition_inputs.asynchronous


def overlay_generated_input_mask(mask, metadata, *, history_offset, buffer_offset, length, sample_embedding=True):
    """Select declared sample embeddings, or native lookup, for generated rows.

    Input-only embeddings have no payload for generated rows, even if the
    sampled ID equals a modality pad ID. Such rows must use native lookup.

    Native history owns/coalesces/clips these logical intervals. The consumer
    only projects them into its current scheduled chunk; page presence is not
    evidence that a row contains a sampled embedding.
    """
    end = history_offset + length
    for start, stop in metadata.get("history_output_ranges", ()):
        left, right = max(start, history_offset), min(stop, end)
        if left < right:
            begin = buffer_offset + left - history_offset
            mask[begin:begin + right-left].fill_(sample_embedding)
