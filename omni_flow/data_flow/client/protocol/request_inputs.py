"""Copy current and already materialized pinned history rows into model inputs."""

import torch

from omni_flow.compute_flow.utils.request_inputs import input_segments, ZeroInput
def copy_pinned_input_tensors(
    memory_manager, *, pinned_fields, inputs, input_start_len,
    destinations, start, length, session_id, req_id,
):
    missing = []
    for name, destination in destinations.items():
        if len(destination) != length:
            raise ValueError(f"input destination {name!r} has the wrong row count")
        for left, right, direct in input_segments(
            inputs, input_start_len, name, start, length, defer_zeros=True,
        ):
            target = destination[left - start:right - start]
            if direct is None:
                missing.append((name, left, right, target))
                continue
            if isinstance(direct, ZeroInput):
                direct.copy_to(target)
                continue
            source = direct if isinstance(direct, torch.Tensor) else torch.as_tensor(direct)
            if source.numel() != target.numel():
                raise ValueError(f"input field {name!r} has an incompatible shape")
            target.copy_(source.reshape(target.shape))

    if not missing:
        return
    # Host grants are single-attach capabilities.  The assembler materializes
    # these fields while its lease is live; no second attach or session rematch
    # is permitted here after SGLang has begun its forward.
    views = pinned_fields or {}
    names = {name for name, _, _, _ in missing}
    absent = names.difference(views)
    if absent:
        raise RuntimeError(f"materialized history snapshot lacks fields: {sorted(absent)}")
    for name, left, right, target in missing:
        source = views[name][left:right]
        if len(source) != right - left or source.numel() != target.numel():
            raise RuntimeError(
                f"pinned history field {name!r} does not cover [{left}, {right})"
            )
        target.copy_(source.reshape(target.shape))
