"""Explicit semantic coordinates for recurrent state; owned by OmniFlow SGLang backend."""

from __future__ import annotations


def state_partition(state_shape, shape, *, field, rank, size, replica_stride=None):
    if not 0 <= rank < size:
        raise ValueError("invalid state partition rank")
    if field == "temporal":
        axis = 0
        groups = [getattr(state_shape, "num_heads", 0)]
    else:
        axis = getattr(state_shape, "conv_slice_axis", 0)
        groups = getattr(state_shape, "conv_shard_groups", None)
        if groups is None:
            return None
    if not groups or any(type(n) is not int or n <= 0 for n in groups):
        return None
    if not 0 <= axis < len(shape):
        return None
    total = sum(groups)
    if all(n % size == 0 for n in groups) and total // size == shape[axis]:
        ranges, offset = [], 0
        for width in groups:
            local = width // size
            ranges.append(dict(start=offset + rank * local, length=local))
            offset += width
        return dict(axis=axis, full_size=offset, ranges=ranges)
    if total == shape[axis]:
        result = dict(axis=axis, full_size=total, ranges=[dict(start=0, length=total)])
        if size > 1:
            result["replicated"] = True
        return result
    if total > shape[axis] and shape[axis] > 0 and total % shape[axis] == 0:
        eff_size = total // shape[axis]
        if (
            1 < eff_size < size
            and size % eff_size == 0
            and all(n % eff_size == 0 for n in groups)
        ):
            if replica_stride is not None:
                if type(replica_stride) is not int or replica_stride <= 0:
                    return None
                if replica_stride != eff_size:
                    return None
                eff_rank = rank % eff_size
            else:
                replica_group = size // eff_size
                eff_rank = rank // replica_group
            ranges, offset = [], 0
            for width in groups:
                local = width // eff_size
                ranges.append(dict(start=offset + eff_rank * local, length=local))
                offset += width
            return dict(axis=axis, full_size=offset, ranges=ranges, replicated=True)
    if all(size % n == 0 for n in groups) and shape[axis] == len(groups):
        ranges, offset = [], 0
        for width in groups:
            replica_group = size // width
            if replica_stride is not None and replica_stride == width:
                head_idx = rank % width
            else:
                head_idx = rank // replica_group
            ranges.append(dict(start=offset + head_idx, length=1))
            offset += width
        return dict(axis=axis, full_size=offset, ranges=ranges, replicated=True)
    return None
