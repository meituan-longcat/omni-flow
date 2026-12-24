"""Explicit synchronous compute for accepted auxiliary recurrent states.

All tensors are borrowed views of caller-owned native state/workspace grants.
The caller holds those grants and the compute stream until the last capture
physically completes. No allocator, worker, IO queue or lifecycle lives here.
"""
from dataclasses import dataclass
import inspect


@dataclass(frozen=True)
class AcceptedStateCompute:
    """A compute adapter's explicit stepwise state materialization capability.

    ``step`` processes exactly one accepted input plus its target hidden state
    and mutates the registered resident state. It must run the real model's
    computation synchronously on the caller's stream. Its returned compute
    output can seed the next draft round. ``capture`` is called after each step
    and must join its native copy before returning, before any state overwrite.
    """
    step: object

    def __post_init__(self):
        if not callable(self.step) or inspect.iscoroutinefunction(self.step):
            raise TypeError('accepted-state step must be synchronous compute')


def _validate_state_views(resident, workspace):
    if not resident or resident.keys() != workspace.keys():
        raise ValueError('accepted-state workspace must cover every resident field')
    ranges = []
    for name, tensor in resident.items():
        saved = workspace[name]
        if (saved.shape != tensor.shape or saved.dtype != tensor.dtype or saved.device != tensor.device):
            raise ValueError('accepted-state workspace differs from the resident layout')
        # Materialization copies operate on independent dense state fields.
        # Reject overlapping field/workspace views before modifying any field.
        for view in (tensor, saved):
            if not view.is_contiguous() or view.numel() == 0:
                raise ValueError('accepted-state compute requires nonempty contiguous field views')
            begin = view.data_ptr()
            end = begin + view.numel() * view.element_size()
            if any(device == view.device and begin < right and left < end
                   for device, left, right in ranges):
                raise ValueError('accepted-state resident and workspace fields must not alias')
            ranges.append((view.device, begin, end))


def save_accepted_state_base(resident, workspace):
    """Explicit compute phase before speculative writes, using native scratch."""
    _validate_state_views(resident, workspace)
    for name, tensor in resident.items():
        workspace[name].copy_(tensor)


def materialize_accepted_state(capability, *, resident, workspace, base_end,
                               inputs, target_hidden_states, accepted_count, capture):
    """Recompute the accepted branch from the saved base and capture each end.

    Unlike speculative scratch, every exposed endpoint is an actual completed
    recurrence over the accepted input prefix. No rejected/padding row is run.
    ``inputs`` and ``target_hidden_states`` must already be gathered along the
    verifier's accepted path (including the newly selected bonus input when the
    auxiliary declares one-token content lookahead). The engine adapter owns
    that semantic conversion; an acceptance count alone cannot establish it.
    """
    if not isinstance(capability, AcceptedStateCompute):
        raise TypeError('auxiliary runner requires an explicit accepted-state compute capability')
    if type(base_end) is not int or base_end < 0:
        raise ValueError('accepted-state base endpoint must be nonnegative')
    if (type(accepted_count) is not int or accepted_count <= 0
            or len(inputs) < accepted_count or len(target_hidden_states) < accepted_count):
        raise ValueError('accepted-state inputs do not cover the accepted path')
    if not callable(capture) or inspect.iscoroutinefunction(capture):
        raise TypeError('accepted-state capture must synchronously join its native copy')
    _validate_state_views(resident, workspace)
    for name, tensor in resident.items():
        tensor.copy_(workspace[name])
    result = None
    for index in range(accepted_count):
        result = capability.step(inputs[index:index + 1], target_hidden_states[index:index + 1])
        if inspect.isawaitable(result):
            if inspect.iscoroutine(result):
                result.close()
            raise TypeError('accepted-state compute returned asynchronous work')
        completion = capture(base_end + index + 1, resident)
        if inspect.isawaitable(completion):
            if inspect.iscoroutine(completion):
                completion.close()
            raise TypeError('accepted-state capture must join before the next recurrence step')
    return result
