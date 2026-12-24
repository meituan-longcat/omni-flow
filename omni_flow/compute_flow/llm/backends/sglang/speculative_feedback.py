"""Explicit token/position-local typed compute for speculative verification.

This contract cannot represent feedback depending on a previous hidden state or
custom token sampling. Native request output grants retain all IO ownership.
"""
from dataclasses import dataclass
import inspect


@dataclass(frozen=True)
class TokenLocalFeedback:
    """Both callbacks receive flat tokens/absolute positions and return fields.

    Inputs may omit schema-defaulted fields. Outputs must satisfy the original
    declared output schema. The draft consumes target hidden states and tokens;
    it has no independent typed-input dependency under this capability.
    """
    inputs: object
    outputs: object

    def __post_init__(self):
        for callback in (self.inputs, self.outputs):
            if not callable(callback) or inspect.iscoroutinefunction(callback):
                raise TypeError('token-local feedback callbacks must be synchronous compute')


def _call(callback, tokens, positions):
    if tokens.ndim != 1 or positions.shape != tokens.shape:
        raise ValueError('token-local feedback requires aligned flat token/position rows')
    value = callback(tokens.clone(), positions.clone())
    if inspect.isawaitable(value):
        if inspect.iscoroutine(value): value.close()
        raise TypeError('token-local feedback callback returned asynchronous work')
    if not isinstance(value, dict):
        raise TypeError('token-local feedback callback must return a field mapping')
    return value


def candidate_inputs(cache, forward):
    import torch
    contract = cache.speculative_feedback_contract
    values = _call(contract.inputs, forward.input_ids, forward.positions)
    specs = {spec.name: spec for spec in cache.input_tensor_specs}
    if values.keys() - specs.keys():
        raise ValueError('candidate feedback contains undeclared input fields')
    result = {}
    for name, spec in specs.items():
        value = values.get(name)
        shape = (len(forward.input_ids), spec.dim)
        if value is None:
            value = torch.full(shape, spec.fill_value, dtype=spec.dtype, device=forward.input_ids.device)
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                or value.dtype != spec.dtype or value.device != forward.input_ids.device):
            raise ValueError('candidate feedback differs from its declared layout')
        result[name] = value
    forward.request_cache_input = result
    return result


def write_accepted_feedback(cache, batch, result, bases=None):
    """Fixed accepted numerical boundary; native code owns ranges and IO."""
    if not batch.reqs:
        return
    invocation = getattr(result, '_omni_numerical_invocation', None)
    if invocation is None:
        invocation = getattr(batch, '_omni_numerical_invocation', None)
    if invocation is None:
        raise RuntimeError('accepted feedback requires its original numerical invocation')
    sampler = getattr(cache.model_runner, '_omni_numerical_sampler', None)
    if sampler is None:
        raise RuntimeError('accepted feedback has no startup-bound numerical sampler')
    result.output_tensor_dict = sampler.run_accepted(
        invocation, result.next_token_ids, result.speculative_num_draft_tokens)
