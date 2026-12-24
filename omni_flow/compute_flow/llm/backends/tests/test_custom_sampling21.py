from types import SimpleNamespace as NS
import pytest
import torch
from sglang.srt.integration.request_runtime import sample_generation


def test_token_sampler_abi_stays_tensor_only():
    tokens = torch.tensor([1, 2])
    runner = NS(model=NS(), sample=lambda logits, batch: tokens)
    assert sample_generation(runner, object(), object()) == (tokens, None)


def test_request_cache_sampling_requires_original_native_invocation_and_sampler():
    tokens = torch.tensor([1, 2])
    runner = NS(model=NS(), sample=lambda logits, batch: tokens, request_cache=NS())
    with pytest.raises(RuntimeError, match="original numerical invocation"):
        sample_generation(runner, object(), object())
    invocation = object()
    batch = NS(_omni_numerical_invocation=invocation)
    with pytest.raises(RuntimeError, match="original numerical invocation"):
        sample_generation(runner, object(), batch)
    seen = []
    runner._omni_numerical_sampler = NS(
        run=lambda inv, logits, b: seen.append((inv, logits, b)) or (tokens, {'audio': tokens})
    )
    logits = object()
    ids, tensors = sample_generation(runner, logits, batch)
    assert ids is tokens and tensors == {'audio': tokens}
    assert seen == [(invocation, logits, batch)]
