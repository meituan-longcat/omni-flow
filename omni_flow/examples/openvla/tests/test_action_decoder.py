from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from omni_flow.examples.openvla.role_impl.action_decoder import (
    OpenVLAActionDecoderHook,
)
from omni_flow.examples.openvla.role_impl.action_decoder_oft import _unnormalize


def test_vanilla_decoder_uses_shared_masked_quantile_transform():
    role = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float64)
    hook = OpenVLAActionDecoderHook(config={}, role=role)
    request = hook.normalize_request(
        None,
        {
            "action_payload": [99, 98],
            "decode_context": json.dumps(
                {
                    "action_dim": 2,
                    "vocab_size": 100,
                    "n_action_bins": 4,
                    "unnorm_key": "bridge_orig",
                    "action_stats": {
                        "q01": [0.0, 10.0],
                        "q99": [2.0, 20.0],
                        "mask": [True, False],
                    },
                }
            ),
        },
    )

    batch = hook.collate([request])
    result = hook.split(hook.decode_batch(batch), batch)[0]

    assert result.actions.dtype == torch.float64
    torch.testing.assert_close(
        result.actions,
        torch.tensor([[1.0 / 3.0, 0.0]], dtype=torch.float64),
    )


def test_vanilla_decoder_runs_a_real_two_request_batch():
    role = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float64)
    hook = OpenVLAActionDecoderHook(config={}, role=role)
    context = {
        "action_dim": 2,
        "vocab_size": 100,
        "n_action_bins": 4,
        "unnorm_key": "bridge_orig",
        "action_stats": {"q01": [0.0, 0.0], "q99": [2.0, 2.0]},
    }
    requests = [
        hook.normalize_request(None, {
            "action_payload": tokens,
            "decode_context": context,
        })
        for tokens in ([99, 98], [98, 99])
    ]
    batch = hook.collate(requests)
    assert batch.tensors["tokens"].shape == (2, 2)
    results = hook.split(hook.decode_batch(batch), batch)
    assert len(results) == 2
    assert not torch.equal(results[0].actions, results[1].actions)


def test_oft_decoder_retains_reference_span_epsilon_and_alias():
    actions = torch.zeros((1, 1), dtype=torch.float64)

    result = _unnormalize(
        actions,
        {
            "normalization_mode": "bounds_q99",
            "action_stats": {"q01": [0.0], "q99": [2.0]},
        },
    )

    assert result.dtype == actions.dtype
    assert result.item() == pytest.approx(1.0 + 0.5e-8, abs=1e-14)
