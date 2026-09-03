from types import SimpleNamespace

import pytest
import torch

from omni_flow.examples.cosmos3.role_impl.action_decoder import (
    Cosmos3ActionDecoderHook,
)
from omni_flow.examples.cosmos3.role_impl.action_encoder import (
    Cosmos3ActionEncoderHook,
)


def _encoder():
    return Cosmos3ActionEncoderHook(
        "unused", device=torch.device("cpu"), dtype=torch.float32
    )


def test_cosmos_action_encoder_padding_domain_and_batching():
    hook = _encoder()
    first = hook.prepare(
        [[1, 2], [3, 4]],
        {"diffusion_params": '{"domain_name":"umi","action_chunk_size":2}'},
    )
    second = hook.prepare([[5, 6]], {"diffusion_params": {"domain_name": "av"}})
    batch = hook.collate([first, second])
    assert batch.tensors["actions"].shape == (2, 2, 64)
    assert batch.tensors["action_domain_id"].tolist() == [6, 1]
    result = hook.split(hook.forward(batch), batch)
    assert [item.token_count for item in result] == [2, 1]
    assert result[0].auxiliary["raw_action_dim"].item() == 2


def test_cosmos_action_encoder_validates_chunk_and_domain():
    hook = _encoder()
    with pytest.raises(ValueError, match="length"):
        hook.prepare(
            [[1, 2]],
            {"diffusion_params": {"domain_name": "umi", "action_chunk_size": 2}},
        )
    with pytest.raises(ValueError, match="unknown Cosmos3 domain"):
        hook.prepare([[1]], {"diffusion_params": {"domain_name": "missing"}})


def test_cosmos_action_decoder_crops_model_padding():
    role = SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)
    hook = Cosmos3ActionDecoderHook(config={}, role=role)
    request = hook.normalize_request(
        None,
        {
            "action_payload": torch.arange(128, dtype=torch.float32).reshape(2, 64),
            "decode_context": '{"raw_action_dim":8,"domain_name":"droid_lerobot"}',
        },
    )
    batch = hook.collate([request])
    output = hook.decode_batch(batch)
    result = hook.split(output, batch)
    assert result[0].actions.shape == (2, 8)
    assert result[0].metadata["domain"] == "droid_lerobot"
