"""CPU contract tests for the model-specific Hunyuan VAE encoder hook."""

import torch

from omni_flow.compute_flow.encoder.output import declared_output_device
from omni_flow.compute_flow.encoder.vae_encoder.base import VaeEncoderBatch
from omni_flow.compute_flow.utils.device import DeviceAdapter
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_vae_encoder import (
    HunyuanImage3VaeEncoderHook,
    _PreparedImage,
    _PreparedRequest,
)


def _hook_without_weights():
    hook = object.__new__(HunyuanImage3VaeEncoderHook)
    hook.device = torch.device("cpu")
    hook.device_adapter = DeviceAdapter(hook.device)
    hook.dtype = torch.float32
    hook.latent_channels = 4
    hook.ffactor_spatial = 8
    hook.patch_size = 2
    hook.hidden_size = 16
    hook.sample_mode = "mean"
    hook.encode_fp16 = True
    hook.enable_tiling = False
    hook.patch_embed = type("Patch", (), {"time_embed": None})()
    return hook


def _request(height, width, seed=7):
    return _PreparedRequest(
        (_PreparedImage(torch.zeros(3, height, width), seed),)
    )


def _multi_request(*sizes, seed=7):
    return _PreparedRequest(
        tuple(
            _PreparedImage(torch.zeros(3, height, width), seed)
            for height, width in sizes
        )
    )


def test_hunyuan_collate_forms_real_homogeneous_device_batch():
    hook = _hook_without_weights()

    batch = hook.collate([_request(32, 48), _request(32, 48)])

    assert batch.lengths.tolist() == [1, 1]
    assert tuple(batch.tensors["images"].shape) == (2, 3, 1, 32, 48)
    assert tuple(batch.tensors["noise"].shape) == (2, 4, 1, 4, 6)
    assert batch.metadata["spatial_shapes"] == [(2, 3), (2, 3)]
    assert hook.graph_key(batch) is not None


def test_hunyuan_collate_defers_mixed_resolutions_to_internal_groups():
    hook = _hook_without_weights()

    batch = hook.collate([_request(32, 48), _request(48, 48)])

    assert batch.tensors == {}
    assert batch.metadata["homogeneous"] is False
    assert hook.graph_key(batch) is None


def test_hunyuan_multi_image_noise_advances_within_one_request():
    hook = _hook_without_weights()
    hook.sample_mode = "sample"

    batch = hook.collate([_multi_request((32, 48), (32, 48), seed=17)])

    first, second = batch.tensors["noise"]
    assert first.dtype == torch.float16
    assert not torch.equal(first, second)


def test_hunyuan_noise_stream_is_independent_across_requests():
    hook = _hook_without_weights()
    hook.sample_mode = "sample"

    batch = hook.collate([_request(32, 48, seed=17), _request(32, 48, seed=17)])

    first, second = batch.tensors["noise"]
    assert torch.equal(first, second)


def test_hunyuan_split_restores_multi_image_request_order():
    hook = object.__new__(HunyuanImage3VaeEncoderHook)
    hook.device = torch.device("cuda")
    hook.hidden_size = 4
    batch = VaeEncoderBatch(
        tensors={},
        lengths=torch.tensor([2, 1]),
        metadata={"spatial_shapes": [(1, 2), (1, 3), (1, 1)]},
    )
    output = [
        torch.ones(2, 4),
        torch.full((3, 4), 2.0),
        torch.full((1, 4), 3.0),
    ]

    results = hook.split(output, batch)

    assert [tuple(result.embeddings.shape) for result in results] == [(5, 4), (1, 4)]
    assert [declared_output_device(result.embeddings) for result in results] == [
        "cuda",
        "cuda",
    ]
    assert results[0].spatial_shapes.tolist() == [[1, 2], [1, 3]]
    assert results[1].embeddings.tolist() == [[3.0, 3.0, 3.0, 3.0]]
