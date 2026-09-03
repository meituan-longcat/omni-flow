from types import SimpleNamespace

import torch

from omni_flow.compute_flow.utils.modeling import (
    PackedAttentionBackend,
    register_attention_backend,
)
from omni_flow.examples.qwen3_vl.role_impl.qwen3_vl_vision import (
    Qwen3VLVisionPatchEmbed,
    Qwen3VLVisionModel,
)


def _tiny_config(**overrides):
    values = {
        "hidden_size": 8,
        "intermediate_size": 16,
        "hidden_act": "gelu_pytorch_tanh",
        "patch_size": 2,
        "temporal_patch_size": 1,
        "in_channels": 3,
        "num_heads": 2,
        "depth": 2,
        "spatial_merge_size": 1,
        "out_hidden_size": 4,
        "num_position_embeddings": 16,
        "deepstack_visual_indexes": [0],
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_local_vision_model_packs_variable_sequence_lengths_and_deepstack():
    model = Qwen3VLVisionModel(
        _tiny_config(), device=torch.device("cpu"), dtype=torch.float32
    ).eval()
    grid = torch.tensor([[1, 2, 2], [1, 1, 2]], dtype=torch.int32)
    position, cos, sin, sequence_lengths = model.position_inputs(grid)

    output = model(
        torch.randn(6, 12), position, cos, sin, sequence_lengths
    )

    assert sequence_lengths == (4, 2)
    assert output.shape == (6, 8)  # main width 4 + one deepstack width 4


def test_local_vision_model_postshuffle_deepstack_supports_merge_size_two():
    model = Qwen3VLVisionModel(
        _tiny_config(spatial_merge_size=2),
        device=torch.device("cpu"),
        dtype=torch.float32,
    ).eval()
    grid = torch.tensor([[1, 2, 2]], dtype=torch.int32)
    position, cos, sin, sequence_lengths = model.position_inputs(grid)

    output = model(
        torch.randn(4, 12), position, cos, sin, sequence_lengths
    )

    assert output.shape == (1, 8)


def test_position_metadata_cache_reuses_tensors_and_is_bounded():
    model = Qwen3VLVisionModel(
        _tiny_config(),
        device=torch.device("cpu"),
        dtype=torch.float32,
    ).eval()
    first_grid = torch.tensor([[1, 2, 2]], dtype=torch.int32)
    first = model.position_inputs(first_grid)
    cached = model.position_inputs(first_grid.clone())

    assert all(left is right for left, right in zip(first[:3], cached[:3]))
    assert first[3] == cached[3]

    for width in range(1, 66):
        model.position_inputs(torch.tensor([[1, 1, width]], dtype=torch.int32))
    assert len(model._position_metadata_cache) == 64
    assert ((1, 2, 2),) not in model._position_metadata_cache


def test_position_metadata_cache_evicts_the_least_recently_used_grid():
    model = Qwen3VLVisionModel(
        _tiny_config(),
        device=torch.device("cpu"),
        dtype=torch.float32,
    ).eval()
    first_grid = torch.tensor([[1, 1, 1]], dtype=torch.int32)
    second_grid = torch.tensor([[1, 1, 2]], dtype=torch.int32)

    first = model.position_inputs(first_grid)
    model.position_inputs(second_grid)
    for width in range(3, 65):
        model.position_inputs(torch.tensor([[1, 1, width]], dtype=torch.int32))
    assert model.position_inputs(first_grid.clone()) is first
    model.position_inputs(torch.tensor([[1, 1, 65]], dtype=torch.int32))

    assert ((1, 1, 1),) in model._position_metadata_cache
    assert ((1, 1, 2),) not in model._position_metadata_cache


def test_vision_blocks_share_one_packed_sequence_metadata_object():
    observed_metadata_ids = []

    class CaptureBackend(PackedAttentionBackend):
        name = "test_capture_metadata"

        def forward(self, query, key, value, sequence_lengths, *, causal, scale):
            del key, value, causal, scale
            observed_metadata_ids.append(id(sequence_lengths))
            return query

    register_attention_backend(
        "test_capture_metadata", CaptureBackend, replace=True
    )
    model = Qwen3VLVisionModel(
        _tiny_config(depth=2),
        device=torch.device("cpu"),
        dtype=torch.float32,
        attention_backend="test_capture_metadata",
    ).eval()
    grid = torch.tensor([[1, 2, 2]], dtype=torch.int32)
    position, cos, sin, sequence_lengths = model.position_inputs(grid)

    model(torch.randn(4, 12), position, cos, sin, sequence_lengths)

    assert len(observed_metadata_ids) == 2
    assert len(set(observed_metadata_ids)) == 1


def test_patch_embed_linear_path_matches_checkpoint_conv3d_math():
    config = _tiny_config()
    patch_embed = Qwen3VLVisionPatchEmbed(
        config, device=torch.device("cpu"), dtype=torch.float32
    ).eval()
    pixels = torch.randn(7, 12)
    patches = pixels.reshape(7, 3, 1, 2, 2)

    expected = patch_embed.proj(patches).reshape(7, config.hidden_size)
    actual = patch_embed(pixels)

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
