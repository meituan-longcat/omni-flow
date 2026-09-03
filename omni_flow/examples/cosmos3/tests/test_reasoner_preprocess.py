from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as tv_functional

from omni_flow.compute_flow.utils.modeling import (
    materialize_packed_sequence_metadata,
)
from omni_flow.examples.cosmos3.role_impl.patch_processor import (
    CosmosVisionPatchProcessor,
    smart_resize,
)
from omni_flow.examples.cosmos3.role_impl.vision_encoder import (
    Cosmos3EdgeVisionModel,
    build_timestamped_video_sequence,
)


def test_cosmos_patch_processor_uses_block_major_merge_layout():
    image = Image.new("RGB", (64, 32), color=(255, 127, 0))
    result = CosmosVisionPatchProcessor(
        patch_size=16,
        merge_size=2,
        temporal_patch_size=2,
        min_pixels=32 * 64,
        max_pixels=32 * 64,
    )(image)
    assert result.grid_thw.tolist() == [[1, 2, 4]]
    assert result.pixel_values.shape == (8, 1536)
    # Static-color patches make normalization and duplicated temporal patches
    # directly observable without relying on a reference framework at runtime.
    first = result.pixel_values[0].reshape(3, 2, 16, 16)
    torch.testing.assert_close(first[0], torch.ones_like(first[0]))
    torch.testing.assert_close(
        first[2], -torch.ones_like(first[2]), atol=1e-6, rtol=0
    )


def test_patch_processor_resizes_uint8_before_normalization():
    image = Image.fromarray(
        np.arange(35 * 51 * 3, dtype=np.uint8).reshape(35, 51, 3)
    )
    result = CosmosVisionPatchProcessor(
        patch_size=16,
        merge_size=2,
        temporal_patch_size=2,
        min_pixels=32 * 64,
        max_pixels=32 * 64,
    )(image)
    source = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)
    resized = tv_functional.resize(
        source,
        [32, 64],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    ).float().div(127.5).sub(1.0)
    expected = (
        resized.unsqueeze(0)
        .repeat(2, 1, 1, 1)
        .view(1, 2, 3, 1, 2, 16, 2, 2, 16)
        .permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        .reshape(8, 1536)
    )
    torch.testing.assert_close(result.pixel_values, expected)


def test_edge_temporal_patch_one_preserves_each_video_frame():
    frames = [Image.new("RGB", (32, 32), color=(index * 20, 0, 0)) for index in range(3)]
    result = CosmosVisionPatchProcessor(
        patch_size=16,
        merge_size=2,
        temporal_patch_size=1,
        min_pixels=1024,
        max_pixels=1024,
    )(frames)
    assert result.grid_thw.tolist() == [[3, 2, 2]]
    assert result.pixel_values.shape == (12, 768)


def test_edge_patch_values_are_hwc_and_block_major():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[0, 0] = (0, 1, 2)
    image[0, 1] = (3, 4, 5)
    result = CosmosVisionPatchProcessor(
        patch_size=16,
        merge_size=2,
        temporal_patch_size=1,
        min_pixels=1024,
        max_pixels=1024,
        channel_last_patches=True,
    )(image)
    expected = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.float32)
    expected = expected / 127.5 - 1
    torch.testing.assert_close(result.pixel_values[0, :6], expected)


def test_edge_cuda_position_interpolation_preserves_checkpoint_dtype():
    if not torch.cuda.is_available():
        return
    config = SimpleNamespace(
        hidden_size=8,
        num_channels=3,
        patch_size=2,
        num_patches=4,
        spatial_merge_size=2,
        num_hidden_layers=0,
        num_attention_heads=2,
        intermediate_size=16,
        layer_norm_eps=1e-6,
    )
    projector_config = SimpleNamespace(
        input_hidden_size=8,
        spatial_merge_size=2,
        merger_intermediate_size=16,
        out_hidden_size=8,
    )
    model = Cosmos3EdgeVisionModel(
        config,
        projector_config=projector_config,
        device="cuda",
        dtype=torch.bfloat16,
    )
    positions, _, _, _ = model.position_inputs(torch.tensor([[1, 4, 4]]))
    assert positions.dtype == torch.bfloat16


def test_edge_vision_model_accepts_packed_sequence_metadata():
    config = SimpleNamespace(
        hidden_size=4,
        num_channels=3,
        patch_size=1,
        num_patches=4,
        spatial_merge_size=1,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=8,
        layer_norm_eps=1e-6,
    )
    projector_config = SimpleNamespace(
        input_hidden_size=4,
        spatial_merge_size=1,
        merger_intermediate_size=8,
        out_hidden_size=4,
    )
    model = Cosmos3EdgeVisionModel(
        config,
        projector_config=projector_config,
        device="cpu",
        dtype=torch.float32,
    ).eval()
    hidden = torch.randn(3, 4)
    metadata = materialize_packed_sequence_metadata(
        (1, 2), token_count=3, device=hidden.device
    )

    output = model.forward_encoded(
        hidden, torch.empty(0), torch.empty(0), metadata
    )

    assert output.shape == hidden.shape


def test_video_smart_resize_accounts_for_the_temporal_volume():
    assert smart_resize(
        64,
        64,
        factor=32,
        min_pixels=1,
        max_pixels=8 * 32 * 32,
        num_frames=8,
        temporal_factor=1,
    ) == (32, 32)


def test_video_encoder_builds_aligned_timestamp_tokens_and_embeddings():
    embedding = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    deepstack = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    dense, dense_deepstack, ids, hashes, grids = build_timestamped_video_sequence(
        embeddings=embedding,
        deepstack_embeddings=deepstack,
        grid_thw=torch.tensor([[2, 2, 4]]),
        timestamps=torch.tensor([0.0, 0.5]),
        timestamp_token_ids=((30,), (31,)),
        video_token_id=18,
        vision_start_token_id=20,
        vision_end_token_id=21,
        content_hash=77,
    )
    assert ids.tolist() == [30, 20, 18, 18, 21, 31, 20, 18, 18, 21]
    assert grids.tolist() == [[1, 2, 4], [1, 2, 4]]
    assert dense.shape == (10, 3)
    assert dense_deepstack.shape == (10, 6)
    visual_rows = ids.eq(18)
    torch.testing.assert_close(dense[visual_rows], embedding)
    torch.testing.assert_close(dense_deepstack[visual_rows], deepstack)
    assert not dense[~visual_rows].any()
    assert not dense_deepstack[~visual_rows].any()
    assert hashes[~visual_rows].tolist() == ids[~visual_rows].tolist()
    assert len(set(hashes[visual_rows].tolist())) == 4
