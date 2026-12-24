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
    _EdgeAttention,
    _load_reasoner_vision_weights,
    build_timestamped_video_sequence,
)


def test_edge_attention_shared_packed_backend_matches_independent_sequences():
    torch.manual_seed(27)
    attention = _EdgeAttention(16, 2, device="cpu", dtype=torch.float32).eval()
    hidden = torch.randn(12, 16)
    lengths = (3, 5, 4)
    expected = []
    with torch.inference_mode():
        for value in hidden.split(lengths):
            q, k, v = [projection(value).view(-1, 2, 8).transpose(0, 1)
                       for projection in (attention.q_proj, attention.k_proj, attention.v_proj)]
            output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            expected.append(output.transpose(0, 1).reshape(-1, 16))
        expected = attention.out_proj(torch.cat(expected))
        metadata = materialize_packed_sequence_metadata(lengths, token_count=12, device=hidden.device)
        actual = attention(hidden, metadata)
        torch.testing.assert_close(actual, expected)
        modified = hidden.clone()
        modified[3:8] += 10
        changed = attention(modified, metadata)
        torch.testing.assert_close(changed[:3], actual[:3], rtol=0, atol=0)
        torch.testing.assert_close(changed[8:], actual[8:], rtol=0, atol=0)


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


def test_nano_vision_loader_executes_qwen_weight_loading(monkeypatch, tmp_path):
    calls = []

    def load(model, path):
        calls.append((model, path))
        return "loaded"

    monkeypatch.setattr(
        "omni_flow.examples.cosmos3.role_impl.vision_encoder."
        "load_qwen3_vl_vision_weights",
        load,
    )
    model = object()

    result = _load_reasoner_vision_weights(model, tmp_path, is_edge=False)

    assert result == "loaded"
    assert calls == [(model, tmp_path / "vision_encoder")]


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


def test_reasoner_mixed_video_batch_uses_its_aligned_layout_without_null_outputs():
    from omni_flow.compute_flow.encoder.vision_encoder.base import VisionEncoderBatch
    from omni_flow.compute_flow.encoder.vision_encoder.role import BatchedVisionEncoderRole
    from omni_flow.examples.cosmos3.role_impl.vision_encoder import Cosmos3ReasonerVisionHook
    hook = object.__new__(Cosmos3ReasonerVisionHook)
    hook.hidden_size, hook.deepstack_count = 2, 1
    hook.device, hook.config = torch.device('cpu'), {}
    hook.video_token_id, hook.vision_start_token_id, hook.vision_end_token_id = 8, 9, 10
    batch = VisionEncoderBatch(tensors={}, token_lengths=torch.tensor([1, 2]), metadata={
        'grid_thw_cpu': torch.tensor([[1, 2, 2], [2, 2, 2]]),
        'modalities': ['image', 'video'], 'token_layouts': [None, None],
        'timestamps': [None, torch.tensor([0.1, 0.2])],
        'timestamp_token_ids': [(), ((11,), (12,))],
        'source_offsets': [0, 1], 'source_lengths': [1, 1],
        'pad_token_ids': [7, 8], 'content_hashes': [123, 456]})
    output = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    results = hook.split(output, batch)
    for result in results:
        BatchedVisionEncoderRole._normalize_result(result)
        assert all(isinstance(value, torch.Tensor) for value in result.auxiliary.values())
        assert 'modality_token_ids' not in result.auxiliary
        assert 'modality_source_context' not in result.auxiliary
    assert results[1].auxiliary['ext_input_ids'].tolist() == [11, 9, 8, 10, 12, 9, 8, 10]
    assert results[1].auxiliary['ext_modality_offset'].item() == 0
    assert results[1].auxiliary['ext_modality_source_length'].item() == 3
    torch.testing.assert_close(results[0].embedding, output[:1, :2])
    torch.testing.assert_close(results[1].embedding[[2, 6]], output[1:, :2])
