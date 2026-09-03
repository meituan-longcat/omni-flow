from types import SimpleNamespace

import torch

from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask

from omni_flow.compute_flow.encoder.output import declared_output_device
from omni_flow.compute_flow.utils.modeling import (
    PackedAttentionBackend,
    materialize_packed_sequence_metadata,
    register_attention_backend,
)
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_vision import (
    HunyuanImage3VisionEncoderHook,
    _PreparedHunyuanImage3Item,
)
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.siglip2 import (
    LightProjector,
    Siglip2VisionTransformer,
)


def _item(length: int, spatial_shape: tuple[int, int]):
    return _PreparedHunyuanImage3Item(
        pixel_values=torch.arange(length * 4, dtype=torch.float32).reshape(length, 4),
        attention_mask=torch.ones(length, dtype=torch.int64),
        spatial_shape=torch.tensor(spatial_shape, dtype=torch.int64),
    )


def _graph_metadata_tensors(lengths: tuple[int, ...], *, device="cpu"):
    metadata = materialize_packed_sequence_metadata(
        lengths, token_count=sum(lengths), device=torch.device(device)
    )
    return {
        "__packed_sequence_starts": metadata.starts,
        "__packed_sequence_lengths": metadata.lengths,
        "__packed_sequence_cu_seqlens": metadata.cu_seqlens,
    }


def test_hunyuan_collate_pads_a_real_batch_and_keeps_cpu_split_metadata():
    hook = object.__new__(HunyuanImage3VisionEncoderHook)
    hook.device = torch.device("cpu")
    hook.dtype = torch.float32
    hook.vision_tower = SimpleNamespace(
        embeddings=lambda pixels, _spatial_shapes: pixels,
        _use_flash_attention_2=False,
    )

    batch = hook.collate([_item(2, (1, 2)), _item(3, (1, 3))])

    assert batch.token_lengths.tolist() == [2, 3]
    assert batch.tensors["hidden_states"].shape == (2, 3, 4)
    assert batch.tensors["attention_mask"].shape == (2, 1, 3, 3)
    assert batch.metadata["spatial_shapes_cpu"].device.type == "cpu"
    assert batch.metadata["spatial_shapes_cpu"].tolist() == [[1, 2], [1, 3]]
    assert batch.metadata["sequence_lengths"] == (2, 3)
    assert batch.tensors["__packed_sequence_starts"].tolist() == [0, 2]
    assert batch.tensors["__packed_sequence_lengths"].tolist() == [2, 3]
    assert batch.tensors["__packed_sequence_cu_seqlens"].tolist() == [0, 2, 5]


def test_hunyuan_split_removes_batch_padding_and_preserves_spatial_shapes():
    hook = object.__new__(HunyuanImage3VisionEncoderHook)
    hook.device = torch.device("cuda")
    batch = SimpleNamespace(
        size=2,
        token_lengths=torch.tensor([2, 3]),
        metadata={"spatial_shapes_cpu": torch.tensor([[1, 2], [1, 3]])},
    )
    output = torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(2, 3, 5)

    results = hook.split(output, batch)

    assert [tuple(result.embedding.shape) for result in results] == [(2, 5), (3, 5)]
    assert [declared_output_device(result.embedding) for result in results] == [
        "cuda",
        "cuda",
    ]
    assert [result.token_count for result in results] == [2, 3]
    assert results[0].auxiliary["vit_spatial_shapes"].tolist() == [[1, 2]]
    assert results[1].auxiliary["vit_spatial_shapes"].tolist() == [[1, 3]]


def test_hunyuan_graph_region_is_tensor_only_encoder_and_projector():
    class Encoder:
        def __call__(self, *, inputs_embeds, **_kwargs):
            return (inputs_embeds + 1,)

    hook = object.__new__(HunyuanImage3VisionEncoderHook)
    hook.vision_tower = SimpleNamespace(
        encoder=Encoder(),
        post_layernorm=lambda value: value * 2,
    )
    hook.projector = lambda value: value + 3
    tensors = {
        "hidden_states": torch.zeros(2, 3, 4),
        "attention_mask": torch.zeros(2, 1, 3, 3),
        **_graph_metadata_tensors((3, 3)),
    }
    hook._active_sequence_lengths = (3, 3)

    output = hook.graph_forward(tensors)

    assert torch.equal(output, torch.full((2, 3, 4), 5.0))


def test_hunyuan_graph_forward_uses_metadata_precomputed_by_collate():
    observed = []

    class Encoder:
        def __call__(self, *, inputs_embeds, sequence_lengths, **_kwargs):
            observed.append(sequence_lengths)
            return (inputs_embeds,)

    hook = object.__new__(HunyuanImage3VisionEncoderHook)
    hook.device = torch.device("cpu")
    hook.dtype = torch.float32
    hook.model_family = "hunyuan_image3"
    hook.vision_tower = SimpleNamespace(
        embeddings=lambda pixels, _spatial_shapes: pixels,
        _use_flash_attention_2=False,
        encoder=Encoder(),
        post_layernorm=lambda value: value,
    )
    hook.projector = lambda value: value
    batch = hook.collate([_item(2, (1, 2)), _item(3, (1, 3))])

    hook.graph_key(batch)
    hook.graph_forward(batch.tensors)

    assert len(observed) == 1
    metadata = observed[0]
    assert metadata.sequence_lengths == (2, 3)
    assert metadata.starts is batch.tensors["__packed_sequence_starts"]
    assert metadata.lengths is batch.tensors["__packed_sequence_lengths"]
    assert metadata.cu_seqlens is batch.tensors["__packed_sequence_cu_seqlens"]


def test_hunyuan_graph_key_depends_on_static_tensor_bucket_not_spatial_values():
    hook = object.__new__(HunyuanImage3VisionEncoderHook)
    hook.model_family = "hunyuan_image3"
    tensors = {
        "hidden_states": torch.zeros(2, 3, 4),
        "attention_mask": torch.zeros(2, 1, 3, 3),
        **_graph_metadata_tensors((2, 3)),
    }
    first = SimpleNamespace(tensors=tensors, metadata={"sequence_lengths": (2, 3)})
    second = SimpleNamespace(
        tensors={name: value.clone() for name, value in tensors.items()},
        metadata={"sequence_lengths": (2, 3)},
    )

    assert hook.graph_key(first) == hook.graph_key(second)

    different = SimpleNamespace(
        tensors={
            **tensors,
            **_graph_metadata_tensors((1, 3)),
        },
        metadata={"sequence_lengths": (1, 3)},
    )
    assert hook.graph_key(first) != hook.graph_key(different)


def test_hunyuan_split_graph_region_matches_original_full_forward():
    config = {
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "patch_size": 2,
        "num_channels": 3,
        "num_patches": 4,
        "hidden_act": "gelu_pytorch_tanh",
        "attention_dropout": 0.0,
        "layer_norm_eps": 1.0e-6,
        "output_attentions": False,
        "output_hidden_states": False,
        "use_return_dict": True,
        "vision_use_head": False,
        "_attn_implementation": "eager",
    }
    torch.manual_seed(7)
    tower = Siglip2VisionTransformer(config).eval()
    projector = LightProjector({
        "projector_type": "linear", "input_dim": 8, "n_embed": 6, "depth": 1,
    }).eval()
    pixels = torch.randn(2, 4, 12)
    mask = torch.ones(2, 4, dtype=torch.int64)
    spatial_shapes = torch.tensor([[2, 2], [1, 4]], dtype=torch.int64)

    reference = projector(
        tower(
            pixel_values=pixels,
            attention_mask=mask,
            spatial_shapes=spatial_shapes,
        ).last_hidden_state
    )
    hidden_states = tower.embeddings(pixels, spatial_shapes)
    graph_mask = _prepare_4d_attention_mask(mask, hidden_states.dtype)
    hook = object.__new__(HunyuanImage3VisionEncoderHook)
    hook.vision_tower = tower
    hook.projector = projector
    hook._active_sequence_lengths = (4, 4)

    actual = hook.graph_forward({
        "hidden_states": hidden_states,
        "attention_mask": graph_mask,
        **_graph_metadata_tensors((4, 4)),
    })

    torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-6)


def test_hunyuan_encoder_reuses_one_packed_metadata_object_across_layers():
    observed_metadata = []

    class CaptureBackend(PackedAttentionBackend):
        name = "test_hunyuan_metadata"

        def forward(self, query, key, value, sequence_lengths, *, causal, scale):
            del key, value, causal, scale
            observed_metadata.append(sequence_lengths)
            return query

    register_attention_backend(
        "test_hunyuan_metadata", CaptureBackend, replace=True
    )
    config = {
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "patch_size": 2,
        "num_channels": 3,
        "num_patches": 4,
        "hidden_act": "gelu_pytorch_tanh",
        "attention_dropout": 0.0,
        "layer_norm_eps": 1.0e-6,
        "output_attentions": False,
        "output_hidden_states": False,
        "use_return_dict": True,
        "vision_use_head": False,
        "_attn_implementation": "eager",
    }
    tower = Siglip2VisionTransformer(
        config, attention_backend="test_hunyuan_metadata"
    ).eval()
    hidden_states = torch.randn(2, 3, 8)
    mask = _prepare_4d_attention_mask(
        torch.tensor([[1, 1, 0], [1, 1, 1]]), hidden_states.dtype
    )
    metadata = materialize_packed_sequence_metadata(
        (2, 3), token_count=5, device=hidden_states.device
    )

    tower.encoder(
        inputs_embeds=hidden_states,
        attention_mask=mask,
        return_dict=True,
        sequence_lengths=metadata,
    )

    assert observed_metadata == [metadata, metadata]
