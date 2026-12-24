import asyncio
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from unittest.mock import AsyncMock

import torch
import yaml

from omni_flow.compute_flow.decoder.vae_decoder import (
    ImageDecoderRequest,
    ImageDecoderRole,
    VaeDecoderRole,
)
from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor
from omni_flow.examples.longcat_next.decoder.omni_gen2_new.modular_longcat_next_visual import (
    VisionAttention,
)
from omni_flow.examples.longcat_next.role_impl.image_decoder_role import (
    LongcatNextImageDecoderRole,
)


def test_longcat_image_decoder_uses_protocol_neutral_image_role():
    assert issubclass(LongcatNextImageDecoderRole, ImageDecoderRole)
    assert not issubclass(LongcatNextImageDecoderRole, VaeDecoderRole)


def test_longcat_configs_define_common_decoder_settings():
    root = Path(__file__).parents[1]
    for name in ("config_sglang.yaml", "config_sglang_multi_llm.yaml"):
        source = (root / name).read_text()
        assert "image_decoder:" in source
        assert "decode: {max_batch_size: 4" in source
        assert "output_name: image_file" in source
        assert "audio_decoder:" in source
        assert "max_batch_size: 8" in source
        assert "output_name: audio_file" in source
        assert "head_enable_tp: True" in source
        assert "head_attention_backend: sdpa" in source


def test_longcat_resources_parallelize_image_and_tensor_batch_audio():
    root = Path(__file__).parents[1]
    for name in ("resource.yaml", "resource_multi_llm.yaml"):
        document = yaml.safe_load((root / name).read_text())
        roles = {
            role["name"]: role["resource"]
            for role in document["resources"]["resource_groups"][0]["roles"]
        }
        image = roles["image_decoder"]
        audio = roles["audio_decoder"]
        assert image["replicas"] == 2
        assert image["accelerator"] == 1
        assert audio["replicas"] == 1
        assert audio["accelerator"] == 1
        assert image["layer"] != audio["layer"]


def test_longcat_start_keeps_decoders_alive_through_long_generation():
    root = Path(__file__).parents[1]
    expected = (
        'export __OMNI_FLOW_REMOTE_CONTEXT_IDLE_TTL_SEC__='
        '"${OMNI_FLOW_LONGCAT_REMOTE_CONTEXT_IDLE_TTL_SEC:-1800}"'
    )
    for name in ("start.sh", "start_multi_llm.sh"):
        assert expected in (root / name).read_text(encoding="utf-8")


def _fake_role():
    role = object.__new__(LongcatNextImageDecoderRole)
    role.device = torch.device("cpu")
    role.dtype = torch.float32
    role.device_adapter = SimpleNamespace(
        activate=lambda: None,
        autocast=lambda **_kwargs: torch.autocast("cpu", enabled=False),
    )
    role.graph_runner = SimpleNamespace(
        is_captured=lambda _key: False,
        capture=lambda *_args: False,
        run=lambda _key, tensors, forward: forward(tensors),
    )
    role._decoder_initialized = True
    role._forward_executor = ComputeExecutor(1)
    role.memory_manager = SimpleNamespace(
        get_real_tensor_async=AsyncMock(side_effect=lambda value, **_kwargs: value),
    )
    role.codebooks = tuple(
        SimpleNamespace(embed=torch.zeros(8, 3)) for _ in range(2)
    )
    role.codebook_sizes = (8, 8)
    role._default_refiner_seed = 42
    role._default_refiner_steps = 28
    role._default_text_guidance = 1.5
    role._default_image_guidance = 1.5
    return role


def test_longcat_decoder_batches_same_grid_and_preserves_request_order():
    role = _fake_role()
    calls = []

    def decode_batch(batch):
        calls.append(tuple(batch.tensors["image_tokens"].shape))
        return [Image.new("RGB", (2, 2), (index, 0, 0))
                for index in range(len(batch.metadata["requests"]))]

    role._decode_batch = decode_batch
    role._publish_result = AsyncMock(side_effect=lambda meta, result: {
        "gc_id": meta.gc_id,
        "pixel": result.image.getpixel((0, 0))[0] if result else None,
    })
    options = '{"gen_image":true,"token_h":2,"token_w":2}'
    tokens_a = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]])
    tokens_b = torch.tensor([[4, 3], [3, 2], [2, 1], [1, 0]])
    meta = lambda rid: SimpleNamespace(gc_id=rid, session_id="session")
    try:
        output = asyncio.run(role.decode({
            "a": (meta("a"), {"mm_infos": options, "image_tokens": tokens_a}),
            "b": (meta("b"), {"mm_infos": options, "image_tokens": tokens_b}),
        }))
    finally:
        asyncio.run(role._forward_executor.close())

    assert calls == [(2, 4, 2)]
    assert output == {
        "a": {"gc_id": "a", "pixel": 0},
        "b": {"gc_id": "b", "pixel": 1},
    }


def test_longcat_decoder_skips_non_image_finish_frame_without_model_call():
    role = _fake_role()
    role._decode_batch = lambda _batch: (_ for _ in ()).throw(
        AssertionError("non-image frame must not enter decoder")
    )
    role._publish_result = AsyncMock(side_effect=lambda _meta, result: {"result": result})
    meta = SimpleNamespace(gc_id="text", session_id="session")
    try:
        output = asyncio.run(role.decode({
            "text": (
                meta,
                {"mm_infos": '{"gen_image":false}', "image_tokens": None},
            ),
        }))
    finally:
        asyncio.run(role._forward_executor.close())
    assert output == {"text": {"result": None}}


def test_longcat_decoder_rejects_token_grid_mismatch():
    role = _fake_role()
    meta = SimpleNamespace(gc_id="bad", session_id="session")
    try:
        role._normalize_decode_request(
            meta,
            {
                "mm_infos": '{"gen_image":true,"token_h":2,"token_w":2}',
                "image_tokens": torch.zeros(3, 2, dtype=torch.long),
            },
        )
    except ValueError as exc:
        assert "token/grid mismatch" in str(exc)
    else:
        raise AssertionError("invalid LongCat token grid should fail")
    finally:
        asyncio.run(role._forward_executor.close())


def test_longcat_batched_model_path_covers_vq_coarse_decoder_and_refiner():
    role = _fake_role()
    role.codebooks = (
        SimpleNamespace(embed=torch.arange(24, dtype=torch.float32).reshape(8, 3)),
        SimpleNamespace(embed=torch.ones(8, 3)),
    )
    coarse_calls = []

    class CoarseDecoder:
        spatial_merge_size = 2

        def __call__(self, embeddings, grids, return_pixel_features=False):
            coarse_calls.append((tuple(embeddings.shape), list(grids)))
            assert return_pixel_features is False
            return {"images": [
                torch.full((3, 4, 4), float(index))
                for index in range(len(grids))
            ]}

    refiner_calls = []

    class Refiner:
        def _denoise_once(self, **kwargs):
            refiner_calls.append({
                "cond_shape": tuple(kwargs["cond_tokens"].shape),
                "ref_shape": tuple(kwargs["ref_img"].shape),
                "generators": len(kwargs["generator"]),
                "steps": kwargs["num_inference_steps"],
            })
            return [Image.new("RGB", (2, 2), (index, 0, 0))
                    for index in range(kwargs["cond_tokens"].shape[0])]

    role.image_decoder = CoarseDecoder()
    role.refiner_pipeline = Refiner()
    role._de_transform = lambda image, **_kwargs: image.unsqueeze(0)
    role._refiner_image_processor = SimpleNamespace(normalize=lambda value: value)
    metadata = {
        "token_h": 2,
        "token_w": 2,
        "seed": 42,
        "steps": 3,
        "text_guidance": 1.5,
        "image_guidance": 1.5,
        "cfg_range": (0.0, 1.0),
    }
    requests = [
        ImageDecoderRequest(
            payload=torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]]),
            metadata=metadata,
        ),
        ImageDecoderRequest(
            payload=torch.tensor([[4, 3], [3, 2], [2, 1], [1, 0]]),
            metadata={**metadata, "seed": 43},
        ),
    ]
    try:
        batch = role._collate_decode_requests(requests)
        output = role._decode_batch(batch)
    finally:
        asyncio.run(role._forward_executor.close())

    assert len(output) == 2
    assert coarse_calls == [
        ((8, 3), [(1, 4, 4), (1, 4, 4)]),
    ]
    assert refiner_calls == [{
        "cond_shape": (2, 4, 3),
        "ref_shape": (2, 3, 4, 4),
        "generators": 2,
        "steps": 3,
    }]


def test_vision_attention_fallback_isolates_packed_requests():
    attention = VisionAttention(
        SimpleNamespace(
            hidden_size=4,
            num_attention_heads=1,
            attention_dropout=0.0,
            subln=False,
            k_bias=False,
            v_bias=False,
            q_bias=False,
            layer_norm_eps=1e-6,
        )
    ).eval()
    with torch.no_grad():
        identity = torch.eye(4)
        attention.q_proj.weight.copy_(identity)
        attention.k_proj.weight.copy_(identity)
        attention.v_proj.weight.copy_(identity)
        attention.out_proj.weight.copy_(identity)
        attention.out_proj.bias.zero_()

    first_segment = torch.tensor(
        [[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]]
    )
    original = torch.cat(
        [
            first_segment,
            torch.tensor(
                [[[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]]
            ),
        ],
        dim=1,
    )
    changed = torch.cat(
        [
            first_segment,
            torch.tensor(
                [[[8.0, 8.0, 8.0, 8.0], [-8.0, -8.0, -8.0, -8.0]]]
            ),
        ],
        dim=1,
    )
    boundaries = torch.tensor([2, 2], dtype=torch.int32)

    isolated_original = attention(original, seq_lens=boundaries)[0]
    isolated_changed = attention(changed, seq_lens=boundaries)[0]
    torch.testing.assert_close(
        isolated_original[:, :2], isolated_changed[:, :2]
    )

    mixed_original = attention(original)[0]
    mixed_changed = attention(changed)[0]
    assert not torch.allclose(mixed_original[:, :2], mixed_changed[:, :2])
