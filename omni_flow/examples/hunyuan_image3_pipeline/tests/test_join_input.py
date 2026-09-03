import asyncio
from types import SimpleNamespace

import torch

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm import (
    HunyuanImage3LlmBackend,
)


class _MemoryManager:
    @staticmethod
    def get_real_tensor(value):
        return value

    @staticmethod
    def wrap_output_for_return(value):
        assert isinstance(value, dict)
        return {
            key: [item] if isinstance(item, torch.Tensor) else item
            for key, item in value.items()
        }

    @staticmethod
    def create_output(_name, *, shape, dtype, **_kwargs):
        return torch.empty(shape, dtype=dtype)


def test_join_input_pairs_encoder_facets_and_leaves_separator_for_native_lookup(
    monkeypatch,
):
    backend = object.__new__(HunyuanImage3LlmBackend)
    backend.memory_manager = _MemoryManager()
    backend.compute_device = "cpu"
    backend.model_config = {"image_token_id": 128006}
    backend._joint_sep_token_id = 128018
    backend.history_input_embs_key = "history_input_embs"
    backend.all_cache_info = [
        ("history_input_embs", torch.bfloat16, 2),
    ]
    layout = {
        "vae_token_h": 1,
        "vae_token_w": 1,
        "vit_token_h": 1,
        "vit_token_w": 2,
    }
    common = {
        "joint_layout": layout,
        "modality_offset": 1,
        "modality_source_length": 4,
        "hash_id": 777,
        "pad_token_id": 128006,
    }
    groups = [
        {
            **common,
            "image_emb": torch.tensor([[2.0, 2.0], [3.0, 3.0]]),
            "vit_spatial_shapes": torch.tensor([[1, 2]]),
        },
        {
            **common,
            "vae_emb": torch.tensor([[1.0, 1.0]]),
            "vae_spatial_shapes": torch.tensor([[1, 1]]),
        },
        {
            "full_text_ids": [9, 128006, 128018, 128006, 128006, 10],
            "modality_count": 1,
            "request_step": -1,
            "max_new_tokens": 4,
        },
    ]

    def parent_join(_self, _meta, normalized):
        yield normalized

    monkeypatch.setattr(SglangBackend, "join_input", parent_join)

    async def collect():
        return [
            item async for item in backend.join_input(
                SimpleNamespace(session_id="session", gc_id="request"), groups
            )
        ]

    normalized = asyncio.run(collect())[0]
    joint = normalized[0]
    joined = joint["image_emb"][0]
    assert joined.tolist() == [
        [1.0, 1.0],
        [0.0, 0.0],
        [2.0, 2.0],
        [3.0, 3.0],
    ]
    assert joined.dtype == torch.bfloat16
    assert joint["pad_token_id"][0].tolist() == [
        128006, 128018, 128006, 128006,
    ]
    assert __import__("json").loads(joint["_hyi3_joint_layout"][0]) == {
        "source_offset": 1,
        "vae_len": 1,
        "sep_len": 1,
        "vit_len": 2,
        "vae_shape": [1, 1],
        "vit_shape": [1, 2],
    }
    assert normalized[1]["full_text_ids"][0] == 9
