# SPDX-License-Identifier: Apache-2.0
"""Cross-example physical mixed-step batching acceptance."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from omni_flow.examples.bagel_pipeline.role_impl import bagel_diffusion
from omni_flow.examples.bagel_pipeline.role_impl.bagel_diffusion import (
    _BagelNumerics,
)
from omni_flow.examples.cosmos3.role_impl import diffusion as cosmos_diffusion
from omni_flow.examples.cosmos3.role_impl.diffusion import _Cosmos3Numerics
from omni_flow.examples.cosmos3.role_impl.modeling.cosmos3 import (
    COSMOS_DOMAIN_IDS_KEY,
    COSMOS_FORWARD_POSITIONS_KEY,
    COSMOS_MEDIA_KIND_KEY,
    COSMOS_MEDIA_VALUES_KEY,
    COSMOS_NOISY_MASK_KEY,
    COSMOS_OUTPUT_ROW_IDS_KEY,
    COSMOS_ROUTE_MASK_KEY,
    COSMOS_TIMESTEPS_KEY,
)
from omni_flow.examples.hunyuan_image3_pipeline.role_impl import (
    hunyuan_image3_diffusion,
)
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_diffusion import (
    _HunyuanImage3Numerics,
)


class _Runtime:
    device = torch.device("cpu")
    model_config = {"hidden_size": 4}

    def __init__(self) -> None:
        self.calls = []

    async def forward_async(self, **kwargs):
        self.calls.append(kwargs)
        count = 1
        for dimension in kwargs["output_shape"]:
            count *= int(dimension)
        return torch.arange(count, dtype=kwargs["output_dtype"]).reshape(
            kwargs["output_shape"]
        )


async def _forward(plans, callback, **kwargs):
    return await callback(**kwargs)


def _artifact(spec, value):
    return SimpleNamespace(spec=spec, value=value)


def _plan(digest, step, inputs, *, rows=1):
    return SimpleNamespace(
        plan_id=f"plan-{digest}",
        request_generation=SimpleNamespace(digest=digest),
        rows=tuple(
            SimpleNamespace(inputs=inputs, metadata={"step_index": step})
            for _ in range(rows)
        ),
        operation=SimpleNamespace(outputs=(SimpleNamespace(name="noise"),)),
    )


def _inputs(condition, latent, schedule):
    return [
        SimpleNamespace(spec=SimpleNamespace(name="condition.ready"), value=condition),
        SimpleNamespace(spec=SimpleNamespace(name="latent.loop"), value=latent),
        SimpleNamespace(spec=SimpleNamespace(name="timestep.schedule"), value=schedule),
    ]


@pytest.mark.asyncio
async def test_hunyuan_mixed_steps_share_one_physical_forward(monkeypatch):
    runtime = _Runtime()
    numerics = object.__new__(_HunyuanImage3Numerics)
    numerics.runtime = runtime
    numerics.image_token_id = 128006
    numerics.kv_planner = SimpleNamespace(
        acknowledge_private_prefix_materialized=lambda *_args: None,
        forward_async=_forward,
    )
    numerics._slot_plans = {
        name: SimpleNamespace(
            slot_ids=torch.tensor([index], dtype=torch.long),
            row_prefix_slot_ids=(None,),
        )
        for index, name in enumerate(("a", "b"))
    }
    numerics._layout = lambda _values, _latent: (
        (
            {
                "branch_id": "cond",
                "suffix_ids": (128006,),
                "prefix_len": 0,
                "private_prefix_ids": (),
            },
        ),
        1,
        1,
    )
    numerics._extras = lambda _values, latent, timestep, step, ids, prefix, **_: {
        "images": latent,
        "timesteps": torch.as_tensor([float(timestep)]),
        "first_step": step == 0,
        "attention_block_ids": torch.full((len(ids),), -1, dtype=torch.long),
    }
    schedule = SimpleNamespace(timesteps=torch.tensor([100.0, 50.0, 0.0]))
    latent = torch.zeros((1, 1, 1, 1), dtype=torch.bfloat16)
    plans = tuple(
        _plan(name, step, _inputs({}, latent, schedule))
        for name, step in (("a", 0), ("b", 1))
    )
    monkeypatch.setattr(hunyuan_image3_diffusion, "ArtifactValue", _artifact)

    result = await numerics.batch_forward_async(
        runtime, SimpleNamespace(batch_id="hunyuan-mixed", plans=plans)
    )

    assert len(runtime.calls) == 1
    assert runtime.calls[0]["req_pool_indices"] == [0, 1]
    assert runtime.calls[0]["extras"]["timesteps"].tolist() == [100.0, 50.0]
    assert set(result) == {"plan-a", "plan-b"}


@pytest.mark.asyncio
async def test_hunyuan_cfg_rows_share_one_request_local_physical_forward(monkeypatch):
    runtime = _Runtime()
    numerics = object.__new__(_HunyuanImage3Numerics)
    numerics.runtime = runtime
    numerics.image_token_id = 128006
    numerics.cfg_physical_batching = True
    numerics.ragged_physical_batching = False
    numerics.kv_planner = SimpleNamespace(
        acknowledge_private_prefix_materialized=lambda *_args: None,
        forward_async=_forward,
    )
    numerics._slot_plans = {
        "cfg": SimpleNamespace(
            slot_ids=torch.tensor([10, 11], dtype=torch.long),
            row_prefix_slot_ids=(None, None),
        )
    }
    numerics._layout = lambda _values, _latent: (
        tuple(
            {
                "branch_id": branch,
                "suffix_ids": (128006,),
                "prefix_len": 0,
                "private_prefix_ids": (),
            }
            for branch in ("cond", "uncond")
        ),
        1,
        1,
    )

    def extras(_values, latent, timestep, step, ids, prefix, *, cache_metadata):
        return {
            "images": latent,
            "timesteps": torch.as_tensor([float(timestep)]),
            "first_step": step == 0,
            "attention_block_ids": torch.full((len(ids),), -1, dtype=torch.long),
            **cache_metadata,
        }

    numerics._extras = extras
    schedule = SimpleNamespace(timesteps=torch.tensor([100.0, 0.0]))
    latent = torch.zeros((1, 1, 1, 1), dtype=torch.bfloat16)
    plan = _plan("cfg", 0, _inputs({}, latent, schedule), rows=2)
    monkeypatch.setattr(hunyuan_image3_diffusion, "ArtifactValue", _artifact)
    monkeypatch.setattr(
        hunyuan_image3_diffusion,
        "build_cache_dit_metadata",
        lambda _runtime, *, state_key, step_index, release_after_forward: {
            "omni_flow_cache_dit": {
                "state_key": state_key,
                "step_index": step_index,
                "release_after_forward": release_after_forward,
            }
        },
    )

    result = await numerics.batch_forward_async(
        runtime, SimpleNamespace(batch_id="hunyuan-cfg", plans=(plan,))
    )

    assert len(runtime.calls) == 1
    call = runtime.calls[0]
    assert call["req_pool_indices"] == [0, 1]
    assert call["extras"]["omni_flow_cache_dit"]["state_key"] == "cfg:cfg"
    assert len(result["plan-cfg"]) == 2


@pytest.mark.asyncio
async def test_bagel_mixed_steps_share_one_physical_forward(monkeypatch):
    runtime = _Runtime()
    numerics = object.__new__(_BagelNumerics)
    numerics.kv_planner = SimpleNamespace(
        forward_async=_forward,
    )
    numerics.runtime = runtime
    numerics._layouts = {name: {"prefix_lens": (1, 1, 1)} for name in ("a", "b")}
    numerics._slot_plans = {
        name: SimpleNamespace(
            slot_ids=torch.arange(base, base + 5, dtype=torch.long),
            prefix_slot_ids=torch.tensor([base + 100], dtype=torch.long),
        )
        for name, base in (("a", 0), ("b", 10))
    }

    def layout(_generation, _values, _latent, _step):
        extras = {
            "bagel_latents": torch.zeros((3, 1), dtype=torch.bfloat16),
            "bagel_timesteps": torch.zeros(3),
            "bagel_latent_position_ids": torch.zeros((3, 1), dtype=torch.long),
            "bagel_forward_positions": torch.zeros((3, 1), dtype=torch.long),
            "bagel_condition_embeddings": torch.zeros((3, 4), dtype=torch.bfloat16),
            "bagel_condition_mask": torch.zeros(3, dtype=torch.bool),
            "bagel_target_mask": torch.ones(3, dtype=torch.bool),
            "attention_block_ids": torch.full((3,), -1, dtype=torch.long),
            "custom_mask_required": True,
        }
        return [torch.zeros(1, dtype=torch.int32) for _ in range(3)], [1] * 3, extras

    numerics._forward_layout = layout
    schedule = SimpleNamespace(steps=(object(), object(), object()))
    values = {"query_rows": ((1,),), "prefix_len": 1}
    latent = torch.zeros((1, 1), dtype=torch.bfloat16)
    plans = tuple(
        _plan(name, step, _inputs(values, latent, schedule), rows=3)
        for name, step in (("a", 1), ("b", 2))
    )
    monkeypatch.setattr(bagel_diffusion, "ArtifactValue", _artifact)

    result = await numerics.batch_forward_async(
        runtime, SimpleNamespace(batch_id="bagel-mixed", plans=plans)
    )

    assert len(runtime.calls) == 1
    assert runtime.calls[0]["req_pool_indices"] == list(range(6))
    assert set(result) == {"plan-a", "plan-b"}


@pytest.mark.asyncio
async def test_cosmos_mixed_steps_share_one_physical_forward(monkeypatch):
    runtime = _Runtime()
    numerics = object.__new__(_Cosmos3Numerics)
    numerics.kv_planner = SimpleNamespace(
        forward_async=_forward,
    )
    numerics.runtime = runtime
    numerics._slot_plans = {
        name: SimpleNamespace(
            slot_ids=torch.tensor([index], dtype=torch.long),
            row_prefix_slot_ids=(None,),
        )
        for index, name in enumerate(("a", "b"))
    }
    numerics._layout = lambda _latent, _params, _prefix, _device: (
        1,
        0,
        torch.zeros((3, 1)),
    )

    def extras(_latent, timestep, _positions, _domain):
        return {
            COSMOS_ROUTE_MASK_KEY: torch.ones(1, dtype=torch.bool),
            COSMOS_MEDIA_KIND_KEY: torch.ones(1, dtype=torch.int32),
            COSMOS_MEDIA_VALUES_KEY: torch.zeros((1, 192), dtype=torch.bfloat16),
            COSMOS_TIMESTEPS_KEY: torch.as_tensor([float(timestep)]),
            COSMOS_DOMAIN_IDS_KEY: torch.zeros(1, dtype=torch.long),
            COSMOS_FORWARD_POSITIONS_KEY: torch.zeros((1, 3)),
            COSMOS_NOISY_MASK_KEY: torch.ones((1, 1), dtype=torch.bfloat16),
            "custom_mask_required": True,
        }

    numerics._model_extras = extras
    schedule = SimpleNamespace(timesteps=torch.tensor([100.0, 50.0, 0.0]))
    values = {
        "diffusion_params": {"mode": "text_to_video"},
        "prefix_len": 0,
        "action_domain_id": 0,
    }
    latent = {"video": torch.zeros(1), "action": None}
    plans = tuple(
        _plan(name, step, _inputs(values, latent, schedule))
        for name, step in (("a", 0), ("b", 1))
    )
    monkeypatch.setattr(cosmos_diffusion, "ArtifactValue", _artifact)

    result = await numerics.batch_forward_async(
        runtime, SimpleNamespace(batch_id="cosmos-mixed", plans=plans)
    )

    assert len(runtime.calls) == 1
    assert runtime.calls[0]["req_pool_indices"] == [0, 1]
    assert runtime.calls[0]["extras"][COSMOS_OUTPUT_ROW_IDS_KEY].tolist() == [0, 1]
    assert runtime.calls[0]["extras"][COSMOS_TIMESTEPS_KEY].tolist() == [100.0, 50.0]
    assert set(result) == {"plan-a", "plan-b"}
