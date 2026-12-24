# SPDX-License-Identifier: Apache-2.0
"""First-wave example adapter acceptance against Diffusion V2 contracts."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from omni_flow.examples.bagel_pipeline.role_impl import (
    diffusion_v2_adapter as bagel_v2,
)
from omni_flow.examples.hunyuan_image3_pipeline.role_impl import (
    diffusion_v2_adapter as hunyuan_v2,
)
from omni_flow.examples.lance_pipeline.role_impl import (
    diffusion_v2_adapter as lance_v2,
)

from omni_flow.examples.bagel_pipeline.role_impl.diffusion_v2_adapter import (
    bagel_cfg_reduce,
    build_bagel_schedule,
    plan_bagel_prefix_branches,
    project_bagel_history,
    project_bagel_request_extras,
)
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.diffusion_v2_adapter import (
    combine_hunyuan_guidance,
    project_hunyuan_request_extras,
)
from omni_flow.examples.lance_pipeline.role_impl.diffusion_v2_adapter import (
    build_lance_schedule,
    lance_cfg_reduce,
    plan_lance_prefix_branches,
    project_lance_history,
    project_lance_request_extras,
)


def test_hunyuan_projection_keeps_only_multimodal_condition_tensors() -> None:
    extras = project_hunyuan_request_extras(
        {
            # Legacy graph-side embedding lookup outputs must not cross the
            # Diffusion V2 boundary. The model performs native lookup from IDs.
            "cond_input_embs": torch.full((2, 3), 1.0),
            "prompt_uncond_embs": torch.full((1, 3), 2.0),
            "vae_spatial_shapes": torch.tensor([[8, 8]]),
            "image_embeds": torch.full((4, 3), 3.0),
        }
    )
    assert set(extras) == {"vae_spatial_shapes", "image_embeds"}
    assert "prompt_embs" not in extras


def test_bagel_projection_keeps_three_distinct_prefix_semantics() -> None:
    normalized = {
        "prefix_len": 12,
        "joined_input_ids": torch.tensor([1, 151654, 151655]),
        "diffusion_params": {"cfg_text_scale": 5.0},
    }
    project_bagel_history(normalized)
    branches = plan_bagel_prefix_branches(normalized, session_id="session")
    assert tuple(item["name"] for item in branches) == (
        "cond",
        "text_uncond",
        "image_uncond",
    )
    assert tuple(item["prefix_len"] for item in branches) == (12, 0, 0)
    extras = project_bagel_request_extras(normalized)
    assert extras["joined_modality_mask"].tolist() == [False, True, True]
    assert extras["cfg_text_scale"] == 5.0
    assert extras["cfg_img_scale"] == 1.5


def test_lance_projection_keeps_only_cond_on_external_gp_prefix() -> None:
    normalized = {
        "prefix_len": 9,
        "joined_input_ids": torch.tensor([1, 151656, 151656]),
        "lance_modality_codes": torch.tensor([0, 2, 4]),
        "diffusion_params": {
            "height": 256,
            "width": 448,
            "num_frames": 9,
            "cfg_text_scale": 4.0,
            "cfg_vit_scale": 2.0,
        },
    }
    project_lance_history(normalized)
    branches = plan_lance_prefix_branches(normalized, session_id="session")
    assert branches == ({"name": "cond", "prefix_len": 9, "session_id": "session"},)
    extras = project_lance_request_extras(normalized)
    assert extras["lance_cfg_branch_names"] == [
        "cond",
        "text_uncond",
        "text_vision_uncond",
    ]
    assert extras["token_height"] == 16
    assert extras["token_width"] == 28
    assert extras["token_frames"] == 3


def test_first_wave_v2_adapters_have_no_legacy_or_sglang_runtime_dependency() -> None:
    for module in (hunyuan_v2, bagel_v2, lance_v2):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "compute_flow.diffusion.sglang_backend" not in source
        assert "sglang.multimodal_gen" not in source
        assert "PipelineStage" not in source
        assert "ForwardBatch" not in source


@pytest.mark.parametrize(
    "path",
    (
        "omni_flow/examples/hunyuan_image3_pipeline/role_impl/modeling/hunyuan_image3.py",
        "omni_flow/examples/bagel_pipeline/role_impl/modeling/bagel.py",
        "omni_flow/examples/lance_pipeline/role_impl/modeling/lance.py",
    ),
)
def test_first_wave_models_do_not_register_through_legacy_diffusion(path) -> None:
    source = Path(path).read_text(encoding="utf-8")
    assert "compute_flow.diffusion.request_cache" not in source


def test_bagel_and_lance_shifted_schedules_match_existing_numerics() -> None:
    shift = 3.0
    bagel_boundaries = torch.linspace(1.0, 0.0, 5)
    bagel_boundaries = (
        shift * bagel_boundaries / (1.0 + (shift - 1.0) * bagel_boundaries)
    )
    bagel = build_bagel_schedule(5, shift=shift)
    assert torch.allclose(
        torch.tensor([step.sigma for step in bagel.steps]),
        bagel_boundaries[:-1],
    )
    assert torch.allclose(
        torch.tensor([-step.delta_sigma for step in bagel.steps]),
        bagel_boundaries[:-1] - bagel_boundaries[1:],
    )

    lance_boundaries = torch.linspace(1.0, 0.0, 6)
    lance_boundaries = (
        shift * lance_boundaries / (1.0 + (shift - 1.0) * lance_boundaries)
    )
    lance = build_lance_schedule(5, shift=shift)
    assert torch.allclose(
        torch.tensor([step.sigma for step in lance.steps]),
        lance_boundaries[:-1],
    )


def test_first_wave_guidance_keeps_model_specific_branch_math() -> None:
    predictions = torch.tensor([[2.0, 4.0], [1.0, 3.0]], dtype=torch.bfloat16)
    hunyuan = combine_hunyuan_guidance(predictions, guidance_scale=2.5)
    torch.testing.assert_close(
        hunyuan,
        torch.tensor([[3.5, 5.5]]),
    )

    cond = torch.tensor([[2.0, 4.0]])
    text_uncond = torch.tensor([[1.0, 3.0]])
    image_uncond = torch.tensor([[0.5, 2.0]])
    bagel = bagel_cfg_reduce(
        cond,
        text_uncond,
        image_uncond,
        cfg_text_scale=2.0,
        cfg_img_scale=1.5,
        cfg_renorm_min=0.0,
        cfg_renorm_type="text_channel",
    )
    text_raw = text_uncond + 2.0 * (cond - text_uncond)
    text_scale = (
        torch.linalg.vector_norm(cond, dim=-1, keepdim=True)
        / (torch.linalg.vector_norm(text_raw, dim=-1, keepdim=True) + 1e-8)
    ).clamp(max=1.0)
    expected_bagel = image_uncond + 1.5 * (text_raw * text_scale - image_uncond)
    torch.testing.assert_close(bagel, expected_bagel)

    lance = lance_cfg_reduce(
        {
            "cond": cond,
            "text_uncond": text_uncond,
            "text_vision_uncond": image_uncond,
        },
        timestep=0.8,
        cfg_text_scale=2.0,
        cfg_vit_scale=1.5,
        cfg_renorm_type="none",
    )
    expected_lance = (
        image_uncond + 2.0 * (cond - text_uncond) + 1.5 * (text_uncond - image_uncond)
    )
    torch.testing.assert_close(lance, expected_lance)


def test_first_wave_guidance_rejects_missing_active_branches() -> None:
    with pytest.raises(ValueError, match="cond and uncond"):
        combine_hunyuan_guidance(torch.ones(1, 2), guidance_scale=2.0)
    with pytest.raises(ValueError, match="text_uncond"):
        lance_cfg_reduce(
            {"cond": torch.ones(1, 2)},
            timestep=0.8,
            cfg_text_scale=2.0,
            cfg_vit_scale=1.0,
        )
