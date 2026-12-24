# SPDX-License-Identifier: Apache-2.0
"""Second-wave example adapter acceptance against Diffusion V2 contracts."""

from __future__ import annotations

from pathlib import Path

import pytest

from omni_flow.examples.cosmos3.role_impl import diffusion_v2_adapter as cosmos
from omni_flow.examples.smolvla.role_impl import diffusion_v2_adapter as smolvla

from omni_flow.compute_flow.diffusion.program.ir import LoopRegion
from omni_flow.compute_flow.diffusion.program.validator import ProgramValidator


def test_cosmos_program_covers_all_modes_and_unipc() -> None:
    assert set(cosmos.MIGRATION_SPEC.variants) == {
        "text_to_video",
        "image_to_video",
        "forward_dynamics",
        "policy",
        "inverse_dynamics",
    }
    program = cosmos.build_cosmos3_program()
    ProgramValidator().validate(program, require_terminal=False, allow_system_ops=False)
    assert program.metadata["solver_id"] == "flow_unipc"
    loop = program.root.children[-1]
    assert isinstance(loop, LoopRegion)
    assert loop.body.children[-1].operation.metadata["solver_id"] == "flow_unipc"


def test_cosmos_projection_preserves_dynamic_cfg_difference() -> None:
    projected = cosmos.project_cosmos3_request_extras(
        {
            "prefix_len": 8,
            "diffusion_params": {
                "mode": "policy",
                "guidance_scale": 2.5,
                "num_frames": 5,
                "height": 32,
                "width": 32,
                "action_chunk_size": 4,
            },
            "negative_input_ids": [1, 2],
        }
    )
    assert projected["diffusion_params"]["mode"] == "policy"
    assert cosmos.cosmos3_extend_tokens(projected["diffusion_params"]) == 6
    assert cosmos.plan_cosmos3_prefix_branches({"prefix_len": 8}, session_id="s") == (
        {"name": "cond", "prefix_len": 8, "session_id": "s"},
    )
    with pytest.raises(ValueError, match="negative_input_ids"):
        cosmos.project_cosmos3_request_extras(
            {"diffusion_params": {"guidance_scale": 2.0}}
        )
    with pytest.raises(ValueError, match="action_latents"):
        cosmos.project_cosmos3_request_extras(
            {"diffusion_params": {"mode": "forward_dynamics"}}
        )


def test_smolvla_projection_and_chunk_contract() -> None:
    request = smolvla.project_smolvla_request(
        {
            "prefix_len": 3,
            "prefix_page_ids": "[10,11,12]",
            "prefix_valid_mask": [True, True, False],
            "action_seed": 7,
            "diffusion_params": '{"num_steps":4}',
            "decode_context": '{"action_dim":7}',
        },
        default_num_steps=10,
        chunk_size=8,
        action_width=32,
    )
    assert request["num_steps"] == 4
    assert request["prefix_page_ids"] == (10, 11, 12)
    assert tuple(step.sigma for step in smolvla.build_smolvla_schedule(4).steps) == (
        1.0,
        0.75,
        0.5,
        0.25,
    )
    branch = smolvla.plan_smolvla_prefix_branches(request, session_id="s")[0]
    assert branch["name"] == "cond"
    assert branch["model_branch"] == "smolvla_action"
    chunk = smolvla.build_smolvla_action_chunk_contract(chunk_tokens=8)
    assert not chunk.current_bidirectional
    assert chunk.prefix_causal
    assert not chunk.publish_prefix_kv
    assert chunk.admission_tokens == 8


def test_second_wave_keeps_tp_sp_no_quantization_baseline() -> None:
    config = smolvla.build_smolvla_runtime_config()
    assert config.parallel.tp_size == 2
    assert config.parallel.sp_size == 2
    assert config.quantization.weight is None
    assert config.quantization.activation is None
    assert config.cache_acceleration.backend == "none"


@pytest.mark.parametrize("module", (cosmos, smolvla))
def test_second_wave_adapters_do_not_depend_on_legacy_runtime(module) -> None:
    source = Path(module.__file__).read_text(encoding="utf-8")
    assert "compute_flow.diffusion_v2." not in source
    assert "compute_flow.diffusion.sglang_backend" not in source
    assert "compute_flow.diffusion.request_cache" not in source
    assert "DiffusionSglangBackend" not in source
    assert "PipelineStage" not in source
    assert "ForwardBatch" not in source
