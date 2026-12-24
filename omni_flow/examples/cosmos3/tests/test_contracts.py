import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from omni_flow.compute_flow.diffusion.world_model import WorldModelMode
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.examples.cosmos3.contracts import (
    Cosmos3Request,
    format_json_video_prompt,
)
from omni_flow.examples.cosmos3.role_impl.diffusion_v2_adapter import (
    MIGRATION_SPEC,
    project_cosmos3_request_extras,
)
from omni_flow.examples.cosmos3.role_impl import diffusion as cosmos_diffusion
from omni_flow.examples.cosmos3.role_impl.diffusion import Cosmos3DiffusionBackend


def test_video_request_defaults_and_messages_prompt():
    request = Cosmos3Request.from_graph_value(
        {
            "model_variant": "edge",
            "mode": "i2v",
            "messages": [{"role": "user", "content": "move the cup"}],
            "image": "file:///tmp/frame.png",
        }
    )
    assert request.mode is WorldModelMode.IMAGE_TO_VIDEO
    assert request.prompt == "move the cup"
    assert request.diffusion_params()["model_variant"] == "edge"
    assert request.guidance_scale == 5.0
    assert request.use_system_prompt is False


def test_image_to_video_reaches_the_diffusion_v2_program():
    request = Cosmos3Request.from_graph_value(
        {
            "mode": "image_to_video",
            "prompt": "move",
            "image": "frame",
        }
    )
    assert "image_to_video" in MIGRATION_SPEC.variants
    projected = project_cosmos3_request_extras(
        {
            "diffusion_params": request.diffusion_params(),
            "negative_input_ids": [1],
        }
    )
    assert projected["diffusion_params"]["mode"] == "image_to_video"


def test_cache_dit_is_not_bypassed_by_cross_request_physical_batching():
    backend = SimpleNamespace(memory_manager=object(), model_path="/model")
    bundle = SimpleNamespace(orchestrator=object())
    with mock.patch.object(
        cosmos_diffusion,
        "build_paged_sglang_runtime",
        return_value=bundle,
    ) as build:
        orchestrator = Cosmos3DiffusionBackend._build_diffusion_orchestrator(
            backend,
            {"llm_backbone_params": {"max_running_requests": 4}},
        )

    assert orchestrator is bundle.orchestrator
    assert build.call_args.kwargs["max_request_batch_size"] == 1


@pytest.mark.parametrize("graph", ["graph_video.py", "graph_action.py", "graph_forward.py"])
def test_generator_prefill_declares_zero_global_kv_reuse(graph):
    # GEN-normalized K must not become a later UND prefix. The graph now
    # supplies the shared native prefix limit; no Python cache hook is used.
    parsed = GraphParser(str(Path(__file__).parents[1] / graph), cur_role=None).structured_graph
    prefill = parsed.interface_nodes["llm.interface.generate"]
    assert prefill.config["kv_prefix_len"] == 0
    assert prefill.config["only_prefill"] is True


def test_system_prompt_is_an_explicit_request_option():
    request = Cosmos3Request.from_graph_value(
        {
            "prompt": "continue driving",
            "mode": "text_to_video",
            "use_system_prompt": True,
        }
    )
    assert request.use_system_prompt is True
    assert "use_system_prompt" not in request.extra


def test_legacy_generator_step_is_accepted_but_not_persisted():
    request = Cosmos3Request.from_graph_value(
        {"prompt": "continue driving", "mode": "text_to_video", "step": 7}
    )
    assert "step" not in request.extra
    assert not hasattr(request, "step")


def test_nano_uses_its_native_guidance_default():
    request = Cosmos3Request.from_graph_value(
        {"model_variant": "nano", "mode": "text_to_video", "prompt": "drive"}
    )
    assert request.guidance_scale == 6.0
    assert request.flow_shift == 10.0


@pytest.mark.parametrize("variant", ["edge", "nano"])
@pytest.mark.parametrize("mode", ["policy", "inverse_dynamics"])
def test_action_generation_uses_upstream_defaults(variant, mode):
    media_key = "video" if mode == "inverse_dynamics" else "image"
    request = Cosmos3Request.from_graph_value(
        {
            "model_variant": variant,
            "mode": mode,
            "prompt": "act",
            media_key: "observation",
        }
    )
    assert request.action_chunk_size == 16
    assert request.num_frames == 17
    assert request.num_inference_steps == 30
    assert request.guidance_scale == 1.0
    assert request.flow_shift == 5.0


def test_action_generation_explicit_parameters_override_defaults():
    request = Cosmos3Request.from_graph_value(
        {
            "mode": "policy",
            "prompt": "act",
            "image": "observation",
            "action_chunk_size": 8,
            "num_frames": 9,
            "num_inference_steps": 12,
            "guidance_scale": 2.0,
            "flow_shift": 4.0,
        }
    )
    assert request.action_chunk_size == 8
    assert request.num_frames == 9
    assert request.num_inference_steps == 12
    assert request.guidance_scale == 2.0
    assert request.flow_shift == 4.0


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("num_inference_steps", "num_inference_steps"),
        ("guidance_scale", "guidance_scale"),
        ("flow_shift", "flow_shift"),
    ],
)
def test_solver_parameters_must_be_positive(field, message):
    with pytest.raises(ValueError, match=message):
        Cosmos3Request.from_graph_value(
            {"mode": "text_to_video", "prompt": "move", field: 0}
        )


def test_json_prompt_uses_actual_generation_metadata():
    prompt = '{"duration":"7s","fps":24,"resolution":{"H":720,"W":1280}}'
    formatted = format_json_video_prompt(
        prompt,
        {"num_frames": 121, "fps": 24.0, "height": 480, "width": 832},
    )
    assert json.loads(formatted) == {
        "duration": "5s",
        "fps": 24.0,
        "resolution": {"H": 480, "W": 832},
    }


def test_forward_dynamics_requires_media_and_action():
    base = {"prompt": "move", "mode": "forward_dynamics", "image": "frame"}
    with pytest.raises(ValueError, match="action chunk"):
        Cosmos3Request.from_graph_value(base)
    request = Cosmos3Request.from_graph_value(
        {
            **base,
            "action": [[0.0] * 8] * 16,
            "action_chunk_size": 16,
            "num_frames": 17,
            "domain_name": "umi",
        }
    )
    assert request.num_frames == 17
    assert request.action_chunk_size == 16
    assert request.guidance_scale == 1.0
    assert request.flow_shift == 5.0


def test_action_frame_alignment_is_strict():
    with pytest.raises(ValueError, match="num_frames"):
        Cosmos3Request.from_graph_value(
            {
                "prompt": "infer",
                "mode": "inverse_dynamics",
                "video": "clip",
                "action_chunk_size": 16,
                "num_frames": 20,
            }
        )


def test_raw_action_dimension_is_explicit_and_bounded():
    # Raw control width is a request contract, not inferred from padded tensors.
    request = Cosmos3Request.from_graph_value(
        {
            "prompt": "act",
            "mode": "policy",
            "image": "frame",
            "raw_action_dim": 14,
        }
    )
    assert request.raw_action_dim == 14
    assert request.diffusion_params()["raw_action_dim"] == 14
    with pytest.raises(ValueError, match="raw_action_dim"):
        Cosmos3Request.from_graph_value(
            {
                "prompt": "act",
                "mode": "policy",
                "image": "frame",
                "raw_action_dim": 65,
            }
        )


def test_video_frame_count_and_resolution_follow_vae_geometry():
    with pytest.raises(ValueError, match="4k\\+1"):
        Cosmos3Request.from_graph_value(
            {"prompt": "move", "mode": "text_to_video", "num_frames": 2}
        )
    with pytest.raises(ValueError, match="multiples of 16"):
        Cosmos3Request.from_graph_value(
            {"prompt": "move", "mode": "text_to_video", "height": 481}
        )
