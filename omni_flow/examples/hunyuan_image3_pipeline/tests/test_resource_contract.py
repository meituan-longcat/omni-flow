# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from types import SimpleNamespace

import yaml

from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3 import (
    HunyuanImage3ForCausalLM,
)


_EXAMPLE_ROOT = Path(__file__).resolve().parents[1]


def test_diffusion_explicitly_joins_the_shared_weight_load_protocol():
    resource = yaml.safe_load(
        (_EXAMPLE_ROOT / "e2e" / "resource.yaml").read_text(encoding="utf-8")
    )
    roles = resource["resources"]["resource_groups"][0]["roles"]
    diffusion = next(role for role in roles if role["name"] == "diffusion")
    env_vars = diffusion["ray_actor_options"]["env_vars"]

    assert env_vars["OMNI_FLOW_SHARED_WEIGHT"] == "1"

    config = yaml.safe_load(
        (_EXAMPLE_ROOT / "e2e" / "config.yaml").read_text(encoding="utf-8")
    )
    backbone = config["diffusion"]["llm_backbone_params"]
    assert not backbone.get("cpu_offload_gb")


def test_hunyuan_moe_uses_the_same_tp2_ep2_topology_in_both_roles():
    config = yaml.safe_load(
        (_EXAMPLE_ROOT / "e2e" / "config.yaml").read_text(encoding="utf-8")
    )

    llm = config["llm"]["backend_params"]
    diffusion = config["diffusion"]["llm_backbone_params"]
    assert (llm["tp_size"], llm["ep_size"]) == (2, 2)
    assert (diffusion["tensor_parallel_size"], diffusion["ep_size"]) == (2, 2)
    assert llm["moe_runner_backend"] == "triton"
    assert diffusion["moe_runner_backend"] == "triton"
    # Graph transport discovers the complete TP device set from the runtime;
    # no model/consumer-specific device or output rank is pinned in YAML.
    assert "external_forward_io_device" not in diffusion
    assert "external_forward_output_rank" not in diffusion
    assert "graph_output_device" not in config["diffusion"]["backend_params"]
    assert not llm.get("quantization")
    assert not diffusion.get("quantization")


def test_hunyuan_exposes_all_64_routed_experts_to_sglang_ep_location():
    location = HunyuanImage3ForCausalLM.get_model_config_for_expert_location(
        SimpleNamespace(num_hidden_layers=32, num_experts=64)
    )

    assert location.num_layers == 32
    assert location.num_logical_experts == 64
    assert location.num_logical_experts % 2 == 0


def test_validated_hunyuan_performance_profile_is_the_default():
    config = yaml.safe_load(
        (_EXAMPLE_ROOT / "e2e" / "config.yaml").read_text(encoding="utf-8")
    )

    cache = config["diffusion"]["llm_backbone_params"][
        "cache_acceleration"
    ]["cache_dit"]
    assert cache["threshold"] == 0.1
    assert cache["max_continuous_skips"] == 2
    assert config["llm"]["backend_params"]["ragged_physical_batching"] is False
    assert config["diffusion"]["llm_backbone_params"][
        "cfg_physical_batching"
    ] is True
    assert "max_total_tokens" not in config["llm"]["backend_params"]
    assert "max_total_tokens" not in config["diffusion"]["llm_backbone_params"]
    assert config["diffusion"]["llm_backbone_params"][
        "max_running_requests"
    ] == 16
    assert (
        "orchestrator_max_inflight_requests"
        not in config["diffusion"]["llm_backbone_params"]
    )
    assert config["llm"]["backend_params"]["max_running_requests"] == 16
    assert "kv_allocation_timeout" not in config["llm"]["backend_params"]
    assert config["llm"]["backend_params"]["enable_deterministic_inference"] is True
    assert config["entry"]["max_running_requests"] == 16

    encoder = config["vae_encoder"]
    assert encoder["dynamic_batching"]["encode"]["max_batch_size"] == 1
    assert encoder["backend_params"]["vae_enable_tiling"] is False
    assert encoder["backend_params"]["release_cuda_cache_after_encode"] is True

    decoder = config["vae"]
    assert decoder["dynamic_batching"]["decode"]["max_batch_size"] == 1
    assert decoder["backend_params"]["vae_enable_tiling"] is False
    assert decoder["backend_params"]["vae_memory_format"] == "channels_last_3d"
    assert decoder["backend_params"]["release_cuda_cache_after_decode"] is True
    assert decoder["backend_params"]["png_compress_level"] == 1
    assert decoder["backend_params"]["vae_tile_sample_min_size"] == 640

    resource = yaml.safe_load(
        (_EXAMPLE_ROOT / "e2e" / "resource.yaml").read_text(encoding="utf-8")
    )
    memory_manager = resource["resources"]["resource_groups"][0][
        "memory_manager"
    ]
    assert "hbm_capacity_gb" not in memory_manager
    assert "offload_timeout_s" not in memory_manager
    assert "upload_timeout_s" not in memory_manager


def test_ci_run_producers_fit_the_shared_request_capacity():
    ci = yaml.safe_load(
        (_EXAMPLE_ROOT / "ci" / "ci.yaml").read_text(encoding="utf-8")
    )
    config = yaml.safe_load(
        (_EXAMPLE_ROOT / "e2e" / "config.yaml").read_text(encoding="utf-8")
    )

    producer_count = ci["execution"]["max_parallel_runs"]
    sender_count = ci["execution"]["max_service_concurrency"]
    service_capacity = config["entry"]["max_running_requests"]

    assert producer_count == 8
    assert sender_count == 8
    assert service_capacity == 16
    assert sender_count <= service_capacity


def test_realworldqa_enables_the_checkpoint_empty_answer_retry_profile():
    ci = yaml.safe_load(
        (_EXAMPLE_ROOT / "ci" / "ci.yaml").read_text(encoding="utf-8")
    )
    benchmark = next(
        suite for suite in ci["suites"] if suite["id"] == "benchmark_performance"
    )
    realworldqa = next(
        run for run in benchmark["runs"] if run["id"] == "realworldqa_c4"
    )

    assert "--model-profile hunyuan_image3_reasoning_retry" in realworldqa["command"]
    assert "--request-attempts 2" in realworldqa["command"]
