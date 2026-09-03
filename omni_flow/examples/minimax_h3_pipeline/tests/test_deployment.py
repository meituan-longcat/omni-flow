from __future__ import annotations

import ast
from pathlib import Path

import yaml

from omni_flow.control_flow.graph.compiler import compile_graph
from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.deploy.launch.config import parse_resource_config
from omni_flow.examples.minimax_h3_pipeline.entry import Entry


ROOT = Path(__file__).resolve().parents[1]


def test_h3_graph_compiles_with_the_production_parser() -> None:
    parser = GraphParser(str(ROOT / "graph_generate.py"), cur_role=None)
    compiled = compile_graph(parser.structured_graph)
    assert compiled is not None
    assert len(parser.structured_graph.all_nodes) == 6
    assert tuple(parser.structured_graph.graph_call_nodes) == (
        "entry.graph_call.generate_video",
    )
    policy = Entry.GRAPH_HTTP_TERMINAL_POLICIES["generate_video"]
    assert policy.retain_keys == ("response",)
    assert policy.required_keys == ("response",)


def test_h3_deployment_names_and_component_placement_are_closed() -> None:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    resource = yaml.safe_load((ROOT / "resource.yaml").read_text(encoding="utf-8"))
    roles = resource["resources"]["resource_groups"][0]["roles"]
    role_names = {item["name"] for item in roles}
    assert role_names == {
        "request_parser",
        "context",
        "diffusion",
        "muxer",
        "entry",
    }
    assert set(config) == role_names
    by_name = {item["name"]: item for item in roles}
    assert by_name["context"]["resource"] == {
        "replicas": 1,
        "accelerator": 1,
        "nodes": 1,
        "layer": 0,
    }
    assert by_name["diffusion"]["resource"]["accelerator"] == 1
    assert by_name["diffusion"]["resource"]["layer"] == 0
    assert config["diffusion"]["backend_params"]["max_total_tokens"] == 70_000
    assert config["diffusion"]["backend_params"]["max_model_batch_rows"] == 1
    assert {
        config[role]["backend_params"]["max_total_tokens"]
        for role in ("request_parser", "context", "diffusion")
    } == {70_000}


def test_h3_resource_layout_has_two_distinct_accelerator_bundles() -> None:
    parsed = parse_resource_config(str(ROOT / "resource.yaml"))
    layout = parsed["resources"]["resource_groups"][0]["_layout"]
    assert (layout["acc_total"], layout["num_nodes"], layout["acc_per_node"]) == (
        2,
        2,
        1,
    )
    assert layout["role_slices"]["context"] == [[0]]
    assert layout["role_slices"]["diffusion"] == [[1]]


def test_h3_tp2_layout_exposes_one_two_gpu_bundle_without_silent_fallback() -> None:
    config = yaml.safe_load(
        (ROOT / "config_ref2va_tp2.yaml").read_text(encoding="utf-8")
    )
    assert config["diffusion"]["backend_params"]["tensor_parallel_size"] == 2
    assert config["diffusion"]["backend_params"]["max_model_batch_rows"] == 2
    assert config["diffusion"]["backend_params"]["max_batch_total_tokens"] == 140_000
    assert config["entry"]["max_running_requests"] == 4
    parsed = parse_resource_config(str(ROOT / "resource_tp2.yaml"))
    layout = parsed["resources"]["resource_groups"][0]["_layout"]
    assert (layout["acc_total"], layout["num_nodes"], layout["acc_per_node"]) == (
        2,
        1,
        2,
    )
    assert layout["role_local_ids"]["diffusion"] == [[[0, 1]]]
    assert layout["role_local_ids"]["context"] == [[[0]]]
    assert layout["role_layers"]["diffusion"] == 0
    assert layout["role_layers"]["context"] == 1


def test_quantized_and_offload_profiles_keep_c4_graph_concurrency() -> None:
    for name in (
        "config_ref2va_fp8_shared.yaml",
        "config_ref2va_int8_shared.yaml",
        "config_ref2va_int8_offload.yaml",
    ):
        config = yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))
        assert config["entry"]["max_running_requests"] == 4
        # These memory-constrained profiles may execute one physical row at a
        # time, but that is a scheduler resource limit rather than an Entry
        # serialization contract.
        assert config["diffusion"]["backend_params"]["max_model_batch_rows"] == 1


def test_tp2_cache_dit_profile_changes_only_the_cache_policy() -> None:
    base = yaml.safe_load((ROOT / "config_tp2.yaml").read_text(encoding="utf-8"))
    cached = yaml.safe_load(
        (ROOT / "config_tp2_cache_dit.yaml").read_text(encoding="utf-8")
    )
    policy = cached["diffusion"]["backend_params"].pop("cache_dit")

    assert cached == base
    assert policy == {
        "profile": "dbcache",
        "warmup_steps": 2,
        "threshold": 0.02,
        "max_continuous_skips": 1,
    }


def test_ci_uses_the_tp2_cache_dit_profile_for_every_request() -> None:
    manifest = yaml.safe_load(
        (ROOT / "ci/ci.yaml").read_text(encoding="utf-8")
    )
    deployment = manifest["deployments"]["tp2_local"]
    start = deployment["nodes"][0]["start"]
    cache_config = "omni_flow/examples/minimax_h3_pipeline/config_tp2_cache_dit.yaml"
    assert f"OMNI_FLOW_H3_CONFIG_PATH={cache_config}" in start
    assert manifest["platforms"]["gpu"]["config"] == cache_config


def test_h3_opt_in_performance_profiles_keep_explicit_safety_gates() -> None:
    optimized = yaml.safe_load(
        (ROOT / "config_ref2va_optimized.yaml").read_text(encoding="utf-8")
    )["diffusion"]["backend_params"]
    assert optimized["attention_backend"] == "auto"
    assert optimized["compile_mode"] == "regional"
    assert optimized["max_model_batch_rows"] == 2
    assert optimized["max_batch_total_tokens"] == 140_000
    optimized_context = yaml.safe_load(
        (ROOT / "config_ref2va_optimized.yaml").read_text(encoding="utf-8")
    )["context"]["backend_params"]
    assert optimized_context["parallel_decode"] is True

    sp = yaml.safe_load((ROOT / "config_ref2va_sp2.yaml").read_text(encoding="utf-8"))[
        "diffusion"
    ]["backend_params"]
    assert sp["tensor_parallel_size"] == 1
    assert sp["sequence_parallel_size"] == 2
    assert sp["max_model_batch_rows"] == 2
    assert sp["max_batch_total_tokens"] == 140_000

    hybrid = yaml.safe_load(
        (ROOT / "config_ref2va_tp2_sp2.yaml").read_text(encoding="utf-8")
    )["diffusion"]["backend_params"]
    assert hybrid["tensor_parallel_size"] == 2
    assert hybrid["sequence_parallel_size"] == 2
    assert hybrid["max_model_batch_rows"] == 2
    parsed = parse_resource_config(str(ROOT / "resource_tp2_sp2.yaml"))
    layout = parsed["resources"]["resource_groups"][0]["_layout"]
    assert layout["role_local_ids"]["diffusion"] == [[[0, 1, 2, 3]]]

    graph = yaml.safe_load(
        (ROOT / "config_ref2va_cuda_graph.yaml").read_text(encoding="utf-8")
    )["diffusion"]["backend_params"]
    assert graph["compile_mode"] == "cuda_graph"
    assert graph["max_capture_buckets"] == 8
    assert graph["compile_single_flight"] is True

    compressed = yaml.safe_load(
        (ROOT / "config_ref2va_int8_offload.yaml").read_text(encoding="utf-8")
    )["diffusion"]["backend_params"]
    assert compressed["quantization"]["weight"] == "int8_weight_only"
    assert compressed["offload"]["mode"] == "layer"
    assert compressed["offload"]["overlap"] is False

    for filename, profile in (
        ("config_ref2va_int8_shared.yaml", "int8_weight_only"),
        ("config_ref2va_fp8_shared.yaml", "fp8_weight_only"),
    ):
        shared = yaml.safe_load((ROOT / filename).read_text(encoding="utf-8"))[
            "diffusion"
        ]["backend_params"]
        assert shared["shared_weights"] is True
        assert shared["quantization"]["weight"] == profile
        assert shared["offload"]["mode"] == "none"


def test_h3_example_has_no_external_diffusion_runtime_dependency() -> None:
    forbidden = ("vllm_omni", "sglang.multimodal_gen")
    for path in sorted(ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            modules: tuple[str, ...] = ()
            if isinstance(node, ast.Import):
                modules = tuple(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                modules = (node.module or "",)
            assert not any(
                module == prefix or module.startswith(prefix + ".")
                for module in modules
                for prefix in forbidden
            ), f"forbidden diffusion dependency in {path}: {modules}"


def test_h3_start_keeps_stream_consumers_alive_through_long_denoise() -> None:
    source = (ROOT / "start.sh").read_text(encoding="utf-8")
    assert (
        'export __OMNI_FLOW_REMOTE_CONTEXT_IDLE_TTL_SEC__="${OMNI_FLOW_H3_REMOTE_CONTEXT_IDLE_TTL_SEC:-1800}"'
        in source
    )
