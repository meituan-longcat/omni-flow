"""Contract tests for Qwen4-35B-A3B EPD graphs, configs, resources, and entry."""
from __future__ import annotations

from pathlib import Path

import yaml

from omni_flow.examples.qwen4.entry import Entry, MODEL_ID, build_openai_envelope

EXAMPLE_DIR = Path(__file__).resolve().parents[1]


def test_qwen4_entry_protocol_and_envelope():
    spec = Entry.OUTPUT_PROTOCOLS["send_request"]
    assert spec["kind"] == "tokens"
    assert spec["reasoning_tags"] is True
    assert spec["initial_in_reasoning"] is False
    assert spec["tools"] is True

    envelope = build_openai_envelope(
        {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 32,
        }
    )
    assert envelope["name"] == "send_request"
    assert envelope["input_params"]["input_request"]["graph_name"] == "send_request"


def test_qwen4_config_declares_cpu_ple_offload_and_aligned_pages():
    cfg = yaml.safe_load((EXAMPLE_DIR / "config_epd_cache_aware.yaml").read_text())
    llm = cfg["llm"]
    bp = llm["backend_params"]
    assert llm["sequence_checkpoint_stride"] == 64
    assert bp["page_size"] == 64
    assert bp["ple_offload_embedding"] is True
    assert bp["ple_offload_backend"] == "pinned"
    assert bp["speculative_algorithm"] == "EAGLE"
    assert bp["speculative_num_steps"] == 2
    assert bp["speculative_eagle_topk"] == 1
    assert bp["speculative_num_draft_tokens"] == 3
    assert bp["json_model_override_args"]["language_model_only"] is True
    assert bp["json_model_override_args"]["omni_architectures"] == [
        "OmniQwen4SplitForConditionalGeneration"
    ]
    assert cfg["llm_prefill"]["__extends__"] == "llm"
    assert cfg["llm_prefill_long"]["__extends__"] == "llm"
    assert (
        cfg["vision_encoder"]["backend_params"]["hook_class"]
        == "omni_flow.examples.qwen4.role_impl.vision_encoder.Qwen4VisionEncoderHook"
    )
    assert cfg["vision_encoder"]["backend_params"]["device"] == "cpu"


def test_qwen4_two_group_four_host_resource_topologies():
    for fname, prefill_roles in (
        ("resource_4node_epd.yaml", {"llm_prefill", "vision_encoder", "entry"}),
        (
            "resource_4node_short_long_epd.yaml",
            {"llm_prefill", "llm_prefill_long", "vision_encoder", "entry"},
        ),
    ):
        res = yaml.safe_load((EXAMPLE_DIR / fname).read_text())["resources"]
        assert res["scheduling"]["enabled"] is True
        assert res["scheduling"]["cache_affinity"]["enabled"] is True
        assert "secondary_dispatch" in res["scheduling"]
        assert "role_overrides" in res["scheduling"]
        assert set(res["scheduling"]["role_overrides"].keys()) >= {"llm_prefill", "llm"}
        if "llm_prefill_long" in prefill_roles:
            assert res["scheduling"]["secondary_dispatch"]["enabled"] is True
            assert "llm_prefill_long" in res["scheduling"]["role_overrides"]
        groups = {g["name"]: g for g in res["resource_groups"]}
        assert set(groups.keys()) == {"prefill_group", "decode_group"}
        expected_min = 1 if "llm_prefill_long" in prefill_roles else 2
        for gname, grp in groups.items():
            assert grp["min_group_count"] == expected_min, (
                f"{fname}:{gname} should declare min_group_count={expected_min}"
            )
            assert grp["placement_strategy"] == "STRICT_PACK"
            role_names = {r["name"] for r in grp["roles"]}
            assert {"entry", "vision_encoder"}.issubset(role_names)
        assert {r["name"] for r in groups["prefill_group"]["roles"]} == prefill_roles
        assert {r["name"] for r in groups["decode_group"]["roles"]} == {
            "llm",
            "vision_encoder",
            "entry",
        }


def test_qwen4_graphs_compile_cleanly():
    from omni_flow.control_flow.sdk.graph import GraphParser

    for graph_name in (
        "graph.py",
        "graph_pd.py",
        "graph_epd.py",
        "graph_epd_cache_aware.py",
        "graph_epd_cache_aware_inspect.py",
    ):
        path = EXAMPLE_DIR / graph_name
        src = path.read_text()
        if "epd" in graph_name:
            assert 'KeyedLoadBalance(input_key_name="image_url")' in src
            assert '"implementation": "entry.parse_multimodal_request"' in src
        compiled = GraphParser(str(path)).compile()
        assert compiled is not None

    ca_src = (EXAMPLE_DIR / "graph_epd_cache_aware.py").read_text()
    assert "vision_encoder.inspect_meta" not in ca_src
    assert '"modality_meta_mode": "local_rust"' in ca_src
    assert "entry.cache_route" in ca_src
    assert "llm_prefill_long" in ca_src
    assert "to_short_prefill" in ca_src
    assert "to_long_prefill" in ca_src
    assert '"llm_prefill_long": {"upstream": ["llm_prefill"], "downstream": ["llm"]}' in ca_src

    inspect_src = (EXAMPLE_DIR / "graph_epd_cache_aware_inspect.py").read_text()
    assert "vision_encoder.inspect_meta" in inspect_src
    assert '"modality_meta_mode": "encoder_inspect"' in inspect_src
    assert "entry.cache_route" in inspect_src
    assert "llm_prefill_long" in inspect_src
    assert "to_short_prefill" in inspect_src
    assert "to_long_prefill" in inspect_src
    assert '"llm_prefill_long": {"upstream": ["llm_prefill"], "downstream": ["llm"]}' in inspect_src


def test_qwen4_distributed_2node_and_ci_manifest_contract():
    import subprocess
    from omni_flow.ci.manifest import load_manifest

    cfg_2node = yaml.safe_load((EXAMPLE_DIR / "config_pd_2node.yaml").read_text())
    bp = cfg_2node["llm"]["backend_params"]
    assert bp["ple_offload_embedding"] is True
    assert bp["ple_offload_backend"] == "pinned"
    assert bp["page_size"] == 64
    assert bp["speculative_algorithm"] == "EAGLE"
    assert bp["dcp_size"] == "${OMNI_FLOW_DECODE_DCP}"
    assert cfg_2node["llm_prefill"]["backend_params"]["dcp_size"] == "${OMNI_FLOW_PREFILL_DCP}"

    res_2node = (EXAMPLE_DIR / "resource_pd_2node.yaml").read_text()
    assert "omni_flow.examples.qwen4.entry.Entry" in res_2node
    assert "omni_flow.role: decode" in res_2node
    assert "omni_flow.role: prefill" in res_2node

    res_1node_epd = yaml.safe_load((EXAMPLE_DIR / "resource_epd_1node.yaml").read_text())["resources"]
    assert res_1node_epd["scheduling"]["secondary_dispatch"]["enabled"] is True
    epd_roles = {r["name"] for r in res_1node_epd["resource_groups"][0]["roles"]}
    assert epd_roles == {"vision_encoder", "llm_prefill", "llm", "entry"}

    for script in ("start.sh", "start_pd.sh", "start_pd_2node.sh", "start_epd_cache_aware.sh"):
        proc = subprocess.run(["bash", "-n", str(EXAMPLE_DIR / script)], capture_output=True, text=True)
        assert proc.returncode == 0, f"{script}: {proc.stderr}"

    manifest = load_manifest(EXAMPLE_DIR / "ci" / "ci.yaml")
    suite_ids = {s.id for s in manifest.suites}
    assert {
        "linear_state",
        "http_smoke",
        "pd_http_smoke",
        "epd_cache_aware_smoke",
        "remote_pd_2node_smoke",
        "remote_pd_2node_dcp2_smoke",
        "remote_epd_4node_cache_aware",
        "remote_epd_4node_het_cache_aware",
    }.issubset(suite_ids)
    assert manifest.deployments["remote_pd_2node_1p1d"].strategy == "distributed"
    assert manifest.deployments["remote_pd_2node_dcp2"].strategy == "distributed"
    assert manifest.deployments["remote_epd_4node_short_long"].strategy == "distributed"
    assert manifest.deployments["remote_epd_4node_het_short_long"].strategy == "distributed"
    assert len(manifest.deployments["remote_epd_4node_short_long"].nodes) == 4
    assert len(manifest.deployments["remote_epd_4node_het_short_long"].nodes) == 4

    cfg_het = yaml.safe_load((EXAMPLE_DIR / "config_epd_4node_het.yaml").read_text())
    assert cfg_het["llm"]["backend_params"]["tensor_parallel_size"] == 1
    assert cfg_het["llm_prefill"]["backend_params"]["tensor_parallel_size"] == 2
    assert cfg_het["llm_prefill"]["backend_params"]["ep_size"] == 2
    long_bp = cfg_het["llm_prefill_long"]["backend_params"]
    assert long_bp["tensor_parallel_size"] == 2
    assert long_bp["attn_cp_size"] == 2
    assert long_bp["enable_prefill_cp"] is True
    assert long_bp["cp_strategy"] == "zigzag"
    assert long_bp["dcp_size"] == 1
    res_het = yaml.safe_load((EXAMPLE_DIR / "resource_4node_het_epd.yaml").read_text())["resources"]
    het_groups = {g["name"]: g for g in res_het["resource_groups"]}
    assert set(het_groups) == {"prefill_long_group", "prefill_short_group", "decode_group"}

    from omni_flow.ci.discovery import discover_example_stages, select_discovered_stages

    repo_root = EXAMPLE_DIR.parents[2]
    pipeline_cfg = yaml.safe_load((repo_root / "omni_flow/ci/pipeline.yaml").read_text())
    stages = discover_example_stages(repo_root, pipeline_cfg["discovery"])
    selected, skipped, _ = select_discovered_stages(
        stages,
        model_names=["qwen4"],
        suite_ids=["remote_pd_2node_smoke", "remote_pd_2node_dcp2_smoke"],
    )
    assert [stage["suite"] for stage in selected] == ["remote_pd_2node_smoke"]
    assert not any(stage["suite"] == "remote_pd_2node_dcp2_smoke" for stage in selected)
    dcp2_skipped = [
        stage
        for stage in skipped
        if stage["name"] == "qwen4" and stage["suite"] == "remote_pd_2node_dcp2_smoke"
    ]
    assert len(dcp2_skipped) == 1
    assert dcp2_skipped[0]["verdict"] == "skipped"
    assert dcp2_skipped[0]["skip_source"] == "config_override"


def test_qwen4_prepare_forward_batch_binds_global_mrope_positions_for_cp_and_qsa():
    import torch
    from types import SimpleNamespace
    from omni_flow.examples.qwen3_vl.role_impl.request_inputs import (
        MROPE_POSITIONS_KEY,
        Qwen3VLRequestInputs,
    )

    packed = torch.tensor(
        [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], dtype=torch.int64
    )
    batch = SimpleNamespace(
        request_cache_input={MROPE_POSITIONS_KEY: packed},
        mrope_positions=None,
    )
    mixin = object.__new__(Qwen3VLRequestInputs)
    mixin.prepare_forward_batch(batch)
    assert batch.mrope_positions is not None
    assert batch.mrope_positions.shape == (3, 4)
    assert batch.mrope_positions.is_contiguous()
    torch.testing.assert_close(batch.mrope_positions, packed.transpose(0, 1).contiguous())
