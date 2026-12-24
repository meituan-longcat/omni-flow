"""Contract & graph compilation tests for Qwen3-Omni Thinker PD + Talker session_hold."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import contextlib
import io
import yaml

import pytest

from omni_flow.ci.discovery import discover_example_stages
from omni_flow.ci.manifest import load_manifest
from omni_flow.ci.workload_profile import _numeric_flag, apply_workload_profile
from omni_flow.control_flow.sdk.graph import GraphParser, compile_graph
from omni_flow.examples.qwen3_omni.role_impl.thinker import Qwen3OmniThinkerRole


EXAMPLE_DIR = Path(__file__).resolve().parents[1]


def test_qwen3_omni_pd_graph_compiles_with_thinker_peer_and_talker_single_kv():
    graph = EXAMPLE_DIR / "graph_pd.py"
    with contextlib.redirect_stdout(io.StringIO()):
        parser = GraphParser(str(graph), cur_role=None)
        parsed = parser.structured_graph
    compiled = compile_graph(parsed)
    assert compiled is not None
    assert set(parsed.roles) == {
        "audio_decoder",
        "audio_encoder",
        "entry",
        "talker",
        "thinker",
        "thinker_prefill",
        "vision_encoder",
    }
    scopes = {
        tuple(sorted(roles)): set(names)
        for names, roles in parser.get_reachable_global_param_groups("entry", "chat")
    }
    assert scopes[("thinker", "thinker_prefill")] == {"thinker_kv_cache"}
    assert scopes[("talker",)] == {"talker_kv_cache"}

    nodes = parsed.interface_nodes
    assert nodes["entry.interface.parse_request"].config["request_parser"]["source_role"] == "thinker_prefill"
    assert nodes["thinker_prefill.interface.generate"].config["as_llm_prefill"] is True


def test_qwen3_omni_pd_config_and_resource_declare_session_hold():
    cfg = yaml.safe_load((EXAMPLE_DIR / "config_pd.yaml").read_text(encoding="utf-8"))
    res = yaml.safe_load((EXAMPLE_DIR / "resource_pd.yaml").read_text(encoding="utf-8"))

    assert cfg["thinker_prefill"]["session_hold"] is True
    assert cfg["thinker_prefill"]["append_inputs"] is False
    assert cfg["thinker_prefill"]["backend_params"]["thinker_pd_stage"] == "prefill"

    assert cfg["thinker"]["session_hold"] is True
    assert cfg["thinker"]["append_inputs"] is True
    assert cfg["thinker"]["backend_params"]["thinker_pd_stage"] == "decode"
    assert "enable_return_hidden_states" not in cfg["thinker"]["backend_params"]

    assert cfg["talker"]["session_hold"] is True
    assert cfg["talker"]["append_inputs"] is True

    roles = {role["name"]: role for role in res["resources"]["resource_groups"][0]["roles"]}
    assert set(roles) == {
        "thinker_prefill",
        "thinker",
        "vision_encoder",
        "talker",
        "audio_encoder",
        "audio_decoder",
        "entry",
    }
    assert roles["talker"]["resource"]["replicas"] == 1
    assert roles["thinker_prefill"]["resource"]["replicas"] == 1
    assert roles["thinker"]["resource"]["replicas"] == 1


def test_thinker_role_pd_stage_disables_prefill_only_exports_on_decode(monkeypatch):
    import omni_qwen3_omni_input_native

    captured = []
    monkeypatch.setattr(
        omni_qwen3_omni_input_native,
        "thinker_service",
        lambda chunk, streaming, res, initial=None, cont=False, skip=False, pd_stage="unified": (
            captured.append((chunk, streaming, initial, cont, skip, pd_stage)) or f"svc:{pd_stage}"
        ),
    )

    for stage in ("prefill", "decode"):
        role = object.__new__(Qwen3OmniThinkerRole)
        role._thinker_pd_stage = stage
        role._talker_bridge_streaming_enabled = True
        role._talker_bridge_chunk_tokens = 8
        role._talker_bridge_initial_chunk_tokens = 8
        role._talker_continuous_stream_enabled = False
        role._skip_text_only_hidden_states = False
        role.config = {"session_hold": True, "append_inputs": stage == "decode"}
        role.model_config = {
            "im_start_token_id": 151644,
            "user_token_id": 872,
            "talker_config": {"accept_hidden_layer": 24},
            "thinker_config": {
                "image_token_id": 151655,
                "video_token_id": 151656,
                "vision_start_token_id": 151652,
                "audio_token_id": 151675,
                "audio_start_token_id": 151669,
                "position_id_per_seconds": 25,
                "vision_config": {"spatial_merge_size": 2, "deepstack_visual_indexes": []},
            },
        }
        role.all_cache_info = [("qwen3_omni_mrope_positions", "int64", 3)]
        role.memory_manager = SimpleNamespace(
            _resources=SimpleNamespace(export_output_service=lambda: object())
        )
        assert role._native_talker_prefix_enabled() is (stage != "decode")
        decl, _ = role._native_prompt_hook()
        assert decl["prompt_tail_fields"] == ["qwen3_omni_mrope_positions"]
        assert ("prefix_limit" in decl) is (stage != "decode")
        assert role._native_business_hook() == f"svc:{stage}"

    assert captured == [
        (8, True, 8, False, False, "prefill"),
        (8, True, 8, False, False, "decode"),
    ]


def test_qwen3_omni_ci_manifest_declares_pd_session_hold_deployments_and_suites():
    manifest = load_manifest(EXAMPLE_DIR / "ci" / "ci.yaml")
    for deployment_id in ("local_pd", "streaming_c1_pd"):
        assert deployment_id in manifest.deployments
        assert deployment_id in manifest.platforms["gpu"].deployments
        deployment = manifest.deployments[deployment_id]
        assert any(
            path.endswith("omni_flow/examples/qwen3_omni/start_pd.sh")
            for path in deployment.identity_files
        )
        assert any(
            path.endswith("omni_flow/examples/qwen3_omni/config_pd.yaml")
            for path in deployment.identity_files
        )
        assert "omni_flow/examples/qwen3_omni/start_pd.sh" in deployment.nodes[0].start
        assert deployment.nodes[0].resources.accelerator_count == 2

    suites = {suite.id: suite for suite in manifest.suites}
    assert suites["combined_quality_pd"].deployment == "local_pd"
    assert {run.id for run in suites["combined_quality_pd"].runs} == {
        "voicebench_mmsu",
        "image_audio_reply",
        "synthetic_all_inputs",
    }
    assert suites["streaming_audio_pd"].deployment == "streaming_c1_pd"
    assert [run.id for run in suites["streaming_audio_pd"].runs] == ["image_audio_c1"]
    assert suites["realtime_cancel_stability_pd"].deployment == "local_pd"
    cancel_run = suites["realtime_cancel_stability_pd"].runs[0]
    assert cancel_run.id == "repeated_cancel_recovery"
    assert "--recovery-policy-config omni_flow/examples/qwen3_omni/config_pd.yaml" in cancel_run.command

    cancel_task = next(task for task in manifest.coverage.tasks if task.id == "realtime_cancel_recovery_pd")
    assert cancel_task.tiers.functional.runs == ["realtime_cancel_stability_pd/repeated_cancel_recovery"]

    for profile, expected_cycles in (("quick", 8), ("release", 128)):
        profiled = apply_workload_profile(
            load_manifest(EXAMPLE_DIR / "ci" / "ci.yaml"),
            profile,
            suite_ids=["realtime_cancel_stability_pd"],
        )
        profiled_cancel = next(
            suite for suite in profiled.suites if suite.id == "realtime_cancel_stability_pd"
        ).runs[0]
        assert _numeric_flag(profiled_cancel.command, "cycles") == expected_cycles

    repo_root = EXAMPLE_DIR.parents[2]
    discovered_pd_suites = {
        stage["suite"]
        for stage in discover_example_stages(repo_root)
        if stage["name"] == "qwen3_omni" and stage["suite"].endswith("_pd")
    }
    assert discovered_pd_suites == {
        "combined_quality_pd",
        "streaming_audio_pd",
        "realtime_cancel_stability_pd",
    }
