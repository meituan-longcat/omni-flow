# SPDX-License-Identifier: Apache-2.0
"""Cross-example Diffusion V2 deployment topology acceptance."""

from __future__ import annotations

from pathlib import Path

import yaml

from omni_flow.deploy.launch.config import parse_resource_config


ROOT = Path(__file__).resolve().parents[3]


def _tp(value: dict, key: str) -> int:
    section = value[key]
    params = section.get("llm_backbone_params", section.get("backend_params", {}))
    return int(params.get("tensor_parallel_size", params.get("tp_size", 1)))


def test_llm_and_diffusion_use_aligned_parallel_topologies() -> None:
    examples = (
        "lance_pipeline",
        "bagel_pipeline",
        "cosmos3",
        "smolvla",
    )
    for name in examples:
        directory = ROOT / "omni_flow" / "examples" / name
        config = yaml.safe_load((directory / "config.yaml").read_text())
        llm_tp = _tp(config, "llm")
        assert llm_tp == _tp(config, "diffusion"), name
        assert llm_tp in (1, 2), name

        if name == "smolvla":
            for role in ("llm", "diffusion"):
                params = config[role].get(
                    "llm_backbone_params", config[role].get("backend_params", {})
                )
                override = params["json_model_override_args"]
                # The 15/5-head checkpoint uses replicated heads under TP2.
                assert override["num_attention_heads"] == 15 * llm_tp
                assert override["num_key_value_heads"] == 5 * llm_tp

        resources = parse_resource_config(str(directory / "resource.yaml"))
        layout = resources["resources"]["resource_groups"][0]["_layout"]
        assert layout["acc_total"] == 2, name
        assert len(layout["role_local_ids"]["llm"][0][0]) == llm_tp, name
        assert len(layout["role_local_ids"]["diffusion"][0][0]) == llm_tp, name
        if llm_tp == 1:
            # A one-GPU-per-role setup must use distinct physical bundles.
            assert layout["role_slices"]["llm"] != layout["role_slices"]["diffusion"], name
        else:
            assert layout["role_slices"]["llm"] == layout["role_slices"]["diffusion"], name

        if name == "smolvla":
            ci = yaml.safe_load((directory / "ci" / "ci.yaml").read_text())
            node = ci["deployments"]["local"]["nodes"][0]
            assert node["resources"]["accelerator_count"] == 2


def test_hunyuan_llm_and_diffusion_remain_tp2_aligned() -> None:
    directory = ROOT / "omni_flow" / "examples" / "hunyuan_image3_pipeline" / "e2e"
    config = yaml.safe_load((directory / "config.yaml").read_text())
    assert int(config["llm"]["backend_params"]["tp_size"]) == 2
    assert _tp(config, "diffusion") == 2
    resources = parse_resource_config(str(directory / "resource.yaml"))
    layout = resources["resources"]["resource_groups"][0]["_layout"]
    assert layout["role_local_ids"]["llm"] == [[[0, 1]]]
    assert layout["role_local_ids"]["diffusion"] == [[[0, 1]]]
