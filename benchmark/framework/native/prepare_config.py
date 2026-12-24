#!/usr/bin/env python3
"""Derive a native numerical-mask deployment from a frozen production plan."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import yaml


def prepare(*, source, base_plan, checkpoint, output, stage_mask="none"):
    source, checkpoint, output = source.resolve(), checkpoint.resolve(), output.resolve()
    base = json.loads(base_plan.read_text())
    if stage_mask not in ("none", "kv_resources"):
        raise ValueError("unsupported native numerical stage mask")
    if stage_mask != "none" and base["history"]:
        raise ValueError("KV resource mask does not support history plans")
    config = yaml.safe_load(Path(base["config"]).read_text())
    resource = yaml.safe_load(Path(base["resource"]).read_text())
    graph = Path(base["graph"])
    raw = json.loads((checkpoint / "config.json").read_text())
    text = raw.get("text_config", raw)
    declaration = dict(layers=text["num_hidden_layers"],
        kv_width=text["kv_lora_rank"] + text["qk_rope_head_dim"], hidden_size=text["hidden_size"],
        dtype="bfloat16", usable_pages=base["expected"]["usable_gpu_pages"], device="cuda:0",
        resource_kind="token_pages", decode_delay_ms=10, stage_mask=stage_mask)
    dtype = text.get("torch_dtype", text.get("dtype", "bfloat16"))
    if dtype != "bfloat16":
        raise ValueError("native numerical mask currently requires explicit BF16 checkpoint geometry")
    old = config["llm"]["backend_params"]
    keys = ("request_cache_config", "history_info_page_count", "history_info_capacity_ratio",
            "page_size", "context_length", "max_total_tokens", "max_running_requests",
            "chunked_prefill_size", "trust_remote_code", "tokenizer_path", "tokenizer_mode", "revision")
    backend = {key: copy.deepcopy(old[key]) for key in keys if key in old}
    backend.update(model_path=str(checkpoint), native_mock=declaration)
    # Resolve only this authored geometry substitution; leave launch-owned env
    # and normal Entry/tokenizer configuration to the original launcher.
    cache = backend.get("request_cache_config", {})
    cache["request_cache_name_dtype_dim"] = [row.replace("${OMNI_FLOW_MODEL_HIDDEN_SIZE}", str(text["hidden_size"]))
        if isinstance(row, str) else row for row in cache.get("request_cache_name_dtype_dim", [])]
    config["llm"]["backend_params"] = backend
    config.pop("llm_prefill", None)  # No PD topology in current stage 2/3.
    for group in resource["resources"]["resource_groups"]:
        group["memory_manager"].update(global_params_model_path=str(checkpoint),
            global_params_cpu_radio=0, global_params_ssd_radio=0)
        for role in group["roles"]:
            env = role.setdefault("ray_actor_options", {}).setdefault("env_vars", {})
            if role["name"] == "llm":
                role["role_class"] = "benchmark.framework.native.backend.Backend"
                for name in ("SGLANG_PLUGINS", "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND", "OMNI_PRODUCTION_MASK_CONFIG",
                             "SGLANG_EXTERNAL_MODEL_PACKAGE", "OMNI_FLOW_ARCHITECTURES", "OMNI_FLOW_LLM_ENGINE"):
                    env.pop(name, None)
            env["OMNI_FLOW_MODEL_ROOT"] = str(checkpoint)
            env["OMNI_FLOW_MODEL_HIDDEN_SIZE"] = str(text["hidden_size"])
    output.mkdir(parents=True, exist_ok=True)
    graph_bytes = graph.read_bytes()
    target_graph = output / "graph.py"
    target_graph.write_bytes(graph_bytes)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (output / "resource.yaml").write_text(yaml.safe_dump(resource, sort_keys=False))
    plan = dict(source=str(source), base_plan=str(base_plan.resolve()), history=bool(base["history"]),
        graph=str(target_graph), origin_graph=str(graph), origin_graph_sha256=hashlib.sha256(graph_bytes).hexdigest(),
        config=str(output / "config.yaml"), resource=str(output / "resource.yaml"),
        numerical_backend="original native compute owner + Rust mock", sglang_requests=False,
        weights_loaded=False, native_mock=declaration, expected=base["expected"],
        kv_tiers=dict(cpu_ratio=0, ssd_ratio=0),
        history_storage="Host primary; separate from KV overflow tiers" if base["history"] else None,
        entry="unchanged production parse/HTTP/tensor publication",
        input_generation_in_ttft=base.get("input_generation_in_ttft", False),
        random_dense_input=base.get("random_dense_input"),
        verify_random_input=base.get("verify_random_input", False),
        status="prepared; requires matching native adapter and actual validation")
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base-plan", "checkpoint", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--stage-mask", choices=("none", "kv_resources"), default="none")
    a = p.parse_args()
    prepare(source=a.source, base_plan=a.base_plan, checkpoint=a.checkpoint, output=a.output, stage_mask=a.stage_mask)
    print(a.output / "plan.json")


if __name__ == "__main__":
    main()
