#!/usr/bin/env python3
"""Clone real production deployment configs; no substitute roles or graph."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import yaml

p = argparse.ArgumentParser()
p.add_argument("--source", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--plugin", type=Path, required=True, help="pip --target installed production plugin")
p.add_argument("--history", action="store_true")
p.add_argument("--random-dense-input", action="store_true", help="native parse preprocessing emits random schema-matched tensor facets; default off")
p.add_argument("--verify-random-input", action="store_true", help="declare a separate native bounded history digest graph and fixed correctness route")
p.add_argument("--input-content-seed", type=int, default=17, help="reproducible random content seed; not resource identity")
p.add_argument("--history-pages", type=int, help="explicit per-field Host history page capacity; default 160000")
p.add_argument("--diagnostics", action="store_true", help="existing role/MM stage diagnostics; separate from performance")
p.add_argument("--verify-input-embedding", action="store_true", help="history correctness-only embedding readback")
p.add_argument("--verify-writes", action="store_true", help="correctness-only GPU readback; never performance")
p.add_argument("--trace-batches", action="store_true", help="diagnostic actual batch/mode/write-count log")
a = p.parse_args()
if a.verify_input_embedding:
    p.error("lookup verification is retired from this harness; validate random dense input through the independent history read interface")
if a.verify_random_input and not a.random_dense_input:
    p.error("--verify-random-input requires --random-dense-input")
if a.random_dense_input and not a.history:
    p.error("--random-dense-input requires a declared history input schema")
if not 0 <= a.input_content_seed < 2**64:
    p.error("--input-content-seed must be a uint64")
if a.history_pages is not None and (not a.history or a.history_pages < 1):
    p.error("--history-pages requires --history and a positive page count")
a.source, a.output, a.plugin = a.source.resolve(), a.output.resolve(), a.plugin.resolve()
a.output.mkdir(parents=True, exist_ok=True)
example = a.source / "omni_flow/examples/deepseek_v2_llm_only"
config = yaml.safe_load((example / ("config.yaml" if a.history else "config_simple.yaml")).read_text())
resource = yaml.safe_load((example / "resource.yaml").read_text())
backend = config["llm"]["backend_params"]
backend.update(page_size=64, max_total_tokens=640000, context_length=66048,
               max_running_requests=128, max_prefill_tokens=131072,
               chunked_prefill_size=4096,
               cuda_graph_config=json.dumps({"decode":{"backend":"disabled"}, "prefill":{"backend":"disabled"}}))
for obsolete in ("disable-piecewise-cuda-graph", "disable_piecewise_cuda_graph", "cuda_graph_max_bs"):
    backend.pop(obsolete, None)
config["llm"]["max_running_requests"] = 128
if a.history:
    backend["history_info_page_count"] = a.history_pages if a.history_pages is not None else 160000
    config["llm"]["input_embedding_lookup"] = False
    config["llm"]["input_embedding_lookup_verify"] = False
graph = example / ("graph.py" if a.history else "graph_simple.py")
origin_graph = graph
random_dense_input = None
if a.random_dense_input:
    schema = backend.get("request_cache_config", {})
    names = schema.get("request_cache_input_names", [])
    if len(names) != 1:
        p.error("random dense facet requires exactly one declared request-cache input tensor")
    rows = [os.path.expandvars(row).split(",") for row in schema.get("request_cache_name_dtype_dim", [])]
    rows = [row for row in rows if row[0] == names[0]]
    if len(rows) != 1 or len(rows[0]) != 3:
        p.error("random dense facet requires one unique dtype,width schema declaration")
    dtype = {"bfloat16": "bf16", "float16": "f16", "float32": "f32", "float64": "f64"}.get(rows[0][1])
    try:
        width = int(rows[0][2])
    except ValueError:
        p.error("dense input width must resolve from the declared schema before launch")
    if dtype is None or width <= 0:
        p.error("dense input schema requires a positive width and floating dtype")
    max_rows = backend["context_length"]
    random_dense_input = dict(dtype=dtype, width=width, max_rows=max_rows,
                              max_bytes=max_rows * width * {"bf16":2,"f16":2,"f32":4,"f64":8}[dtype],
                              content_seed=a.input_content_seed)
    text = graph.read_text()
    replacements = {
        "full_text_ids, request_step, max_new_tokens, sampling_params, input_extra_infos = (":
            "full_text_ids, request_step, max_new_tokens, sampling_params, input_extra_infos, ext_emb, modality_count, modality_offset, modality_source_length, pad_token_id, hash_id = (",
        '"implementation": "entry.parse_text_request",':
            '"implementation": "entry.parse_text_request",\n                "random_dense_input": ' + repr(random_dense_input) + ',',
        "            input_extra_infos,":
            "            input_extra_infos,\n            ext_emb, modality_count, modality_offset, modality_source_length, pad_token_id, hash_id,",
        '"strip_bos_on_append": True': '"strip_bos_on_append": False',
    }
    for before, after in replacements.items():
        if text.count(before) != 1:
            p.error("production graph changed; audit the dense input binding before generating a derivative")
        text = text.replace(before, after)
    if a.verify_random_input:
        text += '\n# Independent correctness request; normal generate is unchanged.\nread_request = Placeholder()\nhistory_digest = llm.read_history_digest(\n    global_parameters=[history_info], inputs_or=[[read_request]],\n    config={"join_mode": True},\n)\nentry._graph_call(name="read_history_digest", inputs=[read_request],\n                  wait_outputs=[history_digest])\n'
    graph = a.output / "graph-dense-input.py"
    graph.write_text("# Derivative of the original production graph; only native parse input and exact-ID facet wiring differ.\n" + text)

config["entry"]["max_running_requests"] = 128
config["entry"].setdefault("chat_options", {})["extension_fields"] = ["output_tokens"]
contract = a.output / "mask-contract.json"
contract.write_text(json.dumps(dict(page_size=64, usable_pages=10000, token_start=1,
                                   token_count=256, prefill_delay_ms=0.0, decode_delay_ms=10.0,
                                   require_rust_tree=True, verify_writes=a.verify_writes,
                                   trace_batches=a.trace_batches), indent=2) + "\n")
for group in resource["resources"]["resource_groups"]:
    group["memory_manager"].update(global_params_cpu_radio=0, global_params_ssd_radio=0)
    for role in group["roles"]:
        env = role.setdefault("ray_actor_options", {}).setdefault("env_vars", {})
        diagnostic_env = dict(OMNI_FLOW_FIRST_OUTPUT_DIAGNOSTICS="1",
                              OMNI_FLOW_HISTORY_STAGE_DIAGNOSTICS="1",
                              OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS="1",
                              OMNI_FLOW_RPC_STAGE_DIAGNOSTICS="lifecycle")
        if a.diagnostics:
            env.update(diagnostic_env)
        else:
            # Existing native scopes include presence-based legacy switches.
            for name in diagnostic_env:
                env.pop(name, None)
        if role["name"] == "entry" and a.verify_random_input:
            role["role_class"] = "benchmark.framework.production.correctness_entry.Entry"
        if role["name"] == "llm":
            env.update(SGLANG_PLUGINS="omni_production_mask",
                       SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="rust",
                       OMNI_PRODUCTION_MASK_CONFIG=str(contract.resolve()))
            env["PYTHONPATH"] = str(a.plugin.resolve()) + os.pathsep + os.environ.get("PYTHONPATH", "")
(a.output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
(a.output / "resource.yaml").write_text(yaml.safe_dump(resource, sort_keys=False))
(a.output / "plan.json").write_text(json.dumps(dict(
    graph=str(graph), origin_graph=str(origin_graph),
    origin_graph_sha256=hashlib.sha256(origin_graph.read_bytes()).hexdigest(),
    config=str(a.output / "config.yaml"), resource=str(a.output / "resource.yaml"),
    hook_contract=str(contract), source=str(a.source), plugin=str(a.plugin), history=a.history,
    verify_writes=a.verify_writes, trace_batches=a.trace_batches, diagnostics=a.diagnostics,
    input_embedding_lookup=False, input_embedding_lookup_verify=False,
    random_dense_input=random_dense_input, verify_random_input=a.verify_random_input,
    input_generation_in_ttft=bool(random_dense_input),
    content_distribution="same configured seed + absolute request_step/element offset; equal positions reuse deterministic content, not independently sampled sessions" if random_dense_input else None,
    expected=dict(page_size=64, usable_gpu_pages=10000, max_running_requests=128,
                  context_length=66048, prompt_tokens=65536, hit_tokens=61440,
                  history_pages=backend.get("history_info_page_count") if a.history else None,
                  output_ids=list(range(1,257))),
    status="prepared; requires matching frozen native bundle and real C1 validation"
), indent=2) + "\n")
print(a.output / "plan.json")
