"""Explicit, offline wire-request export for CLI-owned input descriptions.

Export processes finish BEFORE Rust creates the measured batch. They may only
materialize inputs. No exporter is invoked from a Rust worker or result stream.
"""
import importlib
import json
import os
from pathlib import Path
import subprocess
from omni_flow.utils.client import batch as native_client
from omni_flow.ci.benchmark.native_benchmark import Prepared
from omni_flow.ci.benchmark.native_command import input_cases


def prepare(options, requests, warmup, *, directory):
    options = dict(options, keep_command=True)
    bound, specs = {}, {"requests": [], "warmup": []}
    model = None
    if options.get("bind_model_url"):
        model = native_client.discover_model(os.environ.get("OMNI_CI_SERVICE_ENDPOINT") or os.path.expandvars(options["bind_model_url"]))
    for identity, path, command in input_cases(options, requests, warmup, directory):
        path.mkdir(parents=True, exist_ok=True)
        exported = path / "exported-request.json"
        index = identity.rsplit("-", 1)[1]
        environment = dict(os.environ, OMNI_FLOW_EXPORT_REQUEST=str(exported.resolve()),
                           OMNI_STRESS_REQUEST_ID=index, OMNI_STRESS_REQUEST_DIR=str(path.resolve()),
                           OMNI_STRESS_PHASE="warmup" if identity.startswith("warmup-") else "measured")
        for key, value in options.get("configured_environment", {}).items():
            environment[key] = value.replace("{request_dir}", str(path.resolve())).replace("{request_id}", index).replace(
                "{phase}", "warmup" if identity.startswith("warmup-") else "measured")
        if model:
            environment["OMNI_FLOW_EXPORT_MODEL"] = model
        with (path / "preparation.log").open("wb") as log:
            subprocess.run(command, env=environment, stdout=log, stderr=log, check=True,
                           timeout=options.get("preparation_timeout_s", 300))
        value = json.loads(exported.read_text())
        if value.get("export_contract") != "wire-request-v1":
            raise ValueError("input command did not implement the explicit wire export contract")
        spec = dict(url=value["url"], body=json.dumps(value["payload"], ensure_ascii=False).encode(),
                    headers={"content-type": "application/json"}, framing=value["framing"],
                    terminal="[DONE]" if value["framing"] == "sse" else None,
                    output_json_pointers=value.get("output_json_pointers", []))
        specs["warmup" if identity.startswith("warmup-") else "requests"].append(spec)
        bound[identity] = value
    module, name = options["evaluate"].split(":", 1)
    evaluate_output = getattr(importlib.import_module(module), name)
    def evaluate(row, path):
        from omni_flow.ci.benchmark.native_benchmark import template_row_id
        return evaluate_output(row, path, bound[template_row_id(row)])
    return Prepared(specs["requests"], specs["warmup"], evaluate)
