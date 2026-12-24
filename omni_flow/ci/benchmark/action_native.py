"""Shared offline action-schema adapter; native IO never calls Python."""
import base64
import json
from omni_flow.compute_flow.llm.vla.client import build_action_chat_payload, parse_action_response_stream
from omni_flow.utils.client import batch as native_client
from omni_flow.ci.benchmark.native_benchmark import Prepared, rebase_artifact_path, template_row_id
from omni_flow.ci.benchmark.native_command import input_cases


def prepare(options, requests, warmup, *, directory, parse_args, build_payload, write_result):
    bound, specs = {}, {"requests": [], "warmup": []}
    for identity, path, argv in input_cases(options, requests, warmup, directory):
        args = parse_args(argv)
        payload = build_action_chat_payload(build_payload(args))
        spec = native_client.http_spec(args.url, payload)
        spec["output_json_pointers"] = ["/choices/0/delta/content/0/action/actions"]
        specs["warmup" if identity.startswith("warmup-") else "requests"].append(spec)
        bound[identity] = args
    def evaluate(row, path):
        if row["error"]:
            raise ValueError(row["error"])
        args = bound[template_row_id(row)]
        responses = parse_action_response_stream(b"data: "+base64.b64decode(e["data_base64"])+b"\n" for e in row["events"])
        target = rebase_artifact_path(args.result_json, directory, row, path) or (path / "actions.json")
        write_result(target, responses)
        result = json.loads(target.read_text())
        return dict(result, ok=result["passed"], error="")
    return Prepared(specs["requests"], specs["warmup"], evaluate)
