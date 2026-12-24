"""Immutable OpenAI inputs and offline output evaluation for the Rust client."""
import json
import base64
from pathlib import Path
import uuid
from omni_flow.utils.client import batch as native_client
from omni_flow.ci.benchmark.native_benchmark import Prepared


def evaluate_exported(row, path, exported):
    if exported.get("framing") != "json":
        return native_client.openai_result(row)
    if row.get("error"):
        raise ValueError(row["error"])
    if row.get("terminal_ns") is None or not 200 <= row["status"] < 300:
        raise ValueError("OpenAI JSON response did not complete successfully")
    if len(row["events"]) != 1:
        raise ValueError("OpenAI JSON response requires exactly one complete document")
    value = json.loads(base64.b64decode(row["events"][0]["data_base64"], validate=True))
    if value.get("error") is not None:
        raise ValueError(str(value["error"]))
    choice = value["choices"][0]
    text = choice["message"]["content"]
    if choice.get("finish_reason") == "error" or not isinstance(text, str) or not text.strip():
        raise ValueError("OpenAI JSON response contains no successful generated text")
    duration = (row["drained_ns"] - row["start_ns"]) / 1e6
    return dict(ok=True, passed=True, completed=True, text=text, prediction=text,
                output_tokens=value.get("usage", {}).get("completion_tokens"),
                request_duration_ms=duration, e2e_ms=duration)


def prepare(options, requests, warmup, *, directory=None):
    inline, filename = options.get("payload"), options.get("payload_file")
    if (inline is None) == (filename is None):
        raise ValueError("configure exactly one of payload or payload_file")
    payload = json.loads(Path(filename).read_text()) if filename is not None else inline
    if isinstance(payload, str):
        payload = json.loads(payload)
    payload = json.loads(json.dumps(payload))
    if not isinstance(payload, dict) or payload.get("n", 1) != 1 or payload.get("stream") is False:
        raise ValueError("OpenAI benchmark requires one streaming output choice")
    url = options["url"]
    payload["model"] = options.get("model") or payload.get("model") or native_client.discover_model(url)
    payload["stream"] = True
    payload.setdefault("stream_options", {}).setdefault("include_usage", True)
    def spec():
        value = dict(payload)
        value.setdefault("session_id", "benchmark-" + uuid.uuid4().hex)
        return native_client.http_spec(url, value, headers=options.get("headers"))
    def evaluate(row, _path):
        return native_client.openai_result(row, require_text=options.get("require_text", True))
    return Prepared([spec() for _ in range(requests)], [spec() for _ in range(warmup)], evaluate)
