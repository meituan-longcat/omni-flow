"""Structured concurrent NDJSON requests with session isolation checks."""

from __future__ import annotations
import copy
import json
from pathlib import Path
from typing import Any, Callable
from .protocol import NDJSONClient, canonical_text, native_spec, decode_native_response


def run_concurrent(
    url: str,
    template: dict,
    *,
    requests: int,
    concurrency: int,
    timeout_s: float,
    output: Path,
    deterministic: bool = False,
    deterministic_repeats: int = 2,
    mixed_timeout_requests: int = 0,
    recovery_probe: bool = False,
    payloads: list[dict[str, Any]] | None = None,
    on_response: (
        Callable[[int, dict[str, Any], Any], dict[str, Any] | None] | None
    ) = None,
    raise_on_failure: bool = True,
):
    request_payloads = payloads or [template for _ in range(requests)]
    if payloads is not None and len(payloads) != requests:
        raise ValueError("payload count must equal requests")

    from omni_flow.utils.client import batch as native_client
    prepared = []
    for index, source in enumerate(request_payloads):
        payload = copy.deepcopy(source)
        payload.setdefault("meta", {}).update(session_id=f"ci-session-{index:05d}", ci_marker=f"CI_SESSION_{index:05d}")
        prepared.append(payload)
    raw = native_client.run_batch([native_spec(url,payload) for payload in prepared], [],
        concurrency=concurrency, warmup_concurrency=1, timeout_s=timeout_s,
        directory=native_client.invocation_directory(output.with_suffix(".native")))
    results = []
    for row in raw["requests"]:
        index = int(row["id"].rsplit("-",1)[1])
        payload = prepared[index]
        item = dict(index=index, session_id=payload["meta"]["session_id"], marker=payload["meta"]["ci_marker"],
            duration_ms=(row["drained_ns"]-row["start_ns"])/1e6, text="", token_count=0, finish=False,
            timing_identity=native_client.TIMING_IDENTITY)
        try:
            response = decode_native_response(row, raw)
            text, tokens = canonical_text(response)
            performance = response.performance
            canonical = on_response(index, payload, response) if on_response else None
            item.update(status="passed", text=text, token_count=len(tokens), finish=True, error=None,
                ttft_ms=performance["ttft_ms"]["value"], tpot_ms=performance["tpot_ms"]["value"],
                throughput_tokens_s=performance["output_throughput_tokens_s"]["value"], canonical=canonical)
        except Exception as error:
            item.update(status="failed", error=str(error))
        results.append(item)
    received = {item["index"] for item in results}
    for index in range(requests):
        if index not in received:
            results.append(dict(index=index,session_id=prepared[index]["meta"]["session_id"],
                marker=prepared[index]["meta"]["ci_marker"],status="failed",text="",token_count=0,
                finish=False,duration_ms=None,error="native request not admitted"))
    results.sort(key=lambda item:item["index"])
    elapsed_s = max(native_client.measured_wall_s(raw),1e-9)
    # Detect a strong form of cross-talk when another request marker appears in output.
    for item in results:
        foreign = [
            other["marker"] for other in results if other["index"] != item["index"]
        ]
        leaks = [marker for marker in foreign if marker in item["text"]]
        if leaks:
            item["status"] = "failed"
            item["error"] = f"session cross-talk: {leaks}"
    if not raw["passed"] and not any(item["status"] == "failed" for item in results):
        results.append(dict(index=requests, status="failed", text="", error=str(raw["errors"])))
    deterministic_result = None
    if deterministic:
        copies = []
        for repeat in range(deterministic_repeats):
            deterministic_payload = copy.deepcopy(request_payloads[0])
            deterministic_payload.setdefault("meta", {})[
                "session_id"
            ] = f"deterministic-{repeat}"
            response = NDJSONClient().post(
                url, deterministic_payload, timeout_s=timeout_s
            )
            copies.append(canonical_text(response)[0])
        deterministic_result = {
            "repeats": deterministic_repeats,
            "identical": len(set(copies)) == 1,
        }
        if not deterministic_result["identical"]:
            results.append(
                {
                    "index": requests,
                    "status": "failed",
                    "error": "temperature-zero deterministic outputs differ",
                    "text": "",
                }
            )
    timeout_results = []
    for index in range(mixed_timeout_requests):
        try:
            NDJSONClient().post(
                url,
                copy.deepcopy(request_payloads[index % len(request_payloads)]),
                timeout_s=0.001,
            )
            timeout_results.append({"index": index, "timed_out": False})
        except Exception:
            timeout_results.append({"index": index, "timed_out": True})
    recovery = None
    if recovery_probe:
        try:
            probe = NDJSONClient().post(
                url, copy.deepcopy(request_payloads[0]), timeout_s=timeout_s
            )
            recovery = {"passed": probe.finish_frame is not None}
        except Exception as error:
            recovery = {"passed": False, "error": str(error)}
            results.append(
                {
                    "index": requests + 1,
                    "status": "failed",
                    "error": "post-timeout recovery probe failed",
                    "text": "",
                }
            )
    summary = {
        "schema_version": "1.0",
        "timing_identity": native_client.TIMING_IDENTITY,
        "native_events_file": raw["raw_events_file"],
        "native_passed": raw["passed"],
        "lifecycle_errors": raw["errors"],
        "requests": requests,
        "concurrency": concurrency,
        "passed": sum(i["status"] == "passed" for i in results),
        "failed": sum(i["status"] != "passed" for i in results),
        "wall_duration_s": elapsed_s,
        "request_throughput_s": requests / elapsed_s,
        "deterministic": deterministic_result,
        "mixed_timeouts": timeout_results,
        "recovery_probe": recovery,
        "results": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if summary["failed"] and raise_on_failure:
        raise RuntimeError(f"{summary['failed']} concurrent requests failed")
    return summary
