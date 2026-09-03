"""Structured concurrent NDJSON requests with session isolation checks."""

from __future__ import annotations
import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable
from .protocol import NDJSONClient, canonical_text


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

    def one(index):
        payload = copy.deepcopy(request_payloads[index])
        marker = f"CI_SESSION_{index:05d}"
        session = f"ci-session-{index:05d}"
        payload.setdefault("meta", {})["session_id"] = session
        payload["meta"]["ci_marker"] = marker
        started = time.monotonic()
        try:
            response = NDJSONClient().post(url, payload, timeout_s=timeout_s)
            text, tokens = canonical_text(response)
            performance = response.performance
            value = lambda name: performance[name]["value"]
            canonical = on_response(index, payload, response) if on_response else None
            return {
                "index": index,
                "session_id": session,
                "marker": marker,
                "status": "passed",
                "duration_ms": (time.monotonic() - started) * 1000,
                "text": text,
                "token_count": len(tokens),
                "ttft_ms": value("ttft_ms"),
                "tpot_ms": value("tpot_ms"),
                "throughput_tokens_s": value("output_throughput_tokens_s"),
                "finish": True,
                "error": None,
                "canonical": canonical,
            }
        except Exception as error:
            return {
                "index": index,
                "session_id": session,
                "marker": marker,
                "status": "failed",
                "duration_ms": (time.monotonic() - started) * 1000,
                "text": "",
                "token_count": 0,
                "finish": False,
                "error": str(error),
            }

    batch_started = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(one, i) for i in range(requests)]
        results = [future.result() for future in as_completed(futures)]
    results.sort(key=lambda item: item["index"])
    elapsed_s = max(time.monotonic() - batch_started, 1e-9)
    # Detect a strong form of cross-talk when another request marker appears in output.
    for item in results:
        foreign = [
            other["marker"] for other in results if other["index"] != item["index"]
        ]
        leaks = [marker for marker in foreign if marker in item["text"]]
        if leaks:
            item["status"] = "failed"
            item["error"] = f"session cross-talk: {leaks}"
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
