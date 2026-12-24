#!/usr/bin/env python3
"""Fail-fast mixed synthetic/semantic workload for a running two-node PD service.

The public Entry protocol is OpenAI Chat Completions. The
default correctness request is text-only so the script can drive the
DeepSeek-V2 1P1D graph.  A Qwen3-VL image check remains available explicitly.
Workers claim one request at a time; after the first failed request no worker
can claim additional work, while requests that were already in flight are
allowed to finish and are retained in the output artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.parse
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


SCHEMA_VERSION = 1
BENCHMARK_NAME = "pd_2node_stress"
HERE = Path(__file__).resolve().parent
OMNI_FLOW_ROOT = next(parent for parent in HERE.parents if parent.name == "omni_flow")
REPOSITORY_ROOT = OMNI_FLOW_ROOT.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from omni_flow.examples.deepseek_v2_llm_only.benchmark_client import (  # noqa: E402
    FULL_PROMPT as LOCAL_1P1D_PROMPT,
    aligned_request_prompt,
)
from omni_flow.examples.tools.openai_chat_client import (  # noqa: E402
    graph_envelope_to_chat,
)
from omni_flow.ci.benchmark.native_report import command_report  # noqa: E402
from omni_flow.utils.client.batch import (discover_model, http_spec, run_batch,
    measured_wall_s, openai_result, artifact_directory)
import base64

DEFAULT_IMAGE = OMNI_FLOW_ROOT / "examples" / "qwen3_vl" / "demo.jpeg"
DEEPSEEK_REAL_PROMPT = "中国的首都是哪里？只回答城市名。"
QWEN_REAL_PROMPT = (
    '图片中有几个人和几只狗？只用 JSON 回答，例如 '
    '{"people":1,"dogs":1}。'
)
_SYNTHETIC_SEED = (
    "A fault-tolerant inference service separates prompt prefill from token "
    "decode. Prefix pages may move between GPU, CPU, local storage, and a "
    "remote decode worker. Each transfer must preserve page identity, tensor "
    "layout, request ownership, and metadata visibility under concurrency. "
)
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_LOG_LEVEL_ERROR = re.compile(r"(?:^|\s)\[ERROR\](?:\s|$)")
_RUNTIME_FATAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "memory_manager_handle_error",
        re.compile(r"\[MemoryManager\]\s+handle error\b", re.IGNORECASE),
    ),
    (
        "control_flow_request_failed",
        re.compile(r"\bcontrol-flow request failed\b", re.IGNORECASE),
    ),
    ("ray_actor_died", re.compile(r"\bActorDiedError\b")),
    ("ray_actor_error", re.compile(r"\bRayActorError\b")),
    (
        "ray_actor_creation_task",
        re.compile(r"Exception raised in creation task:", re.IGNORECASE),
    ),
)


@dataclass(frozen=True)
class BenchmarkConfig:
    url: str = "http://127.0.0.1:8181/v1/chat/completions"
    request_count: int = 48
    concurrency: int = 8
    max_new_tokens: int = 64
    timeout_s: float = 300.0
    synthetic_repetitions: int = 24
    synthetic_chars: int = 0
    correctness_mode: str = "deepseek_text"
    image: str = str(DEFAULT_IMAGE)
    run_id: str = "pd-stress"
    topology: str = "unknown"
    workload_profile: str = "stress"
    request_index_offset: int = 0
    model: str | None = None

    def validate(self) -> None:
        if self.request_count <= 0:
            raise ValueError("request count must be positive")
        if self.concurrency <= 0:
            raise ValueError("concurrency must be positive")
        if self.max_new_tokens <= 0:
            raise ValueError("max-new-tokens must be positive")
        if self.timeout_s <= 0:
            raise ValueError("timeout must be positive")
        if self.synthetic_repetitions <= 0:
            raise ValueError("synthetic-repetitions must be positive")
        if self.synthetic_chars < 0:
            raise ValueError("synthetic-chars must be non-negative")
        parsed = urllib.parse.urlparse(self.url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"invalid HTTP URL: {self.url!r}")
        if self.correctness_mode not in {"deepseek_text", "qwen_image"}:
            raise ValueError(
                "correctness-mode must be deepseek_text or qwen_image"
            )
        if self.workload_profile not in {"stress", "local_1p1d"}:
            raise ValueError("workload-profile must be stress or local_1p1d")
        if self.correctness_mode == "qwen_image":
            normalize_image_location(self.image)


@dataclass(frozen=True)
class RequestSpec:
    index: int
    session_id: str
    kind: str
    prompt: str
    image: str | None = None

    @property
    def is_real(self) -> bool:
        return self.kind.startswith("real_")


@dataclass
class RequestResult:
    index: int
    session_id: str
    kind: str
    ok: bool
    status: int = 0
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    e2e_ms: float = 0.0
    stream_token_events: int = 0
    # Historical artifact key; values now require explicit protocol counts.
    output_tokens_approx: int = 0
    output: str = ""
    error: str = ""
    real_correct: bool | None = None
    parsed_answer: dict[str, int] | str | None = None
    inter_chunk_ms: float = 0.0
    output_tokens_available: bool = False


@dataclass
class ClaimOutcome:
    results: list[RequestResult]
    claimed_count: int
    first_failure_index: int | None
    first_failure_reason: str
    stop_source: str = ""
    external_failure: dict[str, Any] | None = None
    interrupted: bool = False
    drain_timed_out: bool = False
    inflight_indexes: tuple[int, ...] = ()


@dataclass(frozen=True)
class ServiceLogFailure:
    kind: str
    line: str
    byte_offset: int


def inspect_runtime_service_line(
    line: str,
    *,
    byte_offset: int = 0,
) -> ServiceLogFailure | None:
    """Classify a real runtime failure without treating message text as level.

    Ray prefixes contain ANSI colour codes.  After removing them, ``[ERROR]``
    is required for the generic log-level rule, so an INFO message whose body
    starts with ``ERROR kv_cache ...`` cannot trip the gate.  A few definitive
    failures do not consistently carry a formatted level in captured Ray
    output and are therefore matched by their exact producer message.
    """

    clean = _ANSI_ESCAPE.sub("", line).strip()
    if not clean:
        return None
    for kind, pattern in _RUNTIME_FATAL_PATTERNS:
        if pattern.search(clean):
            return ServiceLogFailure(kind, clean[-2000:], byte_offset)
    if _LOG_LEVEL_ERROR.search(clean):
        return ServiceLogFailure("service_error_level", clean[-2000:], byte_offset)
    return None


def normalize_image_location(value: str) -> str:
    """Return a URL/data URI unchanged and turn a local image into a file URI."""

    location = str(value).strip()
    if not location:
        raise ValueError("image location cannot be empty")
    if location.startswith(("file://", "http://", "https://", "data:")):
        return location
    path = Path(location).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"image file not found: {path}")
    return path.as_uri()


def synthetic_prompt(index: int, repetitions: int, target_chars: int = 0) -> str:
    """Build a long, mostly shared prefix with a small request-specific suffix."""

    body = _SYNTHETIC_SEED * repetitions
    if target_chars:
        if len(body) < target_chars:
            body = (body * math.ceil(target_chars / len(body)))[:target_chars]
        else:
            body = body[:target_chars]
    return (
        f"{body}\nRequest sequence: {index}. In one short sentence, state the "
        "two invariants that a page transfer must preserve."
    )


def make_request_specs(config: BenchmarkConfig) -> list[RequestSpec]:
    """Create one image correctness probe in the middle of text stress work."""

    config.validate()
    real_index = config.request_count // 2
    image = (
        normalize_image_location(config.image)
        if config.correctness_mode == "qwen_image" else None
    )
    specs: list[RequestSpec] = []
    safe_run_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", config.run_id).strip("-")
    safe_run_id = safe_run_id or "pd-stress"
    for index in range(config.request_count):
        session = f"{safe_run_id}-{index:06d}-{uuid.uuid4().hex[:12]}"
        if config.workload_profile == "local_1p1d":
            specs.append(RequestSpec(
                index=index,
                session_id=session,
                kind="synthetic_text",
                prompt=aligned_request_prompt(
                    LOCAL_1P1D_PROMPT, index + config.request_index_offset,
                ),
            ))
            continue
        if index == real_index:
            if config.correctness_mode == "qwen_image":
                specs.append(RequestSpec(
                    index=index,
                    session_id=session,
                    kind="real_image_correctness",
                    prompt=QWEN_REAL_PROMPT,
                    image=image,
                ))
            else:
                specs.append(RequestSpec(
                    index=index,
                    session_id=session,
                    kind="real_text_correctness",
                    prompt=DEEPSEEK_REAL_PROMPT,
                ))
        else:
            specs.append(RequestSpec(
                index=index,
                session_id=session,
                kind="synthetic_text",
                prompt=synthetic_prompt(
                    index,
                    config.synthetic_repetitions,
                    config.synthetic_chars,
                ),
            ))
    return specs


def build_payload(spec: RequestSpec, config: BenchmarkConfig) -> dict[str, Any]:
    """Build the graph-call envelope consumed by the Qwen3-VL Entry role."""

    content: str | list[dict[str, Any]]
    if spec.image:
        content = [
            {"type": "image_url", "image_url": {"url": spec.image}},
            {"type": "text", "text": spec.prompt},
        ]
    else:
        # DeepSeek's text-only request parser consumes a raw string.  Qwen's
        # parser accepts this OpenAI-compatible form for text-only traffic too.
        content = spec.prompt
    input_request: dict[str, Any] = {
        "messages": [{"role": "user", "content": content}],
        "sampling_params": {
            "max_new_tokens": config.max_new_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            # Synthetic requests generate a fixed amount of decode work.  The
            # real semantic probe may stop naturally after its short answer.
            "ignore_eos": not spec.is_real,
        },
        "input_extra_infos": {},
    }
    if not spec.image:
        input_request["raw_text"] = True
    return {
        "name": "send_request",
        "meta": {"session_id": spec.session_id},
        "user_meta": {
            "_omni_perf_entry_start_unix_ns": 0,
            "_omni_perf_include_in_avg": True,
            "pd_stress_kind": spec.kind,
        },
        "timeout": config.timeout_s,
        "input_params": {
            "input_request": input_request,
        },
    }


def _text_from_event_data(data: Any, key: str) -> str:
    if not isinstance(data, dict):
        return ""
    value = data.get(key)
    if isinstance(value, list):
        return "".join(str(item) for item in value)
    return "" if value is None else str(value)


def parse_people_dogs(text: str) -> dict[str, int] | None:
    """Find the first JSON object containing integer ``people``/``dogs``."""

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if not isinstance(value, dict):
            continue
        people = value.get("people")
        dogs = value.get("dogs")
        if (
            isinstance(people, int) and not isinstance(people, bool)
            and isinstance(dogs, int) and not isinstance(dogs, bool)
        ):
            return {"people": people, "dogs": dogs}
    return None


def validate_real_answer(text: str) -> tuple[bool, dict[str, int] | None]:
    parsed = parse_people_dogs(text)
    return parsed == {"people": 1, "dogs": 1}, parsed


def validate_deepseek_answer(text: str) -> tuple[bool, str]:
    """The real text probe is intentionally tolerant of harmless punctuation."""

    normalized = re.sub(r"\s+", "", text)
    return "北京" in normalized, normalized


def evaluate_request(spec, row):
    value = openai_result(row)
    output = value["text"].strip()
    real_correct, parsed_answer = None, None
    error = value["error"]
    if spec.is_real and output:
        real_correct, parsed_answer = (validate_real_answer(output) if spec.kind == "real_image_correctness"
            else validate_deepseek_answer(output))
        if not real_correct: error = "real semantic correctness failed"
    arrivals = value["output_events_timing"]
    inter_chunk = ((arrivals[-1]["observed_ns"]-arrivals[0]["observed_ns"])/1e6/(len(arrivals)-1)
        if len(arrivals)>1 else 0.0)
    return RequestResult(spec.index,spec.session_id,spec.kind,not bool(error),status=row["status"],
        ttft_ms=value["ttft_ms"] or 0.0,tpot_ms=value["tpot_ms"] or 0.0,e2e_ms=value["e2e_ms"],
        stream_token_events=value["output_events"],output_tokens_approx=value["output_tokens"] or 0,
        output=output,error=error,real_correct=real_correct,parsed_answer=parsed_answer,inter_chunk_ms=inter_chunk,
        output_tokens_available=value["output_tokens"] is not None)


def run_native_requests(specs, config, args):
    prepared=[]
    for spec in specs:
        payload=build_payload(spec,config)
        chat=graph_envelope_to_chat(payload,config.url,model=config.model)
        chat["user_meta"]=payload["user_meta"]
        prepared.append(http_spec(config.url,chat))
    for spec,request in zip(specs,prepared,strict=True):
        request["send_time_unix_ns_json_pointers"] = ["/user_meta/_omni_perf_entry_start_unix_ns"]
        if spec.is_real:
            request["output_contract"] = dict(json_pointer="/choices/0/delta/content",
                **(dict(embedded_object={"people":1,"dogs":1}) if spec.kind == "real_image_correctness"
                    else dict(remove_whitespace=True,contains="北京")))
    log = None
    if args.service_log is not None:
        # Literal AND clauses are a generic native log policy; no caller identity branches.
        log = dict(path=str(args.service_log.expanduser().resolve()),offset=args.service_log_offset,
            poll_s=args.service_log_poll_interval,case_insensitive=True,whitespace_tokens=["[ERROR]"],
            clauses=[["[MemoryManager]", "handle error"],
                ["control-flow request failed"],["ActorDiedError"],["RayActorError"],
                ["Exception raised in creation task:"]])
    native_dir = args.output.with_suffix(".native-"+uuid.uuid4().hex)
    native = run_batch(prepared,[],concurrency=config.concurrency,warmup_concurrency=1,
        timeout_s=config.timeout_s+30,directory=native_dir,
        fail_fast=True,failure_log=log,failure_drain_grace_s=args.failure_drain_grace)
    native["_directory"] = str(native_dir)
    results = [evaluate_request(specs[int(row["id"].rsplit("-",1)[1])],row) for row in native["requests"]]
    failures = [result for result in results if not result.ok]
    clocks={specs[int(row["id"].rsplit("-",1)[1])].index:row["drained_ns"] for row in native["requests"]}
    first = min(failures,key=lambda result:clocks[result.index]) if failures else None
    external = None
    for reason in native["errors"]:
        if reason.startswith("native failure log: "):
            external=json.loads(reason.split(": ",1)[1])
            classified=inspect_runtime_service_line(external["line"],byte_offset=external["byte_offset"])
            if classified is not None:external["kind"]=classified.kind
    outcome = ClaimOutcome(results=sorted(results,key=lambda result:result.index),claimed_count=len(results),
        first_failure_index=first.index if first else None,first_failure_reason=first.error if first else "; ".join(native["errors"]),
        stop_source="service_log" if external else "keyboard_interrupt" if native["interrupted"] else "request_failure" if failures else "native_batch_failure" if not native["passed"] or native["errors"] else "",
        external_failure=external,interrupted=native["interrupted"],
        drain_timed_out=any("interrupted" in (row.get("error") or "") for row in native["requests"]))
    return outcome,native


def timeline_control(url,payload,timeout_s):
    native = run_batch([dict(url=url,body=json.dumps(payload).encode(),headers={"content-type":"application/json"},
        framing="json",terminal=None)],[],concurrency=1,warmup_concurrency=1,timeout_s=timeout_s,
        directory=artifact_directory(prefix="timeline-control"))
    if not native["passed"]: raise RuntimeError(f"timeline control transport failed: {native['errors']}")
    result=json.loads(b"".join(base64.b64decode(event["data_base64"]) for event in native["requests"][0]["events"]))
    if not isinstance(result,dict) or not result.get("success"): raise RuntimeError(f"timeline control rejected: {result!r}")
    result["_native_evidence"]=native
    return result


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def distribution(values: Iterable[float]) -> dict[str, float | int]:
    samples = [float(item) for item in values]
    if not samples:
        return {
            "count": 0, "avg": 0.0, "p50": 0.0, "p95": 0.0,
            "p99": 0.0, "min": 0.0, "max": 0.0,
        }
    return {
        "count": len(samples),
        "avg": statistics.fmean(samples),
        "p50": percentile(samples, 0.50),
        "p95": percentile(samples, 0.95),
        "p99": percentile(samples, 0.99),
        "min": min(samples),
        "max": max(samples),
    }


def summarize(
    config: BenchmarkConfig,
    outcome: ClaimOutcome,
    wall_s: float,
) -> dict[str, Any]:
    results = outcome.results
    successes = [result for result in results if result.ok]
    failures = [result for result in results if not result.ok]
    real = [result for result in results if result.kind.startswith("real_")]
    counts_available=all(result.output_tokens_available for result in successes)
    total_tokens = sum(result.output_tokens_approx for result in successes) if counts_available else None
    return {
        "requested_count": config.request_count,
        "claimed_count": outcome.claimed_count,
        "completed_count": len(results),
        "inflight_count": len(outcome.inflight_indexes),
        "inflight_indexes": list(outcome.inflight_indexes),
        "success_count": len(successes),
        "failure_count": len(failures),
        "stopped_early": bool(
            outcome.stop_source
            or outcome.claimed_count < config.request_count
            or outcome.inflight_indexes
        ),
        "stop_source": outcome.stop_source,
        "service_log_failure": outcome.external_failure,
        "interrupted": outcome.interrupted,
        "drain_timed_out": outcome.drain_timed_out,
        "first_failure_index": outcome.first_failure_index,
        "first_failure_reason": outcome.first_failure_reason,
        "real_request_claimed": bool(real),
        "real_correct": bool(real and real[0].ok and real[0].real_correct),
        "wall_time_s": wall_s,
        "request_throughput_rps": len(successes) / wall_s if wall_s else 0.0,
        "approx_output_tokens_per_s": total_tokens / wall_s if wall_s and total_tokens is not None else None,
        "token_count_coverage": {"known":sum(result.output_tokens_available for result in successes),"successful_requests":len(successes)},
        "approx_output_tokens": total_tokens,
        "ttft_ms": distribution(result.ttft_ms for result in successes),
        "tpot_ms": distribution(
            result.tpot_ms for result in successes
            if result.tpot_ms > 0
        ),
        "inter_chunk_ms": distribution(
            result.inter_chunk_ms for result in successes
            if result.stream_token_events >= 2
        ),
        "e2e_ms": distribution(result.e2e_ms for result in successes),
    }


def timeline_url_for(request_url: str) -> str:
    parsed = urllib.parse.urlsplit(request_url)
    return urllib.parse.urlunsplit((
        parsed.scheme, parsed.netloc, "/timeline/profile", "", "",
    ))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="served model ID; discover once when omitted")
    parser.add_argument("--url", default="http://127.0.0.1:8181/v1/chat/completions")
    parser.add_argument(
        "--requests", "--num-requests", dest="request_count", type=int,
        default=512,
    )
    parser.add_argument("--request-index-offset", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--timeout", "--request-timeout", dest="timeout", type=float,
        default=300.0,
    )
    parser.add_argument("--synthetic-repetitions", type=int, default=24)
    parser.add_argument(
        "--synthetic-chars", type=int, default=0,
        help="when non-zero, force the shared synthetic prefix to this length",
    )
    parser.add_argument(
        "--correctness-mode",
        choices=("deepseek_text", "qwen_image"),
        default="deepseek_text",
        help="default text probe requires 北京; qwen_image requires 1 person/1 dog",
    )
    parser.add_argument("--image", default=str(DEFAULT_IMAGE))
    parser.add_argument("--run-id", default=f"pd-stress-{uuid.uuid4().hex[:8]}")
    parser.add_argument("--topology", default="unknown")
    parser.add_argument(
        "--workload-profile", choices=("stress", "local_1p1d"),
        default="stress",
        help=("stress keeps the long two-node workload; local_1p1d reuses "
              "the exact local PD prompt for topology-aligned performance A/B"),
    )
    parser.add_argument("--output", type=Path, default=Path("benchmark.json"))
    parser.add_argument(
        "--service-log",
        type=Path,
        default=None,
        help="tail this service log and stop on post-offset runtime failures",
    )
    parser.add_argument(
        "--service-log-offset",
        type=int,
        default=0,
        help="byte boundary captured immediately before this workload",
    )
    parser.add_argument(
        "--service-log-poll-interval",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--failure-drain-grace",
        type=float,
        default=10.0,
        help="native grace before cancelling in-flight requests; every transport owner is still joined",
    )
    parser.add_argument(
        "--failure-diagnostic-output",
        type=Path,
        default=None,
        help="atomic diagnostic written after the native cancellation/drain fence completes",
    )
    parser.add_argument(
        "--timeline", "--profile-timeline",
        action=argparse.BooleanOptionalAction, default=False,
        help="bracket the workload with POST /timeline/profile start/stop",
    )
    parser.add_argument("--timeline-url", default=None)
    parser.add_argument("--timeline-session", default=None)
    parser.add_argument("--timeline-timeout", type=float, default=30.0)
    parser.add_argument(
        "--timeline-request-traces",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = BenchmarkConfig(
        url=args.url,
        request_count=args.request_count,
        concurrency=args.concurrency,
        max_new_tokens=args.max_new_tokens,
        timeout_s=args.timeout,
        synthetic_repetitions=args.synthetic_repetitions,
        synthetic_chars=args.synthetic_chars,
        correctness_mode=args.correctness_mode,
        image=args.image,
        run_id=args.run_id,
        topology=args.topology,
        workload_profile=args.workload_profile,
        request_index_offset=args.request_index_offset,
    )
    artifact: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": BENCHMARK_NAME,
        "started_at_unix_s": time.time(),
        "config": asdict(config),
        "timeline": {"enabled": bool(args.timeline)},
        "results": [],
    }
    if args.service_log_offset < 0:
        artifact["fatal_error"] = "service-log offset must be non-negative"
        write_json(args.output, artifact)
        return 2
    if args.service_log_poll_interval <= 0:
        artifact["fatal_error"] = "service-log poll interval must be positive"
        write_json(args.output, artifact)
        return 2
    if args.failure_drain_grace < 0:
        artifact["fatal_error"] = "failure-drain-grace must be non-negative"
        write_json(args.output, artifact)
        return 2
    log_description = dict(enabled=args.service_log is not None,
        path=str(args.service_log.expanduser().resolve()) if args.service_log is not None else None,
        start_offset=args.service_log_offset, last_read_offset=None, owner="native")
    artifact["failure_gate"] = {
        "service_log": (
            dict(log_description)
        ),
        "poll_interval_s": args.service_log_poll_interval,
        "drain_grace_s": args.failure_drain_grace,
        "diagnostic_capture_boundary": "after-native-io-drain",
        "diagnostic_output": (
            str(args.failure_diagnostic_output.expanduser().resolve())
            if args.failure_diagnostic_output is not None else None
        ),
    }
    exit_code = 1
    timeline_started = False
    profile_session = args.timeline_session or (
        f"{config.run_id}-{uuid.uuid4().hex[:8]}"
    )
    timeline_url = args.timeline_url or timeline_url_for(config.url)
    try:
        specs = make_request_specs(config)
        config = replace(config, model=args.model or discover_model(config.url))
        artifact["client_initialization"] = {"model": config.model, "discovery_ms": None}
        artifact["config"] = asdict(config)
        prompt_hashes = sorted({
            hashlib.sha256(spec.prompt.encode("utf-8")).hexdigest()
            for spec in specs
        })
        artifact["workload_contract"] = {
            "profile": config.workload_profile,
            "prompt_sha256": prompt_hashes,
            "prompt_chars": sorted({len(spec.prompt) for spec in specs}),
            "sampling": {
                "max_new_tokens": config.max_new_tokens,
                "temperature": 0.0,
                "top_k": 1,
                "ignore_eos": True,
            },
            "request_plan": {
                "concurrency": config.concurrency,
                "num_requests": config.request_count,
            },
        }
        if args.timeline:
            start_response = timeline_control(
                timeline_url,
                {
                    "action": "start",
                    "session": profile_session,
                    "request_timeline": args.timeline_request_traces,
                },
                args.timeline_timeout,
            )
            timeline_started = True
            artifact["timeline"].update({
                "url": timeline_url,
                "session": profile_session,
                "start": start_response,
            })

        def persist_stop_checkpoint(partial: ClaimOutcome) -> None:
            if args.failure_diagnostic_output is None:
                return
            write_json(args.failure_diagnostic_output, {
                "schema_version": SCHEMA_VERSION,
                "benchmark": BENCHMARK_NAME,
                "run_id": config.run_id,
                "topology": config.topology,
                "detected_at_unix_s": time.time(),
                "service_log": (
                    dict(log_description)
                ),
                "stop_source": partial.stop_source,
                "external_failure": partial.external_failure,
                "first_failure_index": partial.first_failure_index,
                "first_failure_reason": partial.first_failure_reason,
                "claimed_count": partial.claimed_count,
                "completed_count": len(partial.results),
                "inflight_indexes": list(partial.inflight_indexes),
                "completed_results": [
                    asdict(result) for result in partial.results
                ],
            })

        outcome,native = run_native_requests(specs,config,args)
        wall_s = measured_wall_s(native)
        # Preserve the measurement contract at the result root for CI consumers.
        artifact["timing_identity"] = native["timing_identity"]
        artifact["timing_boundaries"] = native["timing_boundaries"]
        artifact["native"] = {key:native[key] for key in ("raw_events_file","timing_identity","timing_boundaries",
            "client_sha256","arrival_schedule","initialization_ns","cleanup_ns","errors","passed","interrupted")}
        by_index = {result.index: asdict(result) for result in outcome.results}
        ordered_evals = [by_index[specs[int(row["id"].rsplit("-", 1)[1])].index] for row in native["requests"]]
        if ordered_evals:
            artifact["native_client"] = command_report(
                native,
                ordered_evals,
                [],
                requests=config.request_count,
                concurrency=config.concurrency,
                warmup=0,
                warmup_concurrency=1,
                directory=Path(native.get("_directory") or Path(native["raw_events_file"]).parent),
                metrics=(),
            )
        if outcome.stop_source: persist_stop_checkpoint(outcome)
        summary = summarize(config, outcome, wall_s)
        artifact["summary"] = summary
        artifact["results"] = [asdict(result) for result in outcome.results]
        artifact["failure_gate"]["service_log"] = (
            dict(log_description)
        )
        artifact["failure_gate"]["detected"] = outcome.external_failure
        # The stress profile owns one semantic probe.  The local_1p1d profile
        # is deliberately performance-only so every request can reuse the
        # exact local benchmark payload; it must not require a probe that the
        # aligned workload intentionally does not dispatch.
        correctness_ok = (
            summary["real_correct"]
            if config.workload_profile == "stress" else True
        )
        exit_code = 0 if (
            native["passed"]
            and not native["interrupted"]
            and not native["errors"]
            and summary["failure_count"] == 0
            and summary["completed_count"] == config.request_count
            and correctness_ok
        ) else 1
    except Exception as exc:  # noqa: BLE001 - always persist the diagnostic
        artifact["fatal_error"] = f"{type(exc).__name__}: {exc}"
        exit_code = 1
    finally:
        if timeline_started:
            try:
                stop_response = timeline_control(
                    timeline_url,
                    {"action": "stop", "session": profile_session},
                    args.timeline_timeout,
                )
                artifact["timeline"]["stop"] = stop_response
            except Exception as exc:  # noqa: BLE001
                artifact["timeline"]["stop_error"] = (
                    f"{type(exc).__name__}: {exc}"
                )
                exit_code = 1
        artifact["finished_at_unix_s"] = time.time()
        artifact["ok"] = exit_code == 0
        write_json(args.output, artifact)
    summary = artifact.get("summary", {})
    print(json.dumps({
        "ok": artifact["ok"],
        "output": str(args.output.expanduser().resolve()),
        "requested": summary.get("requested_count", config.request_count),
        "claimed": summary.get("claimed_count", 0),
        "succeeded": summary.get("success_count", 0),
        "failed": summary.get("failure_count", 0),
        "stop_source": summary.get("stop_source", ""),
        "drain_timed_out": summary.get("drain_timed_out", False),
        "inflight": summary.get("inflight_count", 0),
        "real_correct": summary.get("real_correct", False),
        "fatal_error": artifact.get("fatal_error", ""),
    }, ensure_ascii=False, sort_keys=True), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
