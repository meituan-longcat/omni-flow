#!/usr/bin/env python3
"""Fail-fast mixed synthetic/semantic workload for a running two-node PD service.

The native Entry protocol is streaming NDJSON on ``POST /request``.  The
default correctness request is text-only so the script can drive the
DeepSeek-V2 1P1D graph.  A Qwen3-VL image check remains available explicitly.
Workers claim one request at a time; after the first failed request no worker
can claim additional work, while requests that were already in flight are
allowed to finish and are retained in the output artifact.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


SCHEMA_VERSION = 1
BENCHMARK_NAME = "pd_2node_stress"
HERE = Path(__file__).resolve().parent
OMNI_FLOW_ROOT = next(parent for parent in HERE.parents if parent.name == "omni_flow")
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
    url: str = "http://127.0.0.1:8181/request"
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
    output_tokens_approx: int = 0
    output: str = ""
    error: str = ""
    real_correct: bool | None = None
    parsed_answer: dict[str, int] | str | None = None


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


class ServiceLogGate:
    """Incrementally inspect only bytes appended after benchmark admission."""

    def __init__(self, path: Path, start_offset: int = 0) -> None:
        if start_offset < 0:
            raise ValueError("service-log offset must be non-negative")
        self.path = path.expanduser().resolve()
        self.start_offset = start_offset
        self.offset = start_offset
        self._identity: tuple[int, int] | None = None
        self._partial = b""
        self._partial_offset = start_offset

    def describe(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "path": str(self.path),
            "start_offset": self.start_offset,
            "last_read_offset": self.offset,
        }

    def poll(self) -> ServiceLogFailure | None:
        """Read newly appended complete lines and return the first fatal one."""

        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        identity = (stat.st_dev, stat.st_ino)
        if self._identity is None:
            self._identity = identity
        elif identity != self._identity:
            # A replacement file contains only post-rotation output.
            self._identity = identity
            self.offset = 0
            self._partial = b""
            self._partial_offset = 0
        if stat.st_size < self.offset:
            # The active run log was truncated in place.  Its current contents
            # are new relative to the benchmark's original byte boundary.
            self.offset = 0
            self._partial = b""
            self._partial_offset = 0
        if stat.st_size == self.offset:
            return None

        read_offset = self.offset
        with self.path.open("rb") as stream:
            stream.seek(read_offset)
            appended = stream.read()
        self.offset += len(appended)
        if not appended:
            return None

        if self._partial:
            data = self._partial + appended
            line_offset = self._partial_offset
        else:
            data = appended
            line_offset = read_offset
        pieces = data.splitlines(keepends=True)
        self._partial = b""
        if pieces and not pieces[-1].endswith((b"\n", b"\r")):
            self._partial = pieces.pop()
            self._partial_offset = line_offset + sum(map(len, pieces))

        for raw_line in pieces:
            failure = inspect_runtime_service_line(
                raw_line.decode("utf-8", errors="replace"),
                byte_offset=line_offset,
            )
            if failure is not None:
                return failure
            line_offset += len(raw_line)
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
            "_omni_perf_entry_start_unix_ns": time.time_ns(),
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


def approximate_output_tokens(text: str) -> int:
    """Dependency-free token approximation used when the stream has no count."""

    # CJK characters are commonly individual tokens; contiguous Latin/digit
    # words and remaining punctuation each form one approximate unit.
    return len(re.findall(
        r"[\u3400-\u4dbf\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s\w]", text,
    ))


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


def send_request(spec: RequestSpec, config: BenchmarkConfig) -> RequestResult:
    """Issue one streaming NDJSON request and collect client-side timings."""

    payload = build_payload(spec, config)
    request = urllib.request.Request(
        config.url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/x-ndjson",
        },
        method="POST",
    )
    started = time.perf_counter()
    first_token_at: float | None = None
    last_token_at: float | None = None
    stream_token_events = 0
    status = 0
    pieces: list[str] = []
    final_text = ""
    terminal = False
    try:
        with urllib.request.urlopen(
            request, timeout=config.timeout_s + 30.0,
        ) as response:
            status = int(getattr(response, "status", 200))
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"invalid NDJSON event: {exc}: {line[:200]}") from exc
                kind = event.get("kind")
                data = event.get("data")
                if kind == "wait":
                    now = time.perf_counter()
                    first_token_at = first_token_at or now
                    last_token_at = now
                    stream_token_events += 1
                    text = _text_from_event_data(data, "output_text")
                    if text:
                        pieces.append(text)
                elif kind == "finish":
                    terminal = True
                    final_text = _text_from_event_data(data, "full_output_text")
                    break
                elif kind == "error":
                    raise RuntimeError(f"server error: {data}")
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - preserve the original HTTP failure
            detail = ""
        return RequestResult(
            spec.index, spec.session_id, spec.kind, False,
            status=exc.code,
            e2e_ms=(time.perf_counter() - started) * 1000.0,
            error=f"HTTP {exc.code}: {detail or exc.reason}",
        )
    except Exception as exc:  # noqa: BLE001 - one failed request stops dispatch
        return RequestResult(
            spec.index, spec.session_id, spec.kind, False,
            status=status,
            e2e_ms=(time.perf_counter() - started) * 1000.0,
            error=f"{type(exc).__name__}: {exc}",
        )

    finished = time.perf_counter()
    output = (final_text or "".join(pieces)).strip()
    if not terminal:
        return RequestResult(
            spec.index, spec.session_id, spec.kind, False,
            status=status,
            e2e_ms=(finished - started) * 1000.0,
            output=output,
            error="stream ended without a finish event",
        )
    if not output:
        return RequestResult(
            spec.index, spec.session_id, spec.kind, False,
            status=status,
            e2e_ms=(finished - started) * 1000.0,
            error="request finished without generated text",
        )
    # A final-only response is legal. Treat its arrival as the first output for
    # TTFT, but retain zero stream events so the artifact exposes the fallback.
    first_for_metric = first_token_at or finished
    last_for_metric = last_token_at or first_for_metric
    token_count = stream_token_events or approximate_output_tokens(output)
    tpot_ms = (
        (last_for_metric - first_for_metric) * 1000.0
        / (stream_token_events - 1)
        if stream_token_events >= 2 else 0.0
    )
    real_correct: bool | None = None
    parsed_answer: dict[str, int] | str | None = None
    error = ""
    ok = True
    if spec.is_real:
        if spec.kind == "real_image_correctness":
            real_correct, parsed_answer = validate_real_answer(output)
            expected = '{"people":1,"dogs":1}'
        else:
            real_correct, parsed_answer = validate_deepseek_answer(output)
            expected = "北京"
        if not real_correct:
            ok = False
            error = f"real semantic correctness failed: expected {expected}"
    return RequestResult(
        index=spec.index,
        session_id=spec.session_id,
        kind=spec.kind,
        ok=ok,
        status=status,
        ttft_ms=(first_for_metric - started) * 1000.0,
        tpot_ms=tpot_ms,
        e2e_ms=(finished - started) * 1000.0,
        stream_token_events=stream_token_events,
        output_tokens_approx=token_count,
        output=output,
        error=error,
        real_correct=real_correct,
        parsed_answer=parsed_answer,
    )


class _ClaimState:
    def __init__(self, specs: Sequence[RequestSpec]) -> None:
        self._specs = specs
        self._condition = threading.Condition()
        self._next = 0
        self._stopped = False
        self._stop_monotonic: float | None = None
        self._stop_source = ""
        self._external_failure: dict[str, Any] | None = None
        self._active: dict[int, RequestSpec] = {}
        self.results: list[RequestResult] = []
        self.first_failure_index: int | None = None
        self.first_failure_reason = ""

    def claim(self) -> RequestSpec | None:
        with self._condition:
            if self._stopped or self._next >= len(self._specs):
                return None
            spec = self._specs[self._next]
            self._next += 1
            self._active[spec.index] = spec
            return spec

    def complete(self, result: RequestResult) -> None:
        with self._condition:
            self._active.pop(result.index, None)
            self.results.append(result)
            if not result.ok and not self._stopped:
                self._stopped = True
                self._stop_monotonic = time.monotonic()
                self._stop_source = "request_failure"
                self.first_failure_index = result.index
                self.first_failure_reason = result.error
            self._condition.notify_all()

    def stop_external(
        self,
        source: str,
        failure: dict[str, Any] | None = None,
    ) -> None:
        with self._condition:
            if not self._stopped:
                self._stopped = True
                self._stop_monotonic = time.monotonic()
                self._stop_source = source
                if failure:
                    self.first_failure_reason = str(
                        failure.get("line") or failure.get("reason") or source
                    )
            if failure is not None and self._external_failure is None:
                self._external_failure = dict(failure)
            self._condition.notify_all()

    def wait(self, timeout_s: float) -> None:
        with self._condition:
            self._condition.wait(timeout=max(0.0, timeout_s))

    def progress(self) -> tuple[bool, float | None, bool]:
        """Return ``(stopped, stop_time, finished)`` atomically."""

        with self._condition:
            finished = not self._active and (
                self._stopped or self._next >= len(self._specs)
            )
            return self._stopped, self._stop_monotonic, finished

    def snapshot(
        self,
        *,
        interrupted: bool,
        drain_timed_out: bool,
    ) -> ClaimOutcome:
        with self._condition:
            return ClaimOutcome(
                results=sorted(self.results, key=lambda item: item.index),
                claimed_count=self._next,
                first_failure_index=self.first_failure_index,
                first_failure_reason=self.first_failure_reason,
                stop_source=self._stop_source,
                external_failure=(
                    dict(self._external_failure)
                    if self._external_failure is not None else None
                ),
                interrupted=interrupted,
                drain_timed_out=drain_timed_out,
                inflight_indexes=tuple(sorted(self._active)),
            )

    @property
    def claimed_count(self) -> int:
        with self._condition:
            return self._next


def run_claim_workers(
    specs: Sequence[RequestSpec],
    concurrency: int,
    runner: Callable[[RequestSpec], RequestResult],
    *,
    service_log_gate: ServiceLogGate | None = None,
    failure_drain_grace_s: float = 10.0,
    poll_interval_s: float = 0.1,
    stop_callback: Callable[[ClaimOutcome], None] | None = None,
) -> ClaimOutcome:
    """Run lazy work with externally-triggered stop and bounded draining.

    Worker threads are daemon threads because Python cannot safely cancel a
    blocking ``urlopen`` read.  Once the first request/log/interrupt failure is
    observed, dispatch closes atomically.  In-flight workers receive a bounded
    grace period; completed results are snapshotted even if a stream remains
    wedged beyond that deadline.
    """

    if concurrency <= 0:
        raise ValueError("concurrency must be positive")
    if failure_drain_grace_s < 0:
        raise ValueError("failure-drain-grace must be non-negative")
    if poll_interval_s <= 0:
        raise ValueError("service-log poll interval must be positive")
    state = _ClaimState(specs)

    def worker() -> None:
        while True:
            spec = state.claim()
            if spec is None:
                return
            try:
                result = runner(spec)
            except BaseException as exc:  # keep worker failures in the artifact
                result = RequestResult(
                    spec.index,
                    spec.session_id,
                    spec.kind,
                    False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            state.complete(result)

    threads = [
        threading.Thread(target=worker, name=f"pd-stress-{index}", daemon=True)
        for index in range(min(concurrency, max(1, len(specs))))
    ]
    for thread in threads:
        thread.start()

    interrupted = False
    drain_timed_out = False
    checkpoint_written = False
    while True:
        try:
            if service_log_gate is not None:
                log_failure = service_log_gate.poll()
                if log_failure is not None:
                    state.stop_external(
                        "service_log",
                        asdict(log_failure),
                    )
            stopped, stopped_at, finished = state.progress()
            if stopped and not checkpoint_written and stop_callback is not None:
                try:
                    stop_callback(state.snapshot(
                        interrupted=interrupted,
                        drain_timed_out=False,
                    ))
                except Exception as exc:  # noqa: BLE001 - keep draining safely
                    print(
                        f"failed to write fail-fast checkpoint: "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                checkpoint_written = True
            if finished:
                break
            wait_s = poll_interval_s
            if stopped:
                assert stopped_at is not None
                remaining = failure_drain_grace_s - (
                    time.monotonic() - stopped_at
                )
                if remaining <= 0:
                    drain_timed_out = True
                    break
                wait_s = min(wait_s, remaining)
            state.wait(wait_s)
        except KeyboardInterrupt:
            # A first Ctrl-C is converted into the same bounded fail-fast path
            # so the caller can persist all results that completed beforehand.
            # A second Ctrl-C skips the remaining grace period.
            if interrupted:
                drain_timed_out = bool(state.snapshot(
                    interrupted=True,
                    drain_timed_out=False,
                ).inflight_indexes)
                break
            interrupted = True
            state.stop_external(
                "keyboard_interrupt",
                {"kind": "keyboard_interrupt", "reason": "SIGINT/KeyboardInterrupt"},
            )

    return state.snapshot(
        interrupted=interrupted,
        drain_timed_out=drain_timed_out,
    )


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
    total_tokens = sum(result.output_tokens_approx for result in successes)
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
        "approx_output_tokens_per_s": total_tokens / wall_s if wall_s else 0.0,
        "approx_output_tokens": total_tokens,
        "ttft_ms": distribution(result.ttft_ms for result in successes),
        "tpot_ms": distribution(
            result.tpot_ms for result in successes
            if result.stream_token_events >= 2
        ),
        "e2e_ms": distribution(result.e2e_ms for result in successes),
    }


def timeline_url_for(request_url: str) -> str:
    parsed = urllib.parse.urlsplit(request_url)
    return urllib.parse.urlunsplit((
        parsed.scheme, parsed.netloc, "/timeline/profile", "", "",
    ))


def timeline_control(
    url: str,
    payload: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        raw = response.read().decode("utf-8", errors="replace")
        result = json.loads(raw)
    if not isinstance(result, dict) or not result.get("success"):
        raise RuntimeError(f"timeline control rejected: {result!r}")
    return result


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
    parser.add_argument("--url", default="http://127.0.0.1:8181/request")
    parser.add_argument(
        "--requests", "--num-requests", dest="request_count", type=int,
        default=512,
    )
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
        help="maximum seconds to retain already in-flight requests after stop",
    )
    parser.add_argument(
        "--failure-diagnostic-output",
        type=Path,
        default=None,
        help="atomic checkpoint written as soon as the first stop is observed",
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
    service_log_gate = (
        ServiceLogGate(args.service_log, args.service_log_offset)
        if args.service_log is not None else None
    )
    artifact["failure_gate"] = {
        "service_log": (
            service_log_gate.describe()
            if service_log_gate is not None else {"enabled": False}
        ),
        "poll_interval_s": args.service_log_poll_interval,
        "drain_grace_s": args.failure_drain_grace,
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
        wall_started = time.perf_counter()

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
                    service_log_gate.describe()
                    if service_log_gate is not None else {"enabled": False}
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

        outcome = run_claim_workers(
            specs,
            config.concurrency,
            lambda spec: send_request(spec, config),
            service_log_gate=service_log_gate,
            failure_drain_grace_s=args.failure_drain_grace,
            poll_interval_s=args.service_log_poll_interval,
            stop_callback=persist_stop_checkpoint,
        )
        wall_s = time.perf_counter() - wall_started
        summary = summarize(config, outcome, wall_s)
        artifact["summary"] = summary
        artifact["results"] = [asdict(result) for result in outcome.results]
        artifact["failure_gate"]["service_log"] = (
            service_log_gate.describe()
            if service_log_gate is not None else {"enabled": False}
        )
        artifact["failure_gate"]["detected"] = outcome.external_failure
        # A fail-fast run cannot establish image correctness if it stopped
        # before reaching the middle probe, so that is a failed run too.
        exit_code = 0 if (
            summary["failure_count"] == 0
            and summary["completed_count"] == config.request_count
            and summary["real_correct"]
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
