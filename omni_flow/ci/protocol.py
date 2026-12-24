"""NDJSON request client, protocol validation, and canonical text artifacts."""

from __future__ import annotations

import json
import base64
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from omni_flow.compute_flow.entry.stream_protocol import (
    FRAME_KINDS,
    StreamProtocolError,
    parse_frame,
    validate_frame,
    validate_frames,
)

from .artifacts import ArtifactStore


# Public compatibility names for callers that imported them from CI.
ProtocolError = StreamProtocolError
OMNI_FLOW_FRAME_KINDS = FRAME_KINDS




@dataclass(frozen=True)
class StreamFrame:
    index: int
    kind: str
    data: Any
    received_at_ms: float
    raw: dict[str, Any]


@dataclass
class NDJSONResponse:
    status_code: int
    content_type: str
    duration_ms: float
    frames: list[StreamFrame] = field(default_factory=list)
    raw_lines: list[str] = field(default_factory=list)
    native_report: dict | None = None
    timing_identity: str | None = None

    @property
    def finish_frame(self) -> StreamFrame | None:
        frames = [frame for frame in self.frames if frame.kind == "finish"]
        return frames[-1] if frames else None

    @property
    def performance(self) -> dict[str, dict[str, float | int | str | None]]:
        """Derive transport-level latency and token throughput from stream frames."""
        output_frames = _output_frames(self)
        token_count = len(output_tokens(self))
        first_output_ms = (
            output_frames[0].received_at_ms if output_frames else self.duration_ms
        )
        intervals = [
            current.received_at_ms - previous.received_at_ms
            for previous, current in zip(output_frames, output_frames[1:])
        ]
        first_batch_count = (
            len(_frame_output_tokens(output_frames[0])) if output_frames else 0
        )
        decode_tokens = token_count - first_batch_count
        generation_ms = (
            max(output_frames[-1].received_at_ms - first_output_ms, 0.0)
            if output_frames
            else 0.0
        )
        has_generation_interval = (
            decode_tokens > 0 and len(output_frames) >= 2 and generation_ms > 0
        )
        tpot = generation_ms / decode_tokens if has_generation_interval else None
        throughput = (
            decode_tokens / (generation_ms / 1000) if has_generation_interval else None
        )
        return {
            "request_duration_ms": {"value": self.duration_ms, "unit": "ms"},
            "ttft_ms": {"value": first_output_ms, "unit": "ms"},
            "tpot_ms": {"value": tpot, "unit": "ms/token"},
            "itl_mean_ms": {
                "value": sum(intervals) / len(intervals) if intervals else None,
                "unit": "ms",
            },
            "output_tokens": {"value": token_count, "unit": "tokens"},
            "output_throughput_tokens_s": {"value": throughput, "unit": "tokens/s"},
        }


def native_spec(url, payload):
    return dict(url=url, body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"content-type":"application/json", "accept":"application/x-ndjson"},
        framing="ndjson", terminal="finish", terminal_json_pointer="/kind")


def decode_native_response(row, report=None):
    if row.get("error"):
        raise ProtocolError(row["error"])
    frames, lines = [], []
    for event in row["events"]:
        line = base64.b64decode(event["data_base64"], validate=True).decode("utf-8").strip()
        if not line:
            continue
        lines.append(line)
        value = parse_frame(line, line_number=len(lines))
        frames.append(StreamFrame(len(frames), value["kind"], value.get("data"),
            (event["observed_ns"]-row["start_ns"])/1e6, value))
    from omni_flow.utils.client.batch import TIMING_IDENTITY
    if report is not None and len(report.get("requests", [])) > 1:
        report = {"timing_identity": TIMING_IDENTITY, "request": row,
            "batch_events_file": report["raw_events_file"], "client_sha256": report["client_sha256"],
            "clock_domain_id": report["clock_domain_id"], "evidence_scope": "single-request-from-native-batch"}
    result = NDJSONResponse(row["status"], row["response_headers"].get("content-type", ""),
        (row["drained_ns"]-row["start_ns"])/1e6, frames, lines, report, TIMING_IDENTITY)
    validate_response(result)
    return result


class NDJSONClient:
    def post(self, url: str, payload: dict[str, Any], *, timeout_s: float = 600) -> NDJSONResponse:
        from omni_flow.utils.client import batch as native_client
        with tempfile.TemporaryDirectory(prefix="omni-ci-ndjson-") as directory:
            raw = native_client.run_batch([native_spec(url, payload)], [], concurrency=1,
                warmup_concurrency=1, timeout_s=timeout_s, directory=Path(directory))
        if not raw["requests"]:
            raise ProtocolError("native NDJSON owner returned no response")
        return decode_native_response(raw["requests"][0], raw)


def validate_response(response: NDJSONResponse) -> None:
    if not 200 <= response.status_code < 300:
        raise ProtocolError(f"unexpected HTTP status: {response.status_code}")
    if (
        "ndjson" not in response.content_type.lower()
        and "json" not in response.content_type.lower()
    ):
        raise ProtocolError(f"unexpected content type: {response.content_type!r}")
    validate_frames(
        [{"kind": frame.kind, "data": frame.data} for frame in response.frames]
    )



def _validate_command_frames(frames: list[StreamFrame]) -> None:
    """Command summaries end in one finish; they are not HTTP drain receipts.

    HTTP responses still use validate_response / validate_frames and require
    the physical SYSTEM_FINISH marker. Do not manufacture that marker for a
    benchmark summary or normalized OpenAI SSE observations.
    """
    for frame in frames:
        validate_frame(frame.raw, line_number=frame.index + 1)
        if frame.kind == "error":
            raise ProtocolError(f"server error frame: {frame.data}")
    finishes = [index for index, frame in enumerate(frames) if frame.kind == "finish"]
    if len(finishes) != 1:
        raise ProtocolError(f"expected exactly one finish frame, got {len(finishes)}")
    if finishes[0] != len(frames) - 1:
        raise ProtocolError("finish frame must terminate the stream")


def validate_command_stdout(
    stdout: str,
    *,
    required: bool = False,
) -> NDJSONResponse | None:
    """Validate OmniFlow frames embedded in command stdout.

    Command-backed examples historically print ordinary text or a JSON summary,
    so non-protocol output must remain compatible.  Once a recognized OmniFlow
    frame is present, however, the same fail-closed contract as an HTTP request
    applies: no ``error`` frame and exactly one terminal ``finish`` frame.

    ``required=True`` is used by explicit protocol-aware wrappers such as
    ``command_stress --protocol ndjson``.  In that mode every non-empty stdout
    line must be one recognized frame.  Diagnostics belong on stderr; allowing
    them here would also allow malformed or unknown frames to disappear before
    the accuracy/performance gate sees them.
    """

    # Public examples now emit OpenAI SSE. Reuse the same strict adapter as
    # command_stress; normalization is only for internal CI observations.
    if any(line.lstrip().startswith("data:") for line in stdout.splitlines()):
        from omni_flow.utils.client.openai import validate_openai_sse_stdout
        validation, errors = validate_openai_sse_stdout(stdout)
        if errors:
            raise ProtocolError("; ".join(errors))
        frames = [StreamFrame(row["index"], row["kind"], row["data"], 0.0,
                              {"kind": row["kind"], "data": row["data"]})
                  for row in validation["frames"]]
        _validate_command_frames(frames)
        return NDJSONResponse(200, "text/event-stream", 0.0, frames, stdout.splitlines())

    frames: list[StreamFrame] = []
    raw_lines: list[str] = []
    for line_number, line in enumerate(stdout.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError as error:
            if required:
                raise ProtocolError(
                    f"invalid NDJSON at stdout line {line_number}: {error}"
                ) from error
            continue
        if not isinstance(value, dict):
            if required:
                raise ProtocolError(
                    f"NDJSON stdout line {line_number} must be an object"
                )
            continue
        kind = value.get("kind")
        if kind not in FRAME_KINDS:
            if required:
                raise ProtocolError(
                    f"unknown frame kind at stdout line {line_number}: {kind!r}"
                )
            continue
        value = validate_frame(value, line_number=line_number)
        raw_lines.append(stripped)
        frames.append(
            StreamFrame(
                index=len(frames),
                kind=kind,
                data=value.get("data"),
                received_at_ms=0.0,
                raw=value,
            )
        )

    if not frames:
        if required:
            raise ProtocolError("command produced no OmniFlow NDJSON frames")
        return None

    response = NDJSONResponse(
        status_code=200,
        content_type="application/x-ndjson",
        duration_ms=0.0,
        frames=frames,
        raw_lines=raw_lines,
    )
    _validate_command_frames(frames)
    return response


def _token_ids(value: Any) -> list[int]:
    """Flatten JSON token arrays while excluding booleans and metadata."""

    if isinstance(value, bool):
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, list):
        result: list[int] = []
        for item in value:
            result.extend(_token_ids(item))
        return result
    return []


def _frame_output_tokens(frame: StreamFrame) -> list[int]:
    if not isinstance(frame.data, dict):
        return []
    return _token_ids(frame.data.get("output_tokens"))


def _frame_has_output(frame: StreamFrame) -> bool:
    if not isinstance(frame.data, dict):
        return False
    return bool(frame.data.get("output_text")) or bool(_frame_output_tokens(frame))


def _output_frames(response: NDJSONResponse) -> list[StreamFrame]:
    """Return timed deltas, excluding a metadata-only SYSTEM_FINISH frame."""

    waits = [
        frame
        for frame in response.frames
        if frame.kind == "wait" and _frame_has_output(frame)
    ]
    if waits:
        return waits
    finish = response.finish_frame
    return [finish] if finish is not None and _frame_has_output(finish) else []


def output_tokens(response: NDJSONResponse) -> list[int]:
    """Return one canonical generated-token sequence for metrics/artifacts.

    Entry streams publish generated tokens as per-WAIT deltas and normally end
    with metadata-only ``SYSTEM_FINISH``.  Explicit ``full_output_tokens`` is
    an authoritative cumulative fallback.  Legacy terminal-only streams may
    instead expose ``output_tokens`` on their finish frame.
    """

    wait_tokens: list[int] = []
    for frame in response.frames:
        if frame.kind == "wait":
            wait_tokens.extend(_frame_output_tokens(frame))

    finish = response.finish_frame
    if finish and isinstance(finish.data, dict):
        if isinstance(finish.data.get("full_output_tokens"), list):
            return _token_ids(finish.data["full_output_tokens"])
        finish_tokens = _frame_output_tokens(finish)
        if not wait_tokens:
            return finish_tokens
        if finish_tokens:
            # A terminal list that contains every observed delta is cumulative;
            # otherwise treat it as the final delta of a SYSTEM_FINISH result.
            if finish_tokens[: len(wait_tokens)] == wait_tokens:
                return finish_tokens
            return wait_tokens + finish_tokens
    return wait_tokens


def canonical_text(response: NDJSONResponse) -> tuple[str, list[int]]:
    finish = response.finish_frame
    if finish is None or not isinstance(finish.data, dict):
        raise ProtocolError("finish frame data must be an object")
    text = finish.data.get("full_output_text")
    if not isinstance(text, str):
        chunks = []
        for frame in response.frames:
            if isinstance(frame.data, dict) and isinstance(
                frame.data.get("output_text"), str
            ):
                chunks.append(frame.data["output_text"])
        text = "".join(chunks)
    return text, output_tokens(response)


def write_response_artifacts(
    store: ArtifactStore,
    case_dir: Path,
    payload: dict[str, Any],
    response: NDJSONResponse,
) -> None:
    store.atomic_write_json(case_dir / "request/request.json", payload)
    if response.native_report is not None:
        store.atomic_write_json(case_dir / "response/native-events.json", response.native_report)
    stream_path = case_dir / "response/stream.ndjson"
    stream_path.write_text("\n".join(response.raw_lines) + "\n", encoding="utf-8")
    store.atomic_write_json(
        case_dir / "response/frames.json", [asdict(frame) for frame in response.frames]
    )
    text, tokens = canonical_text(response)
    (case_dir / "outputs/text/output.txt").write_text(text, encoding="utf-8")
    store.atomic_write_json(
        case_dir / "outputs/text/tokens.json",
        {"token_ids": tokens, "token_count": len(tokens), "finish_reason": "finish"},
    )
    store.atomic_write_json(
        case_dir / "outputs/text/text.json",
        {"text": text, "character_count": len(text), "empty": not bool(text.strip())},
    )
    store.atomic_write_json(
        case_dir / "metrics/performance.json",
        {"schema_version": "1.0", "statistics": response.performance},
    )
