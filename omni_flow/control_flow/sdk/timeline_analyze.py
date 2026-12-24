"""HTTP/file command boundary for native Rust timeline report analysis."""
from __future__ import annotations
import argparse
import json
import sys
import urllib.parse
import uuid
from pathlib import Path
from typing import Any
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from omni_flow.control_flow.sdk.timeline import summarize_report
from omni_flow.utils.client.sync_http import NativeHTTPError, open_response

def _request_json(url: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        with open_response(url, body, timeout=30.0, framing="chunks",
                           headers={"Accept": "application/json"},
                           method="GET" if body is None else "POST") as response:
            return json.loads(response.read())
    except NativeHTTPError as exc:
        detail = exc.body.decode("utf-8", errors="replace")
        raise RuntimeError(f"timeline request failed: {exc}: {detail}") from exc
    except (OSError, RuntimeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"timeline request failed: {exc}") from exc


def _extract_report(payload: dict[str, Any]) -> dict[str, Any]:
    report = payload.get("report", payload)
    if not isinstance(report, dict):
        raise ValueError("timeline payload does not contain an object report")
    return report


def _write_payload(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _add_summary_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--window", default="cum", help="cum, w60, w300, or w900")
    parser.add_argument("--top", type=int, default=12, help="number of phase/value rows")
    parser.add_argument(
        "--budget-ms", type=float,
        help="optional p90 latency budget; marks end-to-end spans that exceed it",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    report = subparsers.add_parser("report", help="summarize a saved JSON report")
    report.add_argument("path", type=Path)
    _add_summary_options(report)

    snapshot = subparsers.add_parser("snapshot", help="fetch and summarize current stats")
    snapshot.add_argument("--url", default="http://127.0.0.1:8181/timeline")
    _add_summary_options(snapshot)

    start = subparsers.add_parser("profile-start", help="open an isolated profile window")
    start.add_argument("--url", default="http://127.0.0.1:8181/timeline")
    start.add_argument("--session", default=f"tl-cli-{uuid.uuid4().hex[:12]}")
    start.add_argument("--no-request-timeline", action="store_true")

    stop = subparsers.add_parser("profile-stop", help="close and summarize a profile window")
    stop.add_argument("--url", default="http://127.0.0.1:8181/timeline")
    stop.add_argument("--session", required=True)
    stop.add_argument("--output", type=Path, help="save the complete response as JSON")
    _add_summary_options(stop)

    trace_list = subparsers.add_parser(
        "trace-list", help="list retained per-request timelines"
    )
    trace_list.add_argument("--url", default="http://127.0.0.1:8181/timeline")
    trace_list.add_argument("--limit", type=int, default=20)

    trace = subparsers.add_parser(
        "trace", help="fetch one retained request timeline"
    )
    trace.add_argument("--url", default="http://127.0.0.1:8181/timeline")
    trace.add_argument("--trace-id", required=True)
    trace.add_argument("--output", type=Path, help="save the complete response as JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "report":
            payload = json.loads(args.path.read_text())
        elif args.command == "snapshot":
            payload = _request_json(args.url)
        elif args.command == "profile-start":
            payload = _request_json(
                f"{args.url.rstrip('/')}/profile",
                {
                    "action": "start",
                    "session": args.session,
                    "request_timeline": not args.no_request_timeline,
                },
            )
            if not payload.get("success"):
                raise RuntimeError(str(payload.get("error") or "profile start failed"))
            print(payload["session"])
            return 0
        elif args.command == "profile-stop":
            payload = _request_json(
                f"{args.url.rstrip('/')}/profile",
                {"action": "stop", "session": args.session},
            )
            if args.output:
                _write_payload(args.output, payload)
        elif args.command == "trace-list":
            payload = _request_json(f"{args.url.rstrip('/')}/request")
            traces = payload.get("traces") or []
            for item in traces[:max(1, args.limit)]:
                roles = ",".join(
                    f"{role.get('role', '?')}:{role.get('span_count', 0)}"
                    for role in item.get("roles", [])
                )
                print(
                    f"{item.get('trace_id', '')}  spans={item.get('span_count', 0)} "
                    f"roles={roles or '-'}"
                )
            return 0
        else:
            query = urllib.parse.urlencode({"trace_id": args.trace_id})
            payload = _request_json(
                f"{args.url.rstrip('/')}/request?{query}"
            )
            if args.output:
                _write_payload(args.output, payload)
            report_text = payload.get("report_text")
            if report_text:
                print(report_text)
                return 0

        print(summarize_report(
            _extract_report(payload),
            window=getattr(args, "window", "cum"),
            top=max(1, getattr(args, "top", 12)),
            budget_ms=getattr(args, "budget_ms", None),
        ))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
