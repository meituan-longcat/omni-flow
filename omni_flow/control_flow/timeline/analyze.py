"""Concise command-line analysis for OmniFlow timeline reports.

Examples::

    python -m omni_flow.control_flow.timeline.analyze profile-start \
        --url http://127.0.0.1:8181/timeline --session perf-1
    # Run the workload here.
    python -m omni_flow.control_flow.timeline.analyze profile-stop \
        --url http://127.0.0.1:8181/timeline --session perf-1 \
        --output /tmp/perf-1.json --budget-ms 80
    python -m omni_flow.control_flow.timeline.analyze report /tmp/perf-1.json \
        --budget-ms 80
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Iterable

# Keep the documented ``python path/to/analyze.py ...`` invocation useful in a
# source checkout as well as the preferred ``python -m ...`` form.  Without
# this, Python puts only this file's directory on sys.path and cannot resolve
# the repository-level ``omni_flow`` package.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from omni_flow.control_flow.timeline.stats import RunningStat


def _stat(raw: dict[str, Any]) -> RunningStat:
    return RunningStat.from_dict(raw)


def _fmt_ms(seconds: float) -> str:
    milliseconds = seconds * 1000.0
    return (
        f"{milliseconds:.2f}ms"
        if milliseconds < 1000
        else f"{milliseconds / 1000:.2f}s"
    )


def _fmt_value(name: str, value: float) -> str:
    bare = name.lstrip("#")
    if bare.endswith("_ms"):
        return f"{value:.2f}ms"
    if bare.endswith("_bytes"):
        return f"{value / 1024.0:.2f}KiB" if value >= 1024 else f"{value:.0f}B"
    return f"{value:.3g}"


def _rows(
    report: dict[str, Any], window: str,
) -> Iterable[tuple[str, str, str, RunningStat]]:
    for role, groups in report.items():
        for group, metrics in groups.items():
            for metric, windows in metrics.items():
                raw = windows.get(window)
                if raw and raw.get("count", 0):
                    yield role, group, metric, _stat(raw)


def summarize_report(
    report: dict[str, Any], *, window: str = "cum", top: int = 12,
    budget_ms: float | None = None,
) -> str:
    """Render an actionable summary with separate duration and value units."""
    rows = list(_rows(report, window))
    if not rows:
        return f"timeline: no samples in window {window!r}"

    lines = [f"Timeline summary (window={window})"]
    totals = [row for row in rows if row[2] == "total"]
    if totals:
        lines.extend(("", "Interface lifecycle spans:"))
        for role, group, _, stat in sorted(
            totals, key=lambda row: row[3].pct(0.9), reverse=True,
        )[:top]:
            p90 = stat.pct(0.9)
            budget = ""
            if budget_ms is not None:
                ratio = p90 * 1000.0 / budget_ms
                budget = f"  budget={ratio:.2f}x{' OVER' if ratio > 1.0 else ''}"
            lines.append(
                f"  {role}/{group:<36} n={stat.count:<5} "
                f"avg={_fmt_ms(stat.avg):>9} p50={_fmt_ms(stat.pct(0.5)):>9} "
                f"p90={_fmt_ms(p90):>9} p99={_fmt_ms(stat.pct(0.99)):>9} "
                f"max={_fmt_ms(stat.vmax):>9}{budget}"
            )

    # A generator interface remains open while the control-flow engine sends
    # its output and settles descendant leases.  A large ``iface_end`` tail is
    # therefore framework/path lifetime, not necessarily slow user code.  Make
    # this common attribution trap visible without requiring a raw trace.
    dispatch_by_group = {
        (role, group): stat
        for role, group, metric, stat in rows
        if metric == "downstream_dispatch_wait"
    }
    lifecycle_tails = [
        row for row in rows
        if row[2].endswith("→iface_end")
        and row[2] != "iface_begin→iface_end"
        and (row[0], row[1]) in dispatch_by_group
        and row[3].pct(0.9) >= 0.005
        and row[3].pct(0.9)
        > dispatch_by_group[(row[0], row[1])].pct(0.9) * 1.5
    ]
    if lifecycle_tails:
        lines.extend(("", "Post-output lifecycle waits (not pure user-code time):"))
        for role, group, metric, stat in sorted(
            lifecycle_tails, key=lambda row: row[3].pct(0.9), reverse=True,
        )[:top]:
            dispatch = dispatch_by_group[(role, group)]
            last_mark = metric.split("→", 1)[0]
            lines.append(
                f"  {role}/{group} after {last_mark}: "
                f"avg={_fmt_ms(stat.avg)} p90={_fmt_ms(stat.pct(0.9))}; "
                f"dispatch avg={_fmt_ms(dispatch.avg)}. "
                "The remainder can be lease/descendant completion wait."
            )

    phases = [
        row for row in rows
        if not row[2].startswith("#") and row[2] != "total"
    ]
    if phases:
        lines.extend(("", f"Slowest phases (top {min(top, len(phases))} by p90):"))
        for role, group, metric, stat in sorted(
            phases, key=lambda row: row[3].pct(0.9), reverse=True,
        )[:top]:
            lines.append(
                f"  {role}/{group}/{metric}  n={stat.count} "
                f"avg={_fmt_ms(stat.avg)} p90={_fmt_ms(stat.pct(0.9))} "
                f"max={_fmt_ms(stat.vmax)}"
            )

    values = [row for row in rows if row[2].startswith("#")]
    if values:
        lines.extend(("", f"Recorded values (top {min(top, len(values))}; *_ms by p90):"))
        for role, group, metric, stat in sorted(
            values,
            key=lambda row: (
                row[2].lstrip("#").endswith("_ms"),
                row[3].pct(0.9),
                row[3].count,
            ),
            reverse=True,
        )[:top]:
            lines.append(
                f"  {role}/{group}/{metric}  n={stat.count} "
                f"avg={_fmt_value(metric, stat.avg)} "
                f"p90={_fmt_value(metric, stat.pct(0.9))} "
                f"max={_fmt_value(metric, stat.vmax)}"
            )
    return "\n".join(lines)


def _request_json(url: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="GET" if body is None else "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30.0) as response:
            return json.load(response)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"timeline request failed for {url}: {exc}") from exc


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
