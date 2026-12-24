"""One benchmark entry: Python prepares/evaluates; Rust owns the entire load."""
from __future__ import annotations

from omni_flow.ci.benchmark.native_report import command_report
import argparse
import importlib
import json
import math
from pathlib import Path
import shutil
import time
from omni_flow.utils.client import batch as native_client
from omni_flow.ci.benchmark.command_stress import atomic_write_json, nested_value, parse_metric_fields, stdout_summary
from omni_flow.ci.benchmark.native_client_contract import Prepared


_TEMPLATE_IDENTITY_FILES = ("prompt.txt", "task.txt", "reference.txt", "conditioning.txt", "media.txt")


def template_row_id(row: dict) -> str:
    return str(row.get("template_id") or row["id"])


def template_index_for_row(row: dict) -> int:
    return int(template_row_id(row).rsplit("-", 1)[1])


def rebase_artifact_path(original: Path | str | None, directory: Path, row: dict, target_dir: Path) -> Path | None:
    if original is None:
        return None
    path = Path(original)
    template_id = template_row_id(row)
    if template_id == row["id"]:
        return path
    phase = "warmup" if template_id.startswith("warmup-") else "measured"
    template_dir = (directory / f"{phase}-{template_index_for_row(row):06d}").resolve()
    try:
        relative = path.resolve().relative_to(template_dir)
        return target_dir / relative
    except ValueError:
        return path


def _sync_template_identity_files(directory: Path, row: dict, target_dir: Path) -> None:
    template_id = template_row_id(row)
    if template_id == row["id"]:
        return
    phase = "warmup" if template_id.startswith("warmup-") else "measured"
    template_dir = directory / f"{phase}-{template_index_for_row(row):06d}"
    if not template_dir.is_dir():
        return
    src_inputs = template_dir / "inputs"
    dst_inputs = target_dir / "inputs"
    if src_inputs.is_dir() and not dst_inputs.exists():
        shutil.copytree(src_inputs, dst_inputs)
    resolved_template = str(template_dir.resolve())
    resolved_target = str(target_dir.resolve())
    for name in _TEMPLATE_IDENTITY_FILES:
        src = template_dir / name
        dst = target_dir / name
        if src.is_file() and not dst.exists():
            if name == "media.txt":
                text = src.read_text(encoding="utf-8")
                if resolved_template in text:
                    text = text.replace(resolved_template, resolved_target)
                dst.write_text(text, encoding="utf-8")
            else:
                shutil.copy2(src, dst)


def execute_prepared(prepared, *, concurrency, warmup_concurrency, timeout_s, directory, min_duration_s=None):
    if prepared.protocol == "websocket":
        sessions = [dict(s,measured=False) for s in prepared.warmup]+[dict(s,measured=True) for s in prepared.requests]
        return native_client.run_sessions(sessions,concurrency=concurrency,warmup_concurrency=warmup_concurrency,
            timeout_s=timeout_s,directory=directory,fixed_requests=len(prepared.requests),fixed_warmup=len(prepared.warmup),
            min_duration_s=min_duration_s)
    if prepared.protocol == "http_sequences":
        raw = native_client.run_sequences(prepared.requests, prepared.warmup, concurrency=concurrency,
            warmup_concurrency=warmup_concurrency,
            timeout_s=prepared.http_request_timeout_s if prepared.http_request_timeout_s is not None else timeout_s,
            directory=directory, sequence_timeout_s=timeout_s, min_duration_s=min_duration_s)
        return sequence_report_rows(raw, prepared.requests, prepared.warmup)
    if prepared.protocol == "http":
        return native_client.run_batch(prepared.requests,prepared.warmup,concurrency=concurrency,
            warmup_concurrency=warmup_concurrency,timeout_s=timeout_s,directory=directory,
            min_duration_s=min_duration_s)
    raise ValueError("unknown native protocol adapter")


def sequence_report_rows(raw, requests, warmup):
    """Group completed physical receipts for offline logical-session scoring.

    Admission, sequencing and clocks remain owned by the Rust client. Every
    physical row is retained verbatim; grouping never synthesizes completion.
    """
    grouped = dict(raw, protocol="http_sequences")
    for phase, chains in (("requests", requests), ("warmup", warmup)):
        phase_rows = raw[phase]
        if phase == "requests" and any(row.get("sequence_index") is not None for row in phase_rows):
            by_seq: dict[int, list[dict]] = {}
            for row in phase_rows:
                seq_idx = int(row["sequence_index"])
                by_seq.setdefault(seq_idx, []).append(row)
            output = []
            for seq_idx in sorted(by_seq):
                template_idx = seq_idx % len(chains)
                chain = chains[template_idx]
                members = sorted(by_seq[seq_idx], key=lambda item: int(item["id"].rsplit("-", 1)[1]))
                first, last = members[0], members[-1]
                errors = [row["error"] for row in members if row.get("error")]
                if len(members) != len(chain):
                    errors.append("sequence ended before every declared turn completed")
                row = dict(first, id=f"requests-{seq_idx}", template_id=f"requests-{template_idx}",
                    pass_index=seq_idx // len(chains), terminal_ns=last["terminal_ns"],
                    drained_ns=last["drained_ns"], error="; ".join(errors) or None,
                    events=[event for member in members for event in member["events"]],
                    sequence_results=members)
                output.append(row)
            grouped[phase] = output
            continue
        rows = {row["id"]: row for row in phase_rows}
        output, offset = [], 0
        for index, chain in enumerate(chains):
            members = [rows[f"{phase}-{number}"] for number in range(offset, offset + len(chain))
                       if f"{phase}-{number}" in rows]
            offset += len(chain)
            if not members:
                continue
            first, last = members[0], members[-1]
            errors = [row["error"] for row in members if row.get("error")]
            if len(members) != len(chain):
                errors.append("sequence ended before every declared turn completed")
            row = dict(first, id=f"{phase}-{index}", terminal_ns=last["terminal_ns"],
                drained_ns=last["drained_ns"], error="; ".join(errors) or None,
                events=[event for member in members for event in member["events"]],
                sequence_results=members)
            output.append(row)
        grouped[phase] = output
    executed = len(grouped["requests"])
    expected = executed if (raw.get("min_duration_s") is not None and executed >= len(requests)) else len(requests)
    grouped.update(requested_count=expected,
        template_request_count=len(requests),
        not_started_request_count=max(0, expected-executed),
        warmup_not_started_count=len(warmup)-len(grouped["warmup"]))
    return grouped


def run(args):
    fields = parse_metric_fields(args.metric)
    directory = args.output.with_suffix(".native")
    started = time.perf_counter()
    module, separator, name = args.prepare.partition(":")
    if not separator or not module or not name or ":" in name:
        raise ValueError("--prepare must be module:callable")
    prepare = getattr(importlib.import_module(module), name)
    prepared = prepare(args.client_options, args.requests, args.warmup, directory=directory)
    preparation_ms = (time.perf_counter()-started)*1000
    if not isinstance(prepared, Prepared):
        raise TypeError("input adapter must return Prepared, never a worker or IO callback")
    try:
        if len(prepared.requests) != args.requests or len(prepared.warmup) != args.warmup:
            raise ValueError("input preparation changed the declared load")
        min_duration_s = getattr(args, "min_duration_s", None)
        raw = execute_prepared(prepared,concurrency=args.concurrency,
            warmup_concurrency=args.warmup_concurrency,timeout_s=args.request_timeout_s,
            directory=directory,min_duration_s=min_duration_s)
        def evaluate(row, index, phase):
            index = int(row["id"].rsplit("-", 1)[1])
            path = directory / f"{phase}-{index:06d}"
            path.mkdir(parents=True, exist_ok=True)
            _sync_template_identity_files(directory, row, path)
            try:
                value = prepared.evaluate(row, path)
                if not isinstance(value, dict) or type(value.get("ok")) is not bool:
                    raise TypeError("output evaluator must return an explicit boolean ok field")
                validation = getattr(args, "validation", None)
                if validation is not None:
                    from omni_flow.ci.benchmark.native_command import validate_result
                    value = validate_result(validation, row, path, value)
            except Exception as error:
                value = dict(ok=False, error=f"{type(error).__name__}: {error}")
            for key, location in fields.items():
                try:
                    value[key] = nested_value(value, location)
                except KeyError:
                    value[key] = None
            if "e2e_ms" in fields:
                value["e2e_ms"] = (row["drained_ns"]-row["start_ns"])/1e6
            return value
        measured = [evaluate(row, index, "measured") for index,row in enumerate(raw["requests"])]
        warmup = [evaluate(row, index, "warmup") for index,row in enumerate(raw["warmup"])]
        measured_requests = raw["requested_count"] if min_duration_s is not None else args.requests
        report = command_report(raw, measured, warmup, requests=measured_requests,
            concurrency=args.concurrency, warmup=args.warmup, warmup_concurrency=args.warmup_concurrency,
            directory=directory, metrics=tuple(fields), allow_partial_metrics=getattr(args, "allow_partial_metrics", False))
        report["preparation_ms"] = preparation_ms
        atomic_write_json(args.output, report)
        return report
    finally:
        prepared.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", required=True, help="Offline input adapter; never runs inside the measured batch")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--client-options", default="{}")
    options.add_argument("--client-config", type=Path)
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--warmup-concurrency", type=int, default=1)
    parser.add_argument("--min-duration-s", type=float, default=None)
    parser.add_argument("--request-timeout-s", type=float, default=900)
    parser.add_argument("--metric", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.min_duration_s is not None and (not math.isfinite(args.min_duration_s) or args.min_duration_s <= 0):
        parser.error("--min-duration-s must be a positive finite number")
    args.client_options = json.loads(args.client_config.read_text() if args.client_config else args.client_options)
    if not isinstance(args.client_options, dict):
        parser.error("client options must be a JSON object")
    report = run(args)
    print(json.dumps(stdout_summary(report, args.output)))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
