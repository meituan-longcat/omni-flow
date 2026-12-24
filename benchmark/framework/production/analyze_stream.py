#!/usr/bin/env python3
"""Offline accounting of opt-in native stream and numerical-hook diagnostics."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean_ms": sum(values) / len(values),
            "p95_ms": values[min(len(values) - 1, math.ceil(len(values) * .95) - 1)],
            "max_ms": values[-1]}


def analyze(log, requests, joined):
    clients = [json.loads(line) for line in requests.read_text().splitlines() if line.strip()]
    client_keys = {(row["session_id"], row["start_ns"]) for row in clients}
    if len(client_keys) != len(clients):
        raise ValueError("duplicate client request identity")
    selected = [row for row in json.loads(joined.read_text())
                if (row["session_id"], row["client_start_ns"]) in client_keys]
    joined_keys = {(row["session_id"], row["client_start_ns"]) for row in selected}
    if joined_keys != client_keys or len(selected) != len(clients):
        raise ValueError("each client request requires one causal snapshot join")
    expected = {(row["llm_pid"], row["generate_call"], row["gc_id"]) for row in selected}
    if len(expected) != len(clients):
        raise ValueError("generate owner identity is not unique")
    streams, masks, seen = [], [], set()
    for number, line in enumerate(log.read_text().splitlines(), 1):
        tag = "[detail.llm.generate] "
        if tag in line:
            record = json.loads(line.split(tag, 1)[1])
            if record.get("phase") != "stream_timing" or (record.get("pid"), record.get("call"), record.get("request")) not in expected:
                continue
            detail = record["details"]
            key = (record["pid"], record["call"], detail["start_ns"])
            if key in seen:
                raise ValueError(f"duplicate stream record at line {number}")
            seen.add(key)
            accounted = 0
            for section in ("first_response_stages", "subsequent_stages"):
                for name, counter in detail[section].items():
                    if not 0 <= counter["interrupted"] <= counter["calls"]:
                        raise ValueError(f"invalid interruption count: {key}/{name}")
                    if not 0 <= counter["max_ns"] <= counter["total_ns"]:
                        raise ValueError(f"invalid stage maximum: {key}/{name}")
                    accounted += counter["total_ns"]
            if accounted > detail["wall_ns"]:
                raise ValueError(f"overlapping stage accounting: {key}")
            streams.append(dict(record, line=number, residual_ns=detail["wall_ns"] - accounted))
        tag = "[production.mask.timing] "
        if tag in line:
            record = json.loads(line.split(tag, 1)[1])
            fields = ("validation_ns", "write_host_wall_ns", "logits_host_wall_ns", "sleep_wall_ns")
            if sum(record[field] for field in fields) != record["end_ns"] - record["start_ns"]:
                raise ValueError(f"non-conserving numerical window at line {number}")
            masks.append(record)
    missing = expected - {(row["pid"], row["call"], row["request"]) for row in streams}
    if missing or len(streams) != len(expected):
        raise ValueError(f"missing or duplicate stream diagnostics: {sorted(missing)[:5]}")
    stages = defaultdict(list)
    for row in streams:
        detail = row["details"]
        for section in ("first_response_stages", "subsequent_stages"):
            for name, counter in detail[section].items():
                stages[f"{section}/{name}"].append(counter["total_ns"] / 1e6)
    hook = {}
    for mode in sorted({row["mode"] for row in masks}):
        rows = [row for row in masks if row["mode"] == mode]
        hook[mode] = {field: distribution([row[field] / 1e6 for row in rows])
                      for field in ("validation_ns", "write_host_wall_ns", "logits_host_wall_ns", "sleep_wall_ns")}
        hook[mode].update(calls=len(rows), token_rows=sum(row["write_rows"] for row in rows))
    return {"requested_requests": len(clients), "streams": len(streams),
            "outcomes": {status: sum(row["details"]["outcome"] == status for row in streams)
                         for status in sorted({row["details"]["outcome"] for row in streams})},
            "per_stream_stage_totals": {name: distribution(values) for name, values in stages.items()},
            "per_stream_unattributed_wall": distribution([row["residual_ns"] / 1e6 for row in streams]),
            "hook_all_log_batches_not_request_filtered": hook,
            "limitations": ["Diagnostics ON; stage totals are per stream, not per token.",
                            "next includes backend, queues and the final EOF wait; terminal join is not the final MM fence.",
                            "Numerical hook windows are host wall, not GPU kernels; all-log batches may include warmup/seed.",
                            "A complete diagnostic join does not establish physical completion or CI correctness."],
            "rows": streams}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--joined", type=Path, required=True, help="causal analyze_snapshots joined.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.log, args.requests, args.joined)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "streams.json").write_text(json.dumps(result.pop("rows"), indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
