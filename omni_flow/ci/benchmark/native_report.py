"""CI/benchmark report conversion over already completed native client evidence."""
from __future__ import annotations

import json
from pathlib import Path
from omni_flow.utils.client.batch import TIMING_IDENTITY, TIMING_BOUNDARIES, measured_wall_s, openai_result


def _openai_stream_metrics(row: dict) -> dict:
    if not row.get("events"):
        return {}
    try:
        parsed = openai_result(row, audio=False)
    except Exception:
        return {}
    extracted = {}
    for key in ("output_tokens", "ttft_ms", "tpot_ms", "output_throughput_tokens_s"):
        val = parsed.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            extracted[key] = val
    return extracted


def command_report(native: dict, evaluations: list[dict], warmups: list[dict], *,
                   requests: int, concurrency: int, warmup: int, warmup_concurrency: int,
                   directory: Path, metrics: tuple[str, ...], allow_partial_metrics: bool = False) -> dict:
    """Keep the CI report shape while deriving every duration from Rust clocks."""
    from argparse import Namespace
    from omni_flow.ci.benchmark.command_stress import build_report

    def records(rows, values, phase):
        output = []
        for index, (row, value) in enumerate(zip(rows, values, strict=True)):
            index = int(row["id"].rsplit("-", 1)[1])
            errors = [value["error"]] if value.get("error") else []
            record_metrics = {key: value[key] for key in metrics if value.get(key) is not None}
            if any(key not in record_metrics for key in ("output_tokens", "ttft_ms", "tpot_ms", "output_throughput_tokens_s")):
                for key, val in _openai_stream_metrics(row).items():
                    record_metrics.setdefault(key, val)
            missing = [key for key in metrics if value.get(key) is None] if phase == "measured" else []
            if missing and not allow_partial_metrics:
                errors.append("required metrics unavailable: " + ", ".join(missing))
            path = directory / f"{phase}-{index:06d}"
            path.mkdir(parents=True, exist_ok=True)
            (path / "request.json").write_text(json.dumps(value, ensure_ascii=False) + "\n")
            record = dict(request_id=index, native_request_id=row["id"], phase=phase, ok=value["ok"] and not errors,
                               timed_out="deadline" in (row.get("error") or ""),
                               duration_ms=(row["drained_ns"]-row["start_ns"])/1e6,
                               request_dir=str(path), arrival={key: row[key] for key in
                                   ("lane", "start_ns", "headers_ns", "terminal_ns", "drained_ns")},
                               metrics=record_metrics, errors=errors)
            if row.get("template_id") is not None:
                record["template_id"] = row["template_id"]
                record["template_request_id"] = int(str(row["template_id"]).rsplit("-", 1)[1])
            if row.get("pass_index") is not None:
                record["pass_index"] = int(row["pass_index"])
            if "sequence_results" in row:
                # A logical chain ID must never falsely name one physical row.
                record.pop("native_request_id")
                record["native_sequence_id"] = f"{phase}-sequence-{index}"
                record["native_request_ids"] = [member["id"] for member in row["sequence_results"]]
            output.append(record)
        return sorted(output, key=lambda row: row["request_id"])

    args = Namespace(requests=requests, concurrency=concurrency, warmup=warmup,
                     warmup_concurrency=warmup_concurrency, protocol="native",
                     allow_partial_metrics=allow_partial_metrics, metric=[f"{key}={key}" for key in metrics])
    reserved = set(build_report(args, [], [], [], 0.0, directory))
    reserved |= {"timing_identity", "timing_boundaries", "initialization_ms", "cleanup_ms", "preparation_ms", "client_sha256"}
    if reserved.intersection(metrics):
        raise ValueError("custom metrics cannot replace the shared timing/report fields: " + ", ".join(sorted(reserved.intersection(metrics))))
    report = build_report(args, ["omni-benchmark-client"], records(native["warmup"], warmups, "warmup"),
                          records(native["requests"], evaluations, "measured"), measured_wall_s(native), directory)
    report.update(contract_version=2, tool="omni_flow_native_benchmark", timing_identity=TIMING_IDENTITY,
                  client_runtime="rust", transport_protocol=native.get("protocol", "http"), client_contract="native-external-batch-v1", clock=native["clock"],
                  client_host=native.get("client_host"), clock_domain_id=native.get("clock_domain_id"),
                  warmup_schedule=native["warmup_schedule"],
                  measured_window_ns={"started": native["measured_started_ns"], "drained": native["measured_drained_ns"]},
                  timing_boundaries=TIMING_BOUNDARIES, arrival_schedule=native["arrival_schedule"],
                  initialization_ms=native["initialization_ns"]/1e6,
                  cleanup_ms=native["cleanup_ns"]/1e6,
                  native_asset_preparation_ms=native.get("native_asset_preparation_ns",0)/1e6,
                  warmup_wall_time_s=(native["warmup_drained_ns"]-native["warmup_started_ns"])/1e9,
                  raw_events_file=native["raw_events_file"], lifecycle_errors=native["errors"])
    # Historical consumers use either name. Both describe the identical Rust
    # measured window, never the Python process or preparation duration.
    report["total_wall_time_s"] = report["wall_time_s"]
    report["termination"] = dict(requested=native["interrupted"], signal=None,
                                 reason="native client interrupted" if native["interrupted"] else None)
    report["client_sha256"] = native["client_sha256"]
    report["not_started_request_count"] = native["not_started_request_count"]
    report["warmup_not_started_count"] = native["warmup_not_started_count"]
    if native.get("min_duration_s") is not None:
        passes = [int(row["pass_index"]) for row in native["requests"] if row.get("pass_index") is not None]
        report["measurement_policy"].update({
            "min_duration_s": float(native["min_duration_s"]),
            "template_request_count": int(native.get("template_request_count") or requests),
            "completed_passes": (max(passes) + 1) if passes else 0,
        })
    report["passed"] = report["passed"] and native["passed"]
    return report
