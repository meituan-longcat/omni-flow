#!/usr/bin/env python3
"""Scan a two-node PD run for correctness failures and transfer evidence."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


SCHEMA_VERSION = 1
ANALYSIS_NAME = "pd_2node_log_analysis"
TRANSFER_DIAGNOSTIC_PREFIX = "[TRANSFER-DIAG]"
HERE = Path(__file__).resolve().parent
DEFAULT_RESOURCE_CONFIG = HERE / "resource_pd.yaml"
TEXT_SUFFIXES = {
    "", ".log", ".out", ".err", ".txt", ".json", ".jsonl", ".trace",
}


@dataclass(frozen=True)
class PatternRule:
    name: str
    expression: str
    description: str
    # A match must contain at least one of these literals. The regex remains
    # responsible for boundaries, ordering and the rest of the rule.
    anchors: tuple[str, ...]

    def compile(self) -> re.Pattern[str]:
        return re.compile(self.expression, re.IGNORECASE)


FATAL_RULES: tuple[PatternRule, ...] = (
    PatternRule(
        "traceback",
        r"\bTraceback \(most recent call last\)",
        "unhandled Python traceback",
        ('traceback',),
    ),
    PatternRule(
        "assertion_error",
        r"\bAssertionError\b",
        "runtime assertion failed",
        ('assertionerror',),
    ),
    PatternRule(
        "memory_manager_handler_error",
        r"(?:MemoryManager|memory manager)[^\n]{0,80}(?:handle|handler)[^\n]{0,40}(?:error|failed|exception)",
        "memory-manager RPC handler failed",
        ('memorymanager', 'memory manager'),
    ),
    PatternRule(
        "sglang_backend_exception",
        r"\bSglangBackendException\b|\[entry\.http\][^\n]*graph call failed|_handle_http_request error",
        "SGLang backend or Entry graph call failed",
        ('sglangbackendexception', '[entry.http]', '_handle_http_request'),
    ),
    PatternRule(
        "transfer_failure",
        r"(?:batch[_ -]?transfer(?:_sync)?|prepare_batch_copy|batch_copy|remote[_ -]?copy(?:_to)?)[^\n]{0,180}(?:(?:failed|failure)(?!\s*[:=]\s*0\b)|raised|exception|returned\s+-\d+)",
        "remote/batched transfer failed",
        ('transfer', 'batch_copy', 'remote'),
    ),
    PatternRule(
        "remote_integrity_failure",
        r"remote (?:transfer|layout|staging copy) integrity mismatch|remote integrity (?:digests missing or incomplete|coverage differs)",
        "remote bytes or layout did not pass required verification",
        ('integrity',),
    ),
    PatternRule(
        "staging_quarantine",
        r"(?:staging[^\n]{0,80}quarantin|quarantin[^\n]{0,80}staging)",
        "fixed staging lease entered quarantine",
        ('quarantin',),
    ),
    PatternRule(
        "unknown_completion",
        r"(?:completion[^\n]{0,60}unknown|unknown[^\n]{0,60}completion)",
        "DMA/copy completion could not be established",
        ('unknown',),
    ),
    PatternRule(
        "semantic_reshard_failure",
        r"semantic(?: TP)? reshard(?: planning)?[^\n]{0,100}(?:failed|failure|error|rejected|unsupported)",
        "semantic TP reshard planning/execution failed",
        ('reshard',),
    ),
    PatternRule(
        "subscription_failure",
        r"(?:subscription|subscribe)[^\n]{0,140}(?:failed|failure|tim(?:e|ed)\s+out|timeout\s+(?:waiting|after|expired|exceeded|error)|snapshot[^\n]{0,50}(?:failed|missing|invalid|tim(?:e|ed)\s+out|timeout))",
        "metadata subscription or initial snapshot failed",
        ('subscription', 'subscribe'),
    ),
    PatternRule(
        "mrope_decode_base_missing",
        r"(?:qwen3_vl_mrope_decode_base[^\n]{0,100}(?:required|requires|missing|absent|not found)|(?:required|requires|missing|absent|not found)[^\n]{0,100}qwen3_vl_mrope_decode_base)",
        "Qwen3-VL decode mRoPE base handoff is missing",
        ('qwen3_vl_mrope_decode_base',),
    ),
    PatternRule(
        "slot_page_mismatch",
        r"(?:slot[^\n]{0,80}page|page[^\n]{0,80}slot)[^\n]{0,140}(?:mismatch|inconsistent|stale|missing|not found|invalid|conflict)",
        "late slot binding resolved an invalid/stale page",
        ('slot',),
    ),
    PatternRule(
        "remote_page_unavailable",
        r"(?:not found in L[23][^\n]{0,120}available\s*=\s*\[\]|available\s*=\s*\[\][^\n]{0,120}not found in L[23]|batch_copy[^\n]{0,100}available\s*=\s*\[\])",
        "remote page lookup found no usable L2/L3 provider",
        ('available',),
    ),
    PatternRule(
        "strict_ack_failure",
        r"(?:(?:strict[^\n]{0,50}(?:ack|metadata)|(?:ack|metadata)[^\n]{0,50}strict)[^\n]{0,120}(?:failed|failure|timed out|deadline exceeded|timeout\s+(?:waiting|after|expired|exceeded|error)|missing|rejected|not found)|offload[^\n]{0,80}(?:timed out|deadline exceeded|timeout\s+(?:waiting|after|expired|exceeded|error))[^\n]{0,100}(?:metadata|ack|provider))",
        "strict offload metadata acknowledgement failed or timed out",
        ('strict', 'offload'),
    ),
    PatternRule(
        "offload_timeout",
        r"(?:\boffload\b[^\n]{0,140}(?:timed out|deadline exceeded|completed after (?:its )?deadline|TransferDeadlineExceeded)|TransferDeadlineExceeded[^\n]{0,140}\boffload\b)",
        "offload expired before admission or completed after its deadline",
        ('offload',),
    ),
    PatternRule(
        "metadata_compensation_failure",
        r"(?:(?:delete|remove|retract|unpublish)[^\n]{0,90}(?:meta|provider)[^\n]{0,90}(?:failed|failure|timeout|timed out|error)|metadata[^\n]{0,60}compensation[^\n]{0,80}(?:failed|failure|error)|compensation[^\n]{0,80}provider metadata[^\n]{0,40}(?:failed|failure|error))",
        "failed offload metadata compensation/removal",
        ('meta', 'provider'),
    ),
    PatternRule(
        "worker_or_gpu_failure",
        r"\b(?:RayActorError|WorkerCrashedError|NodeDiedError|CUDA out of memory)\b",
        "Ray worker or GPU failed",
        ('rayactorerror', 'workercrashederror', 'nodediederror', 'cuda out of memory'),
    ),
)


EVIDENCE_RULES: tuple[PatternRule, ...] = (
    PatternRule(
        "remote_copy",
        r"\bREMOTE_COPY_TO\b|\bremote_copy_to\b|prepare_batch_copy|batch_copy|_global_params_search_and_copy|remote copy admission",
        "REMOTE_COPY_TO planning/admission/copy activity; not physical completion proof",
        ('remote_copy_to', 'batch_copy', '_global_params_search_and_copy', 'remote copy admission'),
    ),
    PatternRule(
        "physical_remote_copy",
        r"(?!)",
        "successful structured receipt after native read fence and target publication",
        (),
    ),
    PatternRule(
        "remote_content_integrity",
        r"(?!)",
        "native source and destination BLAKE3 digests match for completed remote reads",
        (),
    ),
    PatternRule(
        "layout_content_integrity",
        r"(?!)",
        "landed layout bytes match the native Host reference",
        (),
    ),
    PatternRule(
        "verified_remote_publication",
        r"(?!)",
        "publication followed verification of every remote source span and final landing",
        (),
    ),
    PatternRule(
        "tp_sender_transform",
        r"sender_reshard|sender[-_ ](?:side[-_ ]?)?(?:permute|permutation|transform)(?!_ms\b)",
        "sender-side TP transform/permutation",
        ('sender',),
    ),
    PatternRule(
        "tp_receiver_permute",
        r"(?:transfer_mode[\"']?\s*[:=]\s*[\"']?reshard_v1\b|receiver[^\n]{0,60}(?:permute|permutation|reshard)(?!_ms\b)|permutation executor)",
        "receiver-side TP permutation",
        ('transfer_mode', 'receiver', 'permutation executor'),
    ),
    PatternRule(
        "strict_ack",
        r"offload_metadata_strict\s*[:=]\s*(?:true|1)|strict[-_ ](?:provider[-_ ]?)?ack|strict metadata",
        "strict metadata ACK mode/activity",
        ('strict',),
    ),
    PatternRule(
        "mm_rpc",
        r"\[detail\.mm\.rpc\]|\bMM RPC\b|\bmm_rpc(?:/|\b)|memory manager[^\n]{0,40}\bRPC\b|RPC[^\n]{0,50}(?:latency|elapsed|duration)[^\n]{0,30}(?:ms|s)\b",
        "memory-manager RPC timing/activity",
        ('rpc',),
    ),
    PatternRule(
        "timeline",
        r"\[timeline\]|timeline[^\n]{0,60}(?:profile|session|report|request|trace)|request[-_ ]timeline",
        "timeline/profile evidence",
        ('timeline',),
    ),
    PatternRule(
        "offload",
        r"\bOFFLOAD\b|\boffload(?:ed|ing)?\b",
        "offload lane activity",
        ('offload',),
    ),
    PatternRule(
        "upload",
        r"\bUPLOAD\b|\bupload(?:ed|ing)?\b|\bpreload\b|\boperation=submit_preload\b",
        "upload/preload lane activity",
        ('upload', 'preload'),
    ),
    PatternRule(
        "watermark_offload",
        r"watermark[^\n]{0,60}offload|offload[^\n]{0,60}watermark",
        "watermark-triggered offload activity",
        ('watermark',),
    ),
    PatternRule(
        "fixed_staging",
        r"fixed[^\n]{0,40}staging|staging[^\n]{0,40}(?:lease|buffer|chunk)",
        "fixed-size remote staging-buffer activity",
        ('staging',),
    ),
)


def _match_count(rule: PatternRule, pattern: re.Pattern[str],
                 line: str, ascii_lower: str | None) -> int:
    if ascii_lower is not None and rule.anchors and not any(
        anchor in ascii_lower for anchor in rule.anchors
    ):
        return 0
    return sum(1 for _ in pattern.finditer(line))


_COMPILED_FATAL = tuple((rule, rule.compile()) for rule in FATAL_RULES)
_COMPILED_EVIDENCE = tuple((rule, rule.compile()) for rule in EVIDENCE_RULES)


def _structured_transfer_evidence(line: str) -> tuple[str, ...] | None:
    """Classify a completed physical transfer without matching JSON keys.

    Every diagnostic record contains both ``sender_permute_ms`` and
    ``receiver_permute_ms``.  Treating those field names as free-form log
    evidence therefore reports a permutation even when both values are zero.
    A successful record is evidence only when its negotiated placement names
    that phase or when the measured phase duration is positive.

    ``None`` means this is not a structured diagnostic line. An empty tuple
    means the record is malformed, failed or lacks positive physical extent;
    callers must not fall back to regex matching for transfer evidence.
    """

    prefix_at = line.find(TRANSFER_DIAGNOSTIC_PREFIX)
    if prefix_at < 0:
        return None
    payload_at = line.find("{", prefix_at + len(TRANSFER_DIAGNOSTIC_PREFIX))
    if payload_at < 0:
        return ()
    try:
        record, _end = json.JSONDecoder().raw_decode(line[payload_at:])
    except (TypeError, ValueError, json.JSONDecodeError):
        return ()
    if not isinstance(record, dict):
        return ()
    if record.get("event") == "omni_flow.remote_integrity":
        spans, size = record.get("spans"), record.get("bytes")
        if (record.get("status") == "success" and record.get("algorithm") == "blake3"
                and type(spans) is int and spans > 0 and type(size) is int and size > 0):
            return ("remote_content_integrity",)
        return ()
    if record.get("event") == "omni_flow.layout_integrity":
        pages = record.get("pages")
        return ("layout_content_integrity",) if record.get("status") == "success" and type(pages) is int and pages > 0 else ()
    if (record.get("event") != "omni_flow.transfer_batch"
            or record.get("operation") != "remote_copy_to"
            or record.get("status") != "success"):
        return ()

    try:
        pages = int(record.get("pages", 0))
        bytes_copied = int(record.get("bytes", 0))
    except (TypeError, ValueError, OverflowError):
        return ()
    if pages <= 0 or bytes_copied <= 0:
        return ()

    placement = str(record.get("placement", "")).strip().lower()
    placement_parts = {
        part for part in re.split(r"[+:,]", placement) if part
    }

    def _positive(field: str) -> bool:
        try:
            return float(record.get(field, 0.0)) > 0.0
        except (TypeError, ValueError):
            return False

    evidence: list[str] = ["remote_copy", "physical_remote_copy"]
    if record.get("integrity") == "blake3":
        evidence.append("verified_remote_publication")
    if ("sender_permute" in placement_parts
            or _positive("sender_permute_ms")):
        evidence.append("tp_sender_transform")
    if ("receiver_permute" in placement_parts
            or _positive("receiver_permute_ms")):
        evidence.append("tp_receiver_permute")
    return tuple(evidence)


def _is_own_report(path: Path) -> bool:
    if "analysis" not in path.name.lower() or path.suffix.lower() != ".json":
        return False
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            prefix = stream.read(8192)
    except OSError:
        return False
    return f'"analysis": "{ANALYSIS_NAME}"' in prefix


def iter_log_files(root: Path, *, excluded: Iterable[Path] = ()) -> Iterable[Path]:
    root = root.expanduser().resolve()
    # A frozen run directory also contains benchmark/result JSON and copies of
    # the harness.  Re-scanning those historical artifacts makes a warm
    # cache-hit workload appear to have repeated the previous cold transfer.
    # When the conventional logs/ subtree exists it is the sole runtime-log
    # authority; ad-hoc callers without that layout retain recursive scanning.
    scan_root = root / "logs" if (root / "logs").is_dir() else root
    excluded_paths = {path.expanduser().resolve() for path in excluded}
    for path in sorted(scan_root.rglob("*")):
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in excluded_paths or path.is_symlink() or not path.is_file():
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if _is_own_report(path):
            continue
        try:
            with path.open("rb") as stream:
                if b"\x00" in stream.read(4096):
                    continue
        except OSError:
            # Keep it as a candidate: scan_logs will report the read error.
            pass
        yield path


def _sample(
    samples: dict[str, list[dict[str, Any]]],
    name: str,
    *,
    path: Path,
    root: Path,
    line_number: int,
    line: str,
    max_samples: int,
) -> None:
    if len(samples[name]) >= max_samples:
        return
    try:
        relative = str(path.relative_to(root))
    except ValueError:
        relative = str(path)
    samples[name].append({
        "file": relative,
        "line": line_number,
        "text": line.strip()[:1000],
    })


def scan_logs(
    root: Path,
    *,
    excluded: Iterable[Path] = (),
    max_samples: int = 100,
    max_line_chars: int = 200_000,
    service_log_offset: int | None = None,
    decode_agent_log_offset: int | None = None,
) -> dict[str, Any]:
    """Recursively scan readable text logs and return raw counts/samples.

    A ``service_log_offset`` defines a benchmark window only for
    ``service.log``.  Ray worker logs do not have a corresponding offset (and
    are commonly reused across warm benchmark passes), so in windowed mode
    they are deliberately not accepted as transfer evidence.  They are still
    scanned in full for fatal patterns: a worker failure must remain visible,
    while successful work from an earlier pass must not satisfy a current-pass
    evidence gate.
    """

    if max_samples < 0:
        raise ValueError("max_samples must be non-negative")
    if max_line_chars <= 0:
        raise ValueError("max_line_chars must be positive")
    if service_log_offset is not None and service_log_offset < 0:
        raise ValueError("service_log_offset must be non-negative")
    if decode_agent_log_offset is not None and decode_agent_log_offset < 0:
        raise ValueError("decode_agent_log_offset must be non-negative")
    root = root.expanduser().resolve()
    fatal_counts: dict[str, int] = defaultdict(int)
    evidence_counts: dict[str, int] = defaultdict(int)
    fatal_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    evidence_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    scan_errors: list[dict[str, str]] = []
    scanned_files: list[str] = []
    scanned_lines = 0
    scanned_bytes = 0
    candidates = list(iter_log_files(root, excluded=excluded))
    for path in candidates:
        try:
            size = path.stat().st_size
            start_offset = 0
            is_service_log = path.name == "service.log"
            is_decode_agent_log = (
                path.name == "node_agent.log"
                and path.parent.name in {"decode", "decode_remote"}
            )
            if service_log_offset is not None and is_service_log:
                # A smaller replacement file means log rotation happened after
                # the benchmark captured its byte offset.  The replacement is
                # entirely in-window, so scan it from byte zero.
                start_offset = (
                    service_log_offset if service_log_offset <= size else 0
                )
            elif decode_agent_log_offset is not None and is_decode_agent_log:
                start_offset = (
                    decode_agent_log_offset
                    if decode_agent_log_offset <= size
                    else 0
                )
            evidence_in_scope = (
                service_log_offset is None
                or is_service_log
                or (decode_agent_log_offset is not None and is_decode_agent_log)
            )
            with path.open("rb") as raw_stream:
                raw_stream.seek(start_offset)
                stream = io.TextIOWrapper(
                    raw_stream, encoding="utf-8", errors="replace"
                )
                for line_number, raw_line in enumerate(stream, 1):
                    scanned_lines += 1
                    structured_transfer = (
                        _structured_transfer_evidence(raw_line)
                        if evidence_in_scope else None
                    )
                    # Timeline JSON may be minified into one very large line.
                    # Bound individual regex inputs without silently dropping
                    # the portion after the first chunk.
                    for offset in range(0, max(1, len(raw_line)), max_line_chars):
                        line = raw_line[offset:offset + max_line_chars]
                        # Preserve Python's Unicode IGNORECASE behavior. In
                        # particular, arbitrary Unicode text bypasses the
                        # ASCII-only literal check.
                        ascii_lower = line.lower() if line.isascii() else None
                        for rule, pattern in _COMPILED_FATAL:
                            count = _match_count(rule, pattern, line, ascii_lower)
                            if not count:
                                continue
                            fatal_counts[rule.name] += count
                            _sample(
                                fatal_samples, rule.name,
                                path=path, root=root, line_number=line_number,
                                line=line, max_samples=max_samples,
                            )
                        for rule, pattern in _COMPILED_EVIDENCE:
                            if not evidence_in_scope:
                                continue
                            if (structured_transfer is not None and rule.name in {
                                    "remote_copy", "tp_sender_transform",
                                    "tp_receiver_permute",
                            }):
                                continue
                            count = _match_count(rule, pattern, line, ascii_lower)
                            if not count:
                                continue
                            evidence_counts[rule.name] += count
                            _sample(
                                evidence_samples, rule.name,
                                path=path, root=root, line_number=line_number,
                                line=line, max_samples=max_samples,
                            )
                    for evidence_name in structured_transfer or ():
                        evidence_counts[evidence_name] += 1
                        _sample(
                            evidence_samples, evidence_name,
                            path=path, root=root, line_number=line_number,
                            line=raw_line, max_samples=max_samples,
                        )
            scanned_files.append(str(path.relative_to(root)))
            scanned_bytes += size - start_offset
        except OSError as exc:
            scan_errors.append({"file": str(path), "error": str(exc)})

    fatal_by_name = {
        rule.name: {
            "count": fatal_counts.get(rule.name, 0),
            "description": rule.description,
            "samples": fatal_samples.get(rule.name, []),
        }
        for rule in FATAL_RULES
    }
    evidence_by_name = {
        rule.name: {
            "count": evidence_counts.get(rule.name, 0),
            "description": rule.description,
            "samples": evidence_samples.get(rule.name, []),
        }
        for rule in EVIDENCE_RULES
    }
    return {
        "root": str(root),
        "candidate_file_count": len(candidates),
        "scanned_file_count": len(scanned_files),
        "scanned_files": scanned_files,
        "scanned_lines": scanned_lines,
        "scanned_bytes": scanned_bytes,
        "service_log_offset": service_log_offset,
        "scan_scope": {
            "fatal": (
                "service_window_and_all_non_service_logs"
                if service_log_offset is not None else "all_logs"
            ),
            "evidence": (
                "service_window_only"
                if service_log_offset is not None else "all_logs"
            ),
        },
        "scan_errors": scan_errors,
        "fatal_count": sum(item["count"] for item in fatal_by_name.values()),
        "fatal": fatal_by_name,
        "evidence": evidence_by_name,
    }


def inspect_strict_config(path: Path, expected_groups: int = 2) -> dict[str, Any]:
    path = path.expanduser().resolve()
    result: dict[str, Any] = {
        "path": str(path),
        "expected_true_count": expected_groups,
        "true_count": 0,
        "false_count": 0,
        "ok": False,
    }
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        result["error"] = str(exc)
        return result
    explicit_true = len(re.findall(
        r"^\s*offload_metadata_strict\s*:\s*true\s*(?:#.*)?$",
        text,
        re.IGNORECASE | re.MULTILINE,
    ))
    mm_groups = len(re.findall(
        r"^\s*memory_manager\s*:",
        text,
        re.MULTILINE,
    ))
    result["true_count"] = explicit_true or mm_groups
    result["false_count"] = len(re.findall(
        r"^\s*offload_metadata_strict\s*:\s*false\s*(?:#.*)?$",
        text,
        re.IGNORECASE | re.MULTILINE,
    ))
    result["ok"] = (
        result["true_count"] == expected_groups
        and result["false_count"] == 0
    )
    return result


def _gate(name: str, required: bool, passed: bool, detail: str) -> dict[str, Any]:
    return {
        "name": name,
        "required": required,
        "passed": bool(passed),
        "detail": detail,
    }


def analyze_logs(
    log_dir: Path,
    *,
    output_path: Path | None = None,
    resource_config: Path = DEFAULT_RESOURCE_CONFIG,
    expected_strict_groups: int = 2,
    require_strict_config: bool = True,
    require_remote_copy: bool = False,
    require_remote_integrity: bool = False,
    require_permute: bool = False,
    require_layout_transfer: bool = False,
    source_ranks: int = 0,
    target_ranks: int = 0,
    allow_empty: bool = False,
    max_samples: int = 100,
    service_log_offset: int | None = None,
    decode_agent_log_offset: int | None = None,
) -> dict[str, Any]:
    log_dir = log_dir.expanduser().resolve()
    excluded = [output_path] if output_path is not None else []
    scan = scan_logs(
        log_dir,
        excluded=excluded,
        max_samples=max_samples,
        service_log_offset=service_log_offset,
        decode_agent_log_offset=decode_agent_log_offset,
    )
    strict = inspect_strict_config(resource_config, expected_strict_groups)
    evidence = scan["evidence"]
    remote_count = int(evidence["physical_remote_copy"]["count"])
    sender_count = int(evidence["tp_sender_transform"]["count"])
    receiver_count = int(evidence["tp_receiver_permute"]["count"])
    permute_count = sender_count + receiver_count
    gates = [
        _gate(
            "fatal_free", True, scan["fatal_count"] == 0,
            f"fatal pattern matches={scan['fatal_count']}",
        ),
        _gate(
            "logs_readable", True, not scan["scan_errors"],
            f"scan errors={len(scan['scan_errors'])}",
        ),
        _gate(
            "logs_present", not allow_empty, scan["scanned_file_count"] > 0,
            f"scanned files={scan['scanned_file_count']}",
        ),
        _gate(
            "strict_offload_config",
            require_strict_config,
            strict["ok"],
            "strict true count="
            f"{strict['true_count']} expected={expected_strict_groups}; "
            f"false count={strict['false_count']}",
        ),
        _gate(
            "remote_copy_evidence",
            require_remote_copy,
            remote_count > 0,
            f"matches={remote_count}",
        ),
        _gate(
            "remote_content_integrity",
            require_remote_integrity,
            remote_count > 0 and evidence["remote_content_integrity"]["count"] > 0
            and evidence["verified_remote_publication"]["count"] == remote_count
            and (permute_count == 0 or evidence["layout_content_integrity"]["count"] > 0),
            f"verified_wire_batches={evidence['remote_content_integrity']['count']}; "
            f"verified_publications={evidence['verified_remote_publication']['count']}/{remote_count}; "
            f"verified_layouts={evidence['layout_content_integrity']['count']}; transform_receipts={permute_count}",
        ),
        _gate(
            "tp_permutation_evidence",
            require_permute,
            permute_count > 0,
            f"sender={sender_count} receiver={receiver_count}",
        ),
    ]
    layout_evidence = None
    if require_layout_transfer:
        from omni_flow.ci.pd.layout_evidence import compare_layouts
        layout_evidence = compare_layouts(
            log_dir / "prefill-model-layouts.json", log_dir / "decode-model-layouts.json",
            source_ranks, target_ranks)
        gates.append(_gate(
            "layout_transfer_evidence", True,
            layout_evidence["valid"] and remote_count > 0
            and (layout_evidence["exact_copy_compatible"] or permute_count > 0),
            json.dumps(layout_evidence, sort_keys=True)))
    ok = all(gate["passed"] for gate in gates if gate["required"])
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis": ANALYSIS_NAME,
        "ok": ok,
        "strict_config": strict,
        "layout_evidence": layout_evidence,
        "gates": gates,
        **scan,
    }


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
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--log-dir", "--root", dest="log_dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--resource-config", "--resource", dest="resource_config",
        type=Path, default=DEFAULT_RESOURCE_CONFIG,
    )
    parser.add_argument("--expected-strict-groups", type=int, default=2)
    parser.add_argument(
        "--require-strict-config",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--require-remote-copy", action="store_true")
    parser.add_argument("--require-remote-integrity", action="store_true")
    parser.add_argument(
        "--require-permute", "--require-tp-permute",
        dest="require_permute", action="store_true",
    )
    parser.add_argument("--require-layout-transfer", action="store_true")
    parser.add_argument("--source-ranks", type=int, default=0)
    parser.add_argument("--target-ranks", type=int, default=0)
    parser.add_argument("--allow-empty", action="store_true")
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument(
        "--service-log-offset",
        type=int,
        default=None,
        help=(
            "scan service.log only after this byte offset; other log files "
            "remain full-history"
        ),
    )
    parser.add_argument(
        "--decode-agent-log-offset",
        type=int,
        default=None,
        help=(
            "scan remote decode node_agent.log for transfer evidence after "
            "this byte offset when running in windowed service_log_offset mode"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    log_dir = args.log_dir or args.root
    if log_dir is None:
        print("error: provide LOG_DIR or --log-dir", file=sys.stderr)
        return 2
    log_dir = log_dir.expanduser().resolve()
    output = args.output or (log_dir / "log_analysis.json")
    if args.expected_strict_groups < 0:
        print("error: --expected-strict-groups must be non-negative", file=sys.stderr)
        return 2
    if args.max_samples < 0:
        print("error: --max-samples must be non-negative", file=sys.stderr)
        return 2
    if args.service_log_offset is not None and args.service_log_offset < 0:
        print("error: --service-log-offset must be non-negative", file=sys.stderr)
        return 2
    if args.decode_agent_log_offset is not None and args.decode_agent_log_offset < 0:
        print("error: --decode-agent-log-offset must be non-negative", file=sys.stderr)
        return 2
    if not log_dir.is_dir():
        report = {
            "schema_version": SCHEMA_VERSION,
            "analysis": ANALYSIS_NAME,
            "ok": False,
            "fatal_error": f"log directory not found: {log_dir}",
        }
        write_json(output, report)
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
        return 1
    report = analyze_logs(
        log_dir,
        output_path=output,
        resource_config=args.resource_config,
        expected_strict_groups=args.expected_strict_groups,
        require_strict_config=args.require_strict_config,
        require_remote_copy=args.require_remote_copy,
        require_remote_integrity=args.require_remote_integrity,
        require_permute=args.require_permute,
        require_layout_transfer=args.require_layout_transfer,
        source_ranks=args.source_ranks,
        target_ranks=args.target_ranks,
        allow_empty=args.allow_empty,
        max_samples=args.max_samples,
        service_log_offset=args.service_log_offset,
        decode_agent_log_offset=args.decode_agent_log_offset,
    )
    write_json(output, report)
    print(json.dumps({
        "ok": report["ok"],
        "output": str(output.expanduser().resolve()),
        "scanned_files": report["scanned_file_count"],
        "fatal_count": report["fatal_count"],
        "remote_copy": report["evidence"]["physical_remote_copy"]["count"],
        "remote_copy_activity": report["evidence"]["remote_copy"]["count"],
        "tp_sender_transform": report["evidence"]["tp_sender_transform"]["count"],
        "tp_receiver_permute": report["evidence"]["tp_receiver_permute"]["count"],
        "strict_config": report["strict_config"]["ok"],
    }, ensure_ascii=False, sort_keys=True), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    raise SystemExit(main())
