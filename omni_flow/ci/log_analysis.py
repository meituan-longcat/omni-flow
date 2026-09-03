"""Fail-closed analysis of logs owned by one CI run.

The scanner deliberately has no process-discovery behavior.  Callers must pass
the run artifact root plus explicit log directories or files below that root.
This keeps analysis from reading another run's logs on a shared machine.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal, Mapping


FilePolicy = Literal["fail", "skip"]
TruncationPolicy = Literal["fail", "skip", "scan_head", "scan_tail"]


class LogPathError(ValueError):
    """A requested log path is not a safe, run-owned path."""


@dataclass(frozen=True)
class LogRule:
    """One line-oriented error signature.

    ``allowed_count=None`` inherits the global allowance.  Counts above the
    allowance block only when both this rule and ``fatal_blocking`` are true.
    """

    id: str
    pattern: str
    allowed_count: int | None = None
    fatal: bool = True
    ignore_case: bool = True

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.id):
            raise ValueError(f"invalid log rule id: {self.id!r}")
        if self.allowed_count is not None and self.allowed_count < 0:
            raise ValueError("log rule allowed_count must be >= 0")
        re.compile(self.pattern, re.IGNORECASE if self.ignore_case else 0)


DEFAULT_ERROR_RULES = (
    LogRule(
        id="structured_error",
        # Match an actual logging severity marker, not ordinary prose such as
        # "error budget".  ANSI/Ray prefixes may precede the timestamp.
        pattern=r"(?:^|\s)\[ERROR\](?:\s|$)",
    ),
    LogRule(
        id="python_traceback",
        pattern=r"^\s*Traceback \(most recent call last\):\s*$",
    ),
    LogRule(
        id="fatal",
        pattern=r"(?:^|[\s:\[\(])FATAL(?:$|[\s:\]\)])",
    ),
    LogRule(
        id="panic",
        pattern=r"(?:^|\s)(?:panic\s*:|panicked(?:\s+at|\s*:))",
    ),
    LogRule(
        id="cuda_oom",
        pattern=(
            r"\b(?:CUDA out of memory|CUDA\s+OOM|CUDA error:\s*out of memory|"
            r"CUDNN_STATUS_ALLOC_FAILED|torch\.cuda\.OutOfMemoryError)\b"
        ),
    ),
    LogRule(
        id="npu_error",
        pattern=(
            r"(?:\bE[ZHR]\d{4}:|\b(?:ACL|HCCL)_(?:ERROR|ERR)\b|"
            r"\b(?:ACL|HCCL|Ascend|NPU)\s+(?:runtime\s+)?"
            r"(?:error|fault)\b)"
        ),
    ),
    LogRule(
        id="segmentation_fault",
        pattern=r"\b(?:segmentation fault|segfault)\b",
    ),
    LogRule(
        id="omni_error_frame",
        pattern=r"(?:[\"']kind[\"']|\bkind)\s*:\s*(?:[\"']error[\"']|error\b)",
    ),
)


@dataclass(frozen=True)
class LogAnalysisConfig:
    rules: tuple[LogRule, ...] = DEFAULT_ERROR_RULES
    ignore_patterns: tuple[str, ...] = ()
    allowed_count: int = 0
    fatal_blocking: bool = True
    max_file_bytes: int = 16 * 1024 * 1024
    truncation_policy: TruncationPolicy = "fail"
    binary_policy: FilePolicy = "fail"
    missing_policy: FilePolicy = "fail"
    excerpt_chars: int = 320
    binary_probe_bytes: int = 8192
    _compiled_rules: tuple[tuple[LogRule, re.Pattern[str]], ...] = field(
        init=False, repr=False, compare=False
    )
    _compiled_ignores: tuple[re.Pattern[str], ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.truncation_policy not in {"fail", "skip", "scan_head", "scan_tail"}:
            raise ValueError(
                f"unsupported truncation_policy: {self.truncation_policy!r}"
            )
        if self.binary_policy not in {"fail", "skip"}:
            raise ValueError(f"unsupported binary_policy: {self.binary_policy!r}")
        if self.missing_policy not in {"fail", "skip"}:
            raise ValueError(f"unsupported missing_policy: {self.missing_policy!r}")
        if self.allowed_count < 0:
            raise ValueError("allowed_count must be >= 0")
        if self.max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be positive")
        if self.excerpt_chars <= 0:
            raise ValueError("excerpt_chars must be positive")
        if self.binary_probe_bytes <= 0:
            raise ValueError("binary_probe_bytes must be positive")
        ids = [rule.id for rule in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError("log rule ids must be unique")
        object.__setattr__(
            self,
            "_compiled_rules",
            tuple(
                (
                    rule,
                    re.compile(
                        rule.pattern,
                        re.IGNORECASE if rule.ignore_case else 0,
                    ),
                )
                for rule in self.rules
            ),
        )
        object.__setattr__(
            self,
            "_compiled_ignores",
            tuple(
                re.compile(pattern, re.IGNORECASE) for pattern in self.ignore_patterns
            ),
        )


def analyze_logs(
    run_root: str | Path,
    *,
    log_directories: Iterable[str | Path] = (),
    files: Iterable[str | Path] = (),
    config: LogAnalysisConfig | None = None,
    output_path: str | Path | None = None,
) -> dict:
    """Scan explicit logs below ``run_root`` and optionally write JSON.

    Relative paths are interpreted below ``run_root``.  Absolute paths are
    accepted only when they resolve below that root.  Symlinked inputs are
    rejected, including symlinks found during recursive directory traversal.
    """

    options = config or LogAnalysisConfig()
    owned_root = _owned_root(run_root)
    requested_directories = list(log_directories)
    requested_files = list(files)
    if not requested_directories and not requested_files:
        raise ValueError("at least one log directory or explicit file is required")

    issues: list[dict] = []
    selected: dict[Path, str] = {}
    for requested in requested_directories:
        directory = _resolve_input(owned_root, requested)
        if not directory.exists():
            _missing_issue(
                issues, owned_root, directory, options.missing_policy, "directory"
            )
            continue
        if not directory.is_dir():
            raise LogPathError(f"log directory is not a directory: {requested}")
        for candidate in sorted(directory.rglob("*"), key=lambda item: item.as_posix()):
            if candidate.is_symlink():
                raise LogPathError(f"symlinked log input is not allowed: {candidate}")
            if candidate.is_file():
                resolved = _resolve_input(owned_root, candidate)
                selected[resolved] = _relative(owned_root, resolved)

    for requested in requested_files:
        source = _resolve_input(owned_root, requested)
        if not source.exists():
            _missing_issue(issues, owned_root, source, options.missing_policy, "file")
            continue
        if not source.is_file():
            raise LogPathError(f"explicit log path is not a file: {requested}")
        selected[source] = _relative(owned_root, source)

    occurrences: list[dict] = []
    file_reports: list[dict] = []
    counts = {rule.id: 0 for rule in options.rules}
    for source, relative in sorted(selected.items(), key=lambda item: item[1]):
        report, matches, file_issues = _scan_file(owned_root, source, relative, options)
        file_reports.append(report)
        issues.extend(file_issues)
        occurrences.extend(matches)
        for match in matches:
            counts[match["rule"]] += match["count"]

    rule_reports = []
    blocking_rules = []
    for rule in options.rules:
        allowed = (
            options.allowed_count if rule.allowed_count is None else rule.allowed_count
        )
        count = counts[rule.id]
        excess = max(0, count - allowed)
        blocking = bool(excess and rule.fatal and options.fatal_blocking)
        rule_report = {
            "id": rule.id,
            "pattern": rule.pattern,
            "fatal": rule.fatal,
            "count": count,
            "allowed_count": allowed,
            "excess_count": excess,
            "blocking": blocking,
        }
        rule_reports.append(rule_report)
        if blocking:
            blocking_rules.append(rule.id)

    blocking_issues = [issue for issue in issues if issue["blocking"]]
    report = {
        "schema_version": "1.0",
        "passed": not blocking_rules and not blocking_issues,
        "run_root": str(owned_root),
        "configuration": {
            "fatal_blocking": options.fatal_blocking,
            "allowed_count": options.allowed_count,
            "max_file_bytes": options.max_file_bytes,
            "truncation_policy": options.truncation_policy,
            "binary_policy": options.binary_policy,
            "missing_policy": options.missing_policy,
        },
        "summary": {
            "file_count": len(file_reports),
            "match_count": sum(counts.values()),
            "blocking_rule_count": len(blocking_rules),
            "issue_count": len(issues),
            "blocking_issue_count": len(blocking_issues),
        },
        "rules": rule_reports,
        "matches": occurrences,
        "files": file_reports,
        "issues": issues,
    }
    if output_path is not None:
        destination = _resolve_output(owned_root, output_path)
        _atomic_json(destination, report)
    return report


def _owned_root(run_root: str | Path) -> Path:
    path = Path(run_root)
    if path.is_symlink():
        raise LogPathError(f"run root must not be a symlink: {run_root}")
    if not path.is_dir():
        raise LogPathError(f"run root is not a directory: {run_root}")
    return path.resolve(strict=True)


def _resolve_input(root: Path, requested: str | Path) -> Path:
    candidate = Path(requested)
    if not candidate.is_absolute():
        candidate = root / candidate
    if candidate.is_symlink():
        raise LogPathError(f"symlinked log input is not allowed: {requested}")
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise LogPathError(f"log path escapes run root: {requested}") from error
    return resolved


def _resolve_output(root: Path, requested: str | Path) -> Path:
    destination = _resolve_input(root, requested)
    parent = destination.parent
    if parent.exists() and not parent.is_dir():
        raise LogPathError(f"log report parent is not a directory: {parent}")
    return destination


def _relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _missing_issue(
    issues: list[dict],
    root: Path,
    path: Path,
    policy: FilePolicy,
    kind: str,
) -> None:
    issues.append(
        {
            "file": _relative(root, path),
            "kind": f"missing_{kind}",
            "policy": policy,
            "blocking": policy == "fail",
            "message": f"requested log {kind} does not exist",
        }
    )


def _scan_file(
    root: Path,
    source: Path,
    relative: str,
    config: LogAnalysisConfig,
) -> tuple[dict, list[dict], list[dict]]:
    size = source.stat().st_size
    binary = _is_binary(source, config.binary_probe_bytes)
    truncated = size > config.max_file_bytes
    issues: list[dict] = []
    base_report = {
        "path": relative,
        "size_bytes": size,
        "bytes_scanned": 0,
        "binary": binary,
        "truncated": truncated,
        "status": "scanned",
        "match_count": 0,
    }
    if binary and config.binary_policy != "skip":
        issues.append(
            {
                "file": relative,
                "kind": "binary",
                "policy": config.binary_policy,
                "blocking": True,
                "message": "binary log rejected before regex scanning",
            }
        )
        return {**base_report, "status": "rejected_binary"}, [], issues
    if binary:
        issues.append(
            {
                "file": relative,
                "kind": "binary",
                "policy": config.binary_policy,
                "blocking": False,
                "message": "binary log skipped",
            }
        )
        return {**base_report, "status": "skipped_binary"}, [], issues
    if truncated and config.truncation_policy in {"fail", "skip"}:
        blocking = config.truncation_policy == "fail"
        issues.append(
            {
                "file": relative,
                "kind": "truncated",
                "policy": config.truncation_policy,
                "blocking": blocking,
                "message": (
                    f"log size {size} exceeds max_file_bytes {config.max_file_bytes}"
                ),
            }
        )
        status = "rejected_truncated" if blocking else "skipped_truncated"
        return {**base_report, "status": status}, [], issues

    if truncated:
        issues.append(
            {
                "file": relative,
                "kind": "truncated",
                "policy": config.truncation_policy,
                "blocking": False,
                "message": (
                    f"scanning only the configured {config.truncation_policy.removeprefix('scan_')} "
                    f"window because log size {size} exceeds max_file_bytes "
                    f"{config.max_file_bytes}"
                ),
            }
        )
    data, first_line = _read_selected_bytes(source, size, config)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        if config.binary_policy == "skip":
            issues.append(
                {
                    "file": relative,
                    "kind": "binary",
                    "policy": "skip",
                    "blocking": False,
                    "message": "non-UTF-8 log skipped",
                }
            )
            return {**base_report, "status": "skipped_binary"}, [], issues
        issues.append(
            {
                "file": relative,
                "kind": "binary",
                "policy": "fail",
                "blocking": True,
                "message": "non-UTF-8 log rejected before regex scanning",
            }
        )
        return {**base_report, "status": "rejected_binary"}, [], issues

    matches = _scan_text(relative, text, first_line, config)
    status = f"scanned_{config.truncation_policy}" if truncated else "scanned"
    return (
        {
            **base_report,
            "bytes_scanned": len(data),
            "status": status,
            "match_count": sum(item["count"] for item in matches),
        },
        matches,
        issues,
    )


def _is_binary(path: Path, probe_bytes: int) -> bool:
    size = path.stat().st_size
    with path.open("rb") as stream:
        if size <= probe_bytes * 2:
            samples = (stream.read(),)
        else:
            head = stream.read(probe_bytes)
            stream.seek(size - probe_bytes)
            tail = stream.read(probe_bytes)
            # The tail starts at an arbitrary byte offset.  Drop only the
            # leading UTF-8 continuation bytes belonging to a character that
            # began before the probe window.
            start = 0
            while start < len(tail) and (tail[start] & 0xC0) == 0x80:
                start += 1
            samples = (head, tail[start:])
    for index, sample in enumerate(samples):
        if b"\0" in sample:
            return True
        try:
            if len(samples) > 1 and index == 0:
                # A head probe may end in the middle of a valid UTF-8 code
                # point.  Appending an ASCII byte completes no valid prefix,
                # so trim at most three trailing bytes until it decodes.
                for trim in range(0, 4):
                    candidate = sample if trim == 0 else sample[:-trim]
                    try:
                        candidate.decode("utf-8")
                        break
                    except UnicodeDecodeError as error:
                        if error.end != len(candidate):
                            raise
                else:
                    return True
            else:
                sample.decode("utf-8")
        except UnicodeDecodeError:
            return True
    return False


def _read_selected_bytes(
    source: Path,
    size: int,
    config: LogAnalysisConfig,
) -> tuple[bytes, int]:
    if size <= config.max_file_bytes:
        return source.read_bytes(), 1
    if config.truncation_policy == "scan_head":
        with source.open("rb") as stream:
            return stream.read(config.max_file_bytes), 1
    if config.truncation_policy != "scan_tail":
        raise AssertionError("truncation policy should have returned before reading")

    offset = size - config.max_file_bytes
    prefix_newlines = 0
    with source.open("rb") as stream:
        remaining = offset
        while remaining:
            chunk = stream.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            prefix_newlines += chunk.count(b"\n")
            remaining -= len(chunk)
        previous = b"\n"
        if offset:
            stream.seek(offset - 1)
            previous = stream.read(1)
        stream.seek(offset)
        data = stream.read(config.max_file_bytes)
    first_line = prefix_newlines + 1
    if previous != b"\n":
        boundary = data.find(b"\n")
        if boundary < 0:
            return b"", first_line + 1
        data = data[boundary + 1 :]
        first_line += 1
    return data, first_line


def _scan_text(
    relative: str,
    text: str,
    first_line: int,
    config: LogAnalysisConfig,
) -> list[dict]:
    matches: list[dict] = []
    for offset, line in enumerate(text.splitlines()):
        if any(pattern.search(line) for pattern in config._compiled_ignores):
            continue
        for rule, pattern in config._compiled_rules:
            count = sum(1 for _ in pattern.finditer(line))
            if count:
                excerpt = line.strip()
                if len(excerpt) > config.excerpt_chars:
                    excerpt = excerpt[: config.excerpt_chars - 1] + "…"
                matches.append(
                    {
                        "file": relative,
                        "line": first_line + offset,
                        "rule": rule.id,
                        "excerpt": excerpt,
                        "count": count,
                        "fatal": rule.fatal,
                    }
                )
    return matches


def _atomic_json(path: Path, value: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
