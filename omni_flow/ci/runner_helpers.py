"""Standalone helper functions for CI SuiteRunner (inventory, media selection, token stats, runtime identity)."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping

from .client_report import _command_stress_report
from .executor import CommandExecutionError, NodeBinding
from .log_analysis import LogAnalysisConfig, LogRule
from .manifest import LogAnalysisSpec, ManifestError
from .metrics import LOWER_IS_BETTER
from .planner import ExecutionPlan
from .protocol import ProtocolError, validate_command_stdout


class LogAnalysisFailure(RuntimeError):
    """Raised when blocking log rules match."""

def _failure_category(error: Exception | None) -> str | None:
    if error is None:
        return None
    if isinstance(error, LogAnalysisFailure):
        return "log"
    name = type(error).__name__.lower()
    if "protocol" in name:
        return "protocol"
    if "timeout" in name:
        return "infra"
    if "connection" in name or "urlerror" in name:
        return "infra"
    if "media" in name:
        return "quality"
    if isinstance(error, CommandExecutionError):
        return "execution"
    return "correctness"


def _log_analysis_config(spec: LogAnalysisSpec) -> LogAnalysisConfig:
    values = {
        "ignore_patterns": tuple(spec.ignore_patterns),
        "allowed_count": spec.allowed_count,
        "fatal_blocking": spec.fatal_blocking,
        "max_file_bytes": spec.max_file_bytes,
        "truncation_policy": spec.truncation_policy,
        "binary_policy": spec.binary_policy,
        "missing_policy": spec.missing_policy,
        "excerpt_chars": spec.excerpt_chars,
        "binary_probe_bytes": spec.binary_probe_bytes,
    }
    if spec.rules:
        values["rules"] = tuple(
            LogRule(
                id=rule.id,
                pattern=rule.pattern,
                allowed_count=rule.allowed_count,
                fatal=rule.fatal,
                ignore_case=rule.ignore_case,
            )
            for rule in spec.rules
        )
    return LogAnalysisConfig(**values)


def _background_ownership(result: Mapping, run_id: str) -> dict | None:
    if result.get("phase") != "start" or not isinstance(result.get("stdout"), str):
        return None
    try:
        value = json.loads(result["stdout"])
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(value, dict):
        return None
    if value.get("run_id") != run_id or not isinstance(value.get("log_path"), str):
        return None
    if value.get("node_id") != result.get("node_id"):
        return None
    return value


def _git_source_state(root: Path) -> dict[str, object]:
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if status.returncode != 0 or revision.returncode != 0:
        raise ValueError("could not validate source worktree for baseline update")
    entries = [value for value in status.stdout.split(b"\0") if value]
    return {
        "dirty": bool(entries),
        "entry_count": len(entries),
        "git_sha": revision.stdout.strip(),
    }


def _owned_log_candidate(run_root: Path, configured: str) -> Path | None:
    """Accept only the executor's explicit run-owned background log namespace."""

    root = run_root.resolve()
    candidate = Path(configured)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        relative = candidate.relative_to(root)
    except ValueError:
        return None
    if relative.parts[:2] != ("logs", "nodes"):
        return None
    # Do not resolve here.  ``analyze_logs`` must see and reject a symlink or
    # a ``..`` escape instead of silently following it.
    return candidate


def _safe_log_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "-", value)[:96] or "unknown"


def _local_accelerator_runtime_identity() -> dict[str, str]:
    """Collect stable local software identity without importing a model stack."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        query = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        rows = [
            [part.strip() for part in line.split(",", 1)]
            for line in query.stdout.splitlines()
            if line.strip()
        ]
        details = subprocess.run(
            [nvidia_smi],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        cuda = re.search(r"CUDA Version:\s*([0-9.]+)", details.stdout)
        if query.returncode == 0 and rows and all(len(row) == 2 for row in rows):
            models = sorted({row[0] for row in rows})
            drivers = sorted({row[1] for row in rows})
            return {
                "platform": "gpu",
                "accelerator_model": "+".join(models),
                "driver_version": "+".join(drivers),
                "cuda_version": cuda.group(1) if cuda else "unknown",
            }
    npu_smi = shutil.which("npu-smi")
    if npu_smi:
        result = subprocess.run(
            [npu_smi, "info"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if result.returncode == 0:
            version = os.environ.get("ASCEND_VERSION") or os.environ.get("CANN_VERSION")
            return {
                "platform": "npu",
                "runtime_version": "npu-smi",
                "cann_version": version or "unknown",
            }
    return {}


def _plan_dict(plan: ExecutionPlan) -> dict:
    return {
        "model": plan.model,
        "level": plan.level,
        "suites": [
            {
                "id": suite.suite.id,
                "restart_policy": suite.suite.restart_policy,
                "managed_redis": suite.deployment.uses_managed_redis(),
                "owned_shm": suite.deployment.strategy == "local",
                "startup_waves": [
                    [node.id for node in wave.nodes] for wave in suite.startup_waves
                ],
                "shutdown_waves": [
                    [node.id for node in wave.nodes] for wave in suite.shutdown_waves
                ],
                "runs": [
                    {
                        **asdict(run),
                        "assertions": run.assertions.model_dump(mode="json"),
                        "required_environment": [
                            item.model_dump(mode="json")
                            for item in run.required_environment
                        ],
                        "concurrency": (
                            run.concurrency.model_dump(mode="json")
                            if run.concurrency
                            else None
                        ),
                        "performance": (
                            run.performance.model_dump(mode="json")
                            if run.performance
                            else None
                        ),
                        "instance_id": run.id,
                    }
                    for run in suite.run_instances
                ],
            }
            for suite in plan.suites
        ],
    }


def load_inventory(path: str | Path | None) -> dict[str, NodeBinding]:
    if path is None:
        return {}
    raw = json.loads(os.path.expandvars(Path(path).read_text(encoding="utf-8")))
    nodes = raw.get("nodes", raw)
    result = {}
    for node_id, value in nodes.items():
        if not isinstance(value, dict):
            raise ValueError(f"inventory node {node_id!r} must be an object")
        if not value.get("host") and not value.get("ip"):
            raise ValueError(f"inventory node {node_id!r} requires host or ip")
        attributes = dict(value.get("attributes", {}))
        for key in (
            "ssh_user",
            "ssh_port",
            "ssh_options",
            "machine_id",
            "accelerator_type",
            "accelerator_model",
            "accelerator_count",
            "device_ids",
        ):
            if key in value:
                attributes[key] = str(value[key])
        result[node_id] = NodeBinding(
            id=node_id,
            host=value.get("host", value.get("ip")),
            workdir=value.get("workdir"),
            attributes=attributes,
            transport=value.get("transport", value.get("executor")),
        )
    return result


def _json_hash(value) -> str:
    encoded = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _output_token_stat_total(
    metric: object, *, default_count: int
) -> tuple[float, int] | None:
    if not isinstance(metric, Mapping):
        return None
    count = metric.get("count")
    if not isinstance(count, (int, float)) or count <= 0:
        value = metric.get("value")
        if isinstance(value, (int, float)) and value >= 0 and default_count > 0:
            return float(value), int(default_count)
        return None
    for field in ("total", "sum"):
        value = metric.get(field)
        if isinstance(value, (int, float)) and value >= 0:
            return float(value), int(count)
    for field in ("avg", "mean", "value"):
        value = metric.get(field)
        if isinstance(value, (int, float)) and value >= 0:
            return float(value) * int(count), int(count)
    return None


def _output_token_jsonl_total(path: Path) -> tuple[float, int] | None:
    total = 0.0
    count = 0
    try:
        with path.open(encoding="utf-8") as stream:
            for raw in stream:
                if not raw.strip():
                    continue
                row = json.loads(raw)
                value = (
                    row.get("output_tokens")
                    if isinstance(row, Mapping)
                    else None
                )
                if not isinstance(value, (int, float)) or value < 0:
                    return None
                total += float(value)
                count += 1
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return (total, count) if count else None


def _collapse_declared_media_aliases(
    case_dir: Path,
    media_sources: list[Path],
) -> list[Path]:
    """Drop client copies that explicitly alias the same service output.

    Generation clients commonly retain both the service-owned source file and
    a requested ``OMNI_CI_OUTPUT_DIR`` copy.  They describe that relationship
    as ``source_media``/``output_media`` in a structured result.  Counting both
    paths as separate model outputs breaks the per-request cardinality contract.

    Only an explicit pair whose two paths are already in the run-owned media
    delta and whose bytes match is collapsed.  Equal outputs from independent
    requests remain distinct.
    """

    if len(media_sources) < 2:
        return list(media_sources)
    selected = {Path(path).resolve(): Path(path) for path in media_sources}
    aliases: set[Path] = set()

    def resolve_selected(raw: object) -> Path | None:
        if not isinstance(raw, str) or not raw:
            return None
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = case_dir / candidate
        resolved = candidate.resolve()
        return resolved if resolved in selected else None

    def visit(value: object) -> None:
        if isinstance(value, dict):
            source = resolve_selected(value.get("source_media"))
            output = resolve_selected(value.get("output_media"))
            if source is not None and output is not None and source != output:
                if (
                    source.stat().st_size == output.stat().st_size
                    and _streaming_file_sha256(source) == _streaming_file_sha256(output)
                ):
                    aliases.add(output)
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    output_root = case_dir / "outputs"
    if output_root.is_dir():
        for result_path in sorted(output_root.rglob("*.json")):
            if result_path.is_symlink() or not result_path.is_file():
                continue
            try:
                visit(json.loads(result_path.read_text(encoding="utf-8")))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
    return [path for path in media_sources if Path(path).resolve() not in aliases]


def _select_measured_media_sources(
    case_dir: Path,
    media_sources: list[Path],
) -> list[Path]:
    """Exclude command-stress warmup media from generated-media evidence.

    The stress report owns immutable per-attempt directories and labels every
    result as ``warmup`` or ``measured``.  Generated-media clients retain a
    request-owned output copy and record it beside the service source.  Prefer
    that copy because its path proves the exact request/phase association
    needed by deferred pairwise judges.
    """

    located = _command_stress_report(case_dir)
    if located is None:
        return media_sources
    report_path, report = located
    results = report.get("results")
    warmups = report.get("warmup_results")
    if not isinstance(results, list) or not isinstance(warmups, list):
        return media_sources

    selected = {Path(path).resolve(): Path(path) for path in media_sources}
    media_suffixes = {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".wav",
        ".mp4",
        ".mov",
        ".mkv",
        ".webm",
    }

    def attempt_media(attempt: object) -> set[Path]:
        if not isinstance(attempt, dict) or attempt.get("phase") != "measured":
            return set()
        request_dir_raw = attempt.get("request_dir")
        if not isinstance(request_dir_raw, str):
            return set()
        request_dir = Path(request_dir_raw).resolve()
        artifacts_dir = report.get("artifacts_dir")
        allowed_root = (
            Path(artifacts_dir).resolve()
            if isinstance(artifacts_dir, str) and artifacts_dir
            else report_path.with_suffix(".requests").resolve()
        )
        try:
            allowed_root.relative_to((case_dir / "outputs").resolve())
        except ValueError:
            return set()
        if not request_dir.is_relative_to(allowed_root) or not request_dir.is_dir():
            return set()
        found: set[Path] = set()
        for media_path in sorted(request_dir.iterdir()):
            if (
                media_path.is_symlink()
                or media_path.suffix.casefold() not in media_suffixes
            ):
                continue
            resolved_media = media_path.resolve()
            if resolved_media in selected:
                found.add(resolved_media)
        for payload_path in sorted(request_dir.glob("*.json")):
            try:
                payload = json.loads(payload_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            # This request-owned copy is stronger evidence than the service
            # source. It is intentionally allowed even though it was not part
            # of the service-output pre/post snapshot.
            raw_output = payload.get("output_media")
            if isinstance(raw_output, str) and raw_output:
                output = Path(raw_output)
                if not output.is_absolute():
                    output = request_dir / output
                if output.is_symlink():
                    continue
                try:
                    resolved_output = output.resolve(strict=True)
                    resolved_output.relative_to(request_dir)
                except (FileNotFoundError, OSError, ValueError):
                    continue
                if (
                    resolved_output.is_file()
                    and resolved_output.suffix.casefold() in media_suffixes
                ):
                    found.add(resolved_output)
                    continue
            for key in ("source_media",):
                raw = payload.get(key)
                if not isinstance(raw, str) or not raw:
                    continue
                candidate = Path(raw)
                if not candidate.is_absolute():
                    candidate = request_dir / candidate
                resolved = candidate.resolve()
                if resolved in selected:
                    found.add(resolved)
        return found

    measured = set().union(*(attempt_media(result) for result in results))
    if not measured:
        # Once a structured stress report exists, phase ownership is part of
        # the evidence contract. Falling back to the unclassified delta could
        # let a warmup artifact satisfy a measured-request assertion.
        return []
    return sorted(measured, key=lambda path: path.as_posix())


def _streaming_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _promotion_metric_policies(specs: list) -> dict[str, dict[str, Any]]:
    """Build one unambiguous promotion contract from blocking run specs."""

    policies: dict[str, dict[str, Any]] = {}
    for spec in specs:
        if not spec.blocking:
            continue
        declared: dict[str, dict[str, Any]] = {}
        for name in spec.field_map:
            lower = name in LOWER_IS_BETTER
            policy: dict[str, Any] = {
                "direction": "lower" if lower else "higher",
                "required": True,
            }
            if lower:
                policy["percentiles"] = ["p50", "p95", "p99"]
            else:
                policy["statistic"] = "p50"
            declared[name] = policy
        for name, metric in spec.metrics.items():
            policy = {
                "direction": metric.direction,
                # Promotion is stricter than runtime extraction: an optional
                # metric cannot disappear and let a partial candidate win.
                "required": True,
            }
            if metric.percentiles is not None:
                policy["percentiles"] = list(metric.percentiles)
            else:
                policy["statistic"] = metric.statistic
            declared[name] = policy
        for name, policy in sorted(declared.items()):
            previous = policies.get(name)
            if previous is not None and previous != policy:
                raise ValueError(
                    f"blocking baseline metric {name!r} has conflicting declarations"
                )
            policies[name] = policy
    return policies


def _canonical_command_text(stdout: str) -> str:
    frames = []
    for line in stdout.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("kind"), str):
            frames.append(value)
    finishes = [item for item in frames if item.get("kind") == "finish"]
    if finishes and isinstance(finishes[-1].get("data"), dict):
        data = finishes[-1]["data"]
        if isinstance(data.get("full_output_text"), str):
            return data["full_output_text"]
        chunks = [
            item.get("data", {}).get("output_text", "")
            for item in frames
            if isinstance(item.get("data"), dict)
        ]
        if any(chunks):
            return "".join(chunks)
    return stdout


def _finite_state_shape(value) -> tuple[int, ...]:
    """Validate a dense, nonempty numeric state tensor without coercion."""
    if isinstance(value, bool):
        raise ValueError("state output must contain finite numeric values")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError("state output must contain finite numeric values")
        return ()
    if not isinstance(value, list) or not value:
        raise ValueError("state output must be a nonempty dense numeric tensor")
    shapes = [_finite_state_shape(item) for item in value]
    if any(shape != shapes[0] for shape in shapes[1:]):
        raise ValueError("state output must be a rectangular numeric tensor")
    return (len(value), *shapes[0])
