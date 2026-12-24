"""Run deferred ASR/VL judges as pipeline-owned, serial services."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import signal
import subprocess
import sys
import time
import uuid
import tempfile
from pathlib import Path
from typing import Any

from .artifacts import find_case_artifacts
from .manifest import _expand_env_defaults, configure_managed_judge_services
from .cleanup import cleanup_runtime


KIND_TO_SERVICE = {
    "vision_judge": ("vision", "vision"),
    "vision_pairwise_judge": ("vision", "vision-pairwise"),
    "asr_judge": ("asr", "asr"),
    "asr_pairwise_judge": ("asr", "asr-pairwise"),
}


from omni_flow.utils.exception_notes import add_exception_note
from omni_flow.utils.client import batch as native_client


def configure_judge_environment(config: dict[str, Any]) -> None:
    """Configure the single pipeline-owned judge service registry."""

    configure_managed_judge_services(config)


def _pending_kinds(run_root: Path) -> dict[str, set[str]]:
    revisions: dict[str, set[str]] = {}
    for path in find_case_artifacts(run_root, "metrics/deferred-evaluations.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for evaluator in payload.get("evaluators", []):
            kind = evaluator.get("kind")
            if kind not in KIND_TO_SERVICE:
                continue
            revision = evaluator.get("model_revision")
            if not revision or revision == "unconfigured":
                raise ValueError(
                    f"deferred evaluator has no immutable model revision: {path}"
                )
            revisions.setdefault(str(kind), set()).add(str(revision))
    return revisions


def _probe_status(url: str, *, method="GET", timeout_s=3) -> int:
    """Readiness policy consumes a fully drained Rust HTTP response."""
    request=dict(url=url,method=method,body=b"{}" if method=="POST" else b"",
        headers={"content-type":"application/json"},framing="binary",terminal=None)
    with tempfile.TemporaryDirectory(prefix="omni-judge-probe-") as temporary:
        raw=native_client.run_batch([request],[],concurrency=1,warmup_concurrency=1,
            timeout_s=timeout_s,directory=Path(temporary)/"native")
        if not raw["requests"]:
            if raw["interrupted"]: raise RuntimeError("judge native probe was interrupted")
            # A completed native initialization report without any HTTP request
            # means its transport could not connect. Missing/corrupt owner reports
            # still raise in run_batch and cannot be mistaken for a free port.
            raise ConnectionError(f"judge native probe could not connect: {raw['errors']}")
        row=raw["requests"][0]
        status=int(row["status"])
        if status==0: raise ConnectionError(row["error"] or "judge endpoint did not answer")
        if row["error"] and 200<=status<300: raise RuntimeError(row["error"])
        return status


def _wait_for_health(url: str, process: subprocess.Popen[bytes], timeout_s: float) -> None:
    deadline=time.monotonic()+timeout_s
    last_error="service did not answer"
    while time.monotonic()<deadline:
        if process.poll() is not None:
            raise RuntimeError(f"judge service exited before health check (returncode={process.returncode})")
        try:
            status=_probe_status(url,timeout_s=3)
            if 200<=status<300: return
            last_error=f"HTTP {status}"
        except Exception as error: last_error=str(error)
        time.sleep(2)
    raise TimeoutError(f"judge health check timed out: {url}: {last_error}")


def _require_free_health_endpoint(url: str) -> None:
    """Refuse to mistake an older service on the judge port for this launch."""
    try: status=_probe_status(url,timeout_s=2)
    except (ConnectionError,TimeoutError): return
    raise RuntimeError(f"judge health endpoint is already occupied before launch: {url} (HTTP {status})")


def _require_endpoint_route(url: str) -> None:
    """Verify that readiness came from a service exposing the configured API."""
    try: status=_probe_status(url,method="POST",timeout_s=5)
    except Exception as error: raise RuntimeError(f"judge endpoint probe failed: {url}: {error}") from error
    if status==404:
        raise RuntimeError(f"judge endpoint route is not mounted: {url} (HTTP 404)")


def _stop_service(process: subprocess.Popen[bytes], timeout_s: float = 90) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=timeout_s)
        return
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def _stop_owned_service(process: subprocess.Popen[bytes], run_id: str) -> dict:
    primary: BaseException | None = None
    try:
        _stop_service(process)
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            cleanup = cleanup_runtime(
                (), run_id=run_id, cleanup_shm=False, match_all_owned=True
            )
        except BaseException as error:
            if primary is None:
                raise
            add_exception_note(primary, f"owned runtime cleanup failed: {type(error).__name__}: {error}")
        else:
            if primary is not None:
                primary._omni_ci_cleanup_report = cleanup
    return cleanup


@contextmanager
def _judge_redis(service, command, env, run_root, run_id, *, cleanup_errors=None):
    """Reuse the CI Redis owner for services declaring an isolated metadata store."""
    if not service.get("managed_redis", False):
        yield command
        return
    from .artifacts import ArtifactStore
    from .context import RunContext
    from omni_flow.utils.redis_management.owned import ManagedRedis

    owner = ManagedRedis(ArtifactStore(RunContext(
        run_id, run_root / "judges" / "services", "judge", "local", "runtime")))
    primary: BaseException | None = None
    try:
        owner.start()
        env.update(owner.environment)
        # The judge consumes this owner's server; it must not create another
        # persistent node-owned Redis on the same dynamic port.
        yield [*command, "--redis-mode", "remote"]
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            owner.stop()
        except BaseException as error:
            if cleanup_errors is not None:
                cleanup_errors.append({
                    **_exception_report(error, phase="redis_cleanup"),
                    "primary": primary is None,
                })
            if primary is None:
                raise
            add_exception_note(primary, f"judge Redis cleanup failed: {type(error).__name__}: {error}")


def _exception_report(error: BaseException, *, phase: str | None = None) -> dict[str, Any]:
    report = {"type": type(error).__name__, "message": str(error)}
    if phase is not None:
        report["phase"] = phase
    if notes := getattr(error, "__notes__", None):
        report["notes"] = list(notes)
    return report


def _atomic_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _persist_managed_report(run_root: Path, report: dict[str, Any]) -> None:
    """Keep the canonical result and each unique owner, including failed starts."""
    failures = []
    destinations = [(run_root / "managed-judges.json", report)]
    destinations.extend(
        (Path(service["ownership_report"]), service) for service in report["services"]
    )
    for path, payload in destinations:
        try:
            _atomic_report(path, payload)
        except Exception as error:
            failures.append(error)
    if failures:
        for secondary in failures[1:]:
            add_exception_note(failures[0],
                f"another managed judge report write failed: {type(secondary).__name__}: {secondary}"
            )
        raise failures[0]


def run_managed_judges(
    *, root: Path, run_root: Path, config: dict[str, Any]
) -> dict[str, Any]:
    """Start only required judges, evaluate all retained cases, then stop them."""

    pending = _pending_kinds(run_root)
    if not pending:
        return {"status": "not_needed", "tags": [], "services": []}

    services_config = config.get("services", {})
    tags: list[str] = []
    service_reports: list[dict[str, Any]] = []
    report = {"status": "running", "tags": tags, "services": service_reports}
    primary: BaseException | None = None
    try:
        for service_name in ("vision", "asr"):
            kinds = sorted(
                cli_kind
                for evaluator_kind, (owner, cli_kind) in KIND_TO_SERVICE.items()
                if owner == service_name and evaluator_kind in pending
            )
            if not kinds:
                continue
            service = services_config.get(service_name)
            if not isinstance(service, dict):
                raise ValueError(f"managed judge service is not configured: {service_name}")
            expected_revision = str(service.get("model_revision", ""))
            observed = set().union(
                *(
                    pending[evaluator_kind]
                    for evaluator_kind, (owner, _cli_kind) in KIND_TO_SERVICE.items()
                    if owner == service_name and evaluator_kind in pending
                )
            )
            if observed != {expected_revision}:
                raise ValueError(
                    f"{service_name} judge revision mismatch: retained={sorted(observed)}, "
                    f"configured={expected_revision!r}"
                )
            command = service.get("start_command")
            if not isinstance(command, list) or not command:
                raise ValueError(f"managed judge start_command is invalid: {service_name}")
            env = os.environ.copy()
            env.update(
                {
                    str(k): os.path.expandvars(_expand_env_defaults(str(v), env))
                    for k, v in service.get("env", {}).items()
                }
            )
            log_path = run_root / "judges" / f"{service_name}-service.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            # This owner starts and stops only its own process session. Legacy
            # startup cleanup scans the Unix user and can kill concurrent runs.
            env["OMNI_FLOW_SKIP_STALE_CLEANUP"] = "1"
            # Ray workers may leave the launcher's process group. Give this judge
            # its own inherited ownership marker so cleanup can drain those workers
            # without touching another model stage or another pipeline.
            judge_run_id = f"{run_root.name}.judge.{service_name}.{uuid.uuid4().hex}"
            env["OMNI_CI_RUN_ID"] = judge_run_id
            env["LOG_FILE"] = str(log_path)
            started = time.time()
            bootstrap_path = run_root / "judges" / f"{service_name}-bootstrap.log"
            cleanup_errors = []
            service_report = {
                "service": service_name,
                "status": "starting",
                "model": service.get("model"),
                "model_revision": expected_revision,
                "log": str(log_path),
                "bootstrap_log": str(bootstrap_path),
                "ownership_run_id": judge_run_id,
                "ownership_report": str(
                    run_root / "judges" / "services" / f"{judge_run_id}.json"
                ),
                "cleanup": {"status": "not_started"},
                "cleanup_errors": cleanup_errors,
                "results": [],
            }
            service_reports.append(service_report)
            primary = None
            phase = "report_start"
            try:
                # Record ownership before creating Redis or a service process.
                _persist_managed_report(run_root, report)
                phase = "endpoint_available"
                _require_free_health_endpoint(str(service["health_url"]))
                phase = "redis_start"
                with _judge_redis(
                    service, command, env, run_root, judge_run_id,
                    cleanup_errors=cleanup_errors,
                ) as command:
                    process = None
                    try:
                        phase = "launch"
                        # Keep launcher diagnostics even if the service never opens LOG_FILE.
                        with bootstrap_path.open("ab") as bootstrap:
                            process = subprocess.Popen(
                                [str(item) for item in command],
                                cwd=root,
                                env=env,
                                stdin=subprocess.DEVNULL,
                                stdout=bootstrap,
                                stderr=subprocess.STDOUT,
                                start_new_session=True,
                            )
                        phase = "health"
                        _wait_for_health(
                            str(service["health_url"]), process,
                            float(service.get("startup_timeout_s", 900)),
                        )
                        phase = "endpoint"
                        _require_endpoint_route(str(service["endpoint"]))
                        phase = "evaluation"
                        for cli_kind in kinds:
                            tag = f"managed-{service_name}-{cli_kind.replace('-', '_')}"
                            output = run_root / "judges" / f"{cli_kind}.json"
                            judge_command = [
                                sys.executable,
                                str(root / "omni_flow/ci/run_deferred_judges.py"),
                                "--run-root",
                                str(run_root),
                                "--kind",
                                cli_kind,
                                "--endpoint",
                                str(service["endpoint"]),
                                "--protocol",
                                str(service["protocol"]),
                                "--model",
                                str(service["model"]),
                                "--model-revision",
                                expected_revision,
                                "--tag",
                                tag,
                                "--output",
                                str(output),
                            ]
                            # The service's resource budget applies to its evaluation
                            # clients too (including the shared media-judge worker cap).
                            completed = subprocess.run(judge_command, cwd=root, env=env, check=False)
                            # A real quality failure returns 1 but still writes a complete,
                            # authenticated report. Finalization, not orchestration, owns
                            # that verdict.
                            if not output.is_file():
                                raise RuntimeError(
                                    f"{cli_kind} judge exited {completed.returncode} without {output}"
                                )
                            tags.append(tag)
                            service_report["results"].append(
                                {
                                    "kind": cli_kind,
                                    "tag": tag,
                                    "returncode": completed.returncode,
                                    "output": str(output),
                                }
                            )
                    except BaseException as error:
                        primary = error
                        service_report["failure_phase"] = phase
                        raise
                    finally:
                        if process is not None:
                            try:
                                service_report["cleanup"] = _stop_owned_service(process, judge_run_id)
                            except BaseException as error:
                                service_report["cleanup"] = getattr(
                                    error, "_omni_ci_cleanup_report", {"status": "failed"}
                                )
                                cleanup_errors.append(_exception_report(error, phase="service_cleanup"))
                                if primary is None:
                                    service_report["failure_phase"] = "service_cleanup"
                                    raise
                                add_exception_note(primary,
                                    f"judge service cleanup failed: {type(error).__name__}: {error}"
                                )
            except BaseException as error:
                primary = error
                service_report["status"] = "failed"
                service_report.setdefault("failure_phase", next(
                    (item["phase"] for item in cleanup_errors if item.get("primary")), phase
                ))
                service_report["error"] = _exception_report(error)
                report["status"] = "failed"
                raise
            else:
                service_report["status"] = "completed"
            finally:
                service_report["duration_seconds"] = time.time() - started
                # A later service may never return; completed evidence must already
                # be durable at this boundary, after both service and Redis cleanup.
                try:
                    _persist_managed_report(run_root, report)
                except BaseException as error:
                    if primary is None:
                        raise
                    add_exception_note(primary,
                        f"managed judge report could not be retained: {type(error).__name__}: {error}"
                    )
        report["status"] = "completed"
        return report
    except BaseException as error:
        primary = error
        report["status"] = "failed"
        report["error"] = _exception_report(error)
        raise
    finally:
        try:
            _persist_managed_report(run_root, report)
        except BaseException as error:
            if primary is None:
                raise
            add_exception_note(primary,
                f"managed judge report could not be retained: {type(error).__name__}: {error}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--config", default="omni_flow/ci/pipeline.yaml")
    args = parser.parse_args()
    root = Path.cwd().resolve()
    import yaml

    pipeline_config = yaml.safe_load((root / args.config).read_text(encoding="utf-8"))
    judges = pipeline_config.get("managed_judges", {})
    configure_judge_environment(judges)
    report = run_managed_judges(
        root=root, run_root=Path(args.run_root).resolve(), config=judges
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
