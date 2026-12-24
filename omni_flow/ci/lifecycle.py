"""Deployment lifecycle with dependency waves, readiness, and rollback."""

from __future__ import annotations

import json
import re
import shlex
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Mapping

from .artifacts import ArtifactStore
from .executor import (
    CommandExecutionError,
    CommandResult,
    Executor,
    NodeBinding,
    render_node_variables,
)
from .planner import SuitePlan


# Reading /proc/<pid>/environ can be delayed while a local Ray runtime is
# starting many workers on a heavily loaded host.  Keep the check fail-closed,
# but give it enough time to distinguish scheduler delay from a dead or
# foreign-owned process.
_BACKGROUND_OWNERSHIP_CHECK_TIMEOUT_S = 120


@dataclass
class DeploymentState:
    status: str = "created"
    started_nodes: list[str] = field(default_factory=list)
    results: list[dict] = field(default_factory=list)
    error: str | None = None
    background_processes: dict[str, dict] = field(default_factory=dict)


class DeploymentLifecycle:
    def __init__(
        self,
        plan: SuitePlan,
        executor: Executor,
        inventory: Mapping[str, NodeBinding],
        store: ArtifactStore,
        runtime_env: Mapping[str, str] | None = None,
    ) -> None:
        self.plan = plan
        self.executor = executor
        self.inventory = inventory
        self.store = store
        self.state = DeploymentState()
        self._state_lock = threading.Lock()
        service_output_root = self._prepare_service_output_root()
        self._runtime_env = {
            **dict(runtime_env or {}),
            "OMNI_CI_RUN_ID": store.context.run_id,
            "OMNI_CI_MODEL": store.context.model,
            "OMNI_CI_LEVEL": store.context.level,
            "OMNI_CI_SUITE_ID": plan.suite.id,
            "OMNI_CI_ARTIFACT_DIR": str(store.run_root),
            "OMNI_CI_DEPLOYMENT_ARTIFACT_DIR": str(store.run_root),
            "OMNI_CI_SERVICE_OUTPUT_DIR": str(service_output_root),
        }
        missing = {node.id for node in plan.deployment.nodes} - set(inventory)
        if missing:
            raise ValueError(f"node inventory is missing bindings: {sorted(missing)}")

    def _prepare_service_output_root(self) -> Path:
        run_root = self.store.run_root.resolve()
        service_output_root = self.store.run_root / "service_outputs"
        try:
            service_output_root.resolve().relative_to(run_root)
        except ValueError as error:
            raise ValueError(
                f"service output path escapes run artifact root: {service_output_root}"
            ) from error
        for name in ("images", "audio", "video", "media"):
            (service_output_root / name).mkdir(parents=True, exist_ok=True)
        return service_output_root.resolve()

    def start(self) -> None:
        self.state.status = "starting"
        self._persist()
        try:
            for wave in self.plan.startup_waves:
                results, execution_errors = self._run_wave(
                    wave.nodes,
                    phase="start",
                    on_result=self._record_started_node,
                )
                if execution_errors:
                    details = "; ".join(
                        f"{node_id}: {type(error).__name__}: {error}"
                        for node_id, error in execution_errors
                    )
                    raise RuntimeError(f"start execution raised: {details}")
                self._require_success("start", results)
                self._require_background_alive(wave.nodes)
                self._wait_ready(wave.nodes)
            self.state.status = "ready"
            self._persist()
        except Exception as error:
            self.state.status = "rolling_back"
            self.state.error = str(error)
            self._persist()
            self.stop(best_effort=True)
            self.state.status = "failed"
            self._persist()
            raise

    def stop(self, *, best_effort: bool = False) -> None:
        self.state.status = "stopping"
        self._persist()
        started = set(self.state.started_nodes)
        errors: list[str] = []
        unconfirmed: dict[str, dict] = {}
        for wave in self.plan.shutdown_waves:
            nodes = tuple(
                node for node in wave.nodes if node.id in started and node.stop
            )
            if nodes:
                try:
                    results, execution_errors = self._run_wave(nodes, phase="stop")
                except Exception as error:
                    results = []
                    execution_errors = [("shutdown-wave", error)]
                errors.extend(
                    f"{node_id}: {type(error).__name__}: {error}"
                    for node_id, error in execution_errors
                )
                errors.extend(
                    f"{result.node_id}: {result.stderr}"
                    for result in results
                    if not result.succeeded
                )
            for node in wave.nodes:
                ownership = self.state.background_processes.get(node.id)
                if node.id not in started or not ownership:
                    continue
                try:
                    result = self.executor.terminate_background(
                        node=self.inventory[node.id], ownership=ownership,
                        grace_s=self.plan.deployment.cleanup_timeout_s,
                        signal_name=node.background_shutdown_signal,
                    )
                except Exception as error:
                    unconfirmed[node.id] = ownership
                    errors.append(
                        f"{node.id}: terminate raised {type(error).__name__}: {error}"
                    )
                    continue
                self.state.results.append({"phase": "terminate", **asdict(result)})
                if not result.succeeded:
                    unconfirmed[node.id] = ownership
                    errors.append(
                        f"{node.id}: failed to terminate owned background process"
                    )
        # A failed authentication/physical receipt cannot retire ownership.
        # Persist the same handle so an explicit retry can observe it again.
        self.state.started_nodes = [node_id for node_id in self.state.started_nodes
                                    if node_id in unconfirmed]
        self.state.background_processes = unconfirmed
        self.state.status = "cleanup_failed" if errors else "stopped"
        if errors:
            self.state.error = "; ".join(errors)
        self._persist()
        if errors and not best_effort:
            raise RuntimeError(self.state.error)

    def _wait_ready(self, nodes: tuple) -> None:
        deadline = time.monotonic() + self.plan.deployment.ready_timeout_s
        pending = {node.id: node for node in nodes if node.ready}
        next_log_check = 0.0
        while pending:
            for node_id, node in list(pending.items()):
                self._require_background_alive((node,))
                result = self._execute(node, node.ready, "ready", timeout_s=30)
                if result.succeeded:
                    self._require_background_alive((node,))
                    pending.pop(node_id)
            if not pending:
                return
            now = time.monotonic()
            if now >= next_log_check:
                tails = self._background_log_tails(pending)
                fatal = {
                    node_id: pattern
                    for node_id, tail in tails.items()
                    for pattern in self.plan.deployment.ready_failure_patterns
                    if re.search(pattern, tail, flags=re.IGNORECASE)
                }
                if fatal:
                    raise RuntimeError(
                        "fatal startup log signature before readiness: "
                        f"{fatal}; log tails: {tails}"
                    )
                next_log_check = now + 5.0
            if time.monotonic() >= deadline:
                tails = self._background_log_tails(pending)
                raise TimeoutError(
                    f"nodes did not become ready: {sorted(pending)}; log tails: {tails}"
                )
            time.sleep(1)

    def _require_background_alive(self, nodes: tuple) -> None:
        for node in nodes:
            ownership = self.state.background_processes.get(node.id)
            if not ownership:
                continue
            pid = ownership["pid"]
            run_id = ownership.get("run_id")
            marker = shlex.quote(f"OMNI_CI_RUN_ID={run_id}")
            command = (
                f"probe() {{ kill -0 {pid} 2>/dev/null || return 1; "
                # One procfs read distinguishes an absent/transient marker
                # from a known foreign owner. Never retry a different run ID,
                # and never re-read after a successful ownership check.
                f"actual=$(grep -az '^OMNI_CI_RUN_ID=' /proc/{pid}/environ "
                "2>/dev/null | tr '\\000' '\\n'); "
                "[ -n \"$actual\" ] || return 2; "
                f"[ \"$actual\" = {marker} ]; }}; "
                "i=0; while :; do probe; status=$?; "
                "[ $status -eq 0 ] && exit 0; "
                "[ $status -eq 1 ] && exit 1; "
                f"kill -0 {pid} 2>/dev/null || exit 1; "
                "[ $i -lt 200 ] || exit 1; sleep 0.05; i=$((i+1)); done"
            )
            result = self.executor.run(
                command,
                node=self.inventory[node.id],
                timeout_s=_BACKGROUND_OWNERSHIP_CHECK_TIMEOUT_S,
            )
            with self._state_lock:
                self.state.results.append({"phase": "ownership", **asdict(result)})
                self._persist()
            if not result.succeeded:
                tails = self._background_log_tails({node.id: node})
                raise RuntimeError(
                    f"background node {node.id!r} exited or lost run ownership "
                    f"before readiness; log tails: {tails}"
                )

    def _record_started_node(self, node, result: CommandResult) -> None:
        """Persist each successful start before another future can fail.

        Nodes in one dependency wave start concurrently.  Recording ownership
        only after every future completed meant that an exception from one
        future discarded already-running siblings and made rollback blind to
        them.  Keep the in-memory state authoritative as each result arrives;
        rollback can then stop every process whose start actually succeeded.
        """

        if not result.succeeded:
            return
        with self._state_lock:
            if node.id not in self.state.started_nodes:
                self.state.started_nodes.append(node.id)
            self._persist()
        if not node.background:
            return
        try:
            ownership = json.loads(result.stdout)
        except (json.JSONDecodeError, TypeError) as error:
            raise RuntimeError(
                f"background node {node.id!r} returned no ownership metadata"
            ) from error
        if ownership.get("node_id") != node.id or not isinstance(
            ownership.get("pid"), int
        ):
            raise RuntimeError(
                f"invalid ownership metadata for background node {node.id!r}: {ownership}"
            )
        with self._state_lock:
            self.state.background_processes[node.id] = ownership
            self._persist()

    def _run_wave(
        self,
        nodes: tuple,
        *,
        phase: str,
        on_result: Callable[[object, CommandResult], None] | None = None,
    ) -> tuple[list[CommandResult], list[tuple[str, Exception]]]:
        with ThreadPoolExecutor(max_workers=max(len(nodes), 1)) as pool:
            futures = [
                (
                    node,
                    pool.submit(
                        self._execute,
                        node,
                        getattr(node, phase),
                        phase,
                        self.plan.deployment.ready_timeout_s,
                    ),
                )
                for node in nodes
            ]
            results: list[CommandResult] = []
            errors: list[tuple[str, Exception]] = []
            for node, future in futures:
                try:
                    result = future.result()
                    results.append(result)
                    if on_result is not None:
                        on_result(node, result)
                except Exception as error:
                    errors.append((node.id, error))
            return results, errors

    def _execute(
        self, node, command: str | None, phase: str, timeout_s: float | None = None
    ) -> CommandResult:
        if node.lifecycle == "resource_only":
            result = CommandResult(
                command="resource-only",
                node_id=node.id,
                returncode=0,
                started_at=time.time(),
                duration_ms=0.0,
                stdout="resource allocated; lifecycle is managed by the orchestrator node",
                stderr="",
            )
            with self._state_lock:
                self.state.results.append({"phase": phase, **asdict(result)})
                self._persist()
            return result
        if not command:
            raise ValueError(
                f"node {node.id!r} has no command for lifecycle phase {phase!r}"
            )
        binding = self.inventory[node.id]
        rendered = render_node_variables(command, self.inventory)
        rendered_env = {
            key: render_node_variables(value, self.inventory)
            for key, value in node.env.items()
        }
        result = self.executor.run(
            rendered,
            node=binding,
            # Run-owned infrastructure values are authoritative.  A stale
            # per-node REDIS_PORT must never reconnect CI to a shared daemon.
            env={**rendered_env, **self._runtime_env},
            cwd=node.working_directory,
            timeout_s=timeout_s,
            background=node.background if phase == "start" else False,
        )
        with self._state_lock:
            self.state.results.append({"phase": phase, **asdict(result)})
            self._persist()
        return result

    @staticmethod
    def _require_success(phase: str, results: list[CommandResult]) -> None:
        for result in results:
            if not result.succeeded:
                raise CommandExecutionError(phase, result)

    def _persist(self) -> None:
        path = (
            self.store.run_root / "deployments" / self.plan.suite.id / "deployment.json"
        )
        self.store.atomic_write_json(path, asdict(self.state))

    def _background_log_tails(self, pending: Mapping[str, object]) -> dict[str, str]:
        tails = {}
        for node_id in pending:
            ownership = self.state.background_processes.get(node_id, {})
            path = ownership.get("log_path")
            if not isinstance(path, str):
                continue
            result = self.executor.run(
                f"tail -n 80 -- {shlex.quote(path)} 2>/dev/null || true",
                node=self.inventory[node_id],
                timeout_s=15,
            )
            tails[node_id] = result.stdout[-12000:]
        return tails
