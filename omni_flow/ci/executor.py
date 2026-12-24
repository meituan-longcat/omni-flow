"""Command executors selected by an explicit :class:`NodeBinding`.

The original CI prototype accepted a host in the inventory but always invoked a
local shell.  That is particularly dangerous for PD tests: a missing remote
configuration looked green while both roles were running on the same machine.
This module therefore keeps local and SSH execution separate and lets
``BindingExecutor`` route only after resolving the binding transport.
"""

from __future__ import annotations

import os
import hashlib
import json
import re
import shlex
import shutil
import socket
import subprocess
import time
import math
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

_NODE_VARIABLE = re.compile(r"\$\{nodes\.([A-Za-z0-9_.-]+)\.([A-Za-z0-9_.-]+)\}")
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BACKGROUND_OWNER = "OMNI_CI_BACKGROUND_OWNER"
_SSH_INHERITED_RUNTIME_ENV = (
    "VIRTUAL_ENV",
    "PYTHONNOUSERSITE",
    "OMNI_CI_PYTHON",
    "OMNI_FLOW_PYTHON_BIN",
    "OMNI_FLOW_SGLANG_PYTHON",
    "OMNI_FLOW_LLM_PYTHON",
    "OMNI_FLOW_TOKENSPEED_PYTHON",
    "OMNI_FLOW_LLM_ENGINE",
    "OMNI_FLOW_REDIS_HOME",
    "REDIS_SERVER_BIN",
    "CUDA_HOME",
    "CUDACXX",
    "CUDAToolkit_ROOT",
    "CC",
    "CXX",
    "NVCC_CCBIN",
    "CUDAHOSTCXX",
    "TRITON_PTXAS_PATH",
    "CPATH",
    "LIBRARY_PATH",
    "OMNI_FLOW_MODEL_ROOT",
    "OMNI_FLOW_MODELS_ROOT",
    "OMNI_FLOW_BENCHMARK_DATA_ROOT",
    "OMNI_FLOW_SOURCE_DIR",
    "SGLANG_SOURCE_DIR",
    "TOKENSPEED_SOURCE_DIR",
    "OMNI_FLOW_SGLANG_PYTHON_PATH",
    "OMNI_FLOW_V2_NATIVE_PYTHONPATH",
    "OMNI_FLOW_NATIVE_LIBRARY",
    "OMNI_FLOW_DATA_FLOW_V2_NATIVE_LIB",
    "OMNI_FLOW_V2_DAEMON",
    "OMNI_FLOW_V2_TEST_DAEMON",
    "OMNI_FLOW_V2_TRANSFER_LIBRARY",
    "OMNI_FLOW_DATA_FLOW_KERNEL_LIBRARY",
    "OMNI_FLOW_NATIVE_LIBSTDCXX",
    "OMNI_FLOW_TORCH_COLLECTIVE_LIBRARY",
    "OMNI_FLOW_TORCH_COLLECTIVE_INSTALL_DIR",
    "OMNI_FLOW_BENCHMARK_CLIENT",
    "OMNI_FLOW_REALTIME_MEDIA_MANIFEST",
    "RAY_AUTH_MODE",
)


@dataclass(frozen=True)
class NodeBinding:
    id: str
    host: str = "127.0.0.1"
    workdir: str | None = None
    attributes: Mapping[str, str] = field(default_factory=dict)
    transport: str | None = None

    def resolve(self, key: str) -> str:
        if key in ("ip", "host"):
            return self.host.split("@", 1)[-1]
        if key in ("target", "ssh_target"):
            return self.ssh_target
        if key in ("workdir", "working_directory") and self.workdir:
            return self.workdir
        if key in self.attributes:
            return str(self.attributes[key])
        raise KeyError(f"node {self.id!r} has no attribute {key!r}")

    @property
    def ssh_target(self) -> str:
        if "@" in self.host:
            return self.host
        user = self.attributes.get("ssh_user")
        return f"{user}@{self.host}" if user else self.host

    @property
    def resolved_transport(self) -> str:
        configured = (
            self.transport
            or self.attributes.get("transport")
            or self.attributes.get("executor")
        )
        if configured:
            value = str(configured).lower()
            if value not in {"local", "ssh"}:
                raise ValueError(
                    f"node {self.id!r} has unsupported transport {configured!r}; expected local or ssh"
                )
            return value
        return "local" if _is_local_host(self.host) else "ssh"


@dataclass(frozen=True)
class CommandResult:
    command: str
    node_id: str
    returncode: int
    started_at: float
    duration_ms: float
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def succeeded(self) -> bool:
        return self.returncode == 0 and not self.timed_out


class CommandExecutionError(RuntimeError):
    def __init__(self, phase: str, result: CommandResult) -> None:
        detail = result.stderr.strip() or result.stdout.strip()
        super().__init__(
            f"{phase} failed on node {result.node_id!r} with exit code "
            f"{result.returncode}: {detail}"
        )
        self.phase = phase
        self.result = result


class Executor(ABC):
    @abstractmethod
    def run(
        self,
        command: str,
        *,
        node: NodeBinding,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
        background: bool = False,
    ) -> CommandResult:
        raise NotImplementedError

    def terminate_background(
        self, *, node: NodeBinding, ownership: Mapping[str, object], grace_s: float = 5.0,
        signal_name: str = "TERM",
    ) -> CommandResult:
        pid = ownership.get("pid")
        if not isinstance(pid, int) or pid < 2:
            raise ValueError(f"invalid background ownership record: {ownership}")
        run_id = ownership.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("background ownership record has no run_id")
        token = ownership.get("owner_token")
        if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{32}", token):
            raise ValueError("background ownership record has no unique owner token")
        if ownership.get("pgid") != pid:
            raise ValueError("background ownership must describe its private process group")
        if not math.isfinite(grace_s) or grace_s <= 0:
            raise ValueError("background shutdown grace must be positive and finite")
        if signal_name not in {"INT", "TERM"}:
            raise ValueError("background shutdown signal must be INT or TERM")
        expected = shlex.quote(f"OMNI_CI_RUN_ID={run_id}")
        owner = shlex.quote(f"{_BACKGROUND_OWNER}={token}")
        # Authenticate the original private session, including after its shell
        # leader exits. A PID/run-id alone could select a later deployment of
        # the same CI run. No process name or model identity grants ownership.
        script = f'''
group_state() {{
    bg_live=0; bg_owned=0
    while read -r bg_pid bg_group bg_session bg_state; do
        [ "$bg_group" = {pid} ] && [ "$bg_session" = {pid} ] || continue
        case "$bg_state" in Z*|X*) continue ;; esac
        [ -r "/proc/$bg_pid/stat" ] || continue
        bg_live=1
        if grep -Fzqx -- {expected} "/proc/$bg_pid/environ" 2>/dev/null &&
           grep -Fzqx -- {owner} "/proc/$bg_pid/environ" 2>/dev/null; then
            bg_owned=1
        fi
    done < <(ps -eo pid=,pgid=,sid=,stat=)
    [ "$bg_live" = 1 ] || return 1
    [ "$bg_owned" = 1 ] || return 2
}}
list_escaped_owned() {{
    while read -r bg_pid bg_state; do
        [ "$bg_pid" != "$$" ] && [ "$bg_pid" != "$PPID" ] || continue
        case "$bg_state" in Z*|X*) continue ;; esac
        [ -r "/proc/$bg_pid/environ" ] || continue
        if grep -Fzqx -- {expected} "/proc/$bg_pid/environ" 2>/dev/null &&
           grep -Fzqx -- {owner} "/proc/$bg_pid/environ" 2>/dev/null; then
            echo "$bg_pid"
        fi
    done < <(ps -eo pid=,stat=)
}}
cleanup_escaped_owned() {{
    bg_escaped=$(list_escaped_owned)
    [ -n "$bg_escaped" ] || return 0
    kill -TERM $bg_escaped 2>/dev/null || true
    bg_esc_deadline=$((SECONDS + 5))
    while [ "$SECONDS" -lt "$bg_esc_deadline" ]; do
        bg_escaped=$(list_escaped_owned)
        [ -n "$bg_escaped" ] || return 0
        sleep 0.2
    done
    bg_escaped=$(list_escaped_owned)
    [ -z "$bg_escaped" ] || {{ kill -KILL $bg_escaped 2>/dev/null || true; sleep 0.2; }}
}}
report_exit() {{ cleanup_escaped_owned; printf '{{"process_group":{pid},"signal":"{signal_name}","escalated":%s}}\\n' "$bg_escalated"; }}
bg_escalated=false
# exec(2) may temporarily hide environ. Retry observation, never a signal.
bg_attempt=0
while :; do
    group_state; bg_status=$?
    [ "$bg_status" = 2 ] || break
    [ "$bg_attempt" -lt 20 ] || {{ echo 'refusing to terminate group without matching owner marker' >&2; exit 3; }}
    sleep 0.05; bg_attempt=$((bg_attempt+1))
done
[ "$bg_status" != 1 ] || {{ report_exit; exit 0; }}
kill -{signal_name} -- -{pid} 2>/dev/null || true
bg_deadline=$((SECONDS + {math.ceil(grace_s)}))
while [ "$SECONDS" -lt "$bg_deadline" ]; do
    group_state; bg_status=$?
    [ "$bg_status" != 1 ] || {{ report_exit; exit 0; }}
    sleep 0.2
done
# A missing/changed marker is uncertainty, never permission to signal a reused group.
group_state; bg_status=$?
[ "$bg_status" != 1 ] || {{ report_exit; exit 0; }}
[ "$bg_status" = 0 ] || {{ echo 'background group ownership changed during drain' >&2; exit 3; }}
kill -KILL -- -{pid} 2>/dev/null || true
bg_escalated=true
bg_attempt=0
while [ "$bg_attempt" -lt 20 ]; do
    group_state; bg_status=$?
    [ "$bg_status" != 1 ] || {{ report_exit; exit 0; }}
    sleep 0.1; bg_attempt=$((bg_attempt+1))
done
group_state; bg_status=$?
[ "$bg_status" != 1 ] || {{ report_exit; exit 0; }}
[ "$bg_status" = 0 ] || {{ echo 'background group ownership changed after termination' >&2; exit 3; }}
echo 'owned process group did not terminate' >&2; exit 4
'''
        return self.run(
            script,
            node=node,
            timeout_s=grace_s + 20,
        )


class LocalExecutor(Executor):
    """Run commands locally and reject accidental remote bindings."""

    def __init__(self) -> None:
        self._background_processes: dict[int, subprocess.Popen] = {}

    def run(
        self,
        command: str,
        *,
        node: NodeBinding,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
        background: bool = False,
    ) -> CommandResult:
        if node.resolved_transport != "local":
            raise ValueError(
                f"LocalExecutor cannot execute remote node {node.id!r} ({node.host}); "
                "use BindingExecutor or SSHExecutor"
            )
        rendered = render_node_variables(command, {node.id: node})
        merged_env = os.environ.copy()
        merged_env.update(_node_environment(node))
        merged_env.update(_string_environment(env))
        # A CI driver reached through SSH may exec Python with SHLVL=0.
        # Bash then treats its noninteractive child as an SSH startup shell
        # and reads ~/.bashrc unless --norc is explicit. Match SSHExecutor's
        # clean-shell contract; setup belongs in the declared command/env.
        merged_env.pop("BASH_ENV", None)
        shell_argv = ["/bin/bash", "--noprofile", "--norc", "-c", rendered]
        started = time.time()
        workdir = str(cwd or node.workdir) if (cwd or node.workdir) else None
        if background:
            merged_env[_BACKGROUND_OWNER] = uuid.uuid4().hex
            log_path = _background_log_path(merged_env, node)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_stream = log_path.open("ab")
            process = subprocess.Popen(
                shell_argv,
                cwd=workdir,
                env=merged_env,
                stdin=subprocess.DEVNULL,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            log_stream.close()
            self._background_processes[process.pid] = process
            ownership = {
                "pid": process.pid,
                "pgid": process.pid,
                "host": node.host,
                "node_id": node.id,
                "command_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
                "log_path": str(log_path),
                "run_id": merged_env.get("OMNI_CI_RUN_ID", ""),
                "owner_token": merged_env[_BACKGROUND_OWNER],
            }
            return CommandResult(
                rendered,
                node.id,
                0,
                started,
                (time.time() - started) * 1000,
                json.dumps(ownership, sort_keys=True),
                "",
            )
        return _run_process(
            shell_argv,
            command=rendered,
            node_id=node.id,
            started=started,
            cwd=workdir,
            env=merged_env,
            timeout_s=timeout_s,
        )

    def terminate_background(
        self, *, node: NodeBinding, ownership: Mapping[str, object], grace_s: float = 5.0,
        signal_name: str = "TERM",
    ) -> CommandResult:
        result = Executor.terminate_background(self, node=node, ownership=ownership,
                                              grace_s=grace_s, signal_name=signal_name)
        if not result.succeeded:
            return result
        pid = ownership.get("pid")
        process = (
            self._background_processes.get(pid) if isinstance(pid, int) else None
        )
        if process is not None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError("background group exit was not confirmed by its original Popen") from error
            self._background_processes.pop(pid, None)
        return result


class SSHExecutor(Executor):
    """Run a command on an SSH host without requiring a remote helper package."""

    def __init__(self, *, binary: str = "ssh") -> None:
        self.binary = binary

    def run(
        self,
        command: str,
        *,
        node: NodeBinding,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        timeout_s: float | None = None,
        background: bool = False,
    ) -> CommandResult:
        if node.resolved_transport != "ssh":
            raise ValueError(f"SSHExecutor requires an ssh binding, got {node.id!r}")
        if shutil.which(self.binary) is None:
            raise FileNotFoundError(f"SSH executable not found: {self.binary}")
        rendered = render_node_variables(command, {node.id: node})
        remote_env = {
            **_inherited_ssh_runtime_environment(),
            **_node_environment(node),
            **_string_environment(env),
        }
        workdir = str(cwd or node.workdir) if (cwd or node.workdir) else None
        remote_script = _remote_script(rendered, remote_env, workdir, background, node)
        ssh_command = [self.binary, *_ssh_options(node), node.ssh_target, remote_script]
        started = time.time()
        return _run_process(
            ssh_command,
            command=rendered,
            node_id=node.id,
            started=started,
            timeout_s=timeout_s,
        )


class BindingExecutor(Executor):
    """Dispatch to local or SSH execution according to ``NodeBinding``."""

    def __init__(
        self,
        *,
        local: Executor | None = None,
        ssh: Executor | None = None,
    ) -> None:
        self.local = local or LocalExecutor()
        self.ssh = ssh or SSHExecutor()

    def run(self, command: str, *, node: NodeBinding, **kwargs) -> CommandResult:
        executor = self.local if node.resolved_transport == "local" else self.ssh
        return executor.run(command, node=node, **kwargs)

    def terminate_background(
        self, *, node: NodeBinding, ownership: Mapping[str, object], grace_s: float = 5.0,
        signal_name: str = "TERM",
    ) -> CommandResult:
        executor = self.local if node.resolved_transport == "local" else self.ssh
        return executor.terminate_background(node=node, ownership=ownership,
                                             grace_s=grace_s, signal_name=signal_name)


def render_node_variables(command: str, inventory: Mapping[str, NodeBinding]) -> str:
    def replace(match: re.Match[str]) -> str:
        node_id, key = match.groups()
        if node_id not in inventory:
            raise KeyError(f"unknown node reference {node_id!r}")
        return inventory[node_id].resolve(key)

    return _NODE_VARIABLE.sub(replace, command)


def _inherited_ssh_runtime_environment() -> dict[str, str]:
    result: dict[str, str] = {}
    for key in _SSH_INHERITED_RUNTIME_ENV:
        value = os.environ.get(key)
        if value:
            result[key] = value
    return result


def _node_environment(node: NodeBinding) -> dict[str, str]:
    attributes = {key: str(value) for key, value in node.attributes.items()}
    environment = {
        "OMNI_CI_NODE_ID": node.id,
        "OMNI_CI_NODE_HOST": node.host.split("@", 1)[-1],
        "OMNI_FLOW_SKIP_STALE_CLEANUP": "1",
        "OMNI_CI_DISALLOW_RAY_AUTO": "1",
    }
    for attribute, variable in (
        ("machine_id", "OMNI_CI_MACHINE_ID"),
        ("accelerator_type", "OMNI_CI_ACCELERATOR_TYPE"),
        ("accelerator_model", "OMNI_CI_ACCELERATOR_MODEL"),
        ("device_ids", "OMNI_CI_DEVICE_IDS"),
    ):
        if attributes.get(attribute):
            environment[variable] = attributes[attribute]
    device_ids = attributes.get("device_ids", "")
    accelerator = attributes.get("accelerator_type", "").lower()
    if device_ids and accelerator == "gpu":
        environment["CUDA_VISIBLE_DEVICES"] = device_ids
    elif device_ids and accelerator == "npu":
        environment["ASCEND_RT_VISIBLE_DEVICES"] = device_ids
        environment["ASCEND_VISIBLE_DEVICES"] = device_ids
    return environment


def _string_environment(env: Mapping[str, str] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, value in (env or {}).items():
        if not _ENV_NAME.fullmatch(key):
            raise ValueError(f"invalid environment variable name: {key!r}")
        result[key] = str(value)
    return result


def _remote_script(
    command: str,
    env: Mapping[str, str],
    workdir: str | None,
    background: bool,
    node: NodeBinding,
) -> str:
    # Cluster BASH_ENV/login profiles can run unrelated Hadoop initialization
    # before our explicit create_env.sh. Keep remote startup deterministic.
    remote_shell = "env -u BASH_ENV /bin/bash --noprofile --norc -c"
    env = dict(env)
    if background:
        env[_BACKGROUND_OWNER] = uuid.uuid4().hex
    statements = [
        f"export {key}={shlex.quote(value)}" for key, value in sorted(env.items())
    ]
    if workdir:
        statements.append(f"cd {shlex.quote(workdir)}")
    if background:
        # The caller owns cleanup through the manifest stop command.  nohup is
        # required because ssh otherwise sends SIGHUP when the connection closes.
        artifact_dir = env.get("OMNI_CI_ARTIFACT_DIR", workdir or "/tmp")
        log_path = f"{artifact_dir}/logs/nodes/{node.id}-start.log"
        command_hash = hashlib.sha256(command.encode("utf-8")).hexdigest()
        run_id = env.get("OMNI_CI_RUN_ID", "")
        # setsid may fork when its caller is already a group leader. Emit the
        # identity from INSIDE the new session, never infer it from outer $!.
        # FD 3 carries only this startup receipt and is closed before business
        # execution, so SSH need not retain the whole service's stdout pipe.
        fields = json.dumps(dict(host=node.host, node_id=node.id,
            command_sha256=command_hash, log_path=log_path, run_id=run_id,
            owner_token=env[_BACKGROUND_OWNER]))[1:-1]
        receipt = ("printf " + shlex.quote('{"pid":%s,"pgid":%s,%s}\n')
                   + ' "$$" "$$" ' + shlex.quote(fields)
                   + " >&3 || exit 1; exec 3>&-; exec "
                   + remote_shell + " " + shlex.quote(command))
        statements.extend(
            [
                f"mkdir -p {shlex.quote(str(Path(log_path).parent))}",
                f"nohup setsid {remote_shell} {shlex.quote(receipt)} 3>&1 >>{shlex.quote(log_path)} 2>&1 </dev/null &",
            ]
        )
    else:
        statements.append(f"exec {remote_shell} {shlex.quote(command)}")
    return "; ".join(statements)


def _ssh_options(node: NodeBinding) -> list[str]:
    attributes = node.attributes
    options = ["-o", "BatchMode=yes"]
    if attributes.get("ssh_port"):
        options.extend(["-p", str(attributes["ssh_port"])])
    configured = attributes.get("ssh_options")
    if configured:
        options.extend(shlex.split(str(configured)))
    return options


def _background_log_path(env: Mapping[str, str], node: NodeBinding) -> Path:
    artifact_dir = env.get("OMNI_CI_ARTIFACT_DIR")
    if artifact_dir:
        return Path(artifact_dir) / "logs" / "nodes" / f"{node.id}-start.log"
    return Path("/tmp") / f"omni-ci-{node.id}-start.log"


def _run_process(
    argv: list[str],
    *,
    command: str,
    node_id: str,
    started: float,
    cwd: str | None = None,
    env: Mapping[str, str] | None = None,
    timeout_s: float | None = None,
) -> CommandResult:
    try:
        completed = subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return CommandResult(
            command,
            node_id,
            completed.returncode,
            started,
            (time.time() - started) * 1000,
            completed.stdout,
            completed.stderr,
        )
    except subprocess.TimeoutExpired as error:
        return CommandResult(
            command,
            node_id,
            124,
            started,
            (time.time() - started) * 1000,
            _to_text(error.stdout),
            _to_text(error.stderr) or f"timed out after {timeout_s}s",
            True,
        )


def _is_local_host(host: str) -> bool:
    value = host.split("@", 1)[-1].strip().lower()
    names = {
        "localhost",
        "127.0.0.1",
        "::1",
        socket.gethostname().lower(),
        socket.getfqdn().lower(),
    }
    try:
        names.update(
            address.lower()
            for address in socket.gethostbyname_ex(socket.gethostname())[2]
        )
    except OSError:
        pass
    return value in names


def _to_text(value: bytes | str | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value
