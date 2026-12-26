"""Subprocess runner for Python Role classes (replaces Ray Actor execution).

Launched either directly by local `ProcessWorkerGroup` or remotely by a host's
`NodeAgent`. Reads a JSON launch spec file containing the module/class path,
args, and kwargs, instantiates the role, and stays alive until SIGTERM/SIGINT.
"""

from __future__ import annotations

import base64
import importlib
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict
from omni_flow.deploy.launch.defaults import (
    DEFAULT_REDIS_PUBLISH_MAX_ATTEMPTS,
    ENV_HEALTH_ENDPOINT_FILE as HEALTH_ENDPOINT_FILE_ENV,
    ENV_ROLE_READY_FILE as ROLE_READY_FILE_ENV,
    ENV_ROLE_READY_REDIS_KEY as ROLE_READY_REDIS_KEY_ENV,
    ENV_ROLE_SPEC_B64 as ROLE_SPEC_B64_ENV,
    ROLE_READY_REDIS_PREFIX,
)

if os.environ.get("REQUEST_CACHE_MODULE_PATH"):
    from omni_flow.compute_flow.llm.backends.sglang.plugin import (
        register_sglang_extensions as _register_sglang_extensions,
    )

    _register_sglang_extensions()


def _write_health_endpoint_file(endpoint: str) -> None:
    path = os.environ.get(HEALTH_ENDPOINT_FILE_ENV, "").strip()
    if not path or not endpoint:
        return
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fp:
            fp.write(f"{endpoint}\n")
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _import_symbol(path: str) -> Any:
    module_path, attr = path.rsplit(":", 1)
    mod = importlib.import_module(module_path)
    return getattr(mod, attr)


def _load_spec(args: list[str]) -> Dict[str, Any]:
    if len(args) == 2 and args[0] == "--spec-b64":
        raw = base64.b64decode(args[1].encode("ascii")).decode("utf-8")
        return json.loads(raw)
    if len(args) == 1 and args[0] == "--spec-env":
        encoded = os.environ.get(ROLE_SPEC_B64_ENV, "")
        if not encoded:
            raise ValueError(f"missing {ROLE_SPEC_B64_ENV} for --spec-env")
        raw = base64.b64decode(encoded.encode("ascii")).decode("utf-8")
        return json.loads(raw)
    if len(args) == 1:
        return json.loads(Path(args[0]).read_text(encoding="utf-8"))
    raise ValueError("Usage: python -m omni_flow.deploy.launch.role_runner <spec.json | --spec-b64 B64 | --spec-env>")


def _publish_ready_redis(
    spec: Dict[str, Any],
    payload: Dict[str, Any],
    *,
    max_attempts: int = DEFAULT_REDIS_PUBLISH_MAX_ATTEMPTS,
) -> None:
    ready_key = os.environ.get(ROLE_READY_REDIS_KEY_ENV, "")
    if not ready_key:
        return
    kwargs = spec.get("kwargs") or {}
    redis_conn = os.environ.get("OMNI_FLOW_REDIS_CONNECTION")
    redis_host = kwargs.get("redis_host") or os.environ.get("OMNI_FLOW_REDIS_HOST")
    redis_port = kwargs.get("redis_port") or os.environ.get("OMNI_FLOW_REDIS_PORT")
    if not redis_conn and not (redis_host and redis_port):
        return
    from omni_flow.utils.redis_management.deployment import connect_primary_client

    last_exc: Exception | None = None
    for attempt in range(max(1, int(max_attempts))):
        client = None
        try:
            client = connect_primary_client(
                redis_conn,
                host=redis_host or "127.0.0.1",
                port=int(redis_port or 6379),
                db=int(kwargs.get("redis_db", os.environ.get("OMNI_FLOW_REDIS_DB", 0)) or 0),
                password=kwargs.get("redis_password") or os.environ.get("OMNI_FLOW_REDIS_PASSWORD"),
                socket_timeout=5.0,
                socket_connect_timeout=5.0,
            )
            client.set(ready_key, json.dumps(payload), ex=3600)
            return
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_attempts:
                time.sleep(min(2.0, 0.2 * (2 ** attempt)))
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
    if last_exc is not None:
        raise last_exc


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    try:
        spec = _load_spec(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    log_file = os.environ.get("OMNI_FLOW_LOG_FILE", "").strip()
    if log_file:
        try:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o666)
            os.dup2(fd, 1)
            os.dup2(fd, 2)
            if fd > 2:
                os.close(fd)
        except OSError:
            pass
    cls = _import_symbol(spec["class_path"])
    try:
        instance = cls(*spec.get("args", []), **spec.get("kwargs", {}))
    except BaseException as exc:
        try:
            _publish_ready_redis(spec, {"ready": False, "pid": os.getpid(), "error": repr(exc)})
        except Exception:
            pass
        raise

    from omni_flow.deploy.launch.worker import detect_visible_accelerator_env

    _, visible = detect_visible_accelerator_env(os.environ)
    devices = [
        item.strip() for item in visible.split(",")
        if item.strip() and item.strip().upper() != "N/A"
    ]
    payload: Dict[str, Any] = {
        "ready": True,
        "pid": os.getpid(),
        "node_id": os.environ.get("OMNI_FLOW_ROLE_NODE_ID") or os.environ.get("OMNI_FLOW_NODE_ID") or "",
        "devices": devices,
    }
    getter = getattr(instance, "get_status_endpoint", None)
    if callable(getter):
        try:
            endpoint = getter()
            if isinstance(endpoint, (tuple, list)) and len(endpoint) == 2 and endpoint[0] and endpoint[1]:
                payload["status_endpoint"] = [str(endpoint[0]), int(endpoint[1])]
                _write_health_endpoint_file(f"{endpoint[0]}:{int(endpoint[1])}")
        except Exception:
            pass

    ready_file = os.environ.get(ROLE_READY_FILE_ENV, "")
    if ready_file:
        try:
            Path(ready_file).write_text(json.dumps(payload) + "\n", encoding="utf-8")
        except OSError:
            pass
    try:
        _publish_ready_redis(spec, payload)
    except Exception:
        pass

    stop_event = threading.Event()

    def _stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        while not stop_event.is_set():
            is_alive = getattr(instance, "is_alive", None)
            if callable(is_alive):
                try:
                    if not is_alive():
                        return 1
                except Exception:
                    return 1
            stop_event.wait(0.5)
    finally:
        for method_name in ("stop", "shutdown", "close"):
            method = getattr(instance, method_name, None)
            if callable(method):
                try:
                    method()
                except Exception:
                    pass
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
