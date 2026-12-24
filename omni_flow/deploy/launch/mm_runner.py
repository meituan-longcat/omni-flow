"""Subprocess runner for remote MemoryManagerActor execution via NodeAgent.

Reads an inline base64 JSON spec (via --spec-env / OMNI_FLOW_MM_SPEC_B64 or
--spec-b64), instantiates MemoryManagerActor locally on the target host,
publishes its (port, ipc_path, client_config, pid) to Redis for the remote
launcher to discover, and stays alive until SIGTERM/SIGINT.
"""

from __future__ import annotations

import base64
import json
import os
import signal
import sys
import time
from typing import Any, Dict
from omni_flow.deploy.launch.defaults import (
    DEFAULT_REDIS_PUBLISH_MAX_ATTEMPTS,
    ENV_HEALTH_ENDPOINT_FILE as HEALTH_ENDPOINT_FILE_ENV,
    ENV_MM_SPEC_B64 as MM_SPEC_B64_ENV,
    MM_INFO_REDIS_PREFIX,
)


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


def _load_spec(args: list[str]) -> Dict[str, Any]:
    if len(args) == 2 and args[0] == "--spec-b64":
        return json.loads(base64.b64decode(args[1].encode("ascii")).decode("utf-8"))
    if len(args) == 1 and args[0] == "--spec-env":
        encoded = os.environ.get(MM_SPEC_B64_ENV, "")
        if not encoded:
            raise ValueError(f"missing {MM_SPEC_B64_ENV} for --spec-env")
        return json.loads(base64.b64decode(encoded.encode("ascii")).decode("utf-8"))
    raise ValueError("Usage: python -m omni_flow.deploy.launch.mm_runner <--spec-env | --spec-b64 B64>")


def _publish_mm_info(
    spec: Dict[str, Any],
    payload: Dict[str, Any],
    *,
    max_attempts: int = DEFAULT_REDIS_PUBLISH_MAX_ATTEMPTS,
) -> None:
    from omni_flow.utils.redis_management.deployment import connect_primary_client

    last_exc: Exception | None = None
    for attempt in range(max(1, int(max_attempts))):
        client = None
        try:
            client = connect_primary_client(
                spec.get("redis_connection") or os.environ.get("OMNI_FLOW_REDIS_CONNECTION"),
                host=spec["redis_host"],
                port=int(spec["redis_port"]),
                db=int(spec.get("redis_db", 0)),
                password=spec.get("redis_password"),
                socket_timeout=5.0,
                socket_connect_timeout=5.0,
            )
            from omni_flow.deploy.launch.versioning import mm_info_redis_key
            sv = spec.get("service_version")
            if sv is None:
                env_sv = os.environ.get("OMNI_FLOW_SERVICE_VERSION", "").strip()
                sv = int(env_sv) if env_sv.isdigit() and int(env_sv) >= 1 else None
            key = mm_info_redis_key(spec["mm_name"], sv)
            client.set(key, json.dumps(payload), ex=3600)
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

    from omni_flow.data_flow.client import memory_manager_actor_class

    actor_cls = memory_manager_actor_class()
    owner_token = os.environ.get("OMNI_FLOW_DEPLOY_PROCESS_OWNER", "")
    try:
        actor = actor_cls(
            mm_config=spec["mm_config"],
            mm_name=spec["mm_name"],
            redis_host=spec["redis_host"],
            redis_port=int(spec["redis_port"]),
            redis_db=int(spec.get("redis_db", 0)),
            redis_password=spec.get("redis_password"),
        )
    except BaseException as exc:
        try:
            _publish_mm_info(
                spec,
                {
                    "ready": False,
                    "mm_name": spec["mm_name"],
                    "owner_token": owner_token,
                    "error": repr(exc),
                },
            )
        except Exception:
            pass
        raise
    stopping = False

    def _stop(_signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        port, ipc_path = actor.get_mm_info(timeout=float(spec.get("mm_info_timeout", 120.0)))
        _write_health_endpoint_file(str(ipc_path))
        client_config = actor.get_client_config()
        _publish_mm_info(
            spec,
            {
                "ready": True,
                "mm_name": spec["mm_name"],
                "actor_name": spec.get("actor_name"),
                "group_name": spec.get("group_name"),
                "host": (spec.get("mm_config") or {}).get("_host_ip"),
                "owner_token": owner_token,
                "pid": actor.get_pid(),
                "port": port,
                "ipc_path": ipc_path,
                "client_config": client_config,
            },
        )
        while not stopping:
            is_alive = getattr(actor, "is_alive", None)
            if callable(is_alive):
                if not is_alive():
                    return 1
            else:
                try:
                    if not actor.ping():
                        return 1
                except Exception:
                    return 1
            time.sleep(0.5)
    except BaseException as exc:
        try:
            _publish_mm_info(
                spec,
                {
                    "ready": False,
                    "mm_name": spec["mm_name"],
                    "owner_token": owner_token,
                    "error": repr(exc),
                },
            )
        except Exception:
            pass
        raise
    finally:
        try:
            shutdown = getattr(actor, "shutdown", None)
            if callable(shutdown):
                shutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
