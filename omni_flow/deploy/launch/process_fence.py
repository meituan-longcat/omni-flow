"""Deployment-only termination barrier for managed worker processes and inherited children.

Every launch receives a unique environment token. Node-local cleanup can find
orphans after the worker exits without matching names or touching other runs.
Subprocess launchers must preserve this environment token and user credentials.
"""
import math
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, wait as futures_wait
from omni_flow.deploy.launch.defaults import (
    DEFAULT_PROCESS_DRAIN_TIMEOUT_S,
    DEFAULT_PROCESS_STOP_MAX_WORKERS,
    ENV_DEPLOY_PROCESS_OWNER as OWNER_ENV,
)


def prepare_owner(env):
    token = uuid.uuid4().hex
    env[OWNER_ENV] = token
    return token


def bind_owner(actor, node_id, token):
    actor._omni_deploy_owner = (node_id, token)
    return actor


def _drain_local(tokens, timeout):
    from omni_flow.control_flow._native import native_process_drain_owned
    native_process_drain_owned(list(tokens), timeout)
    return True


def _capture_local_fence(tokens):
    from omni_flow.control_flow._native import NativeProcessFence
    return NativeProcessFence(list(tokens))


def drain_local_owner(tokens, timeout=DEFAULT_PROCESS_DRAIN_TIMEOUT_S):
    """Drain local process trees owned by deployment tokens using Rust NativeProcessFence."""
    return _drain_local(tokens, timeout)


def terminate_actors(actors, timeout=DEFAULT_PROCESS_DRAIN_TIMEOUT_S):
    """Capture local process fences before signalling, stop handles, and physically drain all owned children."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('termination timeout must be positive and finite')
    if not actors:
        return
    local_node_id = os.environ.get("OMNI_FLOW_NODE_ID") or __import__("socket").gethostname()
    local_entries = []
    reused_fences = {}
    for actor in actors:
        for fence_obj, covered_tokens in getattr(actor, '_omni_deploy_fences', ()):
            reused_fences[id(fence_obj)] = (fence_obj, tuple(covered_tokens))
        owner = getattr(actor, '_omni_deploy_owner', None)
        is_remote = bool(
            owner
            and len(owner) == 2
            and owner[0]
            and owner[0] != local_node_id
            and getattr(actor, '_scheduler', None) is not None
        )
        if owner and len(owner) == 2 and owner[1] and not is_remote:
            local_entries.append((actor, owner[1]))

    covered = {token for _, tokens in reused_fences.values() for token in tokens}
    missing_tokens = tuple(dict.fromkeys(
        token for _, token in local_entries if token not in covered
    ))
    if missing_tokens:
        captured = _capture_local_fence(missing_tokens)
        reused_fences[id(captured)] = (captured, missing_tokens)
    retained = tuple(reused_fences.values())
    if retained:
        for actor, _ in local_entries:
            try:
                actor._omni_deploy_fences = retained
            except Exception:
                pass

    deadline = time.monotonic() + float(timeout)

    def _stop_one(actor):
        stop = getattr(actor, "stop", None) or getattr(actor, "shutdown", None)
        if not callable(stop):
            return
        rem = max(1.0, deadline - time.monotonic())
        try:
            stop(timeout=rem)
        except TypeError:
            try:
                stop()
            except Exception:
                pass
        except Exception:
            pass

    if len(actors) == 1:
        _stop_one(actors[0])
    else:
        pool = ThreadPoolExecutor(
            max_workers=min(len(actors), DEFAULT_PROCESS_STOP_MAX_WORKERS),
            thread_name_prefix="omni-terminate-actor",
        )
        try:
            futs = [pool.submit(_stop_one, actor) for actor in actors]
            rem = max(0.1, deadline - time.monotonic())
            futures_wait(futs, timeout=rem)
        finally:
            pool.shutdown(wait=False)

    drain_errors = []
    failed_fence_ids = set()
    for fence_obj, _ in retained:
        rem = max(0.5, deadline - time.monotonic())
        try:
            fence_obj.drain(rem)
        except Exception as exc:
            drain_errors.append(exc)
            failed_fence_ids.add(id(fence_obj))

    if retained:
        for actor, _ in local_entries:
            try:
                existing = getattr(actor, "_omni_deploy_fences", ()) or ()
                remaining = tuple(
                    item for item in existing if id(item[0]) in failed_fence_ids
                )
                actor._omni_deploy_fences = remaining
            except Exception:
                pass
    if drain_errors:
        raise drain_errors[0]
