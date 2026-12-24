"""Python startup checks and cancellation callbacks for native role lifecycle owners."""
from __future__ import annotations
from omni_flow.utils.native_runtime import asyncio as bridge_asyncio

from enum import Enum
import inspect
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.callbacks import is_async_coroutine_callable


class CancelReceiptState(str, Enum):
    ACCEPTED = 'accepted'
    DRAINED = 'drained'
    PARTIAL = 'partial'
    NOT_FOUND = 'not_found'


CancelReceipt = native().CancelReceipt


InterfaceCancelContext = native().InterfaceCancelContext


class HookStyle(str, Enum):
    TYPED = 'typed'
    LEGACY = 'legacy'


class HookOutcome(str, Enum):
    NOT_CONFIGURED = 'not_configured'
    SUCCEEDED = 'succeeded'
    FAILED = 'failed'
    TIMED_OUT = 'timed_out'


HookSignatureError = native().HookSignatureError


HookResult = native().HookResult


CancelHook = native().CancelHook


def bind_cancel_hook(target: object, interface_name: str):
    if not interface_name:
        raise ValueError('interface_name must not be empty')
    function = getattr(target, f'cancel_{interface_name}', None)
    if function is None:
        return None
    if isinstance(function, native().RustImplementation):
        if function.kind != 'cancel':
            raise HookSignatureError(f'cancel_{interface_name} requires a Rust cancel implementation')
        return CancelHook(interface_name, function, HookStyle.TYPED)
    if not callable(function):
        raise HookSignatureError(f'cancel_{interface_name} is not callable')
    if not is_async_coroutine_callable(function):
        raise HookSignatureError(f'cancel_{interface_name} business hook must be async')
    signature = inspect.signature(function)
    positional = [parameter for parameter in signature.parameters.values()
                  if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    unsupported = [parameter for parameter in signature.parameters.values()
                   if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)]
    required_kw_only = [parameter for parameter in signature.parameters.values()
                       if parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.default is inspect.Parameter.empty]
    if unsupported or required_kw_only or len(positional) not in (1, 2):
        raise HookSignatureError(f'cancel_{interface_name} must accept InterfaceCancelContext or legacy (session_id, gc_id)')
    return CancelHook(interface_name, function, HookStyle.TYPED if len(positional) == 1 else HookStyle.LEGACY)


class CancelHookInvoker:
    """Parameter and await adaptation for the original native hook owner."""
    def __init__(self):
        self._flights = native().CancelHookFlights()

    async def invoke(self, hook, context, *, timeout_s=5.0):
        return await bridge_asyncio.call_native(
            self._flights.invoke_async, native().NativeCompletionPort,
            hook=hook, context=context, timeout_s=timeout_s)


ActivationCancelProbe = native().ActivationCancelProbe


def runtime_is_alive(role):
    if getattr(role, '_start_error', None):
        return False
    server = role.http_server
    threads = [getattr(server, attribute, None) for attribute in
               ('_tcp_thread', '_ipc_thread', '_worker_thread')]
    cleaner = getattr(role, 'session_job_cleaner_thread', None)
    cleaner_stop = getattr(role, 'session_job_cleaner_stop_event', None)
    return native().role_is_alive(
        role._started, bool(getattr(server, '_running', False)),
        [thread.is_alive() for thread in threads if thread is not None],
        cleaner is not None and cleaner_stop is not None and not cleaner_stop.is_set(),
        cleaner.is_alive() if cleaner is not None else True)


def is_alive(role):
    if not runtime_is_alive(role):
        return False
    check_backend = getattr(role, '_check_backend_health', None)
    if callable(check_backend):
        try:
            backend = check_backend()
        except Exception:
            return False
        if isinstance(backend, dict):
            if backend.get('healthy') is False:
                return False
        elif backend is False:
            return False
    return True


def wait_lower_order_roles_ready(role, timeout=600.0, poll_interval=2.0):
    graphs = []
    for parser in role.graph_parsers.values():
        graph = parser.structured_graph
        graphs.append(graph if isinstance(graph, dict) else {
            'roles': list(getattr(graph, 'roles', ()) or ()),
            'role_launch_orders': getattr(graph, 'role_launch_orders', {}) or {},
        })
    barrier = native().StartupBarrier(role.name, graphs, role.resource_config or {})
    if barrier.empty:
        return
    from omni_flow.control_flow._native import NativeServiceRegistry as ServiceRegistry
    reg = getattr(role, 'server_register', None)
    service_version = getattr(reg, 'service_version', None)
    cluster_id = getattr(reg, 'cluster_id', None)
    probe = ServiceRegistry.connect(
        role_name=role.name, ip=role.ip or '0.0.0.0', port=role.port or 0, dp_size=0,
        node_world_size=role.node_world_size, node_rank=role.node_rank,
        redis_host=role._redis_host, redis_port=role._redis_port,
        redis_db=role._redis_db, redis_password=role._redis_password,
        heartbeat_interval=0.02, query_interval=-1,
        redis_connection=getattr(role, '_redis_connection', None),
        service_version=service_version, cluster_id=cluster_id,
    )
    try:
        barrier.wait_registry(probe, timeout, poll_interval)
    finally:
        try:
            probe.stop()
        except Exception:
            pass


def environment_kwargs():
    import os
    environment = dict(os.environ)
    paths = native().role_environment_paths(environment)
    global_config = resource_config = None
    config_path, resource_path = paths['config_path'], paths['resource_path']
    if config_path and os.path.exists(config_path):
        from omni_flow.utils.config_utils import replace_yaml_with_envs
        global_config = replace_yaml_with_envs(input_path=config_path)
    if resource_path and os.path.exists(resource_path):
        from omni_flow.deploy.launch.config import parse_resource_config
        resource_config = parse_resource_config(resource_path)
    return native().role_environment_values(environment, global_config, resource_config)


@classmethod
def fill_from_env(cls, **kwargs):
    return native().role_merge_environment(cls._env_kwargs(), kwargs, True)


@classmethod
def from_env(cls, **overrides):
    return cls(**native().role_merge_environment(cls._env_kwargs(), overrides, False))


__all__ = ['CancelHook', 'CancelHookInvoker', 'CancelReceipt', 'CancelReceiptState', 'HookOutcome', 'HookResult', 'HookSignatureError', 'HookStyle', 'InterfaceCancelContext', 'bind_cancel_hook', 'ActivationCancelProbe', 'is_alive', 'runtime_is_alive', 'wait_lower_order_roles_ready', 'environment_kwargs', 'fill_from_env', 'from_env']
