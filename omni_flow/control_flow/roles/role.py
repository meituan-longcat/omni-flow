"""Public Role facade for the token-path control-flow engine.

The facade owns process infrastructure and application compatibility. Graph
scheduling stays in ``ControlFlowEngine``; request cancellation uses the
baseline ServiceRegistry active-GC-ID/tombstone/endpoint protocol.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import inspect
import io
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Set

from .. import function_tracing
from .cancellation import (
    ActivationCancelProbe,
    CancelReceipt,
    CancelReceiptState,
    CancelHook,
    CancelHookInvoker,
    HookResult,
    InterfaceCancelContext,
    bind_cancel_hook,
)
from ..graph import CompiledGraph, compile_graph
from ..graph.graph_parser import assemble_graph_parsers, build_name_to_gid
from ..protocol import PROTOCOL_VERSION, RequestKey
from ..protocol.events import DataEvent
from ..runtime.diagnostics import runtime_diagnostic, runtime_diagnostics_enabled
from ..support import (
    ContinueBatchingManager,
    DynamicBatchAdmission,
    DynamicBatchingManager,
    RequestCountLease,
    RequestCountLimiter,
    SessionLockManager,
)
from ..support.async_iterator import close_async_iterator
from ..timeline import setup as setup_timeline
from ..transport import (
    DEFAULT_CAPABILITIES,
    Endpoint,
    HandlerSet,
    CanonicalRouteCache,
    ROUTE_CANCEL_GRAPH_CALL,
    ROUTE_STATUS,
    ROUTE_TIMELINE_CTRL,
    ROUTE_TIMELINE_DUMP,
    ROUTE_TIMELINE_REQUEST_TRACE,
    TransportWireCodec,
    ZmqTransport,
)
from .models import EngineProtocol, GraphCallHandle, GraphCallResult, RequestMeta
from omni_flow.data_flow.media_blob import MediaBlobStore, contains_media_uri
from omni_flow.utils.cpu_affinity import apply_cpu_affinity_from_env

logger = logging.getLogger(__name__)


async def _await_owned_task(task: asyncio.Future) -> Any:
    """Keep task ownership until settlement, then restore caller cancellation."""

    cancellation: Optional[asyncio.CancelledError] = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            if cancellation is None:
                cancellation = exc
        except BaseException:
            # Read the authoritative result below after the task settles.
            pass
    try:
        result = task.result()
    except BaseException as exc:
        if cancellation is not None:
            raise cancellation from exc
        raise
    if cancellation is not None:
        raise cancellation
    return result


@dataclass
class _GraphCallControl:
    """A graph is locally cancellable before its public handle exists."""

    request: RequestKey
    engine_ready: concurrent.futures.Future[Optional[EngineProtocol]] = field(
        default_factory=concurrent.futures.Future,
        repr=False,
    )
    cancel_requested: concurrent.futures.Future[str] = field(
        default_factory=concurrent.futures.Future,
        repr=False,
    )
    done: concurrent.futures.Future[None] = field(
        default_factory=concurrent.futures.Future
    )


class _GraphCallCancelledBeforeAdmission(asyncio.CancelledError):
    """The exact RequestKey was cancelled while Role admission was pending."""


@dataclass(eq=False)
class _RequestResourceReleaseGate:
    """One local graph-context generation's resource release state.

    ``RequestKey`` is a protocol identity and may be reused after its transport
    tombstone expires, so it cannot identify a physical allocation generation.
    Idle and terminal callbacks capture this object instead.  Sequential idle
    callbacks are distinct local allocation epochs; terminal cleanup only joins
    the most recently published one.

    ``TokenPathGraphCall`` waits for its idle-release task before invoking the
    terminal finalizers and retiring the context. Consequently no callback for
    an old gate can be published after that generation's terminal cleanup has
    completed. This engine-ordering guarantee, plus the same-session admission
    barrier, is what makes identity-keyed release safe even when a later
    context reuses the same protocol ``RequestKey``.
    """

    request: RequestKey
    current_flight: Optional[concurrent.futures.Future[None]] = field(
        default=None,
        repr=False,
    )


@dataclass
class _ActiveCancelInterface:
    hook: CancelHook
    members: Dict[int, tuple[str, str, Optional[int]]] = field(default_factory=dict)
    done: concurrent.futures.Future[None] = field(
        default_factory=concurrent.futures.Future,
        repr=False,
    )


@dataclass
class _EndpointCancelDrain:
    completion: concurrent.futures.Future[str] = field(
        default_factory=concurrent.futures.Future,
        repr=False,
    )


@dataclass(frozen=True)
class _DirectRouteInstall:
    """CanonicalRouteCache result without a cancellation control store."""

    endpoint: Endpoint
    cancelled: bool = False


class _DirectRouteInstaller:
    async def install_route(
        self, _request: RequestKey, _route: Any, candidate: Endpoint,
    ) -> _DirectRouteInstall:
        return _DirectRouteInstall(candidate)


class _ServiceRouteResolver:
    """Resolve one candidate and verify its token-path capability/boot id."""

    def __init__(self, role: "RoleImpl", local: Endpoint) -> None:
        self.role = role
        self.local = local
        self._verified_lock = threading.Lock()
        self._verification_cache: dict[
            tuple[str, str, str], concurrent.futures.Future[tuple[str, str]]
        ] = {}

    async def _probe_candidate(self, candidate: Endpoint) -> tuple[str, str]:
        raw = await self.role.http_server.send_request(
            host=candidate.ip,
            port=candidate.port,
            path=ROUTE_STATUS,
            json_data={},
            http_timeout=10.0,
            return_error=True,
            ipc_path=candidate.ipc_path or None,
        )
        if isinstance(raw, Mapping) and set(raw).issubset({"result", "error"}):
            if raw.get("error"):
                raise RuntimeError(str(raw["error"]))
            raw = raw.get("result")
        # A status probe is control-plane traffic and has an equivalent TCP
        # route.  Under a simultaneous first C4 delivery the local Rust IPC
        # client can very rarely return an empty/malformed reply while the
        # target remains healthy.  Retry only that malformed IPC response via
        # TCP; valid service errors, capability failures and boot mismatches
        # must continue to fail closed below.
        if not isinstance(raw, Mapping) and candidate.ipc_path:
            logger.warning(
                "malformed IPC status response from %s:%s; retrying over TCP",
                candidate.ip,
                candidate.port,
            )
            raw = await self.role.http_server.send_request(
                host=candidate.ip,
                port=candidate.port,
                path=ROUTE_STATUS,
                json_data={},
                http_timeout=10.0,
                return_error=True,
                ipc_path=None,
            )
            if isinstance(raw, Mapping) and set(raw).issubset({"result", "error"}):
                if raw.get("error"):
                    raise RuntimeError(str(raw["error"]))
                raw = raw.get("result")
        if not isinstance(raw, Mapping):
            raise RuntimeError(
                f"invalid status response from {candidate.ip}:{candidate.port}"
            )
        if PROTOCOL_VERSION not in tuple(raw.get("capabilities", ())):
            raise RuntimeError(
                f"role {candidate.role}@{candidate.ip}:{candidate.port} "
                f"does not support {PROTOCOL_VERSION}"
            )
        actual_boot = str(raw.get("boot_id") or "")
        if not actual_boot:
            raise RuntimeError(
                f"role {candidate.role}@{candidate.ip}:{candidate.port} "
                "did not advertise boot_id"
            )
        if candidate.boot_id and actual_boot != candidate.boot_id:
            raise BootIdMismatch(
                f"registered boot {candidate.boot_id!r} changed to "
                f"{actual_boot!r} for {candidate.role}@"
                f"{candidate.ip}:{candidate.port}"
            )
        return str(raw.get("instance_id") or candidate.instance_id), actual_boot

    async def _verify_candidate(self, candidate: Endpoint) -> Endpoint:
        """Verify each physical process incarnation once, across event loops."""
        if not candidate.boot_id:
            verified = await self._probe_candidate(candidate)
            return replace(
                candidate, instance_id=verified[0], boot_id=verified[1]
            )

        key = (candidate.role, candidate.instance_id, candidate.boot_id)
        with self._verified_lock:
            verification = self._verification_cache.get(key)
            owner = verification is None
            if owner:
                verification = concurrent.futures.Future()
                self._verification_cache[key] = verification
        assert verification is not None
        if not owner:
            verified = await asyncio.shield(asyncio.wrap_future(verification))
            return replace(
                candidate, instance_id=verified[0], boot_id=verified[1]
            )

        try:
            verified = await self._probe_candidate(candidate)
        except BaseException as exc:
            with self._verified_lock:
                if self._verification_cache.get(key) is verification:
                    self._verification_cache.pop(key, None)
            verification.set_exception(exc)
            try:
                verification.exception()
            except BaseException:
                pass
            raise

        with self._verified_lock:
            if self._verification_cache.get(key) is verification:
                for stale_key, stale_verification in tuple(
                    self._verification_cache.items()
                ):
                    same_instance = stale_key[:2] == key[:2]
                    if (
                        same_instance
                        and stale_key != key
                        and stale_verification.done()
                    ):
                        self._verification_cache.pop(stale_key, None)
        verification.set_result(verified)
        return replace(candidate, instance_id=verified[0], boot_id=verified[1])

    async def resolve_candidate(
        self, request: RequestKey, node_key: str, ordinal: int
    ) -> Endpoint:
        role_name = node_key.split(".", 1)[0]
        if role_name == self.role.name:
            return self.local
        from ..graph.graph_define import RoundRobinLoadBalance
        from ..graph.graph_parser import _lb_info_to_instance

        strategy = RoundRobinLoadBalance()
        for plan in self.role.plans.values():
            node = plan.interface_nodes.get(node_key)
            if node is not None:
                strategy = _lb_info_to_instance(getattr(node, "load_balance", None))
                break
        query = {role_name: {node_key: (strategy, ordinal + 1)}}
        registry = self.role.server_register
        structured_resolver = getattr(registry, "get_route_candidates", None)
        route_fn = structured_resolver or registry.get_route_path
        routes = await asyncio.to_thread(
            route_fn,
            request.session_id,
            query,
            True,
            {"session_id": request.session_id, "gc_id": request.gc_id},
            request_key=request,
        )
        candidates = routes.get(role_name, {}).get(node_key, ())
        if ordinal >= len(candidates):
            raise RuntimeError(f"no route candidate for {node_key}#{ordinal}")
        selected = candidates[ordinal]
        if structured_resolver is not None:
            endpoint = Endpoint(
                role=role_name,
                instance_id=str(selected.instance_id),
                boot_id=str(selected.boot_id or ""),
                ip=selected.ip,
                port=int(selected.port),
                ipc_path=selected.ipc_path or "",
                dp_idx=int(selected.dp_idx),
            )
        else:
            ip, port, dp_idx, ipc_path = selected
            endpoint = Endpoint(
                role=role_name,
                instance_id=f"{ip}:{port}",
                boot_id="",
                ip=ip,
                port=int(port),
                ipc_path=ipc_path or "",
                dp_idx=int(dp_idx),
            )
        return await self._verify_candidate(endpoint)


class _TensorMetaAdapter:
    tag = "omni.tensor-meta/v1"

    def can_encode(self, value: Any) -> bool:
        from omni_flow.data_flow.tensor_meta import TensorMeta

        return isinstance(value, TensorMeta)

    def encode(self, value: Any) -> Any:
        return value.to_dict()

    def decode(self, value: Any) -> Any:
        from omni_flow.data_flow.tensor_meta import TensorMeta

        return TensorMeta.from_json(value)


class _AllocationInfoAdapter:
    tag = "omni.allocation-info/v1"

    def can_encode(self, value: Any) -> bool:
        from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo

        return isinstance(value, AllocationInfo)

    def encode(self, value: Any) -> Any:
        return value.to_dict()

    def decode(self, value: Any) -> Any:
        from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo

        return AllocationInfo.from_json(value)


class NullMemoryManager:
    """CPU/test adapter with the complete resource-management surface."""

    def get_real_tensor(self, value: Any) -> Any:
        return value

    def release_tmp_cache(self, gc_id: str, session_id: str) -> bool:
        return True

    def session_global_params_lifecycle(self, **kwargs: Any) -> bool:
        return True

    def reassign_tmp_cache_refs(self, *args: Any, **kwargs: Any) -> None:
        return None

    def alloc_info_list_to_tensor_meta(self, *args: Any, **kwargs: Any) -> Any:
        return None

    def global_params_final_handle(self) -> None:
        return None


class RequestCountLimitLock:
    """Context-manager facade over the request-count limiter."""

    def __init__(
        self,
        backend: "RoleImpl",
        session_id: str,
        *,
        _lease: Optional[RequestCountLease] = None,
        _request_key: Optional[RequestKey] = None,
    ) -> None:
        self.backend = backend
        self.session_id = str(session_id)
        self.request_key = _request_key or RequestKey(
            self.session_id, f"legacy-request-limit:{uuid.uuid4().hex}"
        )
        backend.request_limiter.limit = backend.session_request_count_limit
        self._lease = _lease or backend.request_limiter.try_acquire(self.request_key)
        if self._lease is None:
            raise RuntimeError("session request count limit reached")

    def __enter__(self) -> "RequestCountLimitLock":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self._lease.release()
        return False


class RoleImpl(SessionLockManager):
    """Application-facing role implementation.

    Infrastructure objects are injectable to keep semantic tests deterministic.
    Production defaults still create the existing ZMQ server, memory-manager
    client and ``ServiceRegistry`` lazily, without importing the old control
    flow package.
    """

    def __init__(
        self,
        name: str,
        graph_path: str | Sequence[str],
        config: Optional[Dict[str, Any]] = None,
        *,
        global_config: Optional[Dict[str, Any]] = None,
        resource_config: Optional[Dict[str, Any]] = None,
        redis_host: str = "127.0.0.1",
        redis_port: int = 6379,
        redis_db: int = 0,
        redis_password: Optional[str] = None,
        dp_size: int = 1,
        only_master_serve: Optional[bool] = None,
        only_master_server: Optional[bool] = None,
        server_port: int = 0,
        server_register_query_interval: float = 0.1,
        master_addr: Optional[str] = None,
        master_port: Optional[int] = None,
        node_rank: int = 0,
        node_world_size: int = 1,
        node_num_accelerators: int = 0,
        engine: Optional[EngineProtocol] = None,
        engine_factory: Optional[Callable[..., EngineProtocol]] = None,
        transport: Any = None,
        service_registry: Any = None,
        memory_manager: Any = None,
        http_server: Any = None,
        capability_checker: Optional[Callable[[tuple[str, ...]], Any]] = None,
        _stub_forward_fns: Optional[Mapping[str, Callable[..., Any]]] = None,
        _compiled_plans: Optional[Mapping[str, CompiledGraph]] = None,
        _test_mode: bool = False,
        **kwargs: Any,
    ) -> None:
        if not _test_mode:
            apply_cpu_affinity_from_env(component=f"role:{name}")
        SessionLockManager.__init__(self)
        self.name = name
        self.graph_path = graph_path
        self.config = config or {}
        self.global_config = global_config or {}
        self.resource_config = resource_config or {}
        self._test_mode = _test_mode
        self._redis_host = redis_host
        self._redis_port = int(redis_port)
        self._redis_db = int(redis_db)
        self._redis_password = redis_password
        self._server_port = int(server_port)
        self.server_register_query_interval = server_register_query_interval
        self.master_addr = master_addr
        self.master_port = master_port
        self.node_rank = node_rank
        self.node_world_size = node_world_size
        self.node_num_accelerators = node_num_accelerators
        master_only = only_master_serve if only_master_serve is not None else only_master_server
        if master_only is None:
            master_only = dp_size == 1 or node_world_size == 1
        self.dp_size = (dp_size if node_rank == 0 else 0) if master_only else dp_size // node_world_size

        self.session_request_count_limit = -1
        self.request_limiter = RequestCountLimiter(-1)
        self._batching_managers: Dict[str, DynamicBatchingManager] = {}
        self._continue_batching_managers: Dict[str, ContinueBatchingManager] = {}
        self._batching_managers_lock = threading.Lock()
        self._preload_subscribers_lock = threading.RLock()
        self._preload_subscribed_by_gc: Dict[RequestKey, Set[tuple[Any, ...]]] = {}
        self._preload_subscriber_refs: Dict[tuple[Any, ...], int] = {}

        self.graph_parsers: Dict[str, Any] = {}
        self._name_to_gid: Dict[str, str] = {}
        self.plans: Dict[str, CompiledGraph] = dict(_compiled_plans or {})
        if not self.plans and not _test_mode:
            with contextlib.redirect_stdout(io.StringIO()):
                self.graph_parsers = assemble_graph_parsers(graph_path, role_label=name)
                self._name_to_gid = build_name_to_gid(self.graph_parsers)
                self.plans = {
                    gid: compile_graph(parser.structured_graph)
                    for gid, parser in self.graph_parsers.items()
                }
        self.plan = next(iter(self.plans.values()), None)
        if not self._name_to_gid:
            for gid, plan in self.plans.items():
                for node in plan.graph_call_nodes:
                    self._name_to_gid[node.rsplit(".", 1)[-1]] = gid

        # Cancellation discovery is request-scoped.  The interface table only
        # contains forwards that are executing right now; Redis entries may be
        # stale, so the HTTP handler always re-checks this table before calling
        # a business ``cancel_<interface>`` hook.
        self._active_cancel_interfaces: Dict[
            tuple[RequestKey, str], _ActiveCancelInterface
        ] = {}
        self._active_cancel_lock = threading.RLock()
        self._next_cancel_interface_token = 0
        self._cancel_hooks: Dict[str, Optional[CancelHook]] = {}
        self._cancel_hook_invoker = CancelHookInvoker()

        self._forward_fns: Dict[str, Callable[..., Any]] = {}
        self._collect_self_methods_as_forward()
        self._forward_fns.update(_stub_forward_fns or {})
        self.transport = transport
        self.server_register = service_registry
        self._activation_cancel_probe = ActivationCancelProbe(
            self._read_cancel_tombstone,
            active_cache_ms=float(os.environ.get(
                "OMNI_FLOW_CANCEL_PROBE_ACTIVE_CACHE_MS", "20"
            )),
        )
        self.memory_manager = memory_manager or NullMemoryManager()
        self._configure_global_parameter_capabilities()
        self.http_server = http_server
        self._capability_checker = capability_checker
        self._capabilities_verified = False
        self._engine_factory = engine_factory
        self._engines: Dict[str, EngineProtocol] = {}
        self._engine_lock = threading.RLock()
        if engine is not None:
            if len(self.plans) > 1:
                raise ValueError("one injected engine cannot serve multiple compiled plans")
            self._engines[next(iter(self.plans), "default")] = engine

        self.ip: Optional[str] = None
        self.port: Optional[int] = None
        self.instance_id: Optional[str] = None
        self.boot_id = uuid.uuid4().hex
        self._media_store: Optional[MediaBlobStore] = None
        self._media_staging_enabled = False
        self._started = False
        self._status = "initializing"
        self._start_error: Optional[str] = None
        self._http_server_started_in_init = False
        self._constructor_routes_registered = False
        self._active_handles: Dict[RequestKey, GraphCallHandle] = {}
        self._active_graph_calls: Dict[RequestKey, _GraphCallControl] = {}
        self._cancel_tasks: Set[asyncio.Task] = set()
        self._endpoint_cancel_drains: Dict[
            tuple[str, RequestKey, str], _EndpointCancelDrain
        ] = {}
        self._endpoint_cancel_drain_lock = threading.RLock()
        self._request_gids: Dict[RequestKey, str] = {}
        self._active_lock = threading.RLock()
        self._local_cancel_fences: Dict[RequestKey, tuple[str, float]] = {}
        self._resource_cleanup_flights: Dict[
            _RequestResourceReleaseGate, concurrent.futures.Future[None]
        ] = {}
        self._request_resource_release_flights: Dict[
            _RequestResourceReleaseGate, concurrent.futures.Future[None]
        ] = {}
        # Compatibility only for lightweight subclasses/tests which call the
        # private release helpers directly. Production graph contexts always
        # capture an explicit generation-scoped gate.
        self._legacy_request_resource_release_gates: Dict[
            RequestKey, _RequestResourceReleaseGate
        ] = {}
        self._request_resource_release_executor: Optional[
            concurrent.futures.ThreadPoolExecutor
        ] = None
        # Shutdown is a process/Role transition, not an event-loop Task. A
        # loop-neutral flight lets concurrent callers on any loop join the
        # same attempt and permits a later retry after a failed attempt.
        self._shutdown_flight: Optional[
            concurrent.futures.Future[None]
        ] = None
        # Lightweight/test-mode roles historically accept calls without an
        # explicit start(); production roles open this gate only after their
        # infrastructure is ready.
        self._accepting_graph_work = bool(_test_mode)
        self._graph_admissions = 0
        self._graph_admissions_drained: concurrent.futures.Future[None] = (
            concurrent.futures.Future()
        )
        self._graph_admissions_drained.set_result(None)
        self._bootstrap_transport: Any = None
        self._inbound_materialization_transport: Any = None
        self._transport_register_handlers: Optional[Callable[..., Any]] = None
        # One graph yield may feed several logical input groups on the same
        # target node.  Keep those deliveries independent while sharing the
        # receive-side materialization of an identical tensor payload.  The
        # entries are request-owned and are discarded before tmp-buffer GC.
        self._inbound_tensor_copy_flights: Dict[
            tuple[RequestKey, tuple[Any, ...]], asyncio.Future
        ] = {}
        self._inbound_resource_lock = threading.Lock()
        self._inbound_media_leases: Dict[RequestKey, list[Any]] = {}
        self._timeline = setup_timeline(self.name, self.config, self.global_config)
        function_tracing.setup(self.name)

        if not _test_mode:
            os.environ["__OMNI_FLOW_ROLE__"] = name
            os.environ.setdefault("__OMNI_FLOW_REDIS_HOST__", redis_host)
            os.environ.setdefault("__OMNI_FLOW_REDIS_PORT__", str(redis_port))
            os.environ.setdefault("__OMNI_FLOW_REDIS_DB__", str(redis_db))
            self._build_default_server_and_memory()

    # ------------------------------------------------------------------
    # Environment construction
    # ------------------------------------------------------------------

    @staticmethod
    def _env_kwargs() -> Dict[str, Any]:
        def get(name: str, default: Optional[str] = None) -> Optional[str]:
            value = os.environ.get(name)
            return value if value not in (None, "") else default

        role = get("OMNI_FLOW_ROLE")
        if not role:
            raise ValueError("OMNI_FLOW_ROLE is required")
        paths = [item for item in (get("OMNI_FLOW_GRAPH_PATH", "") or "").split(";") if item]
        graph_path: Any = paths if len(paths) > 1 else (paths[0] if paths else "")
        config = global_config = resource_config = None
        config_path = get("OMNI_FLOW_CONFIG_PATH")
        if config_path and os.path.exists(config_path):
            from omni_flow.utils.config_utils import replace_yaml_with_envs
            from omni_flow.deploy.launch.launch import _resolve_role_config_with_extends

            global_config = replace_yaml_with_envs(input_path=config_path)
            config = _resolve_role_config_with_extends(role, global_config)
        resource_path = get("OMNI_FLOW_RESOURCE_PATH")
        if resource_path and os.path.exists(resource_path):
            from omni_flow.deploy.launch.config import parse_resource_config

            resource_config = parse_resource_config(resource_path)

        def integer(name: str, default: int) -> int:
            try:
                return int(get(name, str(default)) or default)
            except (TypeError, ValueError):
                return default

        master_port = get("OMNI_FLOW_MASTER_PORT")
        return {
            "name": role,
            "graph_path": graph_path,
            "config": config,
            "global_config": global_config,
            "resource_config": resource_config,
            "redis_host": get("OMNI_FLOW_REDIS_HOST", "127.0.0.1"),
            "redis_port": integer("OMNI_FLOW_REDIS_PORT", 6379),
            "redis_db": integer("OMNI_FLOW_REDIS_DB", 0),
            "redis_password": get("OMNI_FLOW_REDIS_PASSWORD"),
            "master_addr": get("OMNI_FLOW_MASTER_ADDR"),
            "master_port": int(master_port) if master_port else None,
            "node_rank": integer("OMNI_FLOW_NODE_RANK", 0),
            "node_world_size": integer("OMNI_FLOW_NODE_WORLD_SIZE", 1),
            "node_num_accelerators": integer("OMNI_FLOW_NODE_NUM_ACCELERATORS", 0),
        }

    @classmethod
    def fill_from_env(cls, **kwargs: Any) -> Dict[str, Any]:
        filled = cls._env_kwargs()
        for key, value in kwargs.items():
            if value is not None or key not in filled:
                filled[key] = value
        return filled

    @classmethod
    def from_env(cls, **overrides: Any) -> "RoleImpl":
        values = cls._env_kwargs()
        values.update(overrides)
        return cls(**values)

    # ------------------------------------------------------------------
    # Infrastructure lifecycle
    # ------------------------------------------------------------------

    def _build_default_server_and_memory(self) -> None:
        """Build the old constructor-time server/MM substrate exactly once."""

        if self.http_server is None:
            from omni_flow.utils.zmq_server import ZmqServer

            self.http_server = ZmqServer(host="0.0.0.0", port=self._server_port, role_name=self.name)
            self._register_constructor_routes()
            self._constructor_routes_registered = True
            self.http_server.start()
            self._http_server_started_in_init = True
            self.ip = ZmqServer.get_local_ip()
            self.port = self.http_server.get_actual_port()
            self.instance_id = f"{self.ip}:{self.port}"
            os.environ["__OMNI_FLOW_INSTANCE_ID__"] = self.instance_id
        elif self.ip is None and getattr(self.http_server, "_running", False):
            # An injected already-running server retains ownership while still
            # exposing the same constructor-time identity to business roles.
            get_local_ip = getattr(type(self.http_server), "get_local_ip", None)
            self.ip = get_local_ip() if get_local_ip is not None else "0.0.0.0"
            self.port = self.http_server.get_actual_port()
            self.instance_id = f"{self.ip}:{self.port}"
            os.environ["__OMNI_FLOW_INSTANCE_ID__"] = self.instance_id
        if isinstance(self.memory_manager, NullMemoryManager):
            try:
                from omni_flow.data_flow.memory_manager_client import MemoryManagerClient

                self.memory_manager = MemoryManagerClient(http_server=self.http_server)
                self._configure_global_parameter_capabilities()
            except Exception:
                logger.exception("memory manager unavailable for role %s; using CPU adapter", self.name)

    def _build_default_infrastructure(self) -> None:
        self._build_default_server_and_memory()
        if self.server_register is None:
            from ..discovery.register import ServiceRegistry

            mm_port = getattr(self.memory_manager, "_mm_port", None)
            mm_ipc_path = getattr(self.memory_manager, "_mm_ipc_path", None)
            self.server_register = ServiceRegistry(
                role_name=self.name,
                ip=self.ip or "0.0.0.0",
                port=self.port or 0,
                dp_size=self.dp_size,
                node_world_size=self.node_world_size,
                node_rank=self.node_rank,
                redis_host=self._redis_host,
                redis_port=self._redis_port,
                redis_db=self._redis_db,
                redis_password=self._redis_password,
                heartbeat_interval=0.02,
                query_interval=self.server_register_query_interval,
                ipc_path=getattr(self.http_server, "ipc_path", None),
                memory_manager_port=mm_port,
                memory_manager_ipc_path=mm_ipc_path,
                boot_id=self.boot_id,
            )
        if self.transport is None:
            local = Endpoint(
                role=self.name,
                instance_id=self.instance_id or f"{self.name}:local",
                boot_id=self.boot_id,
                ip=self.ip or "",
                port=self.port or 0,
                ipc_path=getattr(self.http_server, "ipc_path", "") or "",
            )
            route_cache = CanonicalRouteCache(
                _ServiceRouteResolver(self, local), _DirectRouteInstaller()
            )
            self.transport = ZmqTransport(
                self.http_server,
                local_endpoint=local,
                route_cache=route_cache,
                codec=TransportWireCodec(adapters=(
                    _TensorMetaAdapter(), _AllocationInfoAdapter(),
                )),
                send_timeout=float(
                    os.environ.get("__OMNI_FLOW_SEND_TIMEOUT__", "600")
                ),
                memory_manager=self.memory_manager,
            )

    def _build_media_store(self) -> None:
        if self._media_store is not None:
            return
        config = self.config.get("attachments") or {}
        if not isinstance(config, Mapping):
            raise TypeError("role attachments config must be a mapping")
        self._media_staging_enabled = bool(config.get("enabled", False))
        capacity_gb = float(config.get("capacity_gb", 2.0))
        self._media_store = MediaBlobStore(
            owner_boot_id=self.boot_id,
            owner_host=self.ip or "127.0.0.1",
            root=config.get("root"),
            capacity_bytes=int(capacity_gb * 1024**3),
            fetch_host=str(config.get("fetch_host", "0.0.0.0")),
            fetch_port=int(config.get("fetch_port", 0)),
        )

    def _close_media_store(self) -> None:
        store = self._media_store
        if store is None:
            return
        self._media_store = None
        with contextlib.suppress(Exception):
            store.close()

    def _register_constructor_routes(self) -> None:
        """Register the old constructor-time Role routes before server.start."""

        if self.http_server is None or not hasattr(self.http_server, "register_route"):
            return
        for path, handler in (
            (ROUTE_STATUS, self._handle_status),
            (ROUTE_TIMELINE_DUMP, self._handle_timeline_dump),
            (ROUTE_TIMELINE_CTRL, self._handle_timeline_ctrl),
            (ROUTE_TIMELINE_REQUEST_TRACE, self._handle_timeline_request_trace),
            (ROUTE_CANCEL_GRAPH_CALL, self._handle_cancel_graph_call),
        ):
            try:
                # Match the baseline routing split: status/timeline/cancel are
                # lightweight control-plane routes and must stay on the IO
                # loop.  Putting them on the role worker loop lets a long DiT
                # or LLM forward head-of-line block route discovery and
                # cancellation for unrelated sessions.
                self.http_server.register_route(
                    path, handler, run_in_worker=False
                )
            except TypeError:
                self.http_server.register_route(path, handler)
        self._add_http_route_path(self.http_server)

    def _register_framework_routes(self) -> None:
        if self.http_server is None or not hasattr(self.http_server, "register_route"):
            return
        if not self._constructor_routes_registered:
            self._register_constructor_routes()
        if self.transport is not None and hasattr(self.transport, "register_routes"):
            self.transport.register_routes()

    def start(self) -> None:
        if self._started:
            return
        if self._test_mode:
            with self._active_lock:
                self._shutdown_flight = None
                self._accepting_graph_work = True
            self._started = True
            self._status = "ready"
            return
        try:
            self._build_default_infrastructure()
            self._build_media_store()
            self._install_process_dispatcher()
            self._install_inbound_materialization_handler()
            self._register_framework_routes()
            if self._capability_checker is not None:
                result = self._capability_checker(tuple(DEFAULT_CAPABILITIES))
                if inspect.isawaitable(result):
                    raise RuntimeError("async capability checker cannot be used by synchronous start()")
                if result is False:
                    raise RuntimeError(f"cluster does not support {PROTOCOL_VERSION}")
                self._capabilities_verified = True
            if (
                self.http_server is not None
                and hasattr(self.http_server, "start")
                and not getattr(self.http_server, "_running", False)
            ):
                self.http_server.start()
            if self.server_register is not None and hasattr(self.server_register, "start"):
                self.server_register.start()
            self._start_session_job_cleaner()
            self.memory_manager.global_params_final_handle()
            with self._active_lock:
                self._shutdown_flight = None
                self._accepting_graph_work = True
            self._started = True
            self._status = "ready"
        except Exception as exc:
            self._close_media_store()
            self._status = "failed"
            self._start_error = str(exc)
            raise

    def stop(self) -> None:
        if not self._started:
            return
        if self._status == "stopped":
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "Role.stop() cannot run inside an event loop; "
                "use 'await Role.stop_async()'"
            )
        worker_loop = getattr(self.http_server, "worker_loop", None)
        if worker_loop is not None and worker_loop.is_running():
            future = asyncio.run_coroutine_threadsafe(
                self.stop_async(), worker_loop
            )
            try:
                future.result(timeout=10.0)
            except concurrent.futures.TimeoutError:
                future.cancel()
                raise RuntimeError(
                    "control-flow engine shutdown timed out"
                ) from None
            return
        asyncio.run(self.stop_async())

    async def stop_async(self) -> None:
        """Join one retryable Role-wide shutdown transaction."""

        if not self._started:
            return
        if self._status == "stopped":
            return
        flight, owner = self._claim_shutdown_flight()
        if owner:
            asyncio.create_task(
                self._run_shutdown_attempt(flight),
                name=f"role-shutdown:{self.name}",
            )
        await asyncio.shield(asyncio.wrap_future(flight))

    def _claim_shutdown_flight(
        self,
    ) -> tuple[concurrent.futures.Future[None], bool]:
        """Linearize every sync/async stop caller on one retryable attempt."""

        with self._active_lock:
            flight = self._shutdown_flight
            retry = False
            if flight is not None and flight.done():
                try:
                    flight.result()
                except BaseException:
                    retry = True
                else:
                    return flight, False
            if flight is None or retry:
                flight = concurrent.futures.Future()
                self._shutdown_flight = flight
                self._accepting_graph_work = False
                self._status = "stopping"
                return flight, True
            return flight, False

    def _begin_graph_admission(self) -> None:
        """Enter graph-producing work unless Role shutdown has claimed it."""

        with self._active_lock:
            if not self._accepting_graph_work:
                raise RuntimeError(
                    f"role {self.name!r} is not accepting graph work"
                )
            if self._graph_admissions == 0:
                self._graph_admissions_drained = concurrent.futures.Future()
            self._graph_admissions += 1

    def _end_graph_admission(self) -> None:
        with self._active_lock:
            if self._graph_admissions <= 0:
                raise RuntimeError("graph admission count underflow")
            self._graph_admissions -= 1
            if self._graph_admissions == 0:
                self._graph_admissions_drained.set_result(None)

    async def _run_shutdown_attempt(
        self,
        flight: concurrent.futures.Future[None],
    ) -> None:
        try:
            await self._stop_async_body()
        except BaseException as exc:
            self._status = "failed"
            flight.set_exception(exc)
        else:
            flight.set_result(None)

    async def _stop_async_body(self) -> None:
        """Own one complete engine/resource/backend/infrastructure drain."""

        with self._active_lock:
            admissions_drained = self._graph_admissions_drained
        await asyncio.shield(asyncio.wrap_future(admissions_drained))
        # In-flight admissions may still need discovery/registration services
        # to publish or roll back. Stop those dependencies only after the
        # admission barrier has drained.
        self._stop_discovery()
        with self._engine_lock:
            engines = tuple(dict.fromkeys(self._engines.values()))
        try:
            await asyncio.gather(*(
                close()
                for engine in engines
                if (close := getattr(engine, "close", None)) is not None
            ))
        except Exception:
            logger.exception("control-flow engine shutdown failed")
            raise
        await self._drain_request_resource_release_flights()
        await self._close_batching_managers()
        # Backend-owned workers may depend on the MemoryManager/HTTP transport,
        # but must not be stopped while a ControlFlowEngine can still submit
        # work to them. This hook is therefore after graph drain and request
        # resource release, yet before infrastructure teardown.
        self._stop_backend_before_infrastructure()
        self._stop_infrastructure()

    async def _drain_request_resource_release_flights(self) -> None:
        """Drain physical resource releases through loop-neutral flights."""

        with self._active_lock:
            sessions = {
                gate.request.session_id
                for gate in self._request_resource_release_flights
            }
        for session_id in sessions:
            await self._await_session_request_resource_release_flights(session_id)
        with self._active_lock:
            executor = self._request_resource_release_executor
            self._request_resource_release_executor = None
        if executor is not None:
            executor.shutdown(wait=True)

    async def _close_batching_managers(self) -> None:
        managers = tuple(self._batching_managers.values()) + tuple(
            self._continue_batching_managers.values()
        )
        if managers:
            await asyncio.gather(*(manager.close() for manager in managers))
        self._batching_managers.clear()
        self._continue_batching_managers.clear()

    def _stop_backend_before_infrastructure(self) -> None:
        """Stop role-specific workers after graph drain and before MM teardown.

        The default Role owns no extra backend runtime.  Implementations with
        private process/thread pools can override this synchronous hook; it is
        invoked by the shared shutdown transaction at this lifecycle boundary.
        """

        return None

    def _stop_discovery(self) -> None:
        if self.server_register is not None and hasattr(self.server_register, "stop"):
            try:
                self.server_register.stop()
            except Exception:
                logger.exception("failed to stop %r", self.server_register)

    def _stop_infrastructure(self) -> None:
        self._close_media_store()
        try:
            stop_memory_manager = getattr(self.memory_manager, "stop", None)
            if stop_memory_manager is not None:
                stop_memory_manager()
        except Exception:
            logger.exception("memory manager stop failed")
        if self.http_server is not None and hasattr(self.http_server, "stop"):
            try:
                self.http_server.stop()
            except Exception:
                logger.exception("failed to stop %r", self.http_server)
        self._stop_session_job_cleaner()
        self._started = False
        self._status = "stopped"

    def is_alive(self) -> bool:
        # Preserve the old actor-health contract during construction: launch
        # monitors must not treat the pre-start window as a dead role.
        if not self._started:
            return True
        server = self.http_server
        if server is not None and getattr(server, "_running", False):
            for attribute in ("_tcp_thread", "_ipc_thread", "_worker_thread"):
                thread = getattr(server, attribute, None)
                if thread is not None and not thread.is_alive():
                    logger.error(
                        "role %s is unhealthy: server thread %s stopped",
                        self.name,
                        attribute,
                    )
                    return False
        cleaner = getattr(self, "session_job_cleaner_thread", None)
        cleaner_stop = getattr(self, "session_job_cleaner_stop_event", None)
        if (
            cleaner is not None
            and cleaner_stop is not None
            and not cleaner_stop.is_set()
            and not cleaner.is_alive()
        ):
            logger.error("role %s is unhealthy: session cleaner stopped", self.name)
            return False
        return True

    async def _handle_status(self, request: Any) -> Dict[str, Any]:
        return {
            "status": self._status,
            "role": self.name,
            "instance_id": self.instance_id,
            "boot_id": self.boot_id,
            "protocol_version": PROTOCOL_VERSION,
            "capabilities": list(DEFAULT_CAPABILITIES),
            "error": self._start_error,
        }

    async def _handle_timeline_dump(self, request: Any) -> Dict[str, Any]:
        from ..timeline import collector

        value: Dict[str, Any] = {}
        if hasattr(request, "json"):
            raw = await request.json()
            value = raw if isinstance(raw, dict) else {}
        return collector.handle_dump(self._timeline, self.name, self.instance_id, value)

    async def _handle_timeline_ctrl(self, request: Any) -> Dict[str, Any]:
        from ..timeline import collector

        value = await request.json() if hasattr(request, "json") else {}
        return collector.handle_ctrl(
            self._timeline, self.name, self.instance_id,
            value if isinstance(value, dict) else {},
        )

    async def _handle_timeline_request_trace(self, zmq_req) -> Dict[str, Any]:
        """按 trace_id 返回本角色保留的请求级原始 timeline。"""
        try:
            body = await zmq_req.json()
        except Exception:
            body = {}
        trace_id = str((body or {}).get("trace_id", "")).strip()
        include_spans = bool((body or {}).get("include_spans"))
        if not trace_id:
            if not include_spans:
                return {
                    "success": True,
                    "role": self.name,
                    "instance_id": self.instance_id,
                    "traces": self._timeline.request_trace_summaries(),
                }
            # 多请求指标页需要分别还原每条 trace 的原始 span；在本地有界
            # 缓存中一次性取快照，避免 collector 针对每个 trace 重复广播。
            traces = []
            for summary in self._timeline.request_trace_summaries():
                trace = self._timeline.request_trace(str(summary["trace_id"]))
                if trace is not None:
                    traces.append(trace)
            return {
                "success": True,
                "role": self.name,
                "instance_id": self.instance_id,
                "traces": traces,
            }
        trace = self._timeline.request_trace(trace_id)
        return {
            "success": True,
            "role": self.name,
            "instance_id": self.instance_id,
            "trace": trace,
        }


    def _add_http_route_path(self, http_server: Any) -> None:
        """Subclass hook retained for role-specific internal routes."""

    # ------------------------------------------------------------------
    # Graph execution
    # ------------------------------------------------------------------

    def _gid_for_name(self, name: str) -> str:
        if name in self._name_to_gid:
            return self._name_to_gid[name]
        if len(self.plans) == 1:
            return next(iter(self.plans))
        raise KeyError(f"unknown graph_call {name!r}")

    def _install_process_dispatcher(self) -> None:
        """Install one graph-selecting bootstrap callback for this process."""

        transport = self.transport
        if transport is None or self._bootstrap_transport is transport:
            return
        install = getattr(transport, "set_bootstrap", None)
        if install is None:
            raise TypeError("Role transport must expose set_bootstrap")
        install(self._bootstrap_remote_handler)
        self._bootstrap_transport = transport

    def _install_inbound_materialization_handler(self) -> None:
        """Materialize remote payload resources before engine delivery.

        Remote bootstrap has already completed when handlers are registered.
        Decorating the data handler here therefore preserves token-path
        ordering while reusing the old MemoryManager operation without putting
        data-plane rules into the token-path engine.
        """

        transport = self.transport
        if (
            transport is None
            or transport is self._inbound_materialization_transport
            or not isinstance(transport, ZmqTransport)
        ):
            return
        register = getattr(transport, "register_handlers", None)
        if register is None:
            return

        def register_with_materialization(
            request: RequestKey,
            node_key: str,
            handlers: HandlerSet,
            *,
            loop: Optional[asyncio.AbstractEventLoop] = None,
        ) -> Any:
            on_data = handlers.on_data
            if on_data is not None:
                async def materialized_data(event: DataEvent) -> Any:
                    trace_token = None
                    request_meta = event.user_meta.get("_request_meta", {})
                    trace_id = (
                        str(request_meta.get("function_trace_id", ""))
                        if isinstance(request_meta, Mapping)
                        else ""
                    )
                    if trace_id:
                        function_tracing.start(trace_id, request_key=event.request)
                        trace_token = function_tracing.bind_context(
                            trace_id, request_key=event.request
                        )
                    try:
                        has_media = contains_media_uri(event.payload)
                        if self._inbound_tensor_copy_may_allocate(event) or has_media:
                            mark_resource = handlers.on_resource_activity
                            if mark_resource is not None:
                                marked = mark_resource()
                                if inspect.isawaitable(marked):
                                    await marked
                            # ``_inbound_delivery_started`` has already waited
                            # for the preceding idle release.  A materialization
                            # below therefore begins a new Role-owned resource epoch.
                            self._mark_request_resource_activity(event.request)
                        if has_media:
                            event = await self._localize_inbound_media(event)
                        copied = await self._copy_inbound_tensor_meta(event)
                        result = on_data(copied)
                        return (
                            await result if inspect.isawaitable(result) else result
                        )
                    finally:
                        if trace_token is not None:
                            function_tracing.reset_context(trace_token)

                handlers = replace(handlers, on_data=materialized_data)
            return register(request, node_key, handlers, loop=loop)

        self._transport_register_handlers = register
        transport.register_handlers = register_with_materialization
        self._inbound_materialization_transport = transport

    async def _localize_inbound_media(self, event: DataEvent) -> DataEvent:
        localized, lease = await self._localize_media_inputs(event.payload)
        if lease is None:
            return replace(event, payload=localized)
        try:
            with self._inbound_resource_lock:
                self._inbound_media_leases.setdefault(event.request, []).append(lease)
        except BaseException:
            lease.release()
            raise
        return replace(event, payload=localized)

    @staticmethod
    def _inbound_tensor_payload(event: DataEvent) -> Dict[str, list[Any]]:
        """Return remote TensorMeta fields that may acquire local MM state."""

        if not isinstance(event, DataEvent) or not event.payload:
            return {}
        from omni_flow.data_flow.tensor_meta import TensorMeta

        return {
            key: value
            for key, value in event.payload.items()
            if isinstance(value, list)
            and value
            and all(isinstance(item, TensorMeta) for item in value)
        }

    @classmethod
    def _inbound_tensor_copy_may_allocate(cls, event: DataEvent) -> bool:
        """Whether receive-side conversion may allocate or add an MM ref."""

        return any(
            item.value is None or item.is_tensor
            for values in cls._inbound_tensor_payload(event).values()
            for item in values
        )

    async def _copy_inbound_tensor_meta(self, event: DataEvent) -> DataEvent:
        """Copy only remote ``TensorMeta`` fields into local allocations.

        Local ZMQ dispatch deliberately keeps ``AllocationInfo`` objects
        intact, while remote delivery decodes wire values as ``TensorMeta``.
        The shared handler decorator must therefore select by item type, not
        merely by the outer list shape.
        """

        tensor_payload = self._inbound_tensor_payload(event)
        if not tensor_payload:
            return event
        copy_output = getattr(self.memory_manager, "copy_output_to_input", None)
        if copy_output is None:
            return event

        # ``contextvars`` do not propagate through ``run_in_executor``.  Keep
        # the migrated receive-side trace request scoped by explicitly binding
        # the already-active event context in the MM/RDMA worker thread.
        trace_meta = function_tracing.current_metadata()
        graph_id = (
            next(iter(self.plans))
            if len(self.plans) == 1
            else self.transport.handlers.graph_id(event.request)
        )
        raw_device_map = self.plans[graph_id].input_devices(
            event.target_node, event.group_id
        )
        target_residencies = {
            raw_name: raw_device_map.get(raw_name, "cpu")
            for raw_name in tensor_payload
        }

        # A model output can be referenced by more than one logical route
        # (for example, alternative join facets).  ZMQ still delivers one
        # event per route, but copying the same source allocation once per
        # event adds MM round trips and duplicate refs without changing
        # ownership: all copies belong to the same RequestKey.  Reuse only
        # address-backed tensors; inline tensor values must retain their
        # ordinary reconstruction semantics.
        reusable_payload = {
            name: items
            for name, items in tensor_payload.items()
            if all(item.value is None and item.is_tensor for item in items)
        }
        local_payload = {
            name: items
            for name, items in tensor_payload.items()
            if name not in reusable_payload
        }
        copy_identity = (
            self._inbound_tensor_copy_identity(
                event.event_id, reusable_payload, target_residencies
            )
            if reusable_payload
            else None
        )
        flight_key = (
            (event.request, copy_identity) if copy_identity is not None else None
        )

        def copy(payload_to_copy) -> Any:
            worker_token = None
            if trace_meta:
                function_tracing.attach_current_thread()
                worker_token = function_tracing.bind_context(
                    trace_meta["trace_id"], request_key=event.request
                )
            try:
                return copy_output(
                    event.request.gc_id,
                    event.request.session_id,
                    payload_to_copy,
                    target_residencies={
                        name: target_residencies[name]
                        for name in payload_to_copy
                    },
                )
            finally:
                if worker_token is not None:
                    function_tracing.reset_context(worker_token)

        with self._inbound_resource_lock:
            flight = (
                self._inbound_tensor_copy_flights.get(flight_key)
                if flight_key is not None
                else None
            )
            owns_flight = flight is None
            if owns_flight and flight_key is not None:
                # The shared materialization must not belong to the first
                # delivery coroutine.  Transport cancellation can cancel that
                # caller while ``copy_output_to_input`` is still running in an
                # executor thread; a caller-owned Future would then remain
                # pending forever and strand every duplicate route behind it.
                flight = asyncio.create_task(
                    # Preserve the source fast path: the owner materializes
                    # reusable and inline fields in one top-level
                    # copy_output_to_input call. A duplicate waiter reuses only
                    # the reusable subset and copies its inline fields itself.
                    asyncio.to_thread(copy, tensor_payload),
                    name=f"inbound-tensor-copy:{event.request.gc_id}",
                )
                self._inbound_tensor_copy_flights[flight_key] = flight

                def discard_failed(done: asyncio.Task) -> None:
                    if not done.cancelled() and done.exception() is None:
                        return
                    with self._inbound_resource_lock:
                        if self._inbound_tensor_copy_flights.get(flight_key) is done:
                            self._inbound_tensor_copy_flights.pop(flight_key, None)

                flight.add_done_callback(discard_failed)

        primary_task = flight
        if primary_task is None:
            primary_task = asyncio.create_task(
                asyncio.to_thread(copy, tensor_payload),
                name=f"inbound-inline-copy:{event.request.gc_id}",
            )
        local_task = (
            asyncio.create_task(
                asyncio.to_thread(copy, local_payload),
                name=f"inbound-inline-copy:{event.request.gc_id}",
            )
            if flight is not None and not owns_flight and local_payload
            else None
        )
        tasks = [task for task in (primary_task, local_task) if task is not None]
        collection = asyncio.gather(*tasks, return_exceptions=True)
        results = await _await_owned_task(collection)
        try:
            primary_result = results[0]
            if isinstance(primary_result, BaseException):
                raise primary_result
            converted: Dict[str, Any]
            if flight is None or owns_flight:
                converted = dict(primary_result)
            else:
                converted = {
                    name: primary_result[name] for name in reusable_payload
                }
            if local_task is not None:
                value = results[1]
                if isinstance(value, BaseException):
                    raise value
                converted.update(value)

            payload = dict(event.payload)
            payload.update(converted)
            return replace(event, payload=payload)
        except Exception as exc:
            # DESIGN specifies the migrated operation but no stricter failure
            # policy, so retain the old compatibility behavior: log and pass
            # the decoded payload through for the downstream error surface.
            logger.warning(
                "role %s copy_output_to_input failed; passing payload through",
                self.name,
                exc_info=True,
            )
            return event

    @staticmethod
    def _inbound_tensor_copy_identity(
        event_id: str,
        tensor_payload: Mapping[str, list[Any]],
        target_residencies: Mapping[str, str],
    ) -> tuple[Any, ...]:
        """Identify one address-backed receive materialization.

        Producer occurrence, field names and target residency are part of the
        identity because the MemoryManager records them in its request-owned
        allocation contract. Source addresses and transfer/replica metadata
        distinguish slices even when shape and dtype match.
        """

        fields = [event_id]
        for name in sorted(tensor_payload):
            items = tensor_payload[name]
            fields.append((
                name,
                target_residencies.get(name, "cpu"),
                tuple((
                    tuple(item.shape),
                    str(item.dtype),
                    str(item.device),
                    item.source_ip,
                    item.source_ptr,
                    item.transfer_session_id,
                    (
                        tuple(item.source_transfer_chunk_lengths)
                        if item.source_transfer_chunk_lengths is not None
                        else None
                    ),
                    item.replica_group,
                    item.replica_index,
                ) for item in items),
            ))
        return tuple(fields)

    async def _bootstrap_remote_handler(
        self,
        request: RequestKey,
        node_key: str,
        graph_id: str,
        origin: object | None,
    ) -> None:
        plan = self.plans.get(graph_id)
        if plan is None:
            raise KeyError(f"unknown graph_id {graph_id!r}")
        if node_key not in plan.nodes:
            raise KeyError(
                f"target node {node_key!r} is not in graph {graph_id!r}"
            )
        if node_key.split(".", 1)[0] != self.name:
            raise ValueError(
                f"target node {node_key!r} is not owned by role {self.name!r}"
            )
        self._begin_graph_admission()
        try:
            await self._bootstrap_remote_handler_admitted(
                request, node_key, graph_id, origin
            )
        finally:
            self._end_graph_admission()

    async def _bootstrap_remote_handler_admitted(
        self,
        request: RequestKey,
        node_key: str,
        graph_id: str,
        origin: object | None,
    ) -> None:
        """Select one immutable graph engine and delegate remote attach."""

        engine = self._engine_for(graph_id)
        bootstrap = getattr(engine, "bootstrap_remote_handler", None)
        if bootstrap is None:
            raise TypeError("graph engine does not support remote bootstrap")
        lifecycle = self._session_global_params_lifecycle(
            request=request,
            param_names=sorted(self._bound_global_param_names()),
            subscribers=(),
        )
        release_gate = _RequestResourceReleaseGate(request)
        entered = False
        cleanup_task: Optional[asyncio.Task] = None

        async def cleanup_body() -> None:
            errors: list[BaseException] = []
            if entered:
                try:
                    await lifecycle.__aexit__(None, None, None)
                except BaseException as exc:
                    errors.append(exc)
            try:
                await self._release_terminal_resources(
                    request, release_gate=release_gate
                )
            except BaseException as exc:
                errors.append(exc)
            if errors:
                raise RuntimeError("; ".join(
                    str(item) or type(item).__name__ for item in errors
                ))

        async def cleanup_once() -> None:
            nonlocal cleanup_task
            if cleanup_task is None:
                cleanup_task = asyncio.create_task(
                    cleanup_body(),
                    name=f"remote-role-resource-finalizer:{request.gc_id}",
                )
            await asyncio.shield(cleanup_task)

        try:
            await self._await_session_request_resource_release_flights(
                request.session_id
            )
            await lifecycle.__aenter__()
            entered = True
            await bootstrap(
                request,
                node_key,
                graph_id,
                origin,
                idle_resource_releaser=lambda: self._release_idle_request_resources_async(
                    request, release_gate=release_gate
                ),
                pre_finish_finalizers=(cleanup_once,),
            )
        except BaseException as original:
            try:
                await cleanup_once()
            except BaseException as cleanup_error:
                add_note = getattr(original, "add_note", None)
                if add_note is not None:
                    add_note(f"remote Role cleanup failed: {cleanup_error}")
            raise

    def _engine_for(self, gid: str) -> EngineProtocol:
        with self._engine_lock:
            engine = self._engines.get(gid)
            if engine is not None:
                return engine
            if gid not in self.plans:
                raise KeyError(f"unknown graph_id {gid!r}")
            if self._engine_factory is not None:
                engine = self._engine_factory(
                    self.plans[gid], self._forward_fns,
                    transport=self.transport,
                    graph_id=gid,
                    local_role=self.name,
                )
            else:
                from ..execution.engine import ControlFlowEngine

                async def cancel_prior(request: RequestKey) -> None:
                    await self.cancel_graph_call(
                        request.session_id,
                        request.gc_id,
                        reason="cancel_pre_call",
                        wait=True,
                    )

                engine = ControlFlowEngine(
                    self.plans[gid], self._forward_fns, transport=self.transport,
                    route_cache=getattr(self.transport, "route_cache", None),
                    graph_id=gid,
                    local_role=self.name,
                    transport_adapters=(
                        _TensorMetaAdapter(), _AllocationInfoAdapter(),
                    ),
                    cancel_prior_fn=cancel_prior,
                    cancel_probe_fn=self._activation_cancel_probe,
                )
            self._engines[gid] = engine
            return engine

    async def start_graph_call(
        self,
        name: str,
        session_id: str,
        input_params: Mapping[str, Any],
        *,
        meta: Optional[Mapping[str, Any]] = None,
        user_meta: Optional[Mapping[str, Any]] = None,
        cancel_pre_call: bool = True,
        gc_id: Optional[str] = None,
        _on_cancel_before_admission: Optional[Callable[[], Any]] = None,
    ) -> GraphCallHandle:
        call_started_at = time.perf_counter()
        if not session_id:
            raise ValueError("session_id must not be empty")
        self._begin_graph_admission()
        try:
            await self._verify_cluster_capabilities()
            capability_done_at = time.perf_counter()
            return await self._start_graph_call_admitted(
                name,
                session_id,
                input_params,
                meta=meta,
                user_meta=user_meta,
                cancel_pre_call=cancel_pre_call,
                gc_id=gc_id,
                _on_cancel_before_admission=_on_cancel_before_admission,
                _call_started_at=call_started_at,
                _capability_done_at=capability_done_at,
            )
        finally:
            self._end_graph_admission()

    async def _start_graph_call_admitted(
        self,
        name: str,
        session_id: str,
        input_params: Mapping[str, Any],
        *,
        meta: Optional[Mapping[str, Any]] = None,
        user_meta: Optional[Mapping[str, Any]] = None,
        cancel_pre_call: bool = True,
        gc_id: Optional[str] = None,
        _on_cancel_before_admission: Optional[Callable[[], Any]] = None,
        _call_started_at: float,
        _capability_done_at: float,
    ) -> GraphCallHandle:
        call_started_at = _call_started_at
        capability_done_at = _capability_done_at
        gid = self._gid_for_name(name)
        request = RequestKey(session_id, gc_id or self._gen_gc_id(name, session_id))
        limiter = self.request_limiter
        limiter.limit = self.session_request_count_limit
        lease = limiter.try_acquire(request)
        if lease is None:
            raise RuntimeError("session request count limit reached")
        with self._active_lock:
            if request in self._request_gids or request in self._active_handles:
                lease.release()
                raise ValueError(f"duplicate active RequestKey {request!r}")
            # A stable gc_id may be intentionally reused after its previous
            # tombstone expires.  Starting a new active generation clears the
            # matching process-local cancellation fence alongside the Redis
            # registration. Temporary-MM release state contains only active
            # physical calls and never becomes a RequestKey tombstone.
            self._local_cancel_fences.pop(request, None)
            self._request_gids[request] = gid
            control = _GraphCallControl(request)
            self._active_graph_calls[request] = control

        remove_graph = getattr(
            self.server_register, "remove_cancel_graph_call", None
        )
        control_finished = False

        async def finish_control() -> None:
            nonlocal control_finished
            if control_finished:
                return
            control_finished = True
            with self._active_lock:
                if self._active_graph_calls.get(request) is control:
                    self._active_graph_calls.pop(request, None)
            if callable(remove_graph):
                try:
                    await asyncio.to_thread(
                        remove_graph, request.session_id, request.gc_id,
                    )
                except Exception:
                    logger.exception(
                        "cancel graph registration cleanup failed for %r", request
                    )
            if not control.engine_ready.done():
                control.engine_ready.set_result(None)
            if not control.done.done():
                control.done.set_result(None)

        register_graph = getattr(
            self.server_register, "register_cancel_graph_call", None
        )
        if callable(register_graph):
            try:
                if runtime_diagnostics_enabled():
                    runtime_diagnostic(
                        "graph.start.stage request=%r stage=cancel_register state=enter",
                        request,
                    )
                await asyncio.to_thread(
                    register_graph, request.session_id, request.gc_id,
                )
                if runtime_diagnostics_enabled():
                    runtime_diagnostic(
                        "graph.start.stage request=%r stage=cancel_register state=done",
                        request,
                    )
            except BaseException:
                with self._active_lock:
                    self._request_gids.pop(request, None)
                lease.release()
                await finish_control()
                raise
        cancel_register_done_at = time.perf_counter()

        engine = self._engine_for(gid)
        # Publish the process-local cancellation target before entering the
        # global-parameter lifecycle. Same-session admission may briefly wait
        # for an in-flight MM release ACK; a STOP for this already-registered
        # RequestKey must be able to cancel that local waiter without
        # cancelling the predecessor's shared release operation.
        if not control.engine_ready.done():
            control.engine_ready.set_result(engine)
        subscriber_started_at = time.perf_counter()
        resource_groups = self._reachable_global_param_groups(gid, name)
        subscriber_done_at = time.perf_counter()
        lifecycle = self._global_param_groups_lifecycle(
            request=request,
            resources=resource_groups,
            on_lease_lost=lambda: self.cancel_graph_call(
                request.session_id,
                request.gc_id,
                reason="global parameter lease lost",
            ),
        )
        release_gate = _RequestResourceReleaseGate(request)
        lifecycle_entered = False
        media_store: Optional[MediaBlobStore] = None
        media_scope_id: Optional[str] = None
        cleanup_task: Optional[asyncio.Task] = None

        async def cleanup_body() -> None:
            errors: list[BaseException] = []
            lease.release()
            if media_scope_id is not None and media_store is not None:
                try:
                    media_store.release_scope(media_scope_id)
                except BaseException as exc:
                    errors.append(exc)
            if lifecycle_entered:
                try:
                    await lifecycle.__aexit__(None, None, None)
                except BaseException as exc:
                    errors.append(exc)
            try:
                await self._release_terminal_resources(
                    request, release_gate=release_gate
                )
            except BaseException as exc:
                errors.append(exc)
            if errors:
                raise RuntimeError("; ".join(
                    str(item) or type(item).__name__ for item in errors
                ))

        async def cleanup_once() -> None:
            nonlocal cleanup_task
            if cleanup_task is None:
                cleanup_task = asyncio.create_task(
                    cleanup_body(), name=f"role-resource-finalizer:{request.gc_id}"
                )
            await asyncio.shield(cleanup_task)

        async def notify_cancel_before_admission() -> None:
            if _on_cancel_before_admission is None:
                return
            try:
                value = _on_cancel_before_admission()
                if inspect.isawaitable(value):
                    await value
            except Exception:
                logger.exception(
                    "on_cancel raised before graph admission: session=%s gc_id=%s",
                    request.session_id,
                    request.gc_id,
                )

        async def rollback_failed_start(original: BaseException) -> None:
            with self._active_lock:
                self._request_gids.pop(request, None)
            try:
                await cleanup_once()
            except BaseException as cleanup_error:
                add_note = getattr(original, "add_note", None)
                if add_note is not None:
                    add_note(f"Role cleanup failed: {cleanup_error}")
            try:
                if isinstance(original, _GraphCallCancelledBeforeAdmission):
                    # For compatibility adapters this callback publishes the only
                    # terminal cancellation frame. Keep it inside the wait=True
                    # drain boundary represented by ``control.done``.
                    await notify_cancel_before_admission()
            finally:
                await finish_control()

        try:
            route_started_at = time.perf_counter()
            route_done_at = route_started_at

            async def enter_lifecycle_after_release_barrier() -> Any:
                if runtime_diagnostics_enabled():
                    runtime_diagnostic(
                        "graph.start.stage request=%r stage=resource_release_barrier state=enter",
                        request,
                    )
                await self._await_session_request_resource_release_flights(
                    request.session_id
                )
                if runtime_diagnostics_enabled():
                    runtime_diagnostic(
                        "graph.start.stage request=%r stage=resource_release_barrier state=done",
                        request,
                    )
                    runtime_diagnostic(
                        "graph.start.stage request=%r stage=global_lifecycle state=enter",
                        request,
                    )
                value = await lifecycle.__aenter__()
                if runtime_diagnostics_enabled():
                    runtime_diagnostic(
                        "graph.start.stage request=%r stage=global_lifecycle state=done",
                        request,
                    )
                return value

            enter_task = asyncio.create_task(
                enter_lifecycle_after_release_barrier(),
                name=f"role-lifecycle-admission:{request.gc_id}",
            )
            # Cancel only this loop-local waiter during normal admission.
            # The resource release barrier shields its shared Futures,
            # so cancelling this RequestKey never cancels predecessor cleanup.
            cancel_waiter = asyncio.ensure_future(asyncio.shield(
                asyncio.wrap_future(control.cancel_requested)
            ))
            try:
                await asyncio.wait(
                    {enter_task, cancel_waiter},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                # Cancellation wins a simultaneous completion. If admission
                # already acquired its lease, record that before raising so
                # the normal cleanup path releases it exactly once.
                if enter_task.done() and not enter_task.cancelled():
                    await enter_task
                    lifecycle_entered = True
                if control.cancel_requested.done():
                    if not enter_task.done():
                        enter_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await enter_task
                    reason = control.cancel_requested.result()
                    raise _GraphCallCancelledBeforeAdmission(
                        reason or "cancelled before admission"
                    )
                await enter_task
                lifecycle_entered = True
            finally:
                cancel_waiter.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await cancel_waiter
                # ``asyncio.wait`` does not cancel its children when this
                # graph-call task is itself cancelled (for example during
                # process shutdown).  Do not leave lifecycle admission
                # running without an owner; cancelling and awaiting it lets
                # the lifecycle context settle any in-flight thread acquire
                # and release a late-installed lease.
                if not enter_task.done():
                    enter_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await enter_task
            lifecycle_done_at = time.perf_counter()
        except BaseException as original:
            await rollback_failed_start(original)
            raise
        trace_token = None
        trace_id = str((meta or {}).get("function_trace_id", ""))
        request_id = str((meta or {}).get("request_id", ""))
        # RequestKey, rather than gc_id alone, is the globally unambiguous
        # identity in token-path/v1.  Expose that same identity to the query
        # API so caller-provided GC IDs may be reused by different sessions.
        request_trace_id = f"{request.session_id}:{request.gc_id}"
        request_trace_enabled = self._timeline.enable_request_trace(
            request_trace_id,
            request.gc_id,
            session_id=request.session_id,
            request_id=request_id,
        )
        if trace_id:
            function_tracing.start(
                trace_id, gc_id=request.gc_id, session_id=request.session_id
            )
            trace_token = function_tracing.bind_context(
                trace_id, request_key=request
            )
        try:
            graph_inputs = dict(input_params)
            media_store = self._media_store
            if media_store is not None and self._media_staging_enabled:
                media_scope_id = media_store.new_scope_id()
                try:
                    graph_inputs = await _await_owned_task(asyncio.create_task(
                        asyncio.to_thread(
                            media_store.stage_tree,
                            media_scope_id,
                            graph_inputs,
                        ),
                        name=f"role-media-staging:{media_scope_id}",
                    ))
                except BaseException:
                    media_store.release_scope(media_scope_id)
                    media_scope_id = None
                    raise
            engine_user_meta = {
                **dict(user_meta or {}),
                "_request_meta": dict(meta or {}),
            }
            if request_trace_enabled:
                # DataEvent.user_meta is part of the canonical token-path
                # envelope and is preserved at every derived hop.  Keep the
                # framework-owned keys at the top level so client metadata
                # cannot select an arbitrary trace id.
                engine_user_meta["_tl_request_trace_id"] = request_trace_id
                if request_id:
                    engine_user_meta["_tl_request_id"] = request_id
            engine_start_task = asyncio.create_task(
                engine.start_graph_call(
                    request, name, self._wrap_legacy_inputs(graph_inputs),
                    user_meta=engine_user_meta,
                    # Match the baseline graph-call path: the engine snapshots
                    # locally scheduled predecessors, cancels them through the
                    # injected control-plane callback, and only then admits this
                    # request. Role must not turn this into plain FIFO queuing.
                    cancel_pre_call=cancel_pre_call,
                    idle_resource_releaser=lambda: self._release_idle_request_resources_async(
                        request, release_gate=release_gate
                    ),
                    pre_finish_finalizers=(cleanup_once,),
                ),
                name=f"role-engine-admission:{request.gc_id}",
            )
            if runtime_diagnostics_enabled():
                runtime_diagnostic(
                    "graph.start.stage request=%r stage=engine_admission state=enter",
                    request,
                )
            cancel_waiter = asyncio.ensure_future(asyncio.shield(
                asyncio.wrap_future(control.cancel_requested)
            ))
            try:
                await asyncio.wait(
                    {engine_start_task, cancel_waiter},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if control.cancel_requested.done() and not engine_start_task.done():
                    engine_start_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await engine_start_task
                    reason = control.cancel_requested.result()
                    raise _GraphCallCancelledBeforeAdmission(
                        reason or "cancelled before engine admission"
                    )
                # If admission and cancellation complete together, retain the
                # new engine handle. The normal local-cancel fence below wraps
                # and drains it, preserving terminal cleanup and STOP ordering.
                engine_handle = await engine_start_task
                if runtime_diagnostics_enabled():
                    runtime_diagnostic(
                        "graph.start.stage request=%r stage=engine_admission state=done",
                        request,
                    )
            finally:
                cancel_waiter.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await cancel_waiter
                # Keep engine admission owned by this graph-call task.  A
                # caller-side cancellation must not strand a scheduler entry
                # that has no public handle and therefore cannot be drained.
                if not engine_start_task.done():
                    engine_start_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await engine_start_task
            if runtime_diagnostics_enabled():
                now = time.perf_counter()
                runtime_diagnostic(
                    "graph.start.phases request=%r capability_ms=%.3f "
                    "cancel_register_ms=%.3f subscribers_ms=%.3f route_ms=%.3f "
                    "lifecycle_ms=%.3f engine_start_ms=%.3f total_ms=%.3f",
                    request,
                    (capability_done_at - call_started_at) * 1000,
                    (cancel_register_done_at - capability_done_at) * 1000,
                    (subscriber_done_at - subscriber_started_at) * 1000,
                    (route_done_at - route_started_at) * 1000,
                    (lifecycle_done_at - route_done_at) * 1000,
                    (now - lifecycle_done_at) * 1000,
                    (now - call_started_at) * 1000,
                )
        except BaseException as original:
            await rollback_failed_start(original)
            raise
        finally:
            if trace_token is not None:
                function_tracing.reset_context(trace_token)

        async def terminal(key: RequestKey) -> None:
            with self._active_lock:
                self._active_handles.pop(key, None)
                self._request_gids.pop(key, None)
            try:
                try:
                    await cleanup_once()
                except BaseException:
                    # Baseline ordering commits the public terminal result and
                    # releases the session FIFO before this resource tail.
                    # Cleanup failures are therefore observable only and do
                    # not retroactively rewrite the terminal envelope.
                    logger.exception("request resource finalizer failed for %r", key)
                close_call = getattr(engine, "close_graph_call", None)
                if close_call is not None:
                    await close_call(key)
            except BaseException:
                logger.exception("terminal fallback cleanup failed for %r", key)
            finally:
                await finish_control()

        handle = GraphCallHandle(engine_handle, on_terminal=terminal)
        with self._active_lock:
            self._active_handles[request] = handle
        local_cancel_reason = self._local_cancel_reason(request)
        if local_cancel_reason is not None:
            # Cancellation may have won before the engine published its
            # handle.  Drain it here so wait=True callers observe completion.
            await handle.cancel(
                local_cancel_reason or "cancelled before admission"
            )
            await handle.wait()
        return handle

    async def _verify_cluster_capabilities(self) -> None:
        if self._capabilities_verified:
            return
        if self._capability_checker is not None:
            result = self._capability_checker(tuple(DEFAULT_CAPABILITIES))
            if inspect.isawaitable(result):
                result = await result
            if result is False:
                raise RuntimeError(f"cluster does not support {PROTOCOL_VERSION}")
        elif self.server_register is not None and self.http_server is not None:
            participating_roles = {
                node.split(".", 1)[0]
                for plan in self.plans.values()
                for node in plan.nodes
            }
            roles = await asyncio.to_thread(self.server_register.get_all_roles)
            for role_name, instances in roles.items():
                if role_name not in participating_roles:
                    continue
                for meta in instances.values():
                    raw = await self.http_server.send_request(
                        host=meta.ip, port=meta.port, path=ROUTE_STATUS,
                        json_data={}, http_timeout=5.0, return_error=True,
                        ipc_path=getattr(meta, "ipc_path", None),
                    )
                    if isinstance(raw, Mapping) and set(raw).issubset({"result", "error"}):
                        if raw.get("error"):
                            raise RuntimeError(str(raw["error"]))
                        raw = raw.get("result")
                    capabilities = raw.get("capabilities", ()) if isinstance(raw, Mapping) else ()
                    if PROTOCOL_VERSION not in capabilities:
                        raise RuntimeError(
                            f"role {role_name}@{meta.ip}:{meta.port} cannot mix with "
                            f"{PROTOCOL_VERSION}"
                        )
        self._capabilities_verified = True

    async def _await_session_request_resource_release_flights(
        self,
        session_id: str,
    ) -> None:
        """Wait only for resource releases already in flight for this session.

        A remote graph context can remain reusable until its idle-retirement
        TTL expires. That context lifetime is deliberately not an admission
        barrier: every local idle epoch releases its request resources, and
        a later activation is a new epoch. Role admission therefore drains
        only physical release calls which are currently registered here.

        Waiters shield the shared release Futures.  If an observed release
        fails, retry that request once through the same idempotent single-
        flight path before allowing the new Role request to acquire resources.
        """

        started = time.perf_counter()
        waited_requests: Set[RequestKey] = set()
        try:
            while True:
                with self._active_lock:
                    flights = getattr(
                        self, "_request_resource_release_flights", {}
                    )
                    pending = tuple(
                        (gate, flight)
                        for gate, flight in flights.items()
                        if gate.request.session_id == session_id
                    )
                if not pending:
                    return

                waited_requests.update(gate.request for gate, _ in pending)
                failed: list[tuple[_RequestResourceReleaseGate, BaseException]] = []
                for gate, flight in pending:
                    try:
                        await asyncio.shield(asyncio.wrap_future(flight))
                    except asyncio.CancelledError:
                        raise
                    except BaseException as exc:
                        failed.append((gate, exc))

                # The context gate keeps its completed flight so a delayed
                # terminal callback can join it.  Admission consumes a
                # successful process-wide barrier entry, but deliberately
                # leaves a failed entry published.  `_claim_request_resource_release`
                # replaces that failed Future with the retry Future while
                # holding `_active_lock`; removing it here first would create a
                # gap in which a concurrent same-session admission observes no
                # release at all and starts using MM before the retry exists.
                with self._active_lock:
                    for gate, flight in pending:
                        if (
                            flight.done()
                            and flights.get(gate) is flight
                        ):
                            try:
                                flight.result()
                            except BaseException:
                                # Keep the failed publication until one waiter
                                # atomically promotes it to a retry below.
                                pass
                            else:
                                flights.pop(gate, None)

                retry_errors: list[
                    tuple[_RequestResourceReleaseGate, BaseException]
                ] = []
                for gate, _original in failed:
                    try:
                        await self._release_request_resources_async(
                            gate, new_idle_epoch=False
                        )
                    except asyncio.CancelledError:
                        raise
                    except BaseException as exc:
                        retry_errors.append((gate, exc))
                if retry_errors:
                    details = "; ".join(
                        f"{gate.request.gc_id}: "
                        f"{str(error) or type(error).__name__}"
                        for gate, error in retry_errors
                    )
                    error = RuntimeError(
                        "same-session resource release retry failed: " + details
                    )
                    raise error from retry_errors[0][1]
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000
            if waited_requests and elapsed_ms >= 10.0:
                logger.info(
                    "[role.resource_release_barrier] role=%s session=%s "
                    "requests=%d waited_ms=%.1f",
                    self.name,
                    session_id,
                    len(waited_requests),
                    elapsed_ms,
                )

    async def _release_terminal_resources(
        self,
        request: RequestKey,
        *,
        release_gate: Optional[_RequestResourceReleaseGate] = None,
    ) -> None:
        """Single-flight one context generation's idempotent resource cleanup."""

        gate = self._resolve_request_resource_release_gate(request, release_gate)
        with self._active_lock:
            flight = self._resource_cleanup_flights.get(gate)
            owner = flight is None
            if owner:
                flight = concurrent.futures.Future()
                self._resource_cleanup_flights[gate] = flight
        assert flight is not None
        if not owner:
            await asyncio.shield(asyncio.wrap_future(flight))
            return

        errors: list[BaseException] = []
        try:
            try:
                # The idle path is the prompt release fast path.  Terminal
                # cleanup retries it idempotently in case that path failed or
                # no later local transition existed to trigger another try.
                await self._release_request_resources_async(
                    gate, new_idle_epoch=False
                )
            except BaseException as exc:
                errors.append(exc)
            try:
                preload_released = await asyncio.to_thread(
                    self._unregister_preload_subscribers,
                    request.session_id,
                    gc_id=request.gc_id,
                )
                if not preload_released:
                    raise RuntimeError("preload subscriber cleanup failed")
            except BaseException as exc:
                errors.append(exc)
            if errors:
                raise RuntimeError("; ".join(
                    str(item) or type(item).__name__ for item in errors
                ))
        except BaseException as exc:
            flight.set_exception(exc)
            raise
        else:
            flight.set_result(None)
        finally:
            with self._active_lock:
                if self._resource_cleanup_flights.get(gate) is flight:
                    self._resource_cleanup_flights.pop(gate, None)
                release_flight = gate.current_flight
                if (
                    release_flight is not None
                    and release_flight.done()
                    and self._request_resource_release_flights.get(gate)
                    is release_flight
                ):
                    try:
                        release_flight.result()
                    except BaseException:
                        # Preserve a failed release as an admission barrier so
                        # the next same-session request retries before acquire.
                        pass
                    else:
                        self._request_resource_release_flights.pop(gate, None)

    def _resolve_request_resource_release_gate(
        self,
        request: RequestKey,
        release_gate: Optional[_RequestResourceReleaseGate],
    ) -> _RequestResourceReleaseGate:
        """Resolve an explicit generation gate or a legacy private-call gate."""

        if release_gate is not None:
            if release_gate.request != request:
                raise ValueError("resource release gate request mismatch")
            return release_gate
        with self._active_lock:
            gates = getattr(self, "_legacy_request_resource_release_gates", None)
            if gates is None:
                gates = {}
                self._legacy_request_resource_release_gates = gates
            gate = gates.get(request)
            if gate is None:
                gate = _RequestResourceReleaseGate(request)
                gates[request] = gate
            return gate

    def _mark_request_resource_activity(self, request: RequestKey) -> None:
        """Open a new release epoch after inbound resource acquisition."""

        with self._active_lock:
            gates = getattr(self, "_legacy_request_resource_release_gates", None)
            gate = gates.get(request) if gates is not None else None
            if gate is None:
                return
            flight = gate.current_flight
            if flight is None or not flight.done():
                return
            # A failed release remains an admission barrier and must be retried.
            try:
                flight.result()
            except BaseException:
                return
            flights = getattr(self, "_request_resource_release_flights", None)
            if flights is not None and flights.get(gate) is flight:
                flights.pop(gate, None)
            gate.current_flight = None

    def _release_idle_request_resources(
        self,
        request: RequestKey,
        *,
        release_gate: Optional[_RequestResourceReleaseGate] = None,
    ) -> None:
        """Release one idle resource epoch, coalescing overlapping calls."""

        explicit_gate = release_gate is not None
        gate = self._resolve_request_resource_release_gate(request, release_gate)
        flight, owner = self._claim_request_resource_release(
            gate,
            # Direct calls predate per-context epoch identity and retain their
            # historical sequential-idempotence behavior. Engine callbacks
            # always pass a gate and each invocation is a new local idle epoch.
            new_idle_epoch=explicit_gate,
        )
        if not owner:
            flight.result()
            return
        self._run_request_resource_release(gate, flight)

    def _claim_request_resource_release(
        self,
        gate: _RequestResourceReleaseGate,
        *,
        new_idle_epoch: bool,
    ) -> tuple[concurrent.futures.Future[None], bool]:
        """Publish one release intent before its blocking worker is queued."""

        with self._active_lock:
            flights = getattr(self, "_request_resource_release_flights", None)
            if flights is None:
                # Compatibility for lightweight subclasses which initialize
                # only the Role fields they use instead of calling __init__.
                flights = {}
                self._request_resource_release_flights = flights
            flight = gate.current_flight
            if flight is not None and flight.done():
                try:
                    flight.result()
                except BaseException:
                    # A failed physical call is retryable by the next idle,
                    # terminal or same-session admission waiter.
                    if flights.get(gate) is flight:
                        flights.pop(gate, None)
                    gate.current_flight = None
                    flight = None
                else:
                    if new_idle_epoch:
                        # The engine invokes the callback once per transition
                        # back to local idle. A later invocation owns resources
                        # allocated after the preceding successful release.
                        if flights.get(gate) is flight:
                            flights.pop(gate, None)
                        gate.current_flight = None
                        flight = None
            owner = flight is None
            if owner:
                flight = concurrent.futures.Future()
                gate.current_flight = flight
                flights[gate] = flight
        assert flight is not None
        return flight, owner

    def _run_request_resource_release(
        self,
        gate: _RequestResourceReleaseGate,
        flight: concurrent.futures.Future[None],
    ) -> None:
        """Execute a previously published physical resource release."""

        try:
            self._perform_request_resource_release(gate.request)
        except BaseException as exc:
            flight.set_exception(exc)
            raise
        else:
            flight.set_result(None)
        # Keep completion on the generation-scoped gate. Terminal cleanup may
        # run after the idle callback and must join instead of issuing a
        # duplicate release. A later idle callback deliberately replaces it.

    def _perform_request_resource_release(self, request: RequestKey) -> None:
        """Release request-owned inbound resources at the engine idle boundary."""

        # Materialized inbound tensors belong to this request's temporary
        # allocations. Drop completed single-flight entries before releasing
        # those allocations so a later activity epoch cannot reuse stale data.
        with self._inbound_resource_lock:
            stale = [
                key for key in self._inbound_tensor_copy_flights
                if key[0] == request
            ]
            for key in stale:
                self._inbound_tensor_copy_flights.pop(key, None)
            media_leases = self._inbound_media_leases.pop(request, [])
        errors: list[BaseException] = []
        try:
            self.memory_manager.release_tmp_cache(
                request.gc_id,
                request.session_id,
            )
        except BaseException as exc:
            errors.append(exc)
        failed_media_leases = []
        for lease in media_leases:
            try:
                lease.release()
            except BaseException as exc:
                failed_media_leases.append(lease)
                errors.append(exc)
        if failed_media_leases:
            with self._inbound_resource_lock:
                self._inbound_media_leases.setdefault(request, []).extend(
                    failed_media_leases
                )
        if errors:
            raise RuntimeError("; ".join(
                str(error) or type(error).__name__ for error in errors
            ))

    def _release_idle_request_resources_async(
        self,
        request: RequestKey,
        *,
        release_gate: Optional[_RequestResourceReleaseGate] = None,
    ) -> Any:
        """Release a new idle epoch and survive cancellation of its waiter."""

        explicit_gate = release_gate is not None
        gate = self._resolve_request_resource_release_gate(request, release_gate)
        return self._release_request_resources_async(
            gate,
            new_idle_epoch=explicit_gate,
        )

    def _release_request_resources_async(
        self,
        gate: _RequestResourceReleaseGate,
        *,
        new_idle_epoch: bool,
    ) -> Any:
        """Publish intent and keep blocking MM IPC alive across waiter cancel."""

        flight, owner = self._claim_request_resource_release(
            gate, new_idle_epoch=new_idle_epoch
        )
        if owner:
            with self._active_lock:
                executor = getattr(
                    self, "_request_resource_release_executor", None
                )
                try:
                    if executor is None:
                        executor = concurrent.futures.ThreadPoolExecutor(
                            thread_name_prefix=f"role-resource-release-{self.name}"
                        )
                        self._request_resource_release_executor = executor
                    executor.submit(
                        self._run_request_resource_release, gate, flight
                    )
                except BaseException as exc:
                    error = RuntimeError(
                        "failed to schedule request resource release"
                    )
                    error.__cause__ = exc
                    if not flight.done():
                        flight.set_exception(error)

        async def wait_for_release() -> None:
            # Every caller, including the owner, waits on the shared flight.
            # Cancelling one waiter cannot cancel the independently tracked
            # physical release task or the concurrent Future observed by the
            # next request from this session.
            await asyncio.shield(asyncio.wrap_future(flight))

        return wait_for_release()

    def _local_cancel_reason(self, request: RequestKey) -> Optional[str]:
        """Return an unexpired process-local tombstone for ``request``."""

        now = time.monotonic()
        with self._active_lock:
            self._prune_local_cancel_fences_locked(now)
            value = self._local_cancel_fences.get(request)
            if value is None:
                return None
            reason, expires_at = value
            if expires_at <= now:
                self._local_cancel_fences.pop(request, None)
                return None
            return reason

    def _prune_local_cancel_fences_locked(self, now: float) -> None:
        expired = [
            request for request, (_, expires_at)
            in self._local_cancel_fences.items() if expires_at <= now
        ]
        for request in expired:
            self._local_cancel_fences.pop(request, None)
        while len(self._local_cancel_fences) >= 4096:
            self._local_cancel_fences.pop(next(iter(self._local_cancel_fences)))

    async def _cancel_request_local(
        self,
        request: RequestKey,
        *,
        cancel_id: str,
        reason: str,
    ) -> None:
        """Install a lightweight process-local fence for late admissions."""

        del cancel_id  # Redis owns canonical cross-process cancel identity.
        with self._active_lock:
            self._prune_local_cancel_fences_locked(time.monotonic())
            self._local_cancel_fences[request] = (
                reason,
                time.monotonic() + 300.0,
            )
            control = self._active_graph_calls.get(request)
            if control is not None and not control.cancel_requested.done():
                control.cancel_requested.set_result(reason)
        self._activation_cancel_probe.mark_cancelled(request)

    def _read_cancel_tombstone(self, request: RequestKey) -> bool:
        if self._local_cancel_reason(request) is not None:
            return True
        registry = self.server_register
        check = getattr(registry, "is_cancelled_graph_call", None)
        if not callable(check):
            return False
        return bool(check(request.session_id, request.gc_id))

    def _track_cancel_task(self, task: asyncio.Task) -> None:
        self._cancel_tasks.add(task)

        def finished(done: asyncio.Task) -> None:
            self._cancel_tasks.discard(done)
            if done.cancelled():
                return
            try:
                done.exception()
            except BaseException:
                pass

        task.add_done_callback(finished)

    def _start_endpoint_cancel_drain(
        self,
        request: RequestKey,
        interface: str,
        *,
        cancel_id: str,
        reason: str,
    ) -> _EndpointCancelDrain:
        """Start one tracked drain whose failure survives the HTTP ACK."""

        key = (cancel_id, request, interface)
        with self._endpoint_cancel_drain_lock:
            existing = self._endpoint_cancel_drains.get(key)
            if existing is not None:
                return existing
            drain = _EndpointCancelDrain()
            self._endpoint_cancel_drains[key] = drain

        async def run() -> None:
            detail = ""
            try:
                await self._cancel_existing_engines_local(
                    request,
                    cancel_id=cancel_id,
                    reason=reason,
                )
            except BaseException as exc:
                detail = f"{type(exc).__name__}: {exc}"
                logger.exception(
                    "accepted cancel drain failed for %r/%s",
                    request,
                    interface,
                )
            finally:
                if not drain.completion.done():
                    drain.completion.set_result(detail)
                loop = asyncio.get_running_loop()

                def expire() -> None:
                    with self._endpoint_cancel_drain_lock:
                        if self._endpoint_cancel_drains.get(key) is drain:
                            self._endpoint_cancel_drains.pop(key, None)

                loop.call_later(300.0, expire)

        task = asyncio.create_task(
            run(),
            name=f"role-endpoint-cancel:{request.gc_id}:{interface}",
        )
        self._track_cancel_task(task)
        return drain

    async def _wait_endpoint_cancel_drain(
        self,
        request: RequestKey,
        interface: str,
        *,
        cancel_id: str,
    ) -> Optional[str]:
        key = (cancel_id, request, interface)
        with self._endpoint_cancel_drain_lock:
            drain = self._endpoint_cancel_drains.get(key)
        if drain is None:
            return None
        detail = await asyncio.shield(asyncio.wrap_future(drain.completion))
        with self._endpoint_cancel_drain_lock:
            if self._endpoint_cancel_drains.get(key) is drain:
                self._endpoint_cancel_drains.pop(key, None)
        return detail

    async def _cancel_graph_calls_local(
        self,
        session_id: str,
        gc_id: Optional[str] = None,
        *,
        cancel_id: str,
        reason: str,
        wait: bool,
    ) -> tuple[str, ...]:
        """Fence local active/pre-admission calls selected by RequestKey."""

        with self._active_lock:
            controls = {
                request: control
                for request, control in self._active_graph_calls.items()
                if request.session_id == session_id
                and (gc_id is None or request.gc_id == gc_id)
            }
            handles = {
                request: handle
                for request, handle in self._active_handles.items()
                if request in controls
            }

        async def cancel_one(
            request: RequestKey, control: _GraphCallControl,
        ) -> None:
            await self._cancel_request_local(
                request, cancel_id=cancel_id, reason=reason,
            )
            handle = handles.get(request)

            async def drain_local() -> None:
                if handle is not None:
                    await handle.cancel(reason)
                    # wait() additionally runs the Role terminal callback.
                    await handle.wait()
                    return
                # The RequestKey is visible before engine admission begins.
                # Wait for that engine to be published, then use its purely
                # process-local cancellation path to wake queued/in-flight
                # creation without any distributed cancellation fanout.
                engine = await asyncio.shield(asyncio.wrap_future(
                    control.engine_ready
                ))
                if engine is not None:
                    await engine.cancel_gc(
                        request, reason, cancel_id=cancel_id,
                    )

            task = asyncio.create_task(
                drain_local(), name=f"role-cancel:{request.gc_id}"
            )
            self._track_cancel_task(task)
            if wait:
                await asyncio.shield(task)

        await asyncio.gather(*(
            cancel_one(request, control)
            for request, control in controls.items()
        ))
        if wait:
            await asyncio.gather(*(
                asyncio.shield(asyncio.wrap_future(control.done))
                for control in controls.values()
                if not control.done.done()
            ))
        return tuple(sorted(request.gc_id for request in controls))

    async def _cancel_existing_engines_local(
        self,
        request: RequestKey,
        *,
        cancel_id: str,
        reason: str,
    ) -> None:
        """Cancel matching contexts in already-created local graph engines."""

        with self._engine_lock:
            engines = tuple(dict.fromkeys(self._engines.values()))
        if not engines:
            return

        async def cancel_one(engine: EngineProtocol) -> CancelReceipt:
            cancel = getattr(engine, "cancel_gc_threadsafe", engine.cancel_gc)
            return await cancel(request, reason, cancel_id=cancel_id)

        results = await asyncio.gather(*(
            cancel_one(engine)
            for engine in engines
        ), return_exceptions=True)
        errors = [result for result in results if isinstance(result, BaseException)]
        if errors:
            raise RuntimeError("; ".join(
                str(error) or type(error).__name__ for error in errors
            ))

    async def _cancel_active_interface(
        self,
        request: RequestKey,
        interface: str,
        *,
        cancel_id: str,
        reason: str,
        wait: bool,
    ) -> tuple[str, ...]:
        """Invoke an active hook and drain its process-local engine context."""

        cancelled = await self._invoke_active_interface_hook(
            request,
            interface,
            cancel_id=cancel_id,
            reason=reason,
        )
        if not cancelled:
            return ()
        await self._cancel_existing_engines_local(
            request, cancel_id=cancel_id, reason=reason,
        )
        if wait:
            with self._active_cancel_lock:
                entry = self._active_cancel_interfaces.get((request, interface))
            if entry is not None and not entry.done.done():
                await asyncio.shield(asyncio.wrap_future(entry.done))
            with self._active_lock:
                control = self._active_graph_calls.get(request)
            if control is not None and not control.done.done():
                await asyncio.shield(asyncio.wrap_future(control.done))
        return cancelled

    async def _invoke_active_interface_hook(
        self,
        request: RequestKey,
        interface: str,
        *,
        cancel_id: str,
        reason: str,
    ) -> tuple[str, ...]:
        """Invoke ``cancel_<interface>`` only while that forward is active."""

        # The request fence spans all activations, including the gaps between
        # segments. The backend hook below only targets the current activation.
        await self._cancel_request_local(
            request, cancel_id=cancel_id, reason=reason,
        )
        with self._active_cancel_lock:
            entry = self._active_cancel_interfaces.get((request, interface))
        if entry is None:
            logger.info(
                "[cancel.interface.miss] role=%s request=%r interface=%s",
                self.name,
                request,
                interface,
            )
            return ()

        context = InterfaceCancelContext(
            request=request,
            cancel_id=cancel_id,
            reason=reason,
            role=self.name,
            interface_name=interface,
        )
        hook_result = await self._invoke_active_cancel_hook(context)
        if not hook_result.ok:
            raise RuntimeError(hook_result.detail or "cancel hook failed")
        return (request.gc_id,)

    async def _handle_cancel_graph_call(self, http_request: Any) -> Dict[str, Any]:
        """Accept a Redis-discovered interface cancel without blocking its ACK.

        The caller's owner context is responsible for the public ``wait=True``
        completion boundary.  Waiting for this process's engine terminal from
        inside the ZMQ request handler can form a transport cycle: remote
        cleanup needs the current data-handler ACK while the cancel handler is
        waiting for that cleanup.  Once the hook and local fence are installed,
        schedule the process-local drain and acknowledge acceptance.
        """

        try:
            body = await http_request.json() if hasattr(http_request, "json") else {}
            body = body if isinstance(body, Mapping) else {}
            session_id = str(body.get("session_id") or "")
            gc_id = str(body.get("gc_id") or "")
            interface = str(body.get("interface") or "")
            if not session_id or not gc_id or not interface:
                return {
                    "success": False,
                    "error": "session_id, gc_id and interface are required",
                }
            request = RequestKey(session_id, gc_id)
            cancel_id = str(body.get("cancel_id") or uuid.uuid4().hex)
            reason = str(body.get("reason") or "user_cancel")
            if bool(body.get("wait_for_drain")):
                detail = await self._wait_endpoint_cancel_drain(
                    request,
                    interface,
                    cancel_id=cancel_id,
                )
                if detail is None:
                    return {
                        "success": False,
                        "error": "cancel drain status not found",
                    }
                if detail:
                    return {"success": False, "error": detail}
                return {
                    "success": True,
                    "cancelled_gc_ids": [gc_id],
                    "accepted": True,
                    "drained": True,
                }
            cancelled = await self._invoke_active_interface_hook(
                request,
                interface,
                cancel_id=cancel_id,
                reason=reason,
            )
            if cancelled:
                self._start_endpoint_cancel_drain(
                    request,
                    interface,
                    cancel_id=cancel_id,
                    reason=reason,
                )
            return {
                "success": True,
                "cancelled_gc_ids": list(cancelled),
                "accepted": bool(cancelled),
                "drain_pending": bool(cancelled),
            }
        except Exception as exc:
            logger.exception("cancel graph call endpoint failed")
            return {"success": False, "error": f"{type(exc).__name__}: {exc}"}

    async def _cancel_via_registry(
        self,
        session_id: str,
        gc_id: Optional[str],
        *,
        cancel_id: str,
        reason: str,
        timeout_s: float,
        wait: bool,
    ) -> CancelReceipt:
        if not session_id:
            raise ValueError("session_id must not be empty")
        if gc_id == "":
            raise ValueError("gc_id must not be empty")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        reason = str(reason or "cancelled")

        registry = self.server_register
        get_graphs = getattr(registry, "get_cancel_graph_calls", None)
        target_set: Set[str] = set()
        if callable(get_graphs):
            target_set.update(map(str, await asyncio.to_thread(
                get_graphs, session_id, gc_id,
            )))
        with self._active_lock:
            target_set.update(
                request.gc_id
                for request in self._active_graph_calls
                if request.session_id == session_id
                and (gc_id is None or request.gc_id == gc_id)
            )
        target_ids = sorted(target_set)
        if not target_ids:
            return CancelReceipt(cancel_id, CancelReceiptState.NOT_FOUND)

        mark_many = getattr(registry, "mark_cancelled_graph_calls", None)
        if callable(mark_many):
            await asyncio.to_thread(mark_many, session_id, target_ids)
        else:
            mark_one = getattr(registry, "mark_cancelled_graph_call", None)
            if callable(mark_one):
                await asyncio.gather(*(
                    asyncio.to_thread(mark_one, session_id, target)
                    for target in target_ids
                ))

        # Take one snapshot after installing tombstones.  A later interface
        # registration sees the marker atomically and self-preempts.
        get_interfaces = getattr(registry, "get_cancel_interfaces", None)
        endpoints = (
            await asyncio.to_thread(get_interfaces, session_id, gc_id)
            if callable(get_interfaces) else []
        )
        target_set = set(target_ids)
        deduped: Dict[tuple[str, str, int, str], Mapping[str, Any]] = {}
        for raw in endpoints or ():
            if not isinstance(raw, Mapping):
                continue
            endpoint_gc = str(raw.get("gc_id") or "")
            if endpoint_gc not in target_set:
                continue
            key = (
                endpoint_gc,
                str(raw.get("ip") or ""),
                int(raw.get("port") or 0),
                str(raw.get("interface") or ""),
            )
            deduped[key] = raw

        local_ip = self.ip or getattr(registry, "ip", None)
        local_port = self.port if self.port is not None else getattr(registry, "port", None)
        expected: list[str] = []
        acked: list[str] = []
        failures: Dict[str, str] = {}
        accepted_remote: Set[tuple[str, str, int, str]] = set()

        def is_local_endpoint(raw: Mapping[str, Any]) -> bool:
            return (
                str(raw.get("ip") or "") == str(local_ip or "")
                and int(raw.get("port") or 0) == int(local_port or -1)
            )

        async def cancel_endpoint(
            raw: Mapping[str, Any], *, hook_only: bool = False,
            wait_for_drain: bool = False,
        ) -> None:
            endpoint_gc = str(raw.get("gc_id") or "")
            interface = str(raw.get("interface") or "")
            label = (
                f"{raw.get('role', 'role')}@{raw.get('ip')}:{raw.get('port')}"
                f"/{interface}/{endpoint_gc}"
            )
            endpoint_key = (
                endpoint_gc,
                str(raw.get("ip") or ""),
                int(raw.get("port") or 0),
                interface,
            )
            if not wait_for_drain:
                expected.append(label)
            remote_drain_pending = False
            try:
                if is_local_endpoint(raw):
                    if wait_for_drain:
                        return
                    cancel_local = (
                        self._invoke_active_interface_hook
                        if hook_only else self._cancel_active_interface
                    )
                    kwargs = {
                        "cancel_id": cancel_id,
                        "reason": reason,
                    }
                    if not hook_only:
                        kwargs["wait"] = wait
                    await cancel_local(
                        RequestKey(session_id, endpoint_gc),
                        interface,
                        **kwargs,
                    )
                else:
                    if self.http_server is None:
                        raise RuntimeError("HTTP cancellation transport is unavailable")
                    response = await self.http_server.send_request(
                        host=str(raw.get("ip") or ""),
                        port=int(raw.get("port") or 0),
                        path=str(raw.get("route_path") or ROUTE_CANCEL_GRAPH_CALL),
                        ipc_path=raw.get("ipc_path"),
                        json_data={
                            "session_id": session_id,
                            "gc_id": endpoint_gc,
                            "interface": interface,
                            "cancel_id": cancel_id,
                            "reason": reason,
                            "wait_for_drain": wait_for_drain,
                        },
                        http_timeout=timeout_s,
                        return_error=True,
                        log_prefix=f"[cancel_graph_call {endpoint_gc}/{interface}]",
                    )
                    if (
                        isinstance(response, Mapping)
                        and set(response).issubset({"result", "error"})
                    ):
                        if response.get("error"):
                            raise RuntimeError(str(response["error"]))
                        response = response.get("result")
                    if not isinstance(response, Mapping) or not response.get("success"):
                        error = (
                            response.get("error", "cancel endpoint rejected request")
                            if isinstance(response, Mapping)
                            else "invalid cancel endpoint response"
                        )
                        raise RuntimeError(str(error))
                    remote_drain_pending = response.get("drain_pending") is True
                if not wait_for_drain:
                    acked.append(label)
                    # A successful remote ACK does not necessarily create a
                    # background drain. The active interface can disappear
                    # between registry discovery and endpoint dispatch; that
                    # endpoint then returns accepted=false/drain_pending=false.
                    # Only poll drains that the endpoint explicitly registered.
                    if not is_local_endpoint(raw) and remote_drain_pending:
                        accepted_remote.add(endpoint_key)
            except Exception as exc:
                failures[label] = f"{type(exc).__name__}: {exc}"

        local_endpoints = [
            raw for raw in deduped.values() if is_local_endpoint(raw)
        ]
        remote_endpoints = [
            raw for raw in deduped.values() if not is_local_endpoint(raw)
        ]

        async def dispatch() -> None:
            # In a colocated test/deployment the owner handle and an active
            # business interface share one engine context.  Run every local
            # hook first, then let the single owner path drain that context;
            # concurrent duplicate context.cancel() calls can otherwise wait
            # on one another.  Remote endpoints own separate contexts and may
            # still drain in parallel with the owner.
            await asyncio.gather(*(
                cancel_endpoint(raw, hook_only=True)
                for raw in local_endpoints
            ))
            # Remote handlers first install hook/fence and ACK.  Only then may
            # the owner drain without forming the transport cycle that forced
            # endpoint-side background work in the first place.
            await asyncio.gather(*(
                cancel_endpoint(raw) for raw in remote_endpoints
            ))
            await self._cancel_graph_calls_local(
                session_id,
                gc_id,
                cancel_id=cancel_id,
                reason=reason,
                wait=wait,
            )
            if wait:
                await asyncio.gather(*(
                    cancel_endpoint(raw, wait_for_drain=True)
                    for raw in remote_endpoints
                    if (
                        str(raw.get("gc_id") or ""),
                        str(raw.get("ip") or ""),
                        int(raw.get("port") or 0),
                        str(raw.get("interface") or ""),
                    ) in accepted_remote
                ))

        await asyncio.wait_for(dispatch(), timeout=timeout_s)
        return CancelReceipt(
            cancel_id=cancel_id,
            state=(
                CancelReceiptState.PARTIAL
                if failures else CancelReceiptState.DRAINED
            ),
            target_gc_ids=tuple(target_ids),
            expected_instances=tuple(expected),
            acked_instances=tuple(acked),
            failures=failures,
        )

    async def cancel_graph_call(
        self,
        session_id: str,
        gc_id: Optional[str] = None,
        *,
        wait: bool = False,
        cancel_id: Optional[str] = None,
        reason: str = "user_cancel",
        timeout: float = 30.0,
    ) -> list[str]:
        """Cancel one stable RequestKey through Redis endpoint discovery."""

        receipt = await self._cancel_via_registry(
            str(session_id or ""),
            None if gc_id is None else str(gc_id or ""),
            cancel_id=cancel_id or uuid.uuid4().hex,
            reason=reason,
            timeout_s=float(timeout),
            wait=bool(wait),
        )
        if receipt.failures or receipt.state is CancelReceiptState.PARTIAL:
            raise RuntimeError(
                "cancel graph call was accepted but backend cancellation failed: "
                + "; ".join(
                    f"{name}: {detail}" for name, detail in receipt.failures.items()
                )
            )
        return list(receipt.target_gc_ids)

    async def cancel_session(
        self,
        session_id: str,
        *,
        wait: bool = False,
        cancel_id: Optional[str] = None,
        reason: str = "user_cancel",
        timeout: float = 30.0,
    ) -> list[str]:
        """Cancel the active-GC-ID snapshot for one session."""

        return await self.cancel_graph_call(
            session_id, None, wait=wait, cancel_id=cancel_id,
            reason=reason, timeout=timeout,
        )

    def _gid_for_request(self, request: RequestKey) -> Optional[str]:
        with self._active_lock:
            return self._request_gids.get(request)

    async def graph_call_with_cancel(
        self,
        name: str,
        session_id: str,
        input_params: Dict[str, Any],
        on_result: Callable[[GraphCallResult], Any],
        meta: Optional[Dict[str, Any]] = None,
        user_meta: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        transport: Any = None,
        on_cancel: Optional[Callable[[], Any]] = None,
        cancel_pre_call: bool = True,
        gc_id: Optional[str] = None,
    ) -> None:
        try:
            handle = await self.start_graph_call(
                name, session_id, input_params, meta=meta, user_meta=user_meta,
                cancel_pre_call=cancel_pre_call, gc_id=gc_id,
                _on_cancel_before_admission=on_cancel,
            )
        except _GraphCallCancelledBeforeAdmission:
            # Admission rollback has already emitted the compatibility
            # cancellation callback before publishing control.done.
            return

        cancel_notified = False

        async def notify_cancel(reason: str) -> None:
            nonlocal cancel_notified
            # Baseline callback/timeout cancellation is process-local.  The
            # explicit cancel_graph_call API remains the distributed fanout
            # surface used by callers and cancel_pre_call.
            await handle.request_cancel(reason)
            if not cancel_notified and on_cancel is not None:
                cancel_notified = True
                try:
                    value = on_cancel()
                    if inspect.isawaitable(value):
                        await value
                except Exception:
                    logger.exception("on_cancel raised for %r", handle.request)

        async def consume() -> None:
            async for result in handle:
                try:
                    keep = on_result(result)
                    if inspect.isawaitable(keep):
                        keep = await keep
                except asyncio.CancelledError:
                    keep = False
                except Exception:
                    logger.exception("graph result callback failed")
                    keep = False
                if keep is False and not result.is_system_finish:
                    await notify_cancel("on_result returned false")

        async def wait_for_disconnect() -> None:
            waiter = getattr(transport, "wait_closed", None)
            if callable(waiter):
                value = waiter()
                if inspect.isawaitable(value):
                    await value
                    return
            event = getattr(transport, "disconnect_event", None)
            if event is not None and callable(getattr(event, "wait", None)):
                await event.wait()
                return
            # Plain asyncio.Transport exposes only an instantaneous
            # is_closing() query.  We deliberately do not poll it; stream
            # write failures are caught by the callback path above.
            await asyncio.Future()

        async def consume_with_disconnect() -> None:
            if transport is None:
                await consume()
                return
            consumer = asyncio.create_task(consume())
            disconnected = asyncio.create_task(wait_for_disconnect())
            try:
                done, _ = await asyncio.wait(
                    {consumer, disconnected}, return_when=asyncio.FIRST_COMPLETED
                )
                if disconnected in done:
                    await notify_cancel("caller transport disconnected")
                    consumer.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await consumer
                else:
                    await consumer
            finally:
                disconnected.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await disconnected

        try:
            if timeout is not None and timeout > 0:
                await asyncio.wait_for(consume_with_disconnect(), timeout)
            else:
                await consume_with_disconnect()
        except asyncio.CancelledError:
            await notify_cancel("caller task cancelled")
            raise
        except (asyncio.TimeoutError, ConnectionError, BrokenPipeError):
            await notify_cancel("timeout or caller disconnect")
        except Exception:
            logger.exception("graph result callback failed")
            await notify_cancel("graph result callback failed")

    def _reachable_global_param_names(self, gid: str, graph_call: str) -> list[str]:
        parser = self.graph_parsers.get(gid)
        if parser is None or not hasattr(parser, "get_reachable_nodes_for_graph_call"):
            return []
        names, _ = parser.get_reachable_nodes_for_graph_call(self.name, graph_call)
        return sorted(set(names or ()))

    def _reachable_global_param_groups(
        self, gid: str, graph_call: str,
    ) -> list[tuple[list[str], list[Dict[str, Any]]]]:
        parser = self.graph_parsers.get(gid)
        if parser is None:
            return []
        getter = getattr(parser, "get_reachable_global_param_groups", None)
        if not callable(getter):
            names = self._reachable_global_param_names(gid, graph_call)
            return [(names, self._discover_global_param_subscribers(gid))]
        resources = []
        for names, roles in getter(self.name, graph_call):
            resources.append((
                sorted(set(names)),
                self._discover_global_param_subscribers(gid, roles=set(roles)),
            ))
        return resources

    def _discover_global_param_subscribers(
        self, gid: str, roles: Optional[Set[str]] = None,
    ) -> list[Dict[str, Any]]:
        """Resolve downstream memory-manager subscribers once per GC.

        The canonical data route remains owned by the engine.  Preload is a
        resource concern, so discovering every live endpoint for the roles in
        the selected graph is safe and mirrors the old eager subscription.
        """

        if self.server_register is None or not hasattr(self.server_register, "get_all_roles"):
            return []
        plan = self.plans.get(gid)
        if plan is None:
            return []
        downstream_roles = {
            node.split(".", 1)[0] for node in plan.nodes
            if node.split(".", 1)[0] != self.name
        }
        if roles is not None:
            downstream_roles.intersection_update(roles)
        all_roles = self.server_register.get_all_roles()
        service_endpoints: list[tuple[str, str, int]] = []
        for role in sorted(downstream_roles):
            for meta in (all_roles.get(role, {}) or {}).values():
                service_endpoints.append((role, meta.ip, int(meta.port)))
        if not service_endpoints or not hasattr(self.server_register, "batch_get_mm_info"):
            return []
        mm_info = self.server_register.batch_get_mm_info(
            [(ip, port) for _, ip, port in service_endpoints]
        )
        subscribers: list[Dict[str, Any]] = []
        seen: Set[tuple[Any, ...]] = set()
        for role, ip, port in service_endpoints:
            mm_port, ipc_path = mm_info.get((ip, port), (None, None))
            if not mm_port:
                continue
            key = (role, ip, int(mm_port), ipc_path)
            if key in seen:
                continue
            seen.add(key)
            subscribers.append({
                "role": role,
                "ip": ip,
                "port": int(mm_port),
                "ipc_path": ipc_path,
            })
        return subscribers

    def _resolve_and_register_remote_addrs(
        self,
        session_id: str,
        *,
        gc_id: Optional[str] = None,
        plan: Optional[Any] = None,
        request_meta: Optional[Dict[str, Any]] = None,
        register_preload: bool = True,
    ) -> list[tuple[str, str, int]]:
        """Compatibility discovery helper without installing canonical routes.

        This only primes a legacy endpoint-aware transport and optional preload
        subscriptions.  ``CanonicalRouteCache`` remains the sole owner of a
        real GC route and still installs it lazily on first execution.
        """

        registry = self.server_register
        topology = getattr(self, "mgp", None)
        available_plans = getattr(topology, "plans", None) or self.plans
        if registry is None or not available_plans:
            return []

        from ..graph.graph_define import LoadBalance, RoundRobinLoadBalance
        from ..graph.graph_parser import _lb_info_to_instance

        candidate_plans = [plan] if plan is not None else list(available_plans.values())
        candidate_nodes = (
            set(getattr(plan, "nodes", ()))
            if plan is not None
            else set(getattr(topology, "all_nodes", ()))
            or {node for item in candidate_plans for node in getattr(item, "nodes", ())}
        )
        remote_nodes: list[tuple[str, str]] = []
        query: Dict[str, Dict[str, tuple[LoadBalance, int]]] = {}
        for node_key in sorted(candidate_nodes):
            parts = node_key.split(".")
            if len(parts) != 3 or parts[0] == self.name:
                continue
            role_name = parts[0]
            strategy: LoadBalance = RoundRobinLoadBalance()
            for candidate in candidate_plans:
                node = getattr(candidate, "interface_nodes", {}).get(node_key)
                if node is not None:
                    strategy = _lb_info_to_instance(getattr(node, "load_balance", None))
                    break
            remote_nodes.append((role_name, node_key))
            query.setdefault(role_name, {})[node_key] = (strategy, 1)
        if not remote_nodes:
            return []

        routes = registry.get_route_path(
            session_id,
            query,
            request_meta=request_meta,
        )
        transport = getattr(self, "_shared_transport", None) or self.transport
        endpoints: list[tuple[str, str, int]] = []
        for role_name, node_key in remote_nodes:
            candidates = routes.get(role_name, {}).get(node_key, ())
            if not candidates:
                continue
            ip, port, _dp_idx, ipc_path = candidates[0]
            register = getattr(transport, "register_remote_address", None)
            if callable(register):
                register(node_key, ip, port, ipc_path, gc_id=gc_id)
            endpoint = (role_name, ip, int(port))
            if endpoint not in endpoints:
                endpoints.append(endpoint)
        if register_preload and session_id and gc_id:
            self._register_preload_subscribers(session_id, endpoints, gc_id=gc_id)
        return endpoints

    def _register_preload_subscribers(
        self,
        session_id: str,
        downstream_role_addrs: Sequence[tuple[str, str, int]] | Mapping[str, tuple[str, int]],
        *,
        gc_id: str,
        param_names: Sequence[str] = ("kv_cache", "history_info"),
    ) -> None:
        """Reference-count legacy preload subscribers by complete RequestKey."""

        request = RequestKey(session_id, gc_id)
        normalized_addrs = (
            [(role, address[0], int(address[1]))
             for role, address in downstream_role_addrs.items()]
            if isinstance(downstream_role_addrs, Mapping)
            else [(role, ip, int(port)) for role, ip, port in downstream_role_addrs]
        )
        with self._preload_subscribers_lock:
            if request in self._preload_subscribed_by_gc:
                return
            addresses = [(ip, port) for _role, ip, port in normalized_addrs]
            mm_info = (
                self.server_register.batch_get_mm_info(addresses)
                if addresses and self.server_register is not None
                else {}
            )
            endpoint_keys: Set[tuple[Any, ...]] = set()
            newly_referenced: list[tuple[Any, ...]] = []
            for role_name, ip, service_port in normalized_addrs:
                mm_port, ipc_path = mm_info.get((ip, int(service_port)), (None, None))
                if not mm_port:
                    continue
                endpoint = (
                    session_id, role_name, ip, int(mm_port), ipc_path,
                    tuple(sorted(set(param_names))),
                )
                endpoint_keys.add(endpoint)
                if self._preload_subscriber_refs.get(endpoint, 0) == 0:
                    newly_referenced.append(endpoint)

            added: list[tuple[Any, ...]] = []
            try:
                for endpoint in newly_referenced:
                    sid, role_name, ip, mm_port, ipc_path, names = endpoint
                    result = self.memory_manager.add_session_subscribers(
                        param_names=list(names), session_id=sid, remote_ip=ip,
                        remote_port=mm_port, ipc_path=ipc_path, role=role_name,
                    )
                    if result is not None and not all(result.get(name) is True for name in names):
                        raise RuntimeError(f"failed to add preload subscribers: {result!r}")
                    added.append(endpoint)
            except Exception:
                for endpoint in reversed(added):
                    sid, role_name, ip, mm_port, ipc_path, names = endpoint
                    with contextlib.suppress(Exception):
                        self.memory_manager.remove_session_subscribers(
                            param_names=list(names), session_id=sid, remote_ip=ip,
                            remote_port=mm_port, ipc_path=ipc_path, role=role_name,
                        )
                raise

            for endpoint in endpoint_keys:
                self._preload_subscriber_refs[endpoint] = (
                    self._preload_subscriber_refs.get(endpoint, 0) + 1
                )
            self._preload_subscribed_by_gc[request] = endpoint_keys

    def _unregister_preload_subscribers(self, session_id: str, *, gc_id: str) -> bool:
        request = RequestKey(session_id, gc_id)
        with self._preload_subscribers_lock:
            endpoints = self._preload_subscribed_by_gc.get(request)
            if endpoints is None:
                return True
            final_endpoints = [
                endpoint for endpoint in endpoints
                if self._preload_subscriber_refs.get(endpoint, 0) == 1
            ]
            try:
                for endpoint in final_endpoints:
                    sid, role_name, ip, mm_port, ipc_path, names = endpoint
                    result = self.memory_manager.remove_session_subscribers(
                        param_names=list(names), session_id=sid, remote_ip=ip,
                        remote_port=mm_port, ipc_path=ipc_path, role=role_name,
                    )
                    if result is not None and not all(result.get(name) is True for name in names):
                        raise RuntimeError(f"failed to remove preload subscribers: {result!r}")
            except Exception:
                logger.exception("preload subscriber cleanup failed for %r", request)
                return False

            for endpoint in endpoints:
                remaining = self._preload_subscriber_refs.get(endpoint, 0) - 1
                if remaining > 0:
                    self._preload_subscriber_refs[endpoint] = remaining
                else:
                    self._preload_subscriber_refs.pop(endpoint, None)
            self._preload_subscribed_by_gc.pop(request, None)
            return True

    @contextlib.asynccontextmanager
    async def _global_param_groups_lifecycle(
        self,
        *,
        request: RequestKey,
        resources: Sequence[
            tuple[Sequence[str], Sequence[Mapping[str, Any]]]
        ],
        ttl_ms: int = 60_000,
        on_lease_lost: Optional[Callable[[], Any]] = None,
    ):
        async with contextlib.AsyncExitStack() as stack:
            for param_names, subscribers in resources:
                if not param_names:
                    continue
                await stack.enter_async_context(
                    self._session_global_params_lifecycle(
                        request=request,
                        param_names=list(param_names),
                        subscribers=list(subscribers),
                        ttl_ms=ttl_ms,
                        on_lease_lost=on_lease_lost,
                    )
                )
            yield

    @contextlib.asynccontextmanager
    async def _session_global_params_lifecycle(
        self,
        *,
        request: Optional[RequestKey] = None,
        session_id: Optional[str] = None,
        owner_id: Optional[str] = None,
        param_names: Sequence[str],
        subscribers: Optional[Sequence[Mapping[str, Any]]] = None,
        downstream_role_addrs: Optional[Sequence[tuple[str, str, int]]] = None,
        ttl_ms: int = 60_000,
        on_lease_lost: Optional[Callable[[], Any]] = None,
    ):
        """Acquire, renew and release one request resource lease exactly once."""

        if not param_names:
            yield
            return
        if request is None:
            request = RequestKey(str(session_id or ""), str(owner_id or ""))
        elif session_id is not None or owner_id is not None:
            if session_id not in (None, request.session_id) or owner_id not in (None, request.gc_id):
                raise ValueError("legacy lifecycle identity disagrees with request")
        resolved_subscribers = [dict(item) for item in (subscribers or ())]

        def refresh_subscribers() -> None:
            if not downstream_role_addrs or self.server_register is None:
                return
            mm_info = self.server_register.batch_get_mm_info(
                [(ip, int(port)) for _role, ip, port in downstream_role_addrs]
            )
            known = {
                (item["role"], item["ip"], item["port"], item.get("ipc_path"))
                for item in resolved_subscribers
            }
            for role_name, ip, service_port in downstream_role_addrs:
                mm_port, ipc_path = mm_info.get((ip, int(service_port)), (None, None))
                identity = (role_name, ip, int(mm_port), ipc_path) if mm_port else None
                if identity is not None and identity not in known:
                    resolved_subscribers.append({
                        "role": role_name, "ip": ip, "port": int(mm_port),
                        "ipc_path": ipc_path,
                    })
                    known.add(identity)

        await asyncio.to_thread(refresh_subscribers)
        stop = asyncio.Event()
        acquired = False

        def apply(action: str) -> Any:
            return self.memory_manager.session_global_params_lifecycle(
                action=action,
                session_id=request.session_id,
                owner_id=request.gc_id,
                param_names=list(param_names),
                subscribers=[dict(item) for item in resolved_subscribers],
                ttl_ms=ttl_ms,
            )

        async def renew() -> None:
            while True:
                try:
                    await asyncio.wait_for(stop.wait(), ttl_ms / 3000.0)
                    return
                except asyncio.TimeoutError:
                    pass
                await asyncio.to_thread(refresh_subscribers)
                ok = await asyncio.to_thread(apply, "renew")
                if ok is not True:
                    ok = await asyncio.to_thread(apply, "acquire")
                if ok is True:
                    continue
                if on_lease_lost is not None:
                    result = on_lease_lost()
                    if inspect.isawaitable(result):
                        await result
                raise RuntimeError(
                    f"session lifecycle lease lost: session={request.session_id} "
                    f"owner={request.gc_id}"
                )

        renew_task: Optional[asyncio.Task] = None
        renew_error: Optional[BaseException] = None
        try:
            # ``asyncio.to_thread`` cannot stop the worker after its awaiting
            # task is cancelled. A STOP can arrive while the MM acquire RPC is
            # in flight; abandoning that worker lets it install an owner after
            # this context manager has decided it never entered, leaking the
            # lease until its TTL expires. Settle the shielded RPC first so the
            # normal ``finally`` can release any owner actually installed.
            acquire_task = asyncio.create_task(
                asyncio.to_thread(apply, "acquire"),
                name=f"gp-acquire:{request.gc_id}",
            )
            acquire_cancellation: Optional[asyncio.CancelledError] = None
            while not acquire_task.done():
                try:
                    await asyncio.shield(acquire_task)
                except asyncio.CancelledError as exc:
                    acquire_cancellation = exc
            acquire_result = acquire_task.result()
            if acquire_result is True:
                acquired = True
            if acquire_cancellation is not None:
                raise acquire_cancellation
            if acquire_result is not True:
                raise RuntimeError(
                    "failed to acquire session global params lifecycle: "
                    f"session={request.session_id} owner={request.gc_id}"
                )
            renew_task = asyncio.create_task(renew(), name=f"gp-renew:{request.gc_id}")
            yield
        finally:
            stop.set()
            if renew_task is not None:
                try:
                    await renew_task
                except asyncio.CancelledError:
                    pass
                except BaseException as exc:
                    renew_error = exc
            if acquired:
                try:
                    await asyncio.to_thread(apply, "release")
                except Exception:
                    logger.exception("global parameter release failed for %r", request)
            if renew_error is not None:
                raise renew_error

    # ------------------------------------------------------------------
    # Migrated helpers
    # ------------------------------------------------------------------

    def _collect_self_methods_as_forward(self) -> None:
        nodes = {node for plan in self.plans.values() for node in plan.interface_nodes}
        for node in nodes:
            parts = node.split(".")
            if len(parts) != 3 or parts[0] != self.name:
                continue
            method = getattr(self, parts[-1], None)
            if method is not None and callable(method):
                strategy = next(
                    (plan.batching_strategy(node) for plan in self.plans.values()
                     if node in plan.interface_nodes),
                    "NoBatching",
                )
                if strategy == "DynamicBatching":
                    wrapped = self._make_batched_forward(
                        parts[-1], method
                    )
                elif strategy == "ContinueBatching":
                    wrapped = self._make_continue_batched_forward(
                        parts[-1], method
                    )
                else:
                    wrapped = self._maybe_wrap_legacy_forward(method, node)
                self._forward_fns[node] = self._wrap_cancellable_forward(
                    parts[-1], wrapped
                )

    def _resolve_cancel_hook(self, interface: str) -> Optional[CancelHook]:
        with self._active_cancel_lock:
            if interface not in self._cancel_hooks:
                self._cancel_hooks[interface] = bind_cancel_hook(self, interface)
            return self._cancel_hooks[interface]

    def _enter_cancel_interface(
        self,
        request: RequestKey,
        interface: str,
        *,
        node_key: str = "",
        activation_id: str = "",
        dp_idx: Optional[int] = None,
    ) -> tuple[Optional[int], bool]:
        """Open the exact business-hook execution window.

        Endpoint publication and the tombstone read share one Redis
        transaction.  Therefore a concurrent cancel either discovers this
        endpoint or this method observes the fence before business code runs.
        """

        hook = self._resolve_cancel_hook(interface)
        token: Optional[int] = None
        first = False
        if hook is not None:
            key = (request, interface)
            with self._active_cancel_lock:
                entry = self._active_cancel_interfaces.get(key)
                if entry is None:
                    entry = _ActiveCancelInterface(hook)
                    self._active_cancel_interfaces[key] = entry
                    first = True
                self._next_cancel_interface_token += 1
                token = self._next_cancel_interface_token
                entry.members[token] = (node_key, activation_id, dp_idx)

        registry = self.server_register
        if registry is None:
            return token, False
        try:
            if hook is not None and first:
                register = getattr(registry, "register_cancel_interface", None)
                if callable(register):
                    cancelled = bool(register(
                        request.session_id,
                        request.gc_id,
                        interface,
                        ROUTE_CANCEL_GRAPH_CALL,
                    ))
                    logger.info(
                        "[cancel.register] role=%s request=%r interface=%s "
                        "endpoint=%s:%s pre_cancelled=%s",
                        self.name,
                        request,
                        interface,
                        self.ip,
                        self.port,
                        cancelled,
                    )
                    return token, cancelled
            # The engine already probes before scheduling the activation.
            # Reuse its bounded cache here instead of issuing a second Redis
            # GET immediately before the forward.  The first hook endpoint
            # registration above remains atomic with its tombstone read.
            return token, self._activation_cancel_probe(request)
        except Exception:
            logger.exception(
                "cancel marker/endpoint registration failed for %r/%s",
                request,
                interface,
            )
            return token, False

    def _leave_cancel_interface(
        self, request: RequestKey, interface: str, token: Optional[int],
    ) -> None:
        if token is None:
            return
        key = (request, interface)
        with self._active_cancel_lock:
            entry = self._active_cancel_interfaces.get(key)
            if entry is None:
                return
            entry.members.pop(token, None)
            if not entry.members:
                self._active_cancel_interfaces.pop(key, None)
                if not entry.done.done():
                    entry.done.set_result(None)

    async def _invoke_active_cancel_hook(
        self, context: InterfaceCancelContext,
    ) -> HookResult:
        key = (context.request, context.interface_name)
        with self._active_cancel_lock:
            entry = self._active_cancel_interfaces.get(key)
            if entry is None:
                hook = None
                members: tuple[tuple[str, str, Optional[int]], ...] = ()
            else:
                hook = entry.hook
                members = tuple(entry.members.values())
        active_context = InterfaceCancelContext(
            request=context.request,
            cancel_id=context.cancel_id,
            reason=context.reason,
            role=self.name,
            interface_name=context.interface_name,
            node_keys=tuple(dict.fromkeys(item[0] for item in members if item[0])),
            activation_ids=tuple(
                dict.fromkeys(item[1] for item in members if item[1])
            ),
            dp_indices=tuple(
                dict.fromkeys(item[2] for item in members if item[2] is not None)
            ),
        )
        return await self._cancel_hook_invoker.invoke(hook, active_context)

    def _wrap_cancellable_forward(
        self, interface: str, forward: Callable[..., Any],
    ) -> Callable[..., Any]:
        # Resolve once during Role construction so an invalid business hook
        # signature fails before the first request.
        self._resolve_cancel_hook(interface)

        async def wrapped(payload: Mapping[str, Any]):
            from ..execution import current_forward_invocation

            invocation = current_forward_invocation()
            request = invocation.request
            if self._local_cancel_reason(request) is not None:
                token, cancelled_before_start = None, True
            else:
                token, cancelled_before_start = self._enter_cancel_interface(
                    request,
                    interface,
                    node_key=invocation.node_key,
                    activation_id=invocation.activation_id,
                    dp_idx=(
                        int(invocation.user_meta["dp_room"])
                        if "dp_room" in invocation.user_meta else None
                    ),
                )
            if cancelled_before_start:
                # The hook was never entered.  Remove the active window before
                # installing the process-local fence so the hook proxy cannot
                # mistake preemption for an in-flight backend call.
                self._leave_cancel_interface(request, interface, token)
                await self._cancel_request_local(
                    request,
                    cancel_id=uuid.uuid4().hex,
                    reason="cancelled before interface start",
                )
                logger.info(
                    "[cancel.preempt_before_start] role=%s request=%r interface=%s",
                    self.name,
                    request,
                    interface,
                )
                # Baseline semantics: a tombstoned request whose business hook
                # has not started produces an empty forward.  The local cancel
                # above fences and drains its graph context; leaking
                # CancelledError across the ZMQ handler boundary only turns an
                # expected preemption into a spurious transport error.
                return
            try:
                value = forward(payload)
                if inspect.isawaitable(value):
                    value = await value
                if value is None:
                    return
                if isinstance(value, Mapping):
                    yield value
                    return
                if hasattr(value, "__aiter__"):
                    iterator = value.__aiter__()
                    try:
                        async for item in iterator:
                            yield item
                    finally:
                        await close_async_iterator(iterator)
                    return
                if isinstance(value, Iterable) and not isinstance(
                    value, (str, bytes, bytearray)
                ):
                    for item in value:
                        yield item
                    return
                raise TypeError(
                    "forward result must be mapping, iterable, async iterable, "
                    "awaitable, or None"
                )
            finally:
                self._leave_cancel_interface(request, interface, token)

        return wrapped

    def _request_meta_from_invocation(self) -> RequestMeta:
        from ..execution import current_forward_invocation

        invocation = current_forward_invocation()
        return RequestMeta(
            session_id=invocation.request.session_id,
            dp_room=int(invocation.user_meta.get("dp_room", 0)),
            meta=dict(invocation.user_meta.get("_request_meta", {})),
            user_meta={
                key: value for key, value in invocation.user_meta.items()
                if key not in {"_request_meta", "dp_room"}
            },
            gc_id=invocation.request.gc_id,
            config_from_graph=dict(invocation.config),
        )

    def _wrap_legacy_inputs(self, values: Mapping[str, Any] | list) -> Any:
        """Use the migrated MemoryManager wire shape when it is available.

        The old transport reconstructed an inline tensor on every receive via
        ``TensorMeta.is_tensor``/``copy_output_to_input``.  Same-process
        token-path delivery deliberately skips that wire round-trip, so an
        out-of-pool tensor wrapped as ``AllocationInfo(value=tensor.tolist())``
        must be materialized here.  Otherwise legacy forwards observe a Python
        list from ``get_real_tensor`` instead of the original ``torch.Tensor``.

        The legacy receive compatibility rule is intentionally based on the
        inline value's numeric dtype and shape, not on ``AllocationInfo.size``:
        parser outputs such as ``text_ids`` originate as ``list[int]`` and
        therefore have ``size=None``, but legacy downstream forwards still
        consumed them as tensors.  String/control lists remain ordinary lists.
        """

        from ..runtime.models import GroupedInputs

        if isinstance(values, GroupedInputs):
            return GroupedInputs(
                (self._wrap_legacy_inputs(group) for group in values),
                extras=values._extras,
            )

        wrap = getattr(self.memory_manager, "wrap_output_for_return", None)
        if wrap is None:
            return dict(values)
        import torch

        from omni_flow.data_flow.tensor_meta import TensorMeta
        from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo

        def materialize_inline_tensor(value: AllocationInfo) -> AllocationInfo:
            if (
                not isinstance(value.value, (list, tuple))
                or not value.shape
                or str(value.dtype) in {"str", "None"}
            ):
                return value
            dtype = getattr(torch, str(value.dtype).split(".")[-1], None)
            if dtype is None:
                return value
            try:
                tensor = torch.tensor(value.value, dtype=dtype)
                expected_shape = tuple(value.shape)
                if tuple(tensor.shape) != expected_shape:
                    tensor = tensor.reshape(expected_shape)
                return replace(value, value=tensor)
            except (TypeError, ValueError, RuntimeError):
                # Preserve the previous compatibility fallback: if an unusual
                # dtype/value cannot be materialized, let the business method
                # surface the same value rather than changing routing behavior.
                return value

        def allocation_infos(value: Any) -> Optional[list[AllocationInfo]]:
            if isinstance(value, AllocationInfo):
                return [value]
            if (
                isinstance(value, (list, tuple))
                and value
                and all(isinstance(item, AllocationInfo) for item in value)
            ):
                return list(value)
            # ABC first-N aggregation preserves one value per selected frame.
            # Across the legacy MemoryManager boundary each frame value is
            # already ``list[AllocationInfo]``, so N>1 naturally becomes a
            # nested list.  The old activate_by wrapper flattened those frame
            # dictionaries before invoking the business method; reproduce
            # that shape here without changing ordinary nested Python lists.
            if (
                isinstance(value, (list, tuple))
                and value
                and all(
                    isinstance(group, (list, tuple))
                    and group
                    and all(isinstance(item, AllocationInfo) for item in group)
                    for group in value
                )
            ):
                return [item for group in value for item in group]
            return None

        result: Dict[str, Any] = {}
        for key, value in values.items():
            infos = allocation_infos(value)
            if infos is not None:
                result[key] = [materialize_inline_tensor(item) for item in infos]
                continue
            if isinstance(value, TensorMeta) or (
                isinstance(value, (list, tuple))
                and value
                and all(isinstance(item, TensorMeta) for item in value)
            ):
                result[key] = value
                continue
            try:
                wrapped = wrap({key: value})[key]
                infos = allocation_infos(wrapped)
                result[key] = (
                    [materialize_inline_tensor(item) for item in infos]
                    if infos is not None
                    else wrapped
                )
            except Exception:
                # Baseline compatibility: structured request envelopes (for
                # example LongCat-LION's nested input_request) are not MM
                # fields.  They stay as ordinary Python values until the local
                # parser splits out top-level tensor fields.
                result[key] = value
        return result

    def _maybe_wrap_legacy_forward(self, method: Callable[..., Any], node_key: str) -> Callable[..., Any]:
        try:
            parameters = list(inspect.signature(method).parameters.values())
        except (TypeError, ValueError):
            return method
        positional = [
            parameter for parameter in parameters
            if parameter.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        has_var_keyword = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )
        # Keep the old Role facade's compatibility test: a bound legacy
        # forward has exactly ``(meta, input_params)`` positional parameters.
        # Framework/decorator-owned keyword-only parameters do not change that
        # business contract.  In particular Ray adds ``_ray_trace_ctx`` to
        # ``@torch.no_grad()``-decorated async-generator methods before actor
        # construction; counting every signature parameter would otherwise
        # register those methods as one-payload forwards and call them with the
        # wrong ABI.
        if len(positional) != 2 or has_var_keyword:
            return method

        async def wrapped(payload: Mapping[str, Any]) -> Any:
            meta = self._request_meta_from_invocation()
            result = method(meta, self._wrap_legacy_inputs(payload))
            return await result if inspect.isawaitable(result) else result

        return wrapped

    async def _localize_media_inputs(
        self, input_params: Any,
    ) -> tuple[Any, Any]:
        """Give detached Role work independent ownership of media inputs."""

        store = self._media_store
        if store is None or not contains_media_uri(input_params):
            return input_params, None
        task = asyncio.create_task(
            asyncio.to_thread(store.localize_media_tree, input_params),
            name=f"media-localize:{self.name}",
        )
        cancellation: Optional[asyncio.CancelledError] = None
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                if cancellation is None:
                    cancellation = exc
            except BaseException:
                pass
        try:
            localized, lease = task.result()
        except BaseException as exc:
            if cancellation is not None:
                raise cancellation from exc
            raise
        if cancellation is not None:
            lease.release()
            raise cancellation
        return localized, lease

    def _make_batched_forward(
        self, interface_name: str, raw_method: Callable[..., Any]
    ) -> Callable[[Mapping[str, Any]], Any]:
        async def batched(payload: Mapping[str, Any]) -> Any:
            meta = self._request_meta_from_invocation()
            assert meta.request_key is not None
            input_params = self._wrap_legacy_inputs(payload)
            input_params, media_lease = await self._localize_media_inputs(
                input_params
            )
            try:
                prepare = getattr(self, "_prepare_dynamic_batch", None)
                if callable(prepare):
                    admission = prepare(interface_name, meta, input_params)
                    if inspect.isawaitable(admission):
                        admission = await admission
                    if admission is not None:
                        if not isinstance(admission, DynamicBatchAdmission):
                            raise TypeError(
                                "_prepare_dynamic_batch must return "
                                "DynamicBatchAdmission or None"
                            )
                        if admission.completed:
                            return admission.result
                        input_params = admission.input_params
                manager = self._get_batching_manager(interface_name, raw_method)
                self._timeline.mark("dynamic_batch_enqueue_begin")
                submission = manager.enqueue_request(
                    meta.request_key,
                    meta,
                    input_params,
                    asyncio.get_running_loop(),
                    input_lease=media_lease,
                )
                media_lease = None
                self._timeline.mark("dynamic_batch_enqueue_end")
            finally:
                if media_lease is not None:
                    media_lease.release()
            try:
                result = await submission
                self._timeline.mark("dynamic_batch_result_available")
                return result
            except asyncio.CancelledError:
                manager.cancel_request(meta.request_key)
                raise

        return batched

    def _make_continue_batched_forward(
        self, interface_name: str, raw_method: Callable[..., Any]
    ) -> Callable[[Mapping[str, Any]], Any]:
        async def continued(payload: Mapping[str, Any]):
            meta = self._request_meta_from_invocation()
            assert meta.request_key is not None
            manager = self._get_continue_batching_manager(interface_name, raw_method)
            input_params, media_lease = await self._localize_media_inputs(
                self._wrap_legacy_inputs(payload)
            )
            iterator = manager.iterate(
                meta.request_key, meta, input_params
            ).__aiter__()
            try:
                async for frame in iterator:
                    yield frame
            except asyncio.CancelledError:
                manager.cancel_request(meta.request_key)
                raise
            finally:
                try:
                    await close_async_iterator(iterator)
                finally:
                    try:
                        manager.forget_request(meta.request_key)
                    finally:
                        if media_lease is not None:
                            media_lease.release()

        return continued

    def _get_continue_batching_manager(
        self, interface_name: str, raw_method: Callable[..., Any]
    ) -> ContinueBatchingManager:
        manager = self._continue_batching_managers.get(interface_name)
        if manager is not None:
            return manager
        with self._batching_managers_lock:
            manager = self._continue_batching_managers.get(interface_name)
            if manager is None:
                def forward_one(
                    request_key: RequestKey,
                    meta: RequestMeta,
                    input_params: Dict[str, Any],
                ) -> Any:
                    del request_key
                    return raw_method(meta, input_params)

                manager = ContinueBatchingManager(forward_one)
                self._continue_batching_managers[interface_name] = manager
            return manager

    def _get_batching_manager(
        self, interface_name: str, raw_method: Callable[..., Any]
    ) -> DynamicBatchingManager:
        manager = self._batching_managers.get(interface_name)
        if manager is not None:
            return manager
        with self._batching_managers_lock:
            manager = self._batching_managers.get(interface_name)
            if manager is not None:
                return manager
            settings = (
                (self.config.get("dynamic_batching", {}) or {}).get(interface_name, {})
                if isinstance(self.config, dict) else {}
            ) or {}
            manager = DynamicBatchingManager(
                interface_name=f"{self.name}.{interface_name}",
                forward_fn=self._wrap_batch_resource_management(
                    interface_name, raw_method
                ),
                max_batch_size=int(settings.get("max_batch_size", 32)),
                max_wait_ms=float(settings.get("max_wait_ms", 20.0)),
                max_concurrent_batches=int(settings.get("max_concurrent_batches", 1)),
                loop=getattr(self.http_server, "worker_loop", None),
            )
            self._batching_managers[interface_name] = manager
            return manager

    def _wrap_batch_resource_management(
        self, interface_name: str, method: Callable[..., Any]
    ) -> Callable[[Dict[str, Any]], Any]:
        async def invoke(batch_map: Dict[str, Any]):
            member_requests = list(dict.fromkeys(
                meta.request_key
                for meta, _ in batch_map.values()
                if getattr(meta, "request_key", None) is not None
            ))
            if not member_requests:
                raise RuntimeError(
                    f"dynamic batch {interface_name} has no request owners"
                )
            dispatch_ids = list(batch_map)
            batch_rid = f"batch::{interface_name}::{dispatch_ids[0]}::{len(dispatch_ids)}"
            try:
                parameters = inspect.signature(method).parameters
                value = method(batch_map, batch_rid) if len(parameters) >= 2 else method(batch_map)
                if inspect.isawaitable(value):
                    value = await value
                if hasattr(value, "__aiter__"):
                    iterator = value.__aiter__()
                    try:
                        async for item in iterator:
                            yield item
                    finally:
                        await close_async_iterator(iterator)
                elif inspect.isgenerator(value):
                    for item in value:
                        yield item
                elif value is not None:
                    yield value
            finally:
                reassign = getattr(self.memory_manager, "reassign_tmp_cache_refs", None)
                if reassign is not None:
                    reassign(batch_rid, member_requests)

        return invoke

    def _acquire_request_cache_limit_lock(self, session_id: str) -> Optional[RequestCountLimitLock]:
        self.request_limiter.limit = self.session_request_count_limit
        request_key = RequestKey(
            str(session_id), f"legacy-request-limit:{uuid.uuid4().hex}"
        )
        lease = self.request_limiter.try_acquire(request_key)
        if lease is None:
            return None
        return RequestCountLimitLock(
            self,
            str(session_id),
            _lease=lease,
            _request_key=request_key,
        )

    def _bound_global_param_names(self) -> Set[str]:
        result: Set[str] = set()
        for parser in self.graph_parsers.values():
            for node in parser.structured_graph.all_nodes:
                if getattr(node, "role", None) == self.name:
                    result.update(
                        item.name for item in getattr(node, "global_parameters", ())
                        if getattr(item, "name", None)
                    )
        return result

    def _bound_global_param_equivalents(self) -> Dict[str, str]:
        """Return ``capability -> graph resource name`` for this Role.

        The graph resource name is used for MM isolation and lifecycle leases;
        ``GlobalParameters.equivalent`` is used only for functional dispatch.
        A Role cannot bind two resources claiming the same capability because
        canonical compute calls would otherwise be ambiguous.
        """
        definitions = self._global_parameter_definitions()
        result: Dict[str, str] = {}
        for parser in self.graph_parsers.values():
            for node in parser.structured_graph.all_nodes:
                if getattr(node, "role", None) != self.name:
                    continue
                for item in getattr(node, "global_parameters", ()):
                    name = getattr(item, "name", None)
                    params = definitions.get(
                        str(name), getattr(item, "params", None)
                    )
                    equivalent = getattr(params, "equivalent", None) or name
                    if not name or not equivalent:
                        continue
                    previous = result.get(str(equivalent))
                    if previous is not None and previous != str(name):
                        raise ValueError(
                            f"role {self.name!r} binds multiple global parameters "
                            f"equivalent to {equivalent!r}: {previous!r}, {name!r}"
                        )
                    result[str(equivalent)] = str(name)
        return result

    def _global_parameter_definitions(self) -> Dict[str, Any]:
        """Resolve graph-resource definitions shared through GP references."""
        definitions: Dict[str, Any] = {}
        for parser in self.graph_parsers.values():
            graph = parser.structured_graph
            for item in getattr(graph, "global_parameters", ()):
                name = getattr(item, "name", None)
                params = getattr(item, "params", None)
                if not name or params is None or getattr(params, "is_ref", False):
                    continue
                previous = definitions.get(str(name))
                if previous is not None and previous is not params:
                    raise ValueError(
                        f"global parameter {name!r} has multiple definitions"
                    )
                definitions[str(name)] = params
        return definitions

    def _bound_global_param_recomputability(self) -> Dict[str, bool]:
        """Return ``graph resource name -> recomputable`` for this Role."""
        definitions = self._global_parameter_definitions()
        result: Dict[str, bool] = {}
        for parser in self.graph_parsers.values():
            for node in parser.structured_graph.all_nodes:
                if getattr(node, "role", None) != self.name:
                    continue
                for item in getattr(node, "global_parameters", ()):
                    name = getattr(item, "name", None)
                    if not name:
                        continue
                    params = definitions.get(
                        str(name), getattr(item, "params", None)
                    )
                    value = bool(getattr(params, "recomputable", False))
                    previous = result.get(str(name))
                    if previous is not None and previous != value:
                        raise ValueError(
                            f"global parameter {name!r} has inconsistent "
                            "recomputability"
                        )
                    result[str(name)] = value
        return result

    def _bound_global_param_name(self, equivalent: str) -> Optional[str]:
        """Resolve a functional capability to this Role's graph resource."""
        return self._bound_global_param_equivalents().get(str(equivalent))

    def _configure_global_parameter_equivalents(self) -> None:
        configure = getattr(
            getattr(self, "memory_manager", None),
            "set_global_parameter_equivalents",
            None,
        )
        if callable(configure):
            configure(self._bound_global_param_equivalents())

    def _configure_global_parameter_capabilities(self) -> None:
        """Publish functional aliases and cache-rebuild policy to the MM."""
        self._configure_global_parameter_equivalents()
        configure = getattr(
            getattr(self, "memory_manager", None),
            "set_global_parameter_recomputability",
            None,
        )
        if callable(configure):
            configure(self._bound_global_param_recomputability())

    def wait_lower_order_roles_ready(self, timeout: float = 600.0, poll_interval: float = 2.0) -> None:
        roles: Set[str] = set()
        orders: Dict[str, int] = {}
        for parser in self.graph_parsers.values():
            graph = parser.structured_graph
            roles.update(getattr(graph, "roles", ()) or ())
            orders.update(getattr(graph, "role_launch_orders", {}) or {})
        lower = [role for role in roles if orders.get(role, 0) < orders.get(self.name, 0)]
        if not lower:
            return
        expected: Dict[str, int] = {}
        groups = (
            (self.resource_config or {})
            .get("resources", {})
            .get("resource_groups", [])
        )
        for group in groups:
            min_group_count = int(group.get("min_group_count", 1))
            if min_group_count == 0:
                continue
            for role_config in group.get("roles", ()) or ():
                role_name = role_config.get("name", "")
                if role_name not in lower:
                    continue
                resource = role_config.get("resource") or {}
                replicas = int(
                    resource.get("replicas", role_config.get("replicas", 1))
                )
                expected[role_name] = (
                    expected.get(role_name, 0) + min_group_count * replicas
                )
        for role_name in lower:
            expected.setdefault(role_name, 1)

        from ..discovery.register import ServiceRegistry

        probe = ServiceRegistry(
            role_name=self.name,
            ip=self.ip or "0.0.0.0",
            port=self.port or 0,
            dp_size=0,
            node_world_size=self.node_world_size,
            node_rank=self.node_rank,
            redis_host=self._redis_host,
            redis_port=self._redis_port,
            redis_db=self._redis_db,
            redis_password=self._redis_password,
            heartbeat_interval=0.02,
            query_interval=-1,
        )
        started_at = time.time()
        try:
            while True:
                missing = []
                for role_name, required in expected.items():
                    actual = len(probe._load_role_from_redis(role_name))
                    if actual < required:
                        missing.append(f"{role_name}({actual}/{required})")
                if not missing:
                    return
                if time.time() - started_at >= timeout:
                    raise TimeoutError(
                        "lower-order roles not ready: " + ", ".join(missing)
                    )
                time.sleep(poll_interval)
        finally:
            try:
                probe.stop()
            except Exception:
                pass

    @staticmethod
    def _gen_gc_id(name: str, session_id: str) -> str:
        return f"{name}_{session_id}_{uuid.uuid4().hex[:10]}"

    @staticmethod
    def all_to_list(value: Any) -> Any:
        try:
            from omni_flow.data_flow.tensor_meta import TensorMeta
        except ImportError:  # pragma: no cover
            TensorMeta = ()  # type: ignore[assignment]
        if TensorMeta and isinstance(value, TensorMeta):
            return RoleImpl.all_to_list(value.value) if not value.is_tensor else None
        if isinstance(value, dict):
            return {key: RoleImpl.all_to_list(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [RoleImpl.all_to_list(item) for item in value]
        try:
            import torch

            if isinstance(value, torch.Tensor):
                return value.tolist()
        except ImportError:
            pass
        return value


__all__ = [
    "GraphCallHandle",
    "GraphCallResult",
    "NullMemoryManager",
    "RequestMeta",
    "RequestCountLimitLock",
    "RoleImpl",
]
