"""Application/MM/asyncio boundaries for the independent native Role engine."""
from __future__ import annotations
from omni_flow.utils.native_runtime.hook_adapters import async_implementation, paired_async_hook
from omni_flow.utils.native_runtime import asyncio as bridge_asyncio

import asyncio
import contextlib
from collections.abc import Iterable, Mapping
import inspect
import json
import logging
import os
import threading
import time
import uuid
import weakref

from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.http_context import current_http_exchange
from omni_flow.control_flow._native import NativeServiceRegistry as ServiceRegistry
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.execution import _await_native, EngineGraphCall
from omni_flow.control_flow.sdk.graph import assemble_graph_parsers, build_name_to_gid
from omni_flow.control_flow.sdk.protocol import RequestKey, PROTOCOL_VERSION
from omni_flow.control_flow.sdk.resources import SessionLockManager
from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
from omni_flow.control_flow.sdk.resources import session_global_params_lifecycle, global_param_groups_lifecycle
from omni_flow.control_flow.sdk.role_lifecycle import wait_lower_order_roles_ready, environment_kwargs, fill_from_env, from_env, is_alive, runtime_is_alive
from omni_flow.utils.cpu_affinity import apply_cpu_affinity_from_env
from omni_flow.control_flow.sdk.batching import DynamicBatchAdmission, DynamicBatchingManager, ContinueBatchingManager, _role_batch_callback
from omni_flow.utils.native_runtime.callbacks import close_async_iterator, is_async_coroutine_callable
from omni_flow.control_flow.sdk.timeline import setup as setup_timeline
from omni_flow.control_flow.sdk import timeline_collector as collector
from omni_flow.control_flow.sdk import compute_observability as _compute_obs
from omni_flow.control_flow.sdk.transport_zmq import ZmqServer, ZmqTransport
from omni_flow.control_flow.sdk.transport import DEFAULT_CAPABILITIES, ROUTE_STATUS, ROUTE_DRAIN, ROUTE_NATIVE_SNAPSHOT, ROUTE_CANCEL_GRAPH_CALL, ROUTE_TIMELINE_CTRL, ROUTE_TIMELINE_DUMP, ROUTE_TIMELINE_REQUEST_TRACE
from omni_flow.control_flow.sdk.transport import Endpoint
from omni_flow.control_flow._native import TransportWireCodec
from omni_flow.control_flow.sdk.role_results import GraphCallHandle, GraphCallResult, RequestMeta
from omni_flow.control_flow.sdk.role_transport import _NativeMetaAdapter, _AllocationInfoAdapter
from omni_flow.control_flow.sdk.role_transport import _ServiceRouteResolver
from omni_flow.control_flow.sdk.role_transport import MaterializationBoundary
from omni_flow.control_flow.sdk.role_lifecycle import CancelHookInvoker, InterfaceCancelContext, bind_cancel_hook
from omni_flow.control_flow.sdk.role_admission import AdmittedResourceHandle, RequestResourceScopeRegistry
from omni_flow.control_flow.sdk.role_compat_guards import validate_async_resource_hooks
from omni_flow.control_flow.sdk.role_batching_bridge import (
    get_batching_manager,
    get_continue_batching_manager,
    make_batched_forward,
    make_continue_batched_forward,
    native_batch_resources,
)

_logger = logging.getLogger(__name__)


class NullMemoryManager:
    """Inline and arena-owned local values without physical Data Flow resources."""
    supports_media = False
    global_params_scope = 'request'

    def __init__(self):
        self._native_resources = native().NoPhysicalResources()
        NullMemoryManager._validate_native_overrides(self)

    def _validate_native_overrides(self):
        # The old SDK methods could own real business cleanup even when the
        # declared parameter set was empty. Never inherit an empty provider
        # while silently skipping such an actual implementation.
        for name in ('get_real_tensor', 'release_tmp_cache', 'cancel_resource_waiters',
                     'session_global_params_lifecycle', 'reassign_tmp_cache_refs',
                     'begin_request', 'prepare_request_release', 'finish_request',
                     'wait_disconnect', 'stop', 'native_async_method'):
            for attribute in (name, name + '_async'):
                if getattr(self, attribute, None) is not None:
                    raise TypeError(f'{attribute} requires a native resource service; Python no-resource overrides are unsupported')
        if not is_default_hook(self.global_params_final_handle, _DEFAULT_NULL_FINAL_HANDLE):
            raise TypeError('global_params_final_handle requires a native resource service; Python no-resource overrides are unsupported')

    def _native_binding(self):
        NullMemoryManager._validate_native_overrides(self)
        binding = vars(self).get('_native_resources')
        if binding is None:
            raise TypeError('no-physical-resources startup binding was not initialized')
        return binding

    def native_request_service(self):
        return NullMemoryManager._native_binding(self).request_service()

    def native_control_service(self):
        return NullMemoryManager._native_binding(self).request_service()

    def native_admission_service(self):
        return NullMemoryManager._native_binding(self).request_service()

    def native_cleanup_service(self):
        return NullMemoryManager._native_binding(self).cleanup_service(), None

    def global_params_final_handle(self):
        # Once-only startup declaration; there is no Python request cleanup.
        return NullMemoryManager._native_binding(self).global_params_final_handle()


_DEFAULT_NULL_FINAL_HANDLE = NullMemoryManager.global_params_final_handle


class RoleImpl(SessionLockManager, MaterializationBoundary):
    _env_kwargs = staticmethod(environment_kwargs)
    fill_from_env = fill_from_env
    from_env = from_env
    _session_global_params_lifecycle = session_global_params_lifecycle
    _global_param_groups_lifecycle = global_param_groups_lifecycle
    wait_lower_order_roles_ready = wait_lower_order_roles_ready
    _status = property(
        lambda self: self._admission.role_status(self._shutdown.status),
        lambda self, status: self._admission.set_role_status(status))
    is_alive = is_alive
    _DEFAULT_HEALTH_STALL_TIMEOUT_S = None

    def __init__(self, name, graph_path, config=None, global_config=None,
                 resource_config=None, redis_host='127.0.0.1', redis_port=6379,
                 redis_db=0, redis_password=None, dp_size=1,
                 only_master_serve=None, only_master_server=None, local_dp_ranks=None, server_port=0,
                 server_register_query_interval=0.05, master_addr=None, master_port=None,
                 node_rank=0, node_world_size=1, node_num_accelerators=0, *, memory_manager=None,
                 service_registry=None, transport=None, http_server=None,
                 engine=None, engine_factory=None, _stub_forward_fns=None,
                 _compiled_plans=None, _test_mode=False, capability_checker=None,
                 redis_connection=None, compute_service=None, **kwargs):
        SessionLockManager.__init__(self)
        if not _test_mode:
            apply_cpu_affinity_from_env(component=f'role:{name}')
        redis_connection = redis_connection or os.environ.get("OMNI_FLOW_REDIS_CONNECTION")
        self.name, self.graph_path = name, graph_path
        self.config, self.global_config = dict(config or {}), dict(global_config or {})
        self.resource_config = dict(resource_config or {})
        # Startup-only ABI handle; native lifecycle owns request release fences.
        self._compute_service = compute_service
        loadbalance = getattr(self, '_interface_loadbalance', None)
        if loadbalance is not None and (not isinstance(loadbalance, native().RustImplementation)
                                       or loadbalance.kind != 'load_balance'):
            raise TypeError('_interface_loadbalance requires a Rust load_balance implementation; Python functions are not supported')
        self._test_mode = _test_mode
        self.node_rank, self.node_world_size = node_rank, node_world_size
        self.node_num_accelerators = node_num_accelerators
        self.master_addr, self.master_port = master_addr, master_port
        self.dp_size = native().role_effective_dp_size(
            dp_size, node_rank, node_world_size, only_master_serve, only_master_server, local_dp_ranks)
        self.boot_id = uuid.uuid4().hex
        self._redis_host, self._redis_port = redis_host, redis_port
        self._redis_db, self._redis_password = redis_db, redis_password
        self.server_register_query_interval = server_register_query_interval
        self._server_port = server_port
        config_values = native().role_config_values(self.config)
        global_values = native().role_config_values(self.global_config)
        self._data_delivery_policies = native().DataDeliveryPolicies(self.name, config_values, global_values)
        from omni_flow.control_flow.sdk.backpressure import BackpressureConfig
        self.backpressure = BackpressureConfig(**native().role_backpressure_values(
            config_values, global_values, {name: os.environ['OMNI_FLOW_BACKPRESSURE_' + name.upper()]
                for name in ('poll_interval_ms', 'warn_after_ms', 'warn_interval_ms')
                if 'OMNI_FLOW_BACKPRESSURE_' + name.upper() in os.environ}))
        self.max_running_requests = int(native().role_running_limit(
            name, config_values, global_values, native().role_config_values(self.resource_config),
        ))
        self._session_request_count_limit = -1
        self._admission = native().RoleAdmission(self.max_running_requests, -1, _test_mode)
        self.running_limiter = self._admission.running_limiter
        self.request_limiter = self._admission.session_limiter
        self.graph_parsers = {} if _compiled_plans or _test_mode else assemble_graph_parsers(graph_path, role_label=name)
        self.plans = dict(_compiled_plans or {
            gid: parser.compile() for gid, parser in self.graph_parsers.items()
        })
        # Only graphs compiled by this assembly share a metadata snapshot.
        # Injected/serialized plans must use their actual parser metadata.
        self._graph_metadata = None
        self._graph_metadata_parsers = {}
        if self.graph_parsers and not _compiled_plans:
            self._graph_metadata = native().RoleGraphMetadata.from_plans(
                self.name, {gid: plan for gid, plan in self.plans.items()})
            self._graph_metadata_parsers = {
                gid: (parser, self.plans[gid]) for gid, parser in self.graph_parsers.items()}
        self.plan = next(iter(self.plans.values()), None)
        self._metadata_only = bool(self.plans) and all(
            not isinstance(plan, native().CompiledGraph) for plan in self.plans.values())
        self._name_to_gid = build_name_to_gid(self.graph_parsers) if self.graph_parsers else {}
        if not self._name_to_gid and self.plans:
            if self._metadata_only:
                self._name_to_gid = {name.rsplit('.', 1)[-1]: gid for gid, plan in self.plans.items()
                                     for name in plan.graph_call_nodes}
            else:
                self._name_to_gid = native().role_plan_name_to_gid(
                    {gid: plan for gid, plan in self.plans.items()})
        self._forward_fns = dict(_stub_forward_fns or {})
        # Startup bindings are common nodes or (compiled graph, node) overrides.
        self._engine_forward_fns = {}
        self._forward_legacy = {}
        self._engines = {}
        self._configured_engines = set()
        self._engine_lock = threading.RLock()
        self._business_loop = None
        self._bootstrap_transport = None
        if engine is not None:
            if not isinstance(engine, ControlFlowEngine):
                raise TypeError('Rust Role requires an independent native ControlFlowEngine')
            if len(self.plans) > 1:
                raise ValueError('one injected engine cannot serve multiple compiled plans')
            self._engines[next(iter(self.plans), 'default')] = engine
        self._engine_factory = engine_factory
        self._started = False
        self._start_error = None
        self._resource_receiver = None
        self._local_mm_health = (True, '', '')
        self._health_sync_future = None
        self._health_sync_stop = False
        self._health_downgraded_status = False
        self._shutdown = native().RoleShutdown()
        self._shutdown_binding_lock = threading.RLock()
        self._native_close_plan = None
        self._timeline = setup_timeline(self.name, self.config, self.global_config)
        self.http_server, self.server_register, self.transport = http_server, service_registry, transport
        self._validate_native_request_registry()
        self.memory_manager = memory_manager
        self.ip = self.port = self.instance_id = None
        self._capability_checker = capability_checker
        self._batching_managers = {}
        self._batching_managers_lock = threading.RLock()
        self._batching_specs = {}
        self._continue_batching_managers = {}
        self._media_store = None
        self._media_scopes = None
        self._media_staging_enabled = False
        self._cancel_hooks = {}
        self._cancel_hook_lock = threading.Lock()
        self._cancel_hook_invoker = CancelHookInvoker()
        self._active_cancel_interfaces = native().ActiveCancelInterfaces(
            name, service_registry)
        self._origin_plans = {}
        self._cancel_coordinator = None
        self._native_local_cancel = False
        self._cancel_dispatcher = None
        self._gp_leases = native().RoleLeaseBoundary()
        self._resources = native().RequestResourceCoordinator()
        self._admitted_resource_scopes = RequestResourceScopeRegistry()
        RoleImpl._validate_native_preload_binding(self)
        self._resource_state = native().ResourceCompatibility(self._resources)
        if _test_mode:
            self.memory_manager = memory_manager if memory_manager is not None else NullMemoryManager()
            RoleImpl._bind_native_memory_resources(self)
            self._configure_global_parameter_capabilities()
            self._prepare_forward_fns()
            return
        if not _test_mode:
            os.environ['__OMNI_FLOW_ROLE__'] = name
            os.environ['__OMNI_FLOW_BOOT_ID__'] = self.boot_id
            os.environ.setdefault('__OMNI_FLOW_REDIS_HOST__', redis_host)
            os.environ.setdefault('__OMNI_FLOW_REDIS_PORT__', str(redis_port))
            os.environ.setdefault('__OMNI_FLOW_REDIS_DB__', str(redis_db))
        if self.http_server is None:
            from omni_flow.control_flow.sdk import transport_zmq as server_module
            self.http_server = server_module.ZmqServer(port=server_port, role_name=name)
        self._register_application_routes()
        self.http_server.start()
        self.ip, self.port = self.http_server.get_local_ip(), self.http_server.get_actual_port()
        self.instance_id = f'{self.ip}:{self.port}'
        os.environ['__OMNI_FLOW_INSTANCE_ID__'] = self.instance_id
        if self.memory_manager is None:
            if _test_mode:
                self.memory_manager = NullMemoryManager()
            else:
                from omni_flow.data_flow.client.manager import NativeDataFlowManager
                self.memory_manager = NativeDataFlowManager(http_server=self.http_server)
        RoleImpl._bind_native_memory_resources(self)
        if self.server_register is None:
            resource_scheduling = (self.resource_config.get('resources') or {}).get('scheduling')
            role_scheduling = (self.config or {}).get('scheduling')
            merged_scheduling = None
            if isinstance(resource_scheduling, Mapping) or isinstance(role_scheduling, Mapping):
                merged_scheduling = {}
                if isinstance(resource_scheduling, Mapping):
                    merged_scheduling.update(resource_scheduling)
                if isinstance(role_scheduling, Mapping):
                    merged_scheduling.update(role_scheduling)
            self.server_register = ServiceRegistry.connect(
                role_name=name, ip=self.ip, port=self.port, dp_size=self.dp_size,
                node_world_size=node_world_size, node_rank=node_rank,
                redis_host=redis_host, redis_port=redis_port, redis_db=redis_db,
                redis_password=redis_password, redis_connection=redis_connection, query_interval=server_register_query_interval,
                ipc_path=self.http_server.ipc_path,
                memory_manager_port=getattr(self.memory_manager, '_mm_port', None),
                memory_manager_ipc_path=getattr(self.memory_manager, '_mm_ipc_path', None),
                boot_id=self.boot_id,
                scheduling=merged_scheduling,
            )
        if isinstance(self.server_register, native().NativeServiceRegistry):
            memory_load_service = getattr(self.memory_manager, 'native_admission_service', None)
            self.server_register.bind_load_source(
                self._admission,
                memory_load_service() if callable(memory_load_service) else None,
                (self.config or {}).get('load_reporting'),
                getattr(self, '_interface_loadbalance', None),
            )
        self._configure_global_parameter_capabilities()
        self._prepare_forward_fns()
        self._interface_metric_reporters = {}

    def register_interface_metrics_reporter(self, interface: str, reporter) -> None:
        iface = str(interface or "").strip()
        if not iface or not callable(reporter):
            return
        self._interface_metric_reporters[iface] = reporter

    def update_interface_load_metrics(self, interface: str, metrics) -> None:
        iface = str(interface or "").strip()
        if not iface or not isinstance(metrics, Mapping):
            return
        reg = getattr(self, "server_register", None)
        updater = getattr(reg, "update_interface_load_metrics", None)
        if not callable(updater):
            return
        cleaned = {}
        for key, value in metrics.items():
            name = str(key or "").strip()
            if not name:
                continue
            try:
                num = float(value)
            except (TypeError, ValueError):
                continue
            if num == num and num not in (float("inf"), float("-inf")):
                cleaned[name] = num
        if cleaned:
            updater(iface, cleaned)

    def refresh_interface_load_metrics(self, interface: str) -> None:
        iface = str(interface or "").strip()
        reporter = getattr(self, "_interface_metric_reporters", {}).get(iface)
        if callable(reporter):
            metrics = reporter()
            if isinstance(metrics, Mapping):
                self.update_interface_load_metrics(iface, metrics)

    def register_interface_metrics_service(self, interface: str, service) -> None:
        iface = str(interface or "").strip()
        if not iface or service is None:
            return
        reg = getattr(self, "server_register", None)
        registrar = getattr(reg, "register_interface_metrics_service", None)
        if callable(registrar):
            registrar(iface, service)

    def record_interface_metrics(self, interface: str, metrics) -> None:
        iface = str(interface or "").strip()
        if not iface or not isinstance(metrics, Mapping):
            return
        reg = getattr(self, "server_register", None)
        recorder = getattr(reg, "record_interface_metrics", None)
        if not callable(recorder):
            return
        cleaned = {}
        for key, value in metrics.items():
            name = str(key or "").strip()
            if not name:
                continue
            try:
                num = float(value)
            except (TypeError, ValueError):
                continue
            if num == num and num not in (float("inf"), float("-inf")):
                cleaned[name] = num
        if cleaned:
            recorder(iface, cleaned)

    def _build_default_infrastructure(self):
        if self.transport is not None:
            return
        timeout = native().role_send_timeout_ms(os.environ.get('__OMNI_FLOW_SEND_TIMEOUT__'))
        endpoint = Endpoint(role=self.name, instance_id=self.instance_id or f'{self.name}:local',
                            boot_id=self.boot_id, ip=self.ip or '', port=self.port or 0,
                            ipc_path=getattr(self.http_server, 'ipc_path', '') or '')
        if self._metadata_only:
            # An explicitly injected metadata-only Plan is sufficient for
            # infrastructure inspection. Executing it requires a native plan.
            self.transport = ZmqTransport(
                self.http_server, local_endpoint=endpoint,
                codec=TransportWireCodec(adapters=(_NativeMetaAdapter(), _AllocationInfoAdapter())),
                memory_manager=self.memory_manager, send_timeout=timeout / 1000,
                delivery_policy=self._data_delivery_policy)
            return
        self.transport = ZmqTransport({
            'role': endpoint.role, 'instance_id': endpoint.instance_id, 'boot_id': endpoint.boot_id,
            'ip': endpoint.ip, 'port': endpoint.port, 'ipc_path': endpoint.ipc_path, 'dp_idx': None,
        }, self.server_register, timeout_ms=timeout, plans=self.plans)

    @property
    def session_request_count_limit(self):
        return self.request_limiter.limit

    @session_request_count_limit.setter
    def session_request_count_limit(self, value):
        self.request_limiter.limit = value

    def _register_application_routes(self):
        for path, callback in (
            (ROUTE_STATUS, self._handle_status),
            (ROUTE_DRAIN, self._handle_drain),
            (ROUTE_NATIVE_SNAPSHOT, self._handle_native_snapshot),
            (ROUTE_CANCEL_GRAPH_CALL, self._handle_cancel_graph_call),
            (ROUTE_TIMELINE_DUMP, self._handle_timeline_dump),
            (ROUTE_TIMELINE_CTRL, self._handle_timeline_ctrl),
            (ROUTE_TIMELINE_REQUEST_TRACE, self._handle_timeline_request_trace),
            ('/profiler/control', self._handle_profiler_control),
        ):
            self.http_server.register_route(path, callback, run_in_worker=False)
        self._add_http_route_path(self.http_server)

    def _add_http_route_path(self, http_server):
        """Subclass boundary for application routes before the server starts."""

    @staticmethod
    async def _request_body(body):
        return await body.json() if callable(getattr(body, 'json', None)) else body

    def start(self):
        if self._started:
            return
        if self._test_mode:
            for initialize in vars(self).get('_interface_initializers', ()):
                initialize(self)
            self._admission.open()
            self._started = True
            return
        had_media_store = self._media_store is not None
        try:
            # Parsers must bind the same scope owner that terminal cleanup uses.
            # NativeDataFlowManager is already initialized in Role.__init__.
            if not self._metadata_only:
                self._build_media_store()
            for initialize in vars(self).get('_interface_initializers', ()):
                initialize(self)
            self._build_default_infrastructure()
            if self._metadata_only:
                if callable(getattr(self.transport, 'set_bootstrap', None)):
                    self.transport.set_bootstrap(self._bootstrap_remote_handler)
                if callable(getattr(self.transport, 'register_routes', None)):
                    self.transport.register_routes()
                self._admission.open()
                self.server_register.start()
                self._start_resource_receiver()
                self._start_session_job_cleaner()
                self._started = True
                self._start_health_sync()
                self._watch_memory_manager()
                return
            self._active_cancel_interfaces = native().ActiveCancelInterfaces(
                self.name, self.server_register)
            self._install_cancel_coordinator(self.http_server.worker_loop)
            if self.transport is None:
                self.transport = ZmqTransport({
                    'role': self.name, 'instance_id': self.instance_id, 'boot_id': self.boot_id,
                    'ip': self.ip, 'port': self.port, 'ipc_path': self.http_server.ipc_path,
                    'dp_idx': None,
                }, self.server_register, plans=self.plans, timeout_ms=native().role_send_timeout_ms(
                    os.environ.get('__OMNI_FLOW_SEND_TIMEOUT__')))
            self._install_production_admission(self.transport)
            self.transport._native.configure_delivery(
                self.name, self.config, self.global_config)
            self.http_server._transport = self.transport
            self._build_media_store()
            for gid, plan in self.plans.items():
                bindings = {item['node_key']: item for item in native().role_forward_bindings(
                    self.name, {gid: plan}, self.config)}
                if gid in self._engines:
                    self._configure_native_engine(self._engines[gid], gid)
                    continue
                if self._engine_factory is None:
                    engine = ControlFlowEngine(
                        plan, graph_id=gid, local_role=self.name,
                        worker_count=int(os.environ.get('OMNI_FLOW_NATIVE_FORWARD_WORKERS', '4')),
                        loop=self.http_server.worker_loop, transport=self.transport,
                    )
                else:
                    engine = self._engine_factory(plan, self._forward_fns_for_plan(gid),
                        transport=self.transport, graph_id=gid, local_role=self.name)
                    if not isinstance(engine, ControlFlowEngine):
                        raise TypeError('a production Rust engine factory must return the native ControlFlowEngine')
                self._configure_native_engine(engine, gid)
                for node in plan.nodes:
                    if node.startswith(self.name + '.interface.'):
                        interface = node.split('.interface.', 1)[1]
                        forward = self._engine_forward_fns.get((gid, node), self._engine_forward_fns.get(node, self._forward_fns.get(node, getattr(self, interface, None))))
                        if forward is None:
                            raise AttributeError(f'role {self.name} has no business interface {interface}')
                        spec = bindings[node]
                        self._register_engine_forward(engine, node, interface, forward, spec)
                self._engines[gid] = engine
            for name in self._name_to_gid:
                self._native_origin_plan(name)
            self._admission.open()
            self.server_register.start()
            self._start_resource_receiver()
            self._start_session_job_cleaner()
            self.memory_manager.global_params_final_handle()
            self._started = True
            self._start_health_sync()
            self._watch_memory_manager()
        except BaseException as exc:
            self._start_error = str(exc)
            self._admission.close_admission()
            if not had_media_store and self._media_store is not None:
                try:
                    self._close_media_store()
                except BaseException as cleanup:
                    raise BaseExceptionGroup("Role startup and native media cleanup failed", [exc, cleanup]) from None
            raise

    def _wrap_legacy_inputs(self, value):
        return native().wrap_legacy_inputs(value, self.memory_manager)

    def _prepare_forward_fns(self):
        plans = {gid: plan for gid, plan in self.plans.items() if isinstance(plan, native().CompiledGraph)}
        for spec in native().role_forward_bindings(self.name, plans, self.config):
            node, interface = spec['node_key'], spec['interface_name']
            if node in self._forward_legacy:
                continue
            method = self._forward_fns.get(node, getattr(self, interface, None))
            if method is None:
                continue
            if isinstance(method, native().RustImplementation):
                if method.kind == 'forward' and spec['adapter'] == 'plain':
                    self._engine_forward_fns[node] = method
                    self._forward_fns[node] = method
                    self._forward_legacy[node] = False
                    continue
                if method.kind == 'batch_forward' and spec['adapter'] == 'dynamic':
                    self._batching_specs[interface] = spec
                    self._get_batching_manager(interface, method)
                    self._engine_forward_fns[node] = method
                    self._forward_fns[node] = method
                    self._forward_legacy[node] = False
                    continue
                raise TypeError('native role interface requires a Rust forward with plain inputs or batch_forward with dynamic batching')
            initialize = getattr(method, '_omni_initialize', None)
            if initialize is not None:
                initializers = self.__dict__.setdefault('_interface_initializers', set())
                initializers.add(initialize)
            adapter = {'dynamic': self._make_batched_forward,
                       'continue': self._make_continue_batched_forward,
                       'plain': self._plain_forward}[spec['adapter']]
            adapted, legacy = adapter(spec, method)
            self._engine_forward_fns[node] = adapted
            self._forward_fns[node] = self._sdk_forward_window(interface, adapted, legacy)
            self._forward_legacy[node] = legacy

    def _validate_async_resource_hooks(self):
        validate_async_resource_hooks(self)

    def _ensure_native_lifecycle(self):
        RoleImpl._validate_async_resource_hooks(self)
        RoleImpl._validate_native_preload_binding(self)
        lifecycle = vars(self).get('_native_lifecycle')
        if lifecycle is None:
            loop = getattr(self.http_server, 'worker_loop', None) or self._business_loop
            if loop is None:
                loop = asyncio.get_running_loop()
            binding = self._ensure_role_dispatcher(loop)
            lifecycle = self._native_lifecycle = native().RoleLifecycle(
                self.memory_manager, self._resources, self._active_cancel_interfaces,
                binding.port,
                registry=self.server_register, media=self._media_scopes,
                compute_service=self._compute_service,
                inbound_override=(None if is_default_hook(self._release_request_inbound_media, _DEFAULT_INBOUND_MEDIA_RELEASE)
                                  else self._release_request_inbound_media))
            self._resources.set_native_lifecycle(
                lifecycle,
                is_default_hook(self._release_request_resources, _DEFAULT_REQUEST_RESOURCE_RELEASE)
                and is_default_hook(self._perform_request_resource_release, _DEFAULT_PERFORM_RESOURCE_RELEASE)
                and is_default_hook(self._release_request_inbound_media, _DEFAULT_INBOUND_MEDIA_RELEASE))
            receive = vars(self).get('_receive_payload_boundary')
            if receive is not None:
                lifecycle.add_arena(receive._arena)
            for engine in self._engines.values():
                if isinstance(engine, ControlFlowEngine):
                    lifecycle.add_arena(engine.boundary._arena)
        return lifecycle

    def _configure_native_engine(self, engine, gid):
        if not isinstance(engine, ControlFlowEngine) or gid in self._configured_engines:
            return
        RoleImpl._validate_async_resource_hooks(self)
        RoleImpl._bind_lease_factory(self, [(sorted(self._bound_global_param_names()), [])])
        self._active_cancel_interfaces.validate_async_queries()
        loop = getattr(self.http_server, 'worker_loop', None) or self._business_loop
        if loop is None:
            loop = asyncio.get_running_loop()
        engine.bind_owner_loop(loop)
        self._ensure_role_dispatcher(loop)
        service_factory = getattr(self.memory_manager, 'native_control_service', None)
        default_resource_cancel = is_default_hook(self._cancel_resource_waiters, _DEFAULT_CANCEL_RESOURCE_WAITERS)
        service = service_factory() if callable(service_factory) and default_resource_cancel else None
        if default_resource_cancel and service is None:
            raise TypeError('default resource cancellation requires a native_control_service binding')
        if service is not None:
            waiters = vars(self).get('_capacity_waiters')
            native_waiters = None if waiters is None else getattr(waiters, '_native', None)
            if waiters is not None and (not isinstance(native_waiters, native().PublicTransport)
                    or not is_default_hook(waiters.wake, _DEFAULT_TRANSPORT_CAPACITY_WAKE)):
                raise TypeError('custom capacity wake requires a native notification binding')
            engine.configure_resource_callbacks(engine.resource_uncertain_fn,
                native_service=service, active_interfaces=self._active_cancel_interfaces,
                native_capacity_waiters=native_waiters)
        else:
            engine.configure_resource_callbacks(engine.resource_uncertain_fn, self._cancel_resource_waiters)
        engine._native.set_timeline_recorder(self._timeline)
        engine.boundary.configure_memory(self.memory_manager)
        engine.boundary.configure_timeline(self._timeline)
        engine.boundary.configure_media(self._media_store)
        lifecycle = self._ensure_native_lifecycle()
        lifecycle.add_arena(engine.boundary._arena)
        engine._native.set_role_boundary(
            self._admission, self._finalize_request_resources, gid, self._resources,
            self._before_terminal_resources, self._gp_leases,
            shutdown=self._shutdown, memory_manager=self.memory_manager,
            lifecycle=lifecycle,
            default_pre_cleanup=is_default_hook(self._before_terminal_resources, _DEFAULT_BEFORE_TERMINAL),
            default_finalize=(
                is_default_hook(self._finalize_request_resources, _DEFAULT_FINALIZE_RESOURCES)
                and is_default_hook(getattr(self._admit_resources, '__func__', None), _DEFAULT_RESOURCE_ADMISSION)
                and is_default_hook(getattr(self._release_admitted_resources, '__func__', None), _DEFAULT_RELEASE_ADMITTED_RESOURCES)
            ))
        if not is_default_hook(engine.close, _DEFAULT_ENGINE_CLOSE):
            raise TypeError('engine close override requires a native close binding')
        self._shutdown.register_engine(engine)
        engine._async_initialization = True
        self._configured_engines.add(gid)
        if self._native_local_cancel:
            self._cancel_coordinator.add_engine(engine._native)

    def _forward_fns_for_plan(self, gid):
        configured = {key[1]: forward for key, forward in self._engine_forward_fns.items()
                      if isinstance(key, tuple) and len(key) == 2 and key[0] == gid}
        return {**self._forward_fns, **configured} if configured else self._forward_fns

    def _ensure_engine(self, gid):
        with self._engine_lock:
            if gid in self._engines:
                engine = self._engines[gid]
                self._configure_native_engine(engine, gid)
                return engine
            if gid not in self.plans:
                raise KeyError(f"unknown graph_id {gid!r}")
            plan = self.plans[gid]
            if self._engine_factory is not None:
                engine = self._engine_factory(plan, self._forward_fns_for_plan(gid),
                    transport=self.transport, graph_id=gid, local_role=self.name)
                if not isinstance(engine, ControlFlowEngine):
                    raise TypeError('a production Rust engine factory must return the native ControlFlowEngine')
                self._configure_native_engine(engine, gid)
                self._engines[gid] = engine
                return engine
            if not self._test_mode:
                raise RuntimeError('Role must start before accepting graph work')
            if not isinstance(plan, native().CompiledGraph):
                raise TypeError('graph execution requires a native compiled plan; the injected Plan contains metadata only')
            self._business_loop = asyncio.get_running_loop()
            engine = ControlFlowEngine(plan, graph_id=gid, loop=self._business_loop,
                transport=self.transport, local_role=self.name if self.transport is not None else None)
            self._configure_native_engine(engine, gid)
            bindings = native().role_forward_bindings('*', {gid: plan}, self.config)
            for spec in bindings:
                node, interface = spec['node_key'], spec['interface_name']
                forward = self._engine_forward_fns.get((gid, node), self._engine_forward_fns.get(node, self._forward_fns.get(node)))
                if forward is None and node.startswith(self.name + '.interface.'):
                    forward = getattr(self, interface, None)
                if forward is None:
                    continue
                self._register_engine_forward(engine, node, interface, forward, spec)
            self._engines[gid] = engine
            return engine

    def _engine_for(self, gid):
        return self._ensure_engine(gid)

    def _data_delivery_policy(self, node):
        return self._data_delivery_policies.for_node(node)

    def _build_media_store(self):
        if self._media_store is not None:
            return
        from omni_flow.data_flow.client.media import MediaBlobStore
        options = native().role_media_options(self.config)
        self._media_staging_enabled = options.pop('enabled')
        options['capacity_bytes'] = int(options['capacity_bytes'])
        if not getattr(self.memory_manager, 'supports_media', True):
            if self._media_staging_enabled:
                raise ValueError('media staging requires a media-capable Data Flow client')
            return
        store = MediaBlobStore(
            memory_manager=self.memory_manager, capacity_bytes=options['capacity_bytes'])
        try:
            scopes = native().RoleMediaScopes(store)
        except BaseException as primary:
            try:
                store.close()
            except BaseException as cleanup:
                raise BaseExceptionGroup("media binding and native cleanup failed", [primary, cleanup]) from None
            raise
        self._media_store = store
        self._media_scopes = scopes
        lifecycle = vars(self).get("_native_lifecycle")
        if lifecycle is not None:
            lifecycle.set_media(self._media_scopes)
        for engine in self._engines.values():
            engine.boundary.configure_media(self._media_store)

    def _close_media_store(self):
        if self._media_scopes is not None:
            self._media_scopes.close()
            self._media_scopes = None
        store, self._media_store = self._media_store, None
        if store is not None:
            store.close()

    def stage_media_inputs(self, request, inputs):
        """Publish business-identified media under the role's request lifetime."""
        if self._media_scopes is None:
            raise RuntimeError('media publication requires a media-capable Data Flow client')
        return self._media_scopes.stage(request, inputs)

    @async_implementation(stage_media_inputs)
    async def stage_media_inputs_async(self, request, inputs):
        if self._media_scopes is None:
            raise RuntimeError('media publication requires a media-capable Data Flow client')
        return await self._media_scope_call('stage', request=request, inputs=inputs)

    async def _media_scope_call(self, method, **kwargs):
        binding = self._ensure_role_dispatcher(asyncio.get_running_loop())
        return await bridge_asyncio.call_native(
            getattr(self._media_scopes, method + '_async'), native().NativeCompletionPort,
            dispatcher=binding.port, **kwargs)

    def _compiled_graph_metadata(self):
        bindings = getattr(self, '_graph_metadata_parsers', {})
        if (len(bindings) == len(self.graph_parsers) == len(self.plans)
                and all(self.graph_parsers.get(gid) is parser and self.plans.get(gid) is plan
                        for gid, (parser, plan) in bindings.items())):
            return getattr(self, '_graph_metadata', None)
        return None

    def _bound_global_parameter_metadata(self):
        metadata = self._compiled_graph_metadata()
        if metadata is not None:
            return metadata.bound_global_parameters()
        return native().graph_collection('bound_global_parameters', {
            'graphs': {gid: parser.structured_graph for gid, parser in self.graph_parsers.items()
                       if hasattr(parser, 'structured_graph')},
            'role': self.name,
        })

    def _bound_global_param_names(self):
        return set(self._bound_global_parameter_metadata()['names'])

    def _bound_global_param_equivalents(self):
        return self._bound_global_parameter_metadata()['equivalents']

    def _bound_global_param_name(self, equivalent):
        return self._bound_global_param_equivalents().get(str(equivalent))

    def _configure_global_parameter_equivalents(self):
        configure = getattr(self.memory_manager, 'set_global_parameter_equivalents', None)
        if callable(configure):
            configure(self._bound_global_param_equivalents())

    def _configure_global_parameter_capabilities(self):
        self._configure_global_parameter_equivalents()

    def _discover_global_param_subscribers(self, gid, roles=None):
        registry = self.server_register
        plan = self.plans.get(gid)
        if not isinstance(registry, native().NativeServiceRegistry) or plan is None:
            return []
        return native().SessionLeaseCoordinator.subscribers(
            registry, self.name, sorted(plan.nodes),
            sorted(roles) if roles is not None else None)

    def _reachable_global_param_groups(self, gid, interface):
        if getattr(self.memory_manager, 'global_params_scope', 'session') == 'request':
            return []
        metadata = self._compiled_graph_metadata()
        if metadata is not None:
            return [(names, self._discover_global_param_subscribers(gid, roles))
                    for names, roles in metadata.reachable_global_param_groups(gid, interface)]
        parser = self.graph_parsers.get(gid)
        if parser is None:
            return []
        if not hasattr(parser, 'get_reachable_global_param_groups'):
            names, _ = parser.get_reachable_nodes_for_graph_call(self.name, interface)
            return [(names, self._discover_global_param_subscribers(gid))]
        return [(names, self._discover_global_param_subscribers(gid, roles))
                for names, roles in parser.get_reachable_global_param_groups(self.name, interface)]

    def _bind_lease_factory(self, resources):
        # Startup validation only. Check actual overrides BEFORE scope/empty
        # resource shortcuts: a business scope can own cleanup with no params.
        # Rust request initialization has no Python session-lease callback ABI.
        for name, default in (
                ('_bind_lease_factory', _DEFAULT_BIND_LEASE_FACTORY),
                ('_lease_factory', _DEFAULT_LEASE_FACTORY),
                ('_global_param_groups_lifecycle', _DEFAULT_GLOBAL_GROUPS_LIFECYCLE),
                ('_session_global_params_lifecycle', _DEFAULT_SESSION_LIFECYCLE)):
            if not is_default_hook(getattr(self, name, None), default):
                raise TypeError(f'{name} Python override is unsupported; bind native request-scoped Data Flow resource lifetime and cleanup')
            if getattr(self, name + '_async', None) is not None:
                raise TypeError(f'{name}_async Python override is unsupported; bind native request-scoped Data Flow resource lifetime and cleanup')
        if not getattr(self, '_native_physical_resources', True) and any(names for names, _ in resources):
            raise TypeError('named parameters require a physical native Data Flow service')
        if (getattr(self.memory_manager, 'global_params_scope', 'session') != 'request'
                and any(names for names, _ in resources)):
            raise TypeError('session-scoped Python parameter leases are unsupported; bind native request-scoped Data Flow resources')
        return None

    def _bind_native_memory_resources(self):
        # Startup-only native capability negotiation, never a Python type test.
        self._native_physical_resources = native().memory_has_physical_resources(self.memory_manager)
        if not self._native_physical_resources:
            for name, default in _NO_RESOURCE_ROLE_HOOKS:
                if not is_default_hook(getattr(self, name, None), default):
                    raise TypeError(f'{name} requires a native resource binding; inline-only Role cannot bypass Python cleanup overrides')

    def _validate_native_preload_binding(self):
        for name in ('_register_preload_subscribers', '_unregister_preload_subscribers',
                     '_resolve_and_register_remote_addrs', '_release_preload_subscribers'):
            for attribute in (name, name + '_async'):
                if getattr(self, attribute, None) is not None:
                    raise TypeError(f'{attribute} Python override is unsupported; preload lifetime must bind the native Data Flow request')

    def _validate_native_request_registry(self):
        registry = self.server_register
        if registry is not None and not isinstance(registry, native().NativeServiceRegistry):
            raise TypeError('request registry must bind NativeServiceRegistry; Python registry callbacks are unsupported')
        return registry

    def _lease_factory(self, request, resources, *, on_lease_lost=None, loop=None):
        raise TypeError('_lease_factory synchronous Python lease API is unsupported; native request initialization owns admission, cancellation and physical cleanup')

    async def _bootstrap_remote_handler(self, request, node_key, graph_id, origin):
        self._shutdown.begin()
        try:
            if graph_id not in self.plans:
                raise KeyError(f"unknown graph_id {graph_id!r}")
            native().role_validate_bootstrap_node(self.name, node_key, sorted(self.plans[graph_id].nodes))
            engine = self._ensure_engine(graph_id)
            return await engine.bootstrap_remote_handler(request, node_key, graph_id, origin)
        finally:
            self._shutdown.end()

    async def _before_terminal_resources(self, request, origin):
        await bridge_asyncio.call_native(self._ensure_native_lifecycle().before_terminal_async,
                                        native().NativeCompletionPort, request=request)


    @staticmethod
    def _gen_gc_id(name, session_id):
        return native().new_gc_id(name, session_id)

    @contextlib.asynccontextmanager
    async def temporary_resource_idle(self):
        """Declare a resource-free external-input wait in the current activation.

        The caller must hold no temporary tensors, mapped inputs or pending MM
        IO across this boundary, and must perform no MM operations inside it.
        Global parameters keep their existing session lifecycle. Rust retains
        the activation's cancellation/drain ownership and joins any idle cleanup
        before business execution resumes, including on exception/cancellation.
        """
        from omni_flow.control_flow.sdk.execution import current_forward_invocation
        invocation = current_forward_invocation()
        contexts = [context for engine in self._engines.values()
                    if (context := engine.context_for_request(invocation.request)) is not None
                    and invocation.node_key in context._native.coordinator_nodes()]
        if len(contexts) != 1:
            raise RuntimeError('resource-free wait requires one live invocation owner')
        owner = contexts[0]._native
        owner.begin_resource_free_wait(invocation.node_key, invocation.activation_id)
        try:
            yield
        finally:
            await bridge_asyncio.call_native_owned(
                owner.end_resource_free_wait_async, native().NativeCompletionPort,
                activation=invocation.activation_id)

    def _request_meta_from_invocation(self):
        from omni_flow.control_flow.sdk.execution import current_forward_invocation
        invocation = current_forward_invocation()
        return invocation.request_meta()

    def bind_rust_implementation(self, name, config=None, *, graph_names=(), forward_service=None):
        """Bind a linked Rust implementation, optionally with owned graph APIs.

        Call after Role startup when graph services are requested. The returned
        handle owns native services; graph calls never return through Python.
        """
        if graph_names and not self._started:
            raise RuntimeError('start Role before binding Rust graph services')
        graphs = {graph: self._native_origin_plan(graph) for graph in graph_names}
        compiled_graph_type = native().CompiledGraph
        for gid, plan in (getattr(self, 'plans', None) or {}).items():
            native_plan = plan if isinstance(plan, compiled_graph_type) else getattr(plan, '_native', None)
            if gid not in graphs and isinstance(native_plan, compiled_graph_type):
                graphs[gid] = native_plan
        service = getattr(self.memory_manager, 'native_request_service', None)
        memory = service() if callable(service) else None
        registry = self.server_register if isinstance(self.server_register, native().NativeServiceRegistry) else None
        output_factory = getattr(self.memory_manager, 'native_output_service', None)
        output_service = output_factory() if callable(output_factory) else None
        return native().RustImplementation(name, config, graphs, memory_service=memory,
                                           registry=registry, output_service=output_service,
            forward_service=forward_service, media_scopes=getattr(self, '_media_scopes', None))

    def _register_engine_forward(self, engine, node, interface, forward, spec):
        hook = self._resolve_cancel_hook(interface)
        interface_workers = self.config.get("interface_workers", {})
        if not isinstance(interface_workers, dict):
            raise ValueError("interface_workers must map interface names to positive worker counts")
        workers = interface_workers.get(interface)
        if workers is not None and (isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0):
            raise ValueError("interface_workers values must be positive integers")
        if isinstance(forward, native().RustImplementation):
            if forward.kind == 'batch_forward' and spec['adapter'] == 'dynamic' and interface in self._batching_managers:
                manager = self._batching_managers[interface]
                native_fwd = manager._native.native_forward(self._resources)
                engine.register_forward(node, native_fwd, active_interfaces=self._active_cancel_interfaces,
                                        interface=interface, has_cancel=(hook is not None), worker_count=workers)
                return
            if spec['adapter'] != 'plain' or self._forward_legacy.get(node, False):
                raise TypeError('Rust forward requires native plain activation inputs; Python batching/legacy adapters cannot be bypassed')
            engine.register_forward(node, forward, active_interfaces=self._active_cancel_interfaces,
                                    interface=interface, has_cancel=(hook is not None), worker_count=workers)
            return
        if (spec['adapter'] == 'dynamic'
                and self._media_store is None
                and not callable(getattr(self, '_prepare_dynamic_batch', None))
                and (self._native_output_capture() is None
                     or getattr(self.memory_manager, 'native_batch_resources', None) is not None)
                and interface in self._batching_managers):
            manager = self._batching_managers[interface]
            if hasattr(manager._native, 'native_forward'):
                native_fwd = manager._native.native_forward(self._resources)
                engine.register_forward(node, native_fwd, active_interfaces=self._active_cancel_interfaces,
                                        interface=interface, has_cancel=(hook is not None), worker_count=workers)
                return
        if workers is not None:
            raise ValueError("interface_workers currently requires a native Rust forward")
        if node in self._forward_legacy:
            legacy = self._forward_legacy[node]
        else:
            adapter = {
                'dynamic': self._make_batched_forward,
                'continue': self._make_continue_batched_forward,
                'plain': self._plain_forward,
            }[spec['adapter']]
            forward, legacy = adapter(spec, forward)
        engine.register_forward(
            node, forward, legacy=legacy,
            input_adapter=self._wrap_legacy_inputs if legacy else None,
            output_capture=self._native_output_capture(),
            active_interfaces=self._active_cancel_interfaces,
            interface=interface, has_cancel=(hook is not None))

    def _resolve_cancel_hook(self, interface):
        # Inspection and the bound business callable belong to Python.
        with self._cancel_hook_lock:
            if interface not in self._cancel_hooks:
                hook = bind_cancel_hook(self, interface)
                if self._cancel_coordinator is not None:
                    self._bind_rust_cancel_hook(interface, hook)
                self._cancel_hooks[interface] = hook
            return self._cancel_hooks[interface]

    def _bind_rust_cancel_hook(self, interface, hook):
        if hook is None:
            self._cancel_coordinator.register_framework_hook(interface)
        elif isinstance(hook.function, native().RustImplementation):
            self._cancel_coordinator.register_rust_hook(interface, hook.function)
        else:
            self._cancel_coordinator.register_python_hook(
                interface, hook, self._cancel_hook_invoker._flights)

    def _enter_cancel_interface(self, request, interface, *, node_key='',
                                activation_id='', dp_idx=None):
        admission = self._active_cancel_interfaces.enter(
            request, interface, self._resolve_cancel_hook(interface) is not None,
            node_key, activation_id, dp_idx)
        return admission['token'], admission['cancelled']

    async def _enter_cancel_interface_async(self, request, interface, *, node_key='',
                                            activation_id='', dp_idx=None):
        with bridge_asyncio.completion_scope(native().NativeCompletionPort) as port:
            pending, ticket = self._active_cancel_interfaces.enter_async(
                request, interface, self._resolve_cancel_hook(interface) is not None,
                asyncio.get_running_loop(), port, node_key=node_key,
                activation_id=activation_id, dp_idx=dp_idx)
            guard = await bridge_asyncio.join_owned(pending, on_cancel=ticket.cancel)
            admission = guard.take()
        if admission.get('control_error'):
            if admission['token'] is not None:
                self._leave_cancel_interface(request, interface, admission['token'])
            raise RuntimeError(admission['control_error'])
        return admission['token'], admission['cancelled']

    def _leave_cancel_interface(self, request, interface, token):
        self._active_cancel_interfaces.leave(request, interface, token)

    def _ensure_role_dispatcher(self, loop):
        # The caller's loop observes completion; callbacks retain the Role's
        # business-loop ownership, including HTTP ingress and foreign-loop close.
        # Serialize first registration with engine setup so resource callbacks
        # and engines cannot acquire different dispatchers.
        with self._engine_lock:
            if self._cancel_dispatcher is not None:
                return self._cancel_dispatcher
            owner_loop = (getattr(self.http_server, 'worker_loop', None)
                          or self._business_loop or loop)
            binding = bridge_asyncio.CallbackDispatcher(owner_loop, native().NativeDispatchPort, native().NativeCompletionPort)
            reference = weakref.ref(self)
            async def release_request(request, generation):
                role = reference()
                if role is None:
                    raise RuntimeError('physical resource release lost its Role SDK boundary')
                if is_default_hook(role._release_request_resources, _DEFAULT_REQUEST_RESOURCE_RELEASE):
                    release = role._perform_request_resource_release
                    if not is_async_coroutine_callable(release):
                        raise TypeError('_perform_request_resource_release requires an async business hook')
                    return await release(request)
                if not is_async_coroutine_callable(role._release_request_resources):
                    raise TypeError('_release_request_resources requires an async business hook')
                return await role._release_request_resources(request, generation)
            self._resources.set_async_callbacks(binding.port, release_request)
            self._cancel_dispatcher = binding
            return binding

    def _install_cancel_coordinator(self, loop):
        if self._cancel_coordinator is not None:
            return

        if not is_default_hook(self._cancel_graph_calls_local, _DEFAULT_CANCEL_GRAPH_CALLS_LOCAL):
            raise TypeError('_cancel_graph_calls_local Python override is unsupported; bind an async interface cancel hook or explicit invocation override')
        if not is_async_coroutine_callable(self._cancel_resource_waiters):
            raise TypeError('_cancel_resource_waiters requires an async business hook')
        # Enumerate actual admitted forward interfaces before serving requests.
        # Test-only local graphs can host every role; production binds this
        # Role's compiled forward declarations. Unknown HTTP interfaces do not
        # silently gain a framework/no-hook cancellation implementation.
        plans = {gid: plan for gid, plan in self.plans.items()
                 if isinstance(plan, native().CompiledGraph)}
        for spec in native().role_forward_bindings(
                '*' if self._test_mode else self.name, plans, self.config):
            self._resolve_cancel_hook(spec['interface_name'])
        override = self._invoke_active_cancel_hook
        if not is_default_hook(override, _DEFAULT_ACTIVE_CANCEL_HOOK):
            if not is_async_coroutine_callable(override):
                raise TypeError('_invoke_active_cancel_hook requires an async business hook')
        if not is_async_coroutine_callable(self._cancel_request_local):
            raise TypeError('_cancel_request_local requires an async business hook')

        max_cancel_hooks = self.config.get('max_concurrent_cancel_hooks', 32)
        if type(max_cancel_hooks) is not int or max_cancel_hooks <= 0:
            raise ValueError('max_concurrent_cancel_hooks must be a positive integer')
        service_factory = getattr(self.memory_manager, 'native_control_service', None)
        fence_hook = self._cancel_request_local
        default_fence = is_default_hook(fence_hook, _DEFAULT_CANCEL_REQUEST_LOCAL)
        service = service_factory() if callable(service_factory) and default_fence else None
        if default_fence and service is None:
            raise TypeError('default local cancellation requires a native_control_service binding')
        self._ensure_role_dispatcher(loop)
        self._cancel_coordinator = native().CancelCoordinator(
            self.name, str(self.ip or ''), int(self.port or 0), self._admission,
            None, None, self._cancel_dispatcher.port, self.server_register,
            active_interfaces=self._active_cancel_interfaces,
            max_concurrent_hooks=max_cancel_hooks)
        for interface, hook in self._cancel_hooks.items():
            self._bind_rust_cancel_hook(interface, hook)
        if not is_default_hook(override, _DEFAULT_ACTIVE_CANCEL_HOOK):
            self._cancel_coordinator.register_business_override(override)
        async def fence_callback(request, reason):
            if not is_async_coroutine_callable(fence_hook):
                raise TypeError('_cancel_request_local requires an async business hook')
            return await fence_hook(request, cancel_id='', reason=reason)
        self._cancel_coordinator.configure_local(
            self._gp_leases, service, None if service is not None else fence_callback)
        self._native_local_cancel = True
        for engine in self._engines.values():
            if isinstance(engine, ControlFlowEngine):
                self._cancel_coordinator.add_engine(engine._native)

    async def _cancel_resource_waiters(self, request):
        self._active_cancel_interfaces.mark_cancelled(request, 'request fenced')
        waiters = vars(self).get('_capacity_waiters')
        if waiters is not None:
            waiters.wake(request)
        if (hasattr(self.memory_manager, 'cancel_resource_waiters_async')
                or hasattr(self.memory_manager, 'cancel_resource_waiters')):
            await self._call_memory_manager('cancel_resource_waiters', request.gc_id, request.session_id)

    async def _cancel_request_local(self, request, *, cancel_id, reason):
        self._active_cancel_interfaces.mark_cancelled(request, reason)
        self._admitted_resource_scopes.mark_cancelled(request)
        self._admission.cancel_pending(request)
        if (hasattr(self.memory_manager, 'cancel_resource_waiters_async')
                or hasattr(self.memory_manager, 'cancel_resource_waiters')):
            await self._call_memory_manager('cancel_resource_waiters', request.gc_id, request.session_id)

    async def _cancel_graph_calls_local(self, session_id, gc_id=None, *, cancel_id, reason, wait):
        self._install_cancel_coordinator(asyncio.get_running_loop())
        return await _await_native(self._cancel_coordinator.cancel_local({
            'session_id': session_id, 'gc_id': gc_id, 'cancel_id': cancel_id,
            'reason': reason, 'wait': wait, 'timeout_s': 30.0}))

    @property
    def _cancel_tasks(self):
        if self._cancel_coordinator is None:
            return ()
        return tuple(bridge_asyncio.wrap_future(future) for future in self._cancel_coordinator.endpoint_tasks())

    async def _cancel_active_interface(self, request, interface, *, cancel_id, reason, wait):
        self._install_cancel_coordinator(asyncio.get_running_loop())
        response = await _await_native(self._cancel_coordinator.endpoint({
            'session_id': request.session_id, 'gc_id': request.gc_id,
            'cancel_id': cancel_id, 'reason': reason, 'timeout_s': 30.0, 'wait': True,
        }, interface, False))
        failure = None if response.get('success') else (response.get('error') or 'interface cancellation failed')
        if wait and (response.get('physical_drain') or {}).get('state') == 'pending':
            drained = await _await_native(self._cancel_coordinator.endpoint({
                'session_id': request.session_id, 'gc_id': request.gc_id,
                'cancel_id': cancel_id, 'reason': reason, 'timeout_s': 30.0, 'wait': True,
            }, interface, True, response['physical_drain']['ticket']))
            if not drained.get('success') or not drained.get('drained'):
                failure = drained.get('error') or 'interface physical drain unconfirmed'
        if wait:
            await _await_native(self._active_cancel_interfaces.wait_done(request, interface))
        if failure:
            raise RuntimeError(failure)
        return tuple(response.get('cancelled_gc_ids', ()))

    async def _invoke_active_cancel_hook(self, context):
        # Actual Python overrides may call this default with super(). Rust owns
        # membership context, the shared flight and physical callback completion.
        self._install_cancel_coordinator(asyncio.get_running_loop())
        return await bridge_asyncio.join_owned(bridge_asyncio.wrap_future(
            self._cancel_coordinator.invoke_registered_hook(context)))

    def _native_output_capture(self):
        # The framework manager owns publication; custom/no-MM SDK graphs keep
        # their declared payload boundary and never acquire implicit MM IO.
        resources = getattr(self.memory_manager, '_resources', None)
        return None if resources is None else resources.capture_graph_outputs

    def _sdk_forward_window(self, interface, forward, legacy):
        """Drive opaque Python iterators while Rust owns active membership."""
        self._resolve_cancel_hook(interface)
        async def payload_forward(payload):
            from omni_flow.control_flow.sdk.execution import current_forward_invocation
            invocation = current_forward_invocation()
            request = invocation.request
            token, cancelled = await self._enter_cancel_interface_async(
                request, interface, node_key=invocation.node_key,
                activation_id=invocation.activation_id,
                dp_idx=(int(invocation.user_meta['dp_room'])
                        if 'dp_room' in invocation.user_meta else None))
            try:
                if cancelled:
                    self._active_cancel_interfaces.mark_cancelled(
                        request, 'cancelled before interface start')
                    return
                args = (self._request_meta_from_invocation(), self._wrap_legacy_inputs(payload)) if legacy else (payload,)
                value = await self._call_forward(forward, *args)
                if value is None:
                    return
                if isinstance(value, Mapping):
                    yield value
                elif hasattr(value, '__aiter__'):
                    iterator = value.__aiter__()
                    try:
                        async for frame in iterator:
                            yield frame
                            frame = None
                    finally:
                        frame = None
                        await close_async_iterator(iterator, native=native())
                elif isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray)):
                    async for frame in self._sync_forward_frames(value):
                        yield frame
                else:
                    raise TypeError('forward result must be mapping, iterable, async iterable, awaitable, or None')
            finally:
                # Leaving membership may unblock native request cleanup. The
                # child iterator has drained; discard this adapter's borrows
                # before that signal, including on cancellation tracebacks.
                frame = iterator = value = args = payload = None
                self._leave_cancel_interface(request, interface, token)
        return payload_forward


    async def _call_memory_manager(self, name, *args, **kwargs):
        from omni_flow.utils.native_runtime.calls import invoke_memory_method
        return await invoke_memory_method(native(), self.memory_manager, name, args, kwargs=kwargs)

    async def _call_forward(self, method, *args):
        from omni_flow.utils.native_runtime.calls import invoke_business
        from omni_flow.control_flow.sdk import timeline
        span = timeline.get_current_span() if timeline.is_enabled() else None
        observer = (None if span is None else
                    lambda stage: self._timeline.record(span, stage))
        return await invoke_business(native(), method, args, stream=True, iterator_observer=observer)

    async def _sync_forward_frames(self, value):
        from omni_flow.utils.native_runtime.iterators import BusinessIterator
        stream = BusinessIterator(native(), value)
        try:
            async for frame in stream:
                yield frame
        finally:
            try:
                await stream.aclose()
            finally:
                stream = value = frame = None

    def _plain_forward(self, spec, method):
        try:
            parameters = tuple(inspect.signature(method).parameters.values())
        except (TypeError, ValueError):
            return method, False
        positional = [item for item in parameters if item.kind in (
            inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        legacy = len(positional) == 2 and not any(
            item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters)
        if not legacy:
            return method, False
        # Keep the calling convention visible to the native engine. Wrapping
        # a synchronous generator in an async function only moves its creation;
        # its iterator must remain on the business worker as well.
        return method, True

    async def _release_media_lease_async(self, lease):
        if isinstance(lease, native().RequestResourceHold):
            return await bridge_asyncio.call_native(lease.release_async, native().NativeCompletionPort)
        from omni_flow.utils.native_runtime.calls import invoke_paired_async
        return await invoke_paired_async(native(), lease, 'release')

    async def _localize_media_inputs(self, inputs):
        if self._media_store is None:
            return inputs, None
        from omni_flow.data_flow.client.media import contains_media_uri
        if not contains_media_uri(inputs):
            return inputs, None
        # The SDK owns Python media objects; native request holds own release.
        request = self._request_meta_from_invocation().request_key
        from omni_flow.utils.native_runtime.calls import create_callback_task
        task = create_callback_task(self._media_store.localize_media_tree_async(inputs,
            request=request.gc_id, session_id=request.session_id))
        try:
            return await bridge_asyncio.join_owned(task)
        except BaseException:
            # The shared native join has already fenced the actual callback.
            # Adapt an undelivered business lease to its real release hook.
            if task.done() and not task.cancelled() and task.exception() is None:
                _, lease = task.result()
                await self._release_media_lease_async(lease)
            raise
        finally:
            task = inputs = None

    _native_batch_resources = native_batch_resources
    _get_batching_manager = get_batching_manager
    _make_batched_forward = make_batched_forward
    _get_continue_batching_manager = get_continue_batching_manager
    _make_continue_batched_forward = make_continue_batched_forward

    async def _release_request_resources(self, request, generation):
        handle = self._admitted_resource_scopes.get(request)
        if handle is not None:
            cancelled = self._local_cancel_reason(request) is not None or handle.cancelled
            await self._release_admitted_resources(
                request, handle, generation=generation, terminal=False, cancelled=cancelled
            )
        return await self._perform_request_resource_release(request)

    async def _release_request_inbound_media(self, request):
        await bridge_asyncio.call_native(self._ensure_native_lifecycle().release_inbound_media_async,
                                        native().NativeCompletionPort, request=request)

    async def _perform_request_resource_release(self, request):
        await bridge_asyncio.call_native(self._ensure_native_lifecycle().release_request_async,
                                        native().NativeCompletionPort, request=request)

    async def _finalize_request_resources(self, request, origin):
        handle = self._admitted_resource_scopes.get(request)
        cancelled = self._local_cancel_reason(request) is not None or (handle is not None and handle.cancelled)
        if handle is not None:
            try:
                await self._release_admitted_resources(
                    request, handle, generation=None, terminal=True, cancelled=cancelled
                )
            except BaseException:
                handle.mark_quarantined()
                raise
        try:
            await bridge_asyncio.call_native(self._ensure_native_lifecycle().finalize_async,
                                            native().NativeCompletionPort, request=request, origin=origin)
        except BaseException:
            if handle is not None:
                handle.mark_quarantined()
            raise
        if handle is not None:
            self._admitted_resource_scopes.pop(request)
            handle.release_batch_permit()

    async def _release_admitted_resources(self, request, handle, *, generation=None, terminal=False, cancelled=False):
        """Symmetric teardown hook for resources acquired via ``_admit_resources``.

        Compute roles (LLM, Diffusion v2) override this to drain writers,
        close non-retained tmp/global leases on quiesce (``terminal=False``),
        and retire all retained leases + verify global integrity on terminal
        teardown or graph cancel (``terminal=True``).
        """
        if not terminal or handle is None:
            return
        errors = []
        for resource in (*handle.tmp_handles, *handle.global_handles, *handle.runtime_resources):
            close_async = getattr(resource, "close_async", None)
            if callable(close_async):
                try:
                    await close_async(cancelled=cancelled)
                except TypeError:
                    try:
                        await close_async()
                    except BaseException as exc:
                        errors.append(exc)
                except BaseException as exc:
                    errors.append(exc)
        if errors:
            handle.mark_quarantined()
            if len(errors) == 1:
                raise errors[0]
            raise BaseExceptionGroup("admitted resource release failed", errors)

    def admitted_resource_handle(self, request) -> AdmittedResourceHandle | None:
        return self._admitted_resource_scopes.get(request)

    def attach_runtime_resource(self, request, resource) -> bool:
        return self._admitted_resource_scopes.attach(request, resource)

    def _acquire_request_resource_hold(self, request, media=None):
        factory = getattr(media, 'native_release_service', None)
        service = factory() if callable(factory) else None
        if service is not None or media is None:
            return self._resources.acquire_hold(request, native_media=service)
        binding = self._ensure_role_dispatcher(asyncio.get_running_loop())
        async def release_media():
            await self._release_media_lease_async(media)
        return self._resources.acquire_hold(request, release_media, dispatcher=binding.port)

    def _release_request_resource_hold(self, request):
        self._resources.release_hold(request)

    def _local_cancel_reason(self, request):
        return self._active_cancel_interfaces.reason(request)

    async def _admit_inbound_data(self, request, node_key, graph_id):
        await bridge_asyncio.wrap_future(self._resources.wait_physical_release(request))
        self._validate_async_admission_hook()
        admitted = await self._admit_resources(request, node_key, graph_id)
        handle = admitted if isinstance(admitted, AdmittedResourceHandle) else None
        if handle is not None:
            self._admitted_resource_scopes.bind(request, handle)
        try:
            return self._admission.begin_inbound_after_hook(request, graph_id)
        except BaseException:
            if handle is not None:
                handle.mark_cancelled()
                try:
                    await self._release_admitted_resources(
                        request, handle, generation=None, terminal=True, cancelled=True
                    )
                finally:
                    self._admitted_resource_scopes.pop(request)
                    handle.release_batch_permit()
            raise

    def _install_production_admission(self, transport):
        self._validate_async_admission_hook()
        transport.configure_backpressure(self.backpressure.poll_interval_ms)
        service_factory = getattr(getattr(self, 'memory_manager', None), 'native_admission_service', None)
        if callable(service_factory):
            service = service_factory()
            if service is not None:
                transport.install_resource_admission(self._admission, service,
                    {**self.plans, **{gid: parser.structured_graph
                                    for gid, parser in self.graph_parsers.items()}})
        if (is_default_hook(getattr(self._admit_running_request, '__func__', None), _DEFAULT_RUNNING_ADMISSION)
                and is_default_hook(getattr(self._admit_resources, '__func__', None), _DEFAULT_RESOURCE_ADMISSION)):
            transport.install_admission(self._admission)
            return
        owner = weakref.ref(self)
        binding = self._ensure_role_dispatcher(self.http_server.worker_loop)
        def callback(request, node_key, graph_id):
            role = owner()
            if role is None:
                raise RuntimeError('admission role has been released')
            return role._admit_inbound_data(request, node_key, graph_id)
        transport.install_admission_callback(callback, binding.port)

    def _install_process_dispatcher(self):
        transport = self.transport
        if transport is None or self._bootstrap_transport is transport:
            return
        if getattr(transport, '_production', False):
            # The network adapter registers each graph's native bootstrap.
            self._install_production_admission(transport)
        else:
            transport.set_bootstrap(self._bootstrap_remote_handler)
            transport.set_admission_callback(self._admit_inbound_data)
            self._capacity_waiters = transport
            transport.backpressure = self.backpressure
            transport.retry_cancelled = lambda request: (
                self._shutdown.status != 'open' or self._local_cancel_reason(request) is not None)
        if hasattr(self.memory_manager, 'backpressure'):
            self.memory_manager.backpressure = self.backpressure
        self._bootstrap_transport = transport

    async def _admit_running_request(self, request, node_key=None, graph_id=None):
        plan = self.plans.get(graph_id)
        nodes = plan.nodes if plan is not None and callable(plan.nodes) else getattr(plan, 'nodes', ())
        if node_key is None:
            node_key = self.name + '.graph_call.__running_admission__'
            nodes = [node_key]
        native().role_validate_admission_target(
            self.name, node_key, list(nodes), self._shutdown.status == 'open',
            self._local_cancel_reason(request) is not None)
        self.running_limiter.limit = self.max_running_requests
        lease = self.running_limiter.try_acquire(request)
        if lease is None:
            from omni_flow.control_flow.sdk.backpressure import ResourceBusy
            raise ResourceBusy('role_busy', role=self.name,
                               running=self.running_limiter.active_request_count,
                               limit=self.max_running_requests)
        return lease

    async def _admit_resources(self, request, node_key=None, graph_id=None):
        """Generic overridable resource admission hook (start of request lifecycle).

        Default enforces ``max_batch`` via ``_admit_running_request``. Compute
        roles (LLM, Diffusion v2) may override this hook to atomically admit
        ``max_batch + tmp + global`` and return an admitted resource bundle;
        any failure releases the batch permit and raises ``ResourceBusy``.
        """
        return await self._admit_running_request(request, node_key, graph_id)

    async def _admit_batch_tmp_and_global(
        self,
        request,
        *,
        node_key=None,
        graph_id=None,
        check_history: bool = False,
        check_kv: bool = False,
        tmp_bytes: int | None = None,
        acquire_payload: dict | None = None,
    ):
        """Shared all-or-nothing admission helper for ``max_batch + tmp + global``.

        Acquires the running-batch permit first, then probes Data Flow v2 for
        combined ``tmp`` capacity and ``global_param`` pool pressure (or runs
        the unified ``acquire_request_resources`` transaction when
        ``acquire_payload`` is supplied) in a single native async RPC. On any
        busy/error outcome, rolls back the batch permit so cross-resource
        admission cannot deadlock.
        """
        import json
        lease = await self._admit_running_request(request, node_key, graph_id)
        if not check_history and not check_kv and tmp_bytes is None and acquire_payload is None:
            return AdmittedResourceHandle(batch_permit=lease)
        client = getattr(getattr(self, 'memory_manager', None), '_native_client', None)
        if client is None:
            return AdmittedResourceHandle(batch_permit=lease)
        import omni_flow_data_flow_v2_native as df_native
        recovery_ns = max(1, int(self.backpressure.poll_interval_ms * 4_000_000))
        acquired = None
        try:
            if acquire_payload is not None and hasattr(client, 'acquire_request_resources_async'):
                raw = await bridge_asyncio.call_native(
                    client.acquire_request_resources_async,
                    df_native.NativeCompletionPort,
                    request_json=json.dumps(acquire_payload),
                )
                acquired = json.loads(raw)
            elif hasattr(client, 'check_admission_resources_async'):
                await bridge_asyncio.call_native(
                    client.check_admission_resources_async,
                    df_native.NativeCompletionPort,
                    check_history=check_history,
                    check_kv=check_kv,
                    recovery_ns=recovery_ns,
                    tmp_bytes=tmp_bytes,
                )
        except Exception as exc:
            release = getattr(lease, 'release', None)
            if callable(release):
                release()
            if isinstance(exc, getattr(df_native, 'NativeBusy', ())):
                from omni_flow.control_flow.sdk.backpressure import ResourceBusy
                raise ResourceBusy(str(exc), role=self.name) from exc
            raise
        return AdmittedResourceHandle(
            batch_permit=lease,
            request_id=acquired.get('request') if isinstance(acquired, dict) else None,
            tmp_handles=(acquired.get('tmp'),) if isinstance(acquired, dict) and acquired.get('tmp') else (),
            global_handles=(acquired.get('global'),) if isinstance(acquired, dict) and acquired.get('global') else (),
        )

    async def _release_mm_request_resources(
        self,
        request_id: int,
        *,
        snapshot_operations: list[int] | None = None,
        allocation_operations: list[int] | None = None,
        retire_operations: list[int] | None = None,
        release_tmp_names: list[str] | None = None,
        verify_global_integrity: bool = False,
        release_request: bool = False,
    ):
        """Single-RPC unified MM resource release (tmp + global_param + integrity check)."""
        import json
        client = getattr(getattr(self, 'memory_manager', None), '_native_client', None)
        if client is None or not hasattr(client, 'release_request_resources_async'):
            return None
        import omni_flow_data_flow_v2_native as df_native
        epoch, owner_id = client.owner
        payload = {
            "owner": {"epoch": epoch, "id": owner_id},
            "request": int(request_id),
            "snapshot_operations": list(snapshot_operations or ()),
            "allocation_operations": list(allocation_operations or ()),
            "retire_operations": list(retire_operations or ()),
            "release_tmp_names": list(release_tmp_names or ()),
            "retire_receipt": True,
            "verify_global_integrity": bool(verify_global_integrity),
            "release_request": bool(release_request),
        }
        raw = await bridge_asyncio.call_native(
            client.release_request_resources_async,
            df_native.NativeCompletionPort,
            request_json=json.dumps(payload),
        )
        return json.loads(raw)

    def _claim_request_resource_release(self, gate, *, new_idle_epoch):
        return self._resource_state.claim(gate, new_idle_epoch)

    def _schedule_request_resource_release(self, gate, flight):
        self._resource_state.schedule(gate, flight)

    def _remove_request_resource_release_flight_locked(self, gate, flight):
        self._resource_state.remove(gate, flight)

    def _release_request_resources_async(self, gate, *, new_idle_epoch):
        future, owner = self._resource_state.claim(gate, new_idle_epoch)
        if owner:
            self._resource_state.schedule(gate, future)
        async def wait():
            return await bridge_asyncio.join_owned(bridge_asyncio.wrap_future(future))
        return wait()

    def _release_idle_request_resources_async(self, gate):
        return self._release_request_resources_async(gate, new_idle_epoch=True)

    def _release_idle_request_resources(self, gate):
        flight, owner = self._resource_state.claim(gate, True)
        if owner:
            self._resource_state.schedule(gate, flight)
        return flight.result()

    async def _release_terminal_resources(self, gate):
        return await bridge_asyncio.join_owned(bridge_asyncio.wrap_future(self._resource_state.terminal(gate)))

    async def _await_session_request_resource_release_flights(self, session_id):
        # This observer may be abandoned; its physical flights remain native
        # owners. An abandoned admission must not consume a completed index.
        await bridge_asyncio.wrap_future(self._resources.wait_session_releases(session_id))

    def _quarantine_request_resources(self, request, reason):
        self._resources.quarantine(request, reason)

    def _validate_async_admission_hook(self):
        from omni_flow.utils.native_runtime.callbacks import is_async_coroutine_callable
        if not is_async_coroutine_callable(self._admit_running_request):
            raise TypeError('_admit_running_request requires an async business hook')
        if not is_async_coroutine_callable(self._admit_resources):
            raise TypeError('_admit_resources requires an async business hook')

    def _native_origin_plan(self, name):
        self._validate_async_admission_hook()
        plan = self._origin_plans.get(name)
        if plan is not None:
            return plan
        gid = self._name_to_gid[name]
        engine = self._ensure_engine(gid)
        loop = getattr(self.http_server, "worker_loop", None) or self._business_loop
        if loop is None:
            loop = asyncio.get_running_loop()
        self._install_cancel_coordinator(loop)
        if not self._native_local_cancel or not isinstance(engine, ControlFlowEngine):
            raise TypeError("graph calls require a native ControlFlowEngine")
        def warning(reason, capacity, waited_ms):
            _logger.warning("backpressure waiting role=%s request=RequestKey reason=%s waited_ms=%.0f capacity=%s",
                            self.name, reason, waited_ms, capacity or {})
        RoleImpl._bind_lease_factory(self, self._reachable_global_param_groups(gid, name))
        plan = native().GraphStartPlan(
            engine._native, gid, name, self._cancel_coordinator, self._resources,
            self._shutdown, engine.boundary._arena, self._timeline,
            sorted({node.split('.')[0] for compiled in self.plans.values() for node in compiled.nodes}),
            str(self.ip or ''), registry=self.server_register,
            capability_checker=self._capability_checker,
            admission_probe=(None if (is_default_hook(self._admit_running_request, _DEFAULT_RUNNING_ADMISSION)
                                      and is_default_hook(self._admit_resources, _DEFAULT_RESOURCE_ADMISSION))
                             else self._admit_resources),
            event_loop=loop,
            poll_interval=self.backpressure.poll_interval_ms / 1000,
            check_registry=self.http_server is not None,
            warning_callback=warning,
            warn_after=self.backpressure.warn_after_ms / 1000,
            warn_interval=self.backpressure.warn_interval_ms / 1000,
            capability_plan=next(iter(self._origin_plans.values()), None),
            serialize_sessions=getattr(self, 'SERIALIZE_GRAPH_CALLS', False))
        self._origin_plans[name] = plan
        return plan

    def _start_origin_ticket(self, plan, name, session_id, input_params, meta, user_meta,
                             cancel_pre_call, gc_id):
        request = RequestKey(session_id, gc_id or self._gen_gc_id(name, session_id))
        exchange = current_http_exchange.get()
        if exchange is not None:
            exchange.bind_trace(request, self._timeline, self.name)
        self.running_limiter.limit = self.max_running_requests
        if cancel_pre_call is None:
            cancel_pre_call = getattr(self, 'DEFAULT_CANCEL_PRE_CALL', True)
        return request, plan.start(request, input_params, meta, user_meta, cancel_pre_call)

    async def start_graph_call(self, name, session_id, input_params, *, meta=None,
                               user_meta=None, cancel_pre_call=None, gc_id=None,
                               _on_cancel_before_admission=None, session_hold=None):
        if session_hold is not None:
            if type(session_hold) is not bool:
                raise ValueError("session_hold must be boolean or None")
            user_meta = dict(user_meta or {}, session_hold=session_hold)
        plan = self._native_origin_plan(name)
        request, ticket = self._start_origin_ticket(
            plan, name, session_id, input_params, meta, user_meta, cancel_pre_call, gc_id)
        with bridge_asyncio.completion_scope(native().NativeCompletionPort) as port:
            future = bridge_asyncio.wrap_future(ticket.result_async(asyncio.get_running_loop(), port))
            try:
                handle, lease = await bridge_asyncio.join_owned(future, on_cancel=ticket.cancel)
            except asyncio.CancelledError:
                await bridge_asyncio.join_owned(bridge_asyncio.wrap_future(
                    ticket.drain_async(asyncio.get_running_loop(), port)))
                if _on_cancel_before_admission is not None:
                    await _on_cancel_before_admission()
                raise
        engine = self._engines[self._name_to_gid[name]]
        engine_handle = EngineGraphCall(handle, engine.boundary, lease, engine)
        ticket.accept()
        return GraphCallHandle(engine_handle)

    async def graph_call_with_cancel(self, name, session_id, input_params, on_result,
                                     meta=None, user_meta=None, timeout=None, transport=None,
                                     on_cancel=None, cancel_pre_call=None, gc_id=None, session_hold=None):
        if session_hold is not None:
            if type(session_hold) is not bool:
                raise ValueError("session_hold must be boolean or None")
            user_meta = dict(user_meta or {}, session_hold=session_hold)
        plan = self._native_origin_plan(name)
        _request, ticket = self._start_origin_ticket(
            plan, name, session_id, input_params, meta, user_meta, cancel_pre_call, gc_id)
        engine = self._engines[self._name_to_gid[name]]
        def result_callback(raw):
            from omni_flow.control_flow.sdk.payload import decode_event
            from omni_flow.control_flow.sdk.role_results import result_from_envelope
            return on_result(result_from_envelope(decode_event(engine.boundary, raw, 'result_envelope')))
        with bridge_asyncio.completion_scope(native().NativeCompletionPort) as port:
            future = bridge_asyncio.wrap_future(ticket.consume_async(
                asyncio.get_running_loop(), port, result_callback, on_cancel, timeout))
            try:
                await bridge_asyncio.join_owned(future, on_cancel=ticket.cancel)
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():
                    raise

    async def cancel_graph_call(self, session_id, gc_id=None, *, reason='user_cancel', wait=False,
                                cancel_id=None, timeout=30.0, release_session=False):
        if type(release_session) is not bool:
            raise ValueError('release_session must be boolean')
        self._install_cancel_coordinator(asyncio.get_running_loop())
        return await _await_native(self._cancel_coordinator.cancel_checked({
            'session_id': str(session_id or ''), 'gc_id': None if gc_id is None else str(gc_id or ''),
            'cancel_id': cancel_id or uuid.uuid4().hex, 'reason': str(reason or 'cancelled'),
            'timeout_s': float(timeout), 'wait': bool(wait), 'release_session': bool(release_session),
        }))

    async def cancel_session(self, session_id, *, reason='user_cancel', wait=False,
                             cancel_id=None, timeout=30.0, release_session=False):
        return await self.cancel_graph_call(session_id, None, reason=reason, wait=wait,
                                            cancel_id=cancel_id, timeout=timeout, release_session=release_session)

    async def _handle_cancel_graph_call(self, body):
        try:
            body = await self._request_body(body)
            body = body if isinstance(body, Mapping) else {}
            session_id = str(body.get('session_id') or '')
            gc_id = str(body.get('gc_id') or '')
            interface = str(body.get('interface') or '')
            if not session_id or not gc_id or not interface:
                return {'success': False, 'error': 'session_id, gc_id and interface are required'}
            self._install_cancel_coordinator(asyncio.get_running_loop())
            return await _await_native(self._cancel_coordinator.endpoint({
                'session_id': session_id, 'gc_id': gc_id,
                'cancel_id': str(body.get('cancel_id') or uuid.uuid4().hex),
                'reason': str(body.get('reason') or 'user_cancel'),
                'timeout_s': 30.0, 'wait': True, 'release_session': bool(body.get('release_session', False)),
            }, interface, bool(body.get('wait_for_drain')), body.get('drain_ticket')))
        except Exception as error:
            return {'success': False, 'error': f'{type(error).__name__}: {error}'}

    async def _handle_status(self, body=None):
        snapshot = self.health_snapshot()
        receiver_status = None
        receiver_descriptor = None
        receiver = getattr(self, '_resource_receiver', None)
        if receiver is not None:
            with contextlib.suppress(Exception):
                receiver_status = receiver.status()
            with contextlib.suppress(Exception):
                receiver_descriptor = receiver.descriptor()
        return {
            'status': snapshot['status'],
            'ready': snapshot['ready'],
            'alive': snapshot['alive'],
            'healthy': snapshot['healthy'],
            'health_state': snapshot['health_state'],
            'busy': snapshot['busy'],
            'progress_seq': snapshot['progress_seq'],
            'stall_seconds': snapshot['stall_seconds'],
            'health_detail': snapshot['health_detail'],
            'max_running_requests': self.max_running_requests,
            'running_requests': self._admission.active_request_count,
            'role': self.name, 'instance_id': self.instance_id, 'boot_id': self.boot_id,
            'service_version': getattr(getattr(self, 'server_register', None), 'service_version', None),
            'resource_receiver': receiver_status,
            'resource_descriptor': receiver_descriptor,
            'protocol_version': PROTOCOL_VERSION, 'capabilities': list(DEFAULT_CAPABILITIES),
            'rpc_routes': sorted(getattr(self.http_server, '_routes', {})),
            'error': self._start_error,
        }

    async def _handle_drain(self, body=None):
        try:
            if hasattr(self._admission, 'begin_draining'):
                self._admission.begin_draining()
            else:
                self._admission.close_admission()
                with contextlib.suppress(Exception):
                    self._admission.set_role_status('draining')
            if self.server_register is not None:
                with contextlib.suppress(Exception):
                    self.server_register.set_status('draining')
                with contextlib.suppress(Exception):
                    self.server_register.heartbeat()
            return {
                'ok': True,
                'draining': True,
                'status': 'draining',
                'running_requests': int(getattr(self._admission, 'active_request_count', 0) or 0),
                'role': self.name,
                'instance_id': self.instance_id,
                'boot_id': self.boot_id,
            }
        except Exception as error:
            return {'ok': False, 'draining': False, 'error': f'{type(error).__name__}: {error}'}

    async def _handle_native_snapshot(self, body=None):
        return self.native_snapshot()

    def _get_health_tracker(self):
        tracker = getattr(self, '_health_tracker', None)
        if tracker is None:
            from omni_flow.control_flow.sdk.health import (
                ComputeHealthTracker,
                stall_timeout_from_config,
            )
            tracker = ComputeHealthTracker(
                stall_timeout_seconds=stall_timeout_from_config(
                    getattr(self, 'config', None),
                    default=getattr(self, '_DEFAULT_HEALTH_STALL_TIMEOUT_S', None),
                ),
            )
            self._health_tracker = tracker
        return tracker

    def _check_backend_health(self):
        tracker = getattr(self, '_health_tracker', None)
        running = int(getattr(getattr(self, '_admission', None), 'active_request_count', 0) or 0)
        if tracker is not None:
            self._observe_runtime_progress(tracker)
            return tracker.evaluate(external_active=running).to_dict()
        return {
            'healthy': True,
            'state': 'busy' if running > 0 else 'idle',
            'busy': running > 0,
            'active_work': running,
            'progress_seq': 0,
            'stall_seconds': 0.0,
            'detail': '',
        }

    def _observe_runtime_progress(self, tracker) -> None:
        """Feed lock-free native request completion and outbound frame counters
        into ComputeHealthTracker so roles running on native Rust paths record
        forward progress even while active_request_count never drops to zero."""
        completed = int(getattr(getattr(self, '_admission', None), 'completed_request_count', 0) or 0)
        native_transport = getattr(getattr(self, 'transport', None), '_native', None)
        sent = int(getattr(native_transport, 'data_frames_sent', 0) or 0)
        observed = completed + sent
        previous = getattr(self, '_last_runtime_progress_seq', None)
        if previous is None:
            self._last_runtime_progress_seq = observed
            if observed > 0:
                tracker.record_progress()
        elif observed > previous:
            self._last_runtime_progress_seq = observed
            tracker.record_progress()

    def _local_health_snapshot(self):
        status = self._status
        try:
            backend = self._check_backend_health()
        except Exception as error:
            backend = {
                'healthy': False,
                'state': 'fatal',
                'busy': False,
                'progress_seq': 0,
                'stall_seconds': 0.0,
                'detail': f'{type(error).__name__}: {error}',
            }
        if not isinstance(backend, dict):
            backend = {'healthy': bool(backend), 'state': 'idle' if backend else 'fatal', 'busy': False, 'progress_seq': 0, 'stall_seconds': 0.0, 'detail': ''}
        runtime_ok = bool(runtime_is_alive(self))
        backend_ok = bool(backend.get('healthy', True))
        mm_ok, mm_state, mm_detail = getattr(self, '_local_mm_health', (True, '', ''))
        alive = runtime_ok and backend_ok and bool(mm_ok)
        healthy = alive
        ready = healthy and status == 'ready'
        health_state = backend.get('state', 'idle' if healthy else 'fatal')
        health_detail = str(backend.get('detail', '') or '')
        if runtime_ok and backend_ok and not mm_ok:
            health_state = mm_state or 'mm_unhealthy'
            health_detail = mm_detail or 'local memory manager unhealthy'
        return {
            'status': status,
            'alive': alive,
            'healthy': healthy,
            'ready': ready,
            'health_state': health_state,
            'busy': bool(backend.get('busy', False)),
            'progress_seq': int(backend.get('progress_seq', 0) or 0),
            'stall_seconds': float(backend.get('stall_seconds', 0.0) or 0.0),
            'health_detail': health_detail,
        }

    def health_snapshot(self):
        return self._local_health_snapshot()

    async def _refresh_local_mm_health_async(self):
        mm = getattr(self, 'memory_manager', None)
        request_async = getattr(mm, 'request_async', None)
        if not callable(request_async):
            return self._local_mm_health
        try:
            reply = await asyncio.wait_for(request_async('liveness'), timeout=2.0)
        except asyncio.TimeoutError:
            self._local_mm_health = (False, 'mm_stalled', 'local memory manager liveness RPC timed out')
            return self._local_mm_health
        except Exception as error:
            self._local_mm_health = (False, 'mm_unhealthy', f'local memory manager liveness failed: {error}')
            return self._local_mm_health
        if isinstance(reply, Mapping) and not bool(reply.get('healthy', reply.get('ready', True))):
            raw_state = str(reply.get('state') or 'unhealthy')
            state = raw_state if raw_state.startswith('mm_') else f'mm_{raw_state}'
            detail = str(reply.get('detail') or 'local memory manager unhealthy')
            self._local_mm_health = (False, state, detail)
        else:
            self._local_mm_health = (True, '', '')
        return self._local_mm_health

    def _sync_health_to_registry(self):
        reg = getattr(self, 'server_register', None)
        if reg is None:
            return
        snapshot = self._local_health_snapshot()
        cas = getattr(reg, 'compare_and_set_status', None)
        if snapshot['healthy']:
            touch = getattr(reg, 'touch_liveness', None)
            if callable(touch):
                with contextlib.suppress(Exception):
                    touch()
            if getattr(self, '_health_downgraded_status', False):
                restored = False
                if callable(cas):
                    with contextlib.suppress(Exception):
                        restored = bool(cas('unhealthy', 'healthy'))
                elif self._status != 'draining' and callable(getattr(reg, 'set_status', None)):
                    with contextlib.suppress(Exception):
                        reg.set_status('healthy')
                        restored = True
                if restored or self._status == 'draining':
                    self._health_downgraded_status = False
            return
        if self._status == 'draining':
            return
        if not getattr(self, '_health_downgraded_status', False):
            downgraded = False
            if callable(cas):
                with contextlib.suppress(Exception):
                    downgraded = bool(cas('healthy', 'unhealthy'))
            elif callable(getattr(reg, 'set_status', None)):
                with contextlib.suppress(Exception):
                    reg.set_status('unhealthy')
                    downgraded = True
            if downgraded:
                self._health_downgraded_status = True

    async def _health_sync_loop(self, sync_interval: float, mm_probe_interval: float):
        last_mm_probe_ts = time.monotonic()
        try:
            while not getattr(self, '_health_sync_stop', False):
                await asyncio.sleep(sync_interval)
                if getattr(self, '_health_sync_stop', False):
                    break
                now = time.monotonic()
                if mm_probe_interval > 0.0 and (now - last_mm_probe_ts) >= mm_probe_interval:
                    last_mm_probe_ts = now
                    await self._refresh_local_mm_health_async()
                self._sync_health_to_registry()
        except asyncio.CancelledError:
            pass
        except Exception:
            _logger.debug('Role %s health sync loop stopped unexpectedly', self.name, exc_info=True)

    def _start_health_sync(self):
        reg = getattr(self, 'server_register', None)
        loop = getattr(getattr(self, 'http_server', None), 'worker_loop', None)
        if reg is None or loop is None or not loop.is_running():
            return
        cfg = self.config if isinstance(self.config, Mapping) else {}
        raw_wd = cfg.get('health_liveness_watchdog_seconds')
        watchdog_timeout = 20.0 if raw_wd is None else float(raw_wd)
        raw_sync = cfg.get('health_sync_interval_seconds')
        sync_interval = 5.0 if raw_sync is None else float(raw_sync)
        raw_mm = cfg.get('health_mm_probe_interval_seconds')
        mm_probe_interval = 10.0 if raw_mm is None else float(raw_mm)
        if watchdog_timeout > 0.0:
            sync_interval = max(0.05, min(sync_interval, watchdog_timeout / 3.0))
            enable_wd = getattr(reg, 'enable_liveness_watchdog', None)
            if callable(enable_wd):
                with contextlib.suppress(Exception):
                    enable_wd(watchdog_timeout)
        else:
            sync_interval = max(0.05, sync_interval)
        self._health_sync_stop = False
        self._health_sync_future = asyncio.run_coroutine_threadsafe(
            self._health_sync_loop(sync_interval, mm_probe_interval),
            loop,
        )

    def _stop_health_sync(self):
        self._health_sync_stop = True
        fut = getattr(self, '_health_sync_future', None)
        self._health_sync_future = None
        if fut is not None:
            with contextlib.suppress(Exception):
                fut.cancel()
        reg = getattr(self, 'server_register', None)
        disable_wd = getattr(reg, 'disable_liveness_watchdog', None)
        if callable(disable_wd):
            with contextlib.suppress(Exception):
                disable_wd()

    def get_status_endpoint(self):
        ip = getattr(self, 'ip', None)
        port = getattr(self, 'port', None)
        if ip and port:
            return (str(ip), int(port))
        return None

    async def _attach_native_timeline(self, result, action, body):
        endpoint = getattr(self.memory_manager, '_mm_ipc_path', None)
        if endpoint is None:
            return result
        return await self._call_forward(
            native().timeline_attach_native_mm, endpoint, result, action, body)

    async def _handle_timeline_dump(self, body):
        body = await self._request_body(body)
        result = collector.handle_dump(self._timeline, self.name, self.instance_id, body)
        return await self._attach_native_timeline(result, 'dump', body)

    async def _handle_timeline_ctrl(self, body):
        body = await self._request_body(body)
        result = collector.handle_ctrl(self._timeline, self.name, self.instance_id, body)
        return await self._attach_native_timeline(result, 'control', body)

    async def _handle_timeline_request_trace(self, body):
        body = await self._request_body(body)
        result = collector.handle_request_trace(self._timeline, self.name, self.instance_id, body)
        return await self._attach_native_timeline(result, 'traces', body)

    async def _handle_profiler_control(self, body):
        from types import SimpleNamespace
        from omni_flow.control_flow.sdk.profiler import handle_control
        async def json_body():
            return await self._request_body(body)
        return await handle_control(self, SimpleNamespace(json=json_body))

    def _watch_memory_manager(self):
        if not self._native_physical_resources:
            return
        memory = self.memory_manager.native_dependency_service()
        ray_section = (self.resource_config or {}).get('resources', {}).get('ray', {}) or {}
        raw_timeout = ray_section.get('restart_termination_timeout_seconds', 60)
        try:
            restart_timeout = max(1, int(raw_timeout))
        except (TypeError, ValueError):
            restart_timeout = 60
        # Dependency observation must not occupy the engine dispatcher being
        # drained before MM.close. Both ports use the same existing owner loop.
        binding = bridge_asyncio.CallbackDispatcher(self.http_server.worker_loop,
            native().NativeDispatchPort, native().NativeCompletionPort)
        self._memory_manager_dispatcher = binding
        self._memory_manager_watch = native().watch_role_dependency(
            binding.port, memory, self._capture_native_close_plan,
            restart_timeout)

    def _capture_native_close_plan(self):
        # Snapshot only: native actions remain deferred until the Rust owner
        # crosses their physical predecessors. No MM IO starts here.
        with self._shutdown_binding_lock:
            if self._native_close_plan is not None:
                return self._native_close_plan
            for name, default in _NATIVE_SHUTDOWN_HOOKS:
                if not is_default_hook(getattr(self, name, None), default):
                    raise TypeError(f'{name} override requires an async business shutdown hook or native close binding')
            for name in ('_stop_infrastructure_async', '_drain_before_infrastructure', '_stop_async_body', '_run_shutdown_attempt', '_on_memory_manager_lost', '_close_media_store_async', '_close_batching_managers', '_drain_request_resource_release_flights'):
                if getattr(self, name, None) is not None:
                    raise TypeError(f'{name} override requires the async business shutdown interface')
            memory = (self.memory_manager.native_shutdown_service()
                      if self._native_physical_resources else None)
            sessions = (self.memory_manager.native_session_shutdown_service()
                        if self._native_physical_resources else None)
            media = self._media_store.native_shutdown_service() if self._media_store is not None else None
            loop = (getattr(self.http_server, 'worker_loop', None) or self._business_loop
                    or asyncio.get_running_loop())
            dispatcher = bridge_asyncio.CallbackDispatcher(loop, native().NativeDispatchPort, native().NativeCompletionPort)
            try:
                self._native_close_plan = native().RoleClosePlan(
                    self._shutdown, self._admission, self._resources,
                    self._stop_backend_before_infrastructure, dispatcher, self._finish_native_shutdown,
                    registry=self.server_register, media=self._media_scopes, media_service=media,
                    cancel=self._cancel_coordinator, cancel_dispatcher=self._cancel_dispatcher,
                    memory_service=memory, session_service=sessions, dependency_dispatcher=getattr(self, '_memory_manager_dispatcher', None),
                    timeline=self._timeline, session_locks=self._session_lock_manager)
            except BaseException:
                # Binding has admitted no work. Roll back only the unused
                # owner-loop adapter; native component owners stay untouched.
                try:
                    loop.call_soon_threadsafe(dispatcher._close)
                except RuntimeError:
                    dispatcher.port.close()
                raise
            return self._native_close_plan

    async def stop_async(self):
        if not self._started or self._shutdown.status == 'stopped':
            return
        loop = asyncio.get_running_loop()
        if any(loop is getattr(self.http_server, name, None) for name in ('loop', 'worker_loop')):
            raise RuntimeError('Role.stop_async() requires an external control loop')
        try:
            await bridge_asyncio.call_native(self._shutdown.run_owned_async,
                native().NativeCompletionPort, self._capture_native_close_plan())
        finally:
            if self._shutdown.status == 'stopped':
                self._native_close_plan = None

    def _begin_graph_admission(self):
        self._shutdown.begin()

    def _finish_native_shutdown(self):
        # Host object/loop teardown only. Rust already joined native resources,
        # business hooks, MM and callback ports before entering this bridge.
        self._stop_resource_receiver()
        self._origin_plans.clear()
        self._batching_managers.clear()
        self._continue_batching_managers.clear()
        self._media_scopes = self._media_store = None
        self._cancel_coordinator = self._cancel_dispatcher = None
        self._memory_manager_dispatcher = None
        self._finish_stop_infrastructure()

    async def _stop_backend_before_infrastructure(self):
        """Business implementations close private workers at this SDK boundary."""

    def _stop_discovery(self):
        self._stop_health_sync()
        self._stop_resource_receiver()
        if callable(getattr(self.server_register, 'stop', None)):
            with contextlib.suppress(Exception):
                self.server_register.stop()

    def _start_resource_receiver(self):
        raw = os.environ.get('OMNI_FLOW_RESOURCE_PLACEMENT_JSON', '').strip()
        if not raw or not isinstance(self.server_register, native().NativeServiceRegistry):
            return
        try:
            placement = json.loads(raw)
            self._resource_receiver = native().ResourceReceiver.start(
                self.server_register,
                self._admission,
                placement,
            )
        except Exception:
            _logger.warning(
                'Role %s failed to start ResourceReceiver from OMNI_FLOW_RESOURCE_PLACEMENT_JSON',
                self.name,
                exc_info=True,
            )

    def _stop_resource_receiver(self):
        receiver = self._resource_receiver
        self._resource_receiver = None
        if receiver is not None:
            with contextlib.suppress(Exception):
                receiver.close()

    def resource_receiver_descriptor(self):
        receiver = self._resource_receiver
        return receiver.descriptor() if receiver is not None else None

    def resource_receiver_status(self):
        receiver = self._resource_receiver
        return receiver.status() if receiver is not None else None

    def _stop_infrastructure(self):
        raise TypeError('synchronous infrastructure override is retired; use async business shutdown')

    def _finish_stop_infrastructure(self):
        if self.http_server is not None:
            self.http_server.stop()
        self._started = False

    def stop(self):
        if not self._started or self._shutdown.status == 'stopped':
            return
        # The business loop must remain alive until native callbacks physically
        # drain. A caller-independent loop adapts the native close future.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.stop_async())
        else:
            raise RuntimeError("Role.stop() cannot run inside an event loop; use 'await Role.stop_async()'")

    def native_snapshot(self):
        engines = {gid: engine._native.snapshot() for gid, engine in self._engines.items()}
        transport = self.transport._native.snapshot()
        memory_diagnostics = getattr(self.memory_manager, 'native_stage_diagnostics', None)
        cleanup = {
            key: sum(item['cleanup_indexes'][key] for item in engines.values())
            for key in ('runtime_requests', 'prefix_requests', 'abc_requests', 'order_requests', 'initialization_rollbacks')
        }
        cleanup['sessions'] = self._resources.session_flight_count
        cleanup['route_requests'] = transport['route_requests']
        cleanup['resource_generations'] = self._resources.generation_count
        cleanup['physical_resource_releases'] = self._resources.physical_count
        cleanup['admission_contexts'] = self._admission.retained_count
        cleanup['admission_pending'] = self._admission.pending_count
        cleanup['global_parameter_leases'] = self._gp_leases.active_count
        cleanup['global_parameter_physical_leases'] = self._gp_leases.physical_count
        cleanup['media_scopes'] = self._media_scopes.count if self._media_scopes is not None else 0
        cleanup['active_cancel_interfaces'] = self._active_cancel_interfaces.active_count
        cleanup['active_cancel_members'] = self._active_cancel_interfaces.member_count
        cleanup['admission_control_owners'] = self._active_cancel_interfaces.control_count
        cleanup['opaque_payload_requests'] = sum(
            engine.boundary._arena.retained_request_count for engine in self._engines.values())
        cleanup['opaque_payload_objects'] = sum(
            len(engine.boundary._arena) for engine in self._engines.values())
        cleanup['result_event_dtos'] = sum(
            engine.boundary._arena.retained_result_event_count for engine in self._engines.values())
        for key in ('bindings_active', 'outbound_requests', 'outbound_calls', 'handlers',
                    'delivery_flights', 'bootstrap_flights', 'terminal_flights', 'work_peer_requests'):
            cleanup[key] = transport[key]
        return {
            'contexts': sum(item['contexts'] for item in engines.values()),
            'active_requests': self._admission.active_request_count,
            'active_handles': sum(item['contexts'] for item in engines.values()),
            'active_graph_calls': self._active_cancel_interfaces.control_count,
            'quarantined_resources': self._resources.quarantined_count,
            'retained_requests': transport['retained_requests'],
            'terminal_ttl_s': transport['terminal_ttl_s'],
            'cleanup_indexes': cleanup,
            'native_engines': engines, 'native_transport': transport,
            'native_memory_diagnostics': memory_diagnostics() if memory_diagnostics is not None else None,
            'resource_generations': self._resources.generation_count,
            'physical_resource_releases': self._resources.physical_count,
            'admission_contexts': self._admission.retained_count,
            'admission_pending': self._admission.pending_count,
            'plans': {gid: list(plan.nodes) for gid, plan in self.plans.items()},
        }

    @staticmethod
    def all_to_list(value):
        from omni_flow.data_flow.client.types import AllocationInfo
        if isinstance(value, AllocationInfo):
            return None if value.is_tensor else RoleImpl.all_to_list(value.value)
        if isinstance(value, dict):
            return {key: RoleImpl.all_to_list(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [RoleImpl.all_to_list(item) for item in value]
        if callable(getattr(value, 'tolist', None)):
            return value.tolist()
        return value


_RequestResourceReleaseGate = native().RequestResourceReleaseGate

_DEFAULT_RUNNING_ADMISSION = RoleImpl._admit_running_request
_DEFAULT_BIND_LEASE_FACTORY = RoleImpl._bind_lease_factory
_DEFAULT_LEASE_FACTORY = RoleImpl._lease_factory
_DEFAULT_GLOBAL_GROUPS_LIFECYCLE = RoleImpl._global_param_groups_lifecycle
_DEFAULT_SESSION_LIFECYCLE = RoleImpl._session_global_params_lifecycle
_DEFAULT_RESOURCE_ADMISSION = RoleImpl._admit_resources
_DEFAULT_RELEASE_ADMITTED_RESOURCES = RoleImpl._release_admitted_resources

__all__ = ['AdmittedResourceHandle', 'RequestResourceScopeRegistry', 'RoleImpl', 'NullMemoryManager',
           'RequestMeta', 'GraphCallHandle', 'GraphCallResult']

_DEFAULT_CANCEL_RESOURCE_WAITERS = RoleImpl._cancel_resource_waiters

_DEFAULT_REQUEST_RESOURCE_RELEASE = RoleImpl._release_request_resources

_DEFAULT_CANCEL_REQUEST_LOCAL = RoleImpl._cancel_request_local
_DEFAULT_CANCEL_GRAPH_CALLS_LOCAL = RoleImpl._cancel_graph_calls_local
_DEFAULT_TRANSPORT_CAPACITY_WAKE = ZmqTransport.wake

_DEFAULT_BEFORE_TERMINAL = RoleImpl._before_terminal_resources
_DEFAULT_FINALIZE_RESOURCES = RoleImpl._finalize_request_resources

_DEFAULT_PERFORM_RESOURCE_RELEASE = RoleImpl._perform_request_resource_release
_DEFAULT_INBOUND_MEDIA_RELEASE = RoleImpl._release_request_inbound_media

_DEFAULT_ACTIVE_CANCEL_HOOK = RoleImpl._invoke_active_cancel_hook

# Fixed startup identities, including paired async methods. This is capability
# validation only; these framework callbacks are never invoked by the empty MM.
_NO_RESOURCE_ROLE_HOOKS = tuple((name, getattr(RoleImpl, name)) for name in (
    '_release_request_resources', '_perform_request_resource_release',
    '_release_request_inbound_media', '_before_terminal_resources',
    '_finalize_request_resources'))

_DEFAULT_ENGINE_CLOSE = ControlFlowEngine.close
_NATIVE_SHUTDOWN_HOOKS = tuple((name, getattr(RoleImpl, name)) for name in
    ('_stop_infrastructure', '_stop_discovery', '_finish_native_shutdown', '_finish_stop_infrastructure'))

