"""Framework-only adapter for request-owned native sequence handles.

No content matching, page hashing, wire construction or publication scheduler
lives here. Numeric request IDs come exclusively from the shared native client.
"""
import json
from omni_flow.utils.native_runtime.gates import KeyedGate

from omni_flow.utils.native_runtime.calls import native_call, adapter_call, completion_call, run_async

from omni_flow.data_flow.client.protocol.sequence import (
    MatchAllocManyRequest,
)


class DataFlowV2Sequence:
    def __init__(self, manager, config, *, history_binding="history_info", resource_projection=None):
        self.manager = manager
        self._resource_projection = (resource_projection if resource_projection is not None else
                                     getattr(manager, "_sequence_resource_projection", None))
        self.history_binding = history_binding
        self.config = dict(config)
        self._host_service_group = self.config.pop("host_service_group", None)
        if isinstance(self.config.get("kv"), dict):
            self.config.setdefault("kv_page_size", self.config.get("page_size", 1))
            self.config.setdefault("participants", [item["rank"] for item in self.config["kv"].get("components", [])])
        self.config.setdefault("mode", "autoregressive")
        self.config.setdefault("role", None)
        self.config.setdefault("ipc", None)
        self.native = None
        # Startup descriptions only; no allocation handles or lifecycle state.
        self.resource_group_layouts = ()
        self._kv_replica_manifests = ()
        self._host_role = None
        # Local ownership only; MM request scopes remain the sole authority.
        import omni_flow_data_flow_v2_native as native
        self._bookkeeping = KeyedGate(native)
        self._state = native.NativeSequenceProviderState(self._bookkeeping._gate)
        self._native_publications = native.NativePublicationRegistry()
        self._compute_sessions = getattr(manager, "_compute_sessions", None)
        if self._compute_sessions is not None:
            self._state.set_compute_sessions(self._compute_sessions)

    def _publication_kv_configs(self, bindings):
        """Startup-only projection of all explicitly registered KV aliases."""
        projection = self._kv_projection()
        configs = []
        for binding in bindings:
            # Match allocation discovery's physical visibility. Independent
            # consumers of one parameter can each register local TP rank zero;
            # another consumer's device is not part of this owner's roster.
            manifests = self.manager.discover_model(binding)
            groups = projection.replica_memberships(manifests)
            for members in groups or (None,):
                selected = projection.select_replica_manifests(manifests, members)
                config, _, _ = projection.kv_config_from_manifests(selected)
                configs.append(config)
        return configs

    def ensure_publication_roster(self, bindings):
        """Validate this consumer without narrowing the frozen startup roster."""
        self.manager._sequence_cleanup.ensure_publication_roster(
            self.manager._native_client, json.dumps(self._publication_kv_configs(bindings)))

    def configure_publication_roster(self, bindings, *, history_bindings=()):
        """Freeze the complete explicitly registered startup resource roster."""
        bindings = tuple(bindings)
        configs = self._publication_kv_configs(bindings)
        history_bindings = tuple(history_bindings)
        if history_bindings:
            raise ValueError("history_info has been removed; publication roster accepts KV bindings only")
        self.manager._sequence_cleanup.configure_publication_roster(
            self.manager._native_client, json.dumps(configs))

    async def declare_publication_expected_async(self, prepared, request, session, start, end):
        from omni_flow.utils.native_runtime.asyncio import call_native
        return await call_native(prepared.lease.declare_publication_expected_async,
                                 self.native_bridge.NativeCompletionPort,
                                 name=request, session=session, start=start, end=end)

    def _session_owner(self):

        sessions = getattr(self.manager, "_compute_sessions", None)
        if sessions is not self._compute_sessions:
            self._compute_sessions = sessions
            if sessions is not None:
                self._state.set_compute_sessions(sessions)
        policy = getattr(self.manager, "_compute_session_policy", None)
        return self._compute_sessions if policy is None or policy() else None

    @property
    def native_bridge(self):
        import omni_flow_data_flow_v2_native as native
        return native

    def _service_id(self, request):
        # Graph identity is shared across PP/TP MMs; numeric request IDs are local.
        group = self._host_service_group or self._host_role or self.config.get("role")
        if not group:
            # A capability alias (e.g. history_info) is local to its manager.
            # Independent pipeline stages must not accidentally share a master
            # merely because they use the same alias. Canonical resource names
            # also remain identical across ranks of the same binding.
            group = self.manager.parameter_name(self.history_binding)
        return json.dumps([str(request.session_id if self._session_owner() is not None else request.request_id), group], separators=(",", ":"))

    @property
    def _session_errors(self):
        return self._native_publications.failure_snapshot()

    # Diagnostic copies only. Runtime state is never mutated through these.
    @property
    def _handles(self):
        return self._state.handles_snapshot()

    @property
    def _futures(self):
        return self._state.futures_snapshot()

    @property
    def _clip_sources(self):
        return self._state.clips_snapshot()

    def _kv_projection(self):
        projection = getattr(self, '_resource_projection', None)
        if projection is None:
            raise ValueError('KV discovery requires an explicit compute resource projection')
        return projection

    def _ensure_kv_steps(self, participants=None):
        if "kv" not in self.config:
            self._kv_projection()
            manifests = yield adapter_call(self.manager, "discover_model", "kv_cache")
            explicit = bool(self._kv_projection().replica_memberships(manifests))
            selected = self._kv_projection().select_replica_manifests(manifests, participants)
            kv, page_size, ranks = self._kv_projection().kv_config_from_manifests(selected)
            self.config["kv"] = kv
            # Native Sequence is immutable configuration; existing leases keep
            # their original native owners. Refresh only the wrapper on first KV discovery.
            self.native = None
            self.resource_group_layouts = self._kv_projection().resource_layouts_from_manifests(selected, kv)
            self.config.setdefault("kv_page_size", page_size)
            if not self.config.get("participants"):
                self.config["participants"] = ranks
            if explicit:
                # Immutable discovery descriptions only, never request grants.
                from copy import deepcopy
                self._kv_replica_manifests = tuple(deepcopy(manifests))

    def _request_kv_config(self, participants):
        manifests = getattr(self, "_kv_replica_manifests", ())
        if not manifests:
            if participants is not None:
                raise ValueError("KV replica selection requires registered replica membership")
            return self.config
        selected = self._kv_projection().select_replica_manifests(manifests, participants)
        kv, page_size, ranks = self._kv_projection().kv_config_from_manifests(selected)
        if page_size != self.config["kv_page_size"]:
            raise ValueError("KV replicas must preserve canonical token page geometry")
        return dict(self.config, kv=kv, participants=ranks)

    def resource_layouts_for_replica(self, participants=None):
        """Pure registered geometry for the request's native demand callback."""
        config = self._request_kv_config(participants)
        manifests = getattr(self, "_kv_replica_manifests", ())
        if not manifests:
            return self.resource_group_layouts
        selected = self._kv_projection().select_replica_manifests(manifests, participants)
        return self._kv_projection().resource_layouts_from_manifests(selected, config["kv"])

    def _remember(self, key, lease):
        self._state.remember(key, lease)

    def _track_future(self, key, future):
        self._state.track(key, future)

    async def close_prepared_async(self, prepared):
        """Close one prepared read/allocation after its caller's physical fence."""
        from omni_flow.utils.native_runtime.asyncio import call_native
        return await call_native(prepared.lease.close_async, self.native_bridge.NativeCompletionPort)

    def native_lifecycle_binding(self):
        """Explicit native ownership binding; no Python lifecycle callback."""
        return self._state, self._native_publications, self._bookkeeping._owner()

    async def sync_async(self, session_id):
        from omni_flow.utils.native_runtime.asyncio import call_native
        return await call_native(self._state.sync_async, self.native_bridge.NativeCompletionPort,
                                 session=session_id, publications=self._native_publications, owner=self._bookkeeping._owner())

    def _finish_prepare_steps(self, numeric, request, *, kv_config=None, io_context=None):
        from omni_flow.utils.native_runtime.calls import native_callback_call
        from omni_flow.utils.native_runtime.callbacks import is_async_callable
        select_async = request.select_prefix is not None and is_async_callable(request.select_prefix)
        async_callbacks = select_async or (request.before_allocate is not None and is_async_callable(request.before_allocate))
        # Pass the original frozen request, including resource_demands, into
        # Rust Plan.request. Only that owner may interpret group requirements
        # after prefix selection and issue the grouped allocation transaction.
        has_callbacks = any(hook is not None for hook in (
            request.select_prefix, request.before_allocate, request.resource_demands_for_snapshot))
        invoke = native_callback_call if has_callbacks else native_call
        callback_options = {"async_callbacks": async_callbacks} if has_callbacks else {}
        if kv_config is None:
            raise ValueError("native prepare requires a KV configuration")
        operation = "prepare_kv_prefix"
        arguments = dict(config_json=json.dumps(kv_config), page_size=self.config["kv_page_size"])
        return (yield invoke(
            self.native_bridge, operation, client=self.manager._native_client,
            numeric=numeric, session=request.session_id,
            service=self._service_id(request) if request.purpose in {"generate", "allocation", "diffusion"} else "",
            request=request, registry=self._state, io_context=io_context, **arguments, **callback_options))

    async def prepare_async(self, request):
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._prepare_steps(request), native)

    def native_prepare_io_binding(self, request):
        if (getattr(self.prepare_async, "__func__", None) is not DataFlowV2Sequence.prepare_async
                or getattr(self.match_alloc_async, "__func__", None) is not DataFlowV2Sequence.match_alloc_async
                or request.history):
            return None
        return self._prepare_io_async

    async def _prepare_io_async(self, request, io_context):
        return await run_async(self._prepare_steps(request, io_context=io_context), self.native_bridge)

    def _prepare_steps(self, request, *, io_context=None):
        if request.history:
            raise ValueError("history_info has been removed; use kv_cache with direct inputs or session_hold")
        if request.serving_checkpoint:
            raise NotImplementedError('activation checkpoints require a history-backed sequence')
        if request.kv:
            yield from self._ensure_kv_steps(request.kv_replica_participants)
            self._request_kv_config(request.kv_replica_participants)
        if self._session_owner() is not None:
            raise ValueError("session_hold requires native LLM generate owner")
        if request.truncate_len is not None:
            raise ValueError("KV-only requests have no history session to truncate")
        return (yield from self._prepare_kv_only_steps(request, io_context=io_context))

    async def match_alloc_async(self, request):
        return await self.prepare_async(request)

    def native_prepare_many_io_binding(self, request):
        if getattr(self.match_alloc_many_async, "__func__", None) is not DataFlowV2Sequence.match_alloc_many_async:
            return None
        return self._match_alloc_many_io_async

    async def match_alloc_many_async(self, request):
        return await self._match_alloc_many_io_async(request)

    async def _match_alloc_many_io_async(self, request, io_context=None):
        if not isinstance(request, MatchAllocManyRequest):
            raise TypeError("match_alloc_many requires MatchAllocManyRequest")
        # A real async business override must keep its semantics. The native
        # batch binding is valid only for this provider's native implementation.
        if (getattr(self.match_alloc_async, "__func__", None) is not DataFlowV2Sequence.match_alloc_async
                or getattr(self.prepare_async, "__func__", None) is not DataFlowV2Sequence.prepare_async):
            from omni_flow.data_flow.client.protocol.sequence import match_alloc_many_steps
            return await run_async(match_alloc_many_steps(self, request, io_context), self.native_bridge)
        from omni_flow.utils.native_runtime.asyncio import call_native
        if self._session_owner() is not None:
            raise ValueError("session_hold requires a history-backed sequence")
        await run_async(self._ensure_kv_steps(), self.native_bridge)
        config = self._request_kv_config(None)
        return await call_native(self.native_bridge.prepare_kv_many_async, self.native_bridge.NativeCompletionPort,
            client=self.manager._native_client,
            numeric=self.manager.resolve_request(request.request_id, request.session_id),
            service=self._service_id(request), request=request,
            config_json=json.dumps(config["kv"]), page_size=self.config["kv_page_size"],
            registry=self._state, publications=self._native_publications, io_context=io_context)


    def _prepare_kv_only_steps(self, request, *, io_context=None):
        if not request.kv:
            raise ValueError("history-free native prepare requires KV")
        config = self._request_kv_config(request.kv_replica_participants)
        numeric = self.manager.resolve_request(request.request_id, request.session_id)
        return (yield from self._finish_prepare_steps(numeric, request, kv_config=config["kv"], io_context=io_context))

    def publish(self, request):
        return self._state.publish(self._native_publications, request,
                                   json.dumps(request.history_metadata or {}))

    async def wait_ready_async(self, prepared):
        return await run_async(self._wait_ready_steps(prepared), self.native_bridge)

    def _wait_ready_steps(self, prepared):
        if prepared.lease.closed:
            raise RuntimeError("sequence lease is closed")
        if prepared.ready is not None:
            yield completion_call(prepared.ready)

    async def hold_session_async(self, *, session_id, request_id, role=None, ipc=None, preload_targets=()):
        from omni_flow.utils.native_runtime.asyncio import call_native
        held = await call_native(self._state.hold_session_async, self.native_bridge.NativeCompletionPort,
            client=self.manager._native_client, key=(request_id, session_id), role=role, ipc=ipc,
            targets_json=json.dumps(preload_targets), owner=self._bookkeeping._owner())
        if role is not None:
            self._host_role = role
        return held

    @staticmethod
    async def release_session_async(lease):
        from omni_flow.utils.native_runtime.asyncio import call_native
        import omni_flow_data_flow_v2_native as native
        if lease is None:
            return dict(released=False, deferred_to_request_end=True)
        return json.loads(await call_native(lease.close_async, native.NativeCompletionPort))

    async def prepare_finish_async(self, req_id, session_id, cancel=False):
        from omni_flow.utils.native_runtime.asyncio import call_native
        await call_native(self._state.finish_async, self.native_bridge.NativeCompletionPort,
                          key=(str(req_id), session_id), publications=self._native_publications,
                          cancel=cancel, owner=self._bookkeeping._owner())
        return {"released": False, "deferred_to_request_end": True}

    async def release_async(self, request_id, session_id):
        return await self.prepare_finish_async(request_id, session_id)

    async def cancel_async(self, *, req_id, session_id):
        binding = getattr(self.manager, "native_cancel_binding", None)
        client = binding() if binding is not None else None
        if client is not None:
            from omni_flow.utils.native_runtime.asyncio import call_native
            return await call_native(self.native_bridge.cancel_sequence_async, self.native_bridge.NativeCompletionPort,
                registry=self._state, key=(str(req_id), session_id), client=client)
        # Only an actual business override crosses back into Python. Native
        # signalling and the callback share the same owned completion fence.
        from functools import partial
        from omni_flow.utils.native_runtime.calls import native_callback_call
        callback = partial(self.manager.cancel_resource_waiters_async, req_id=req_id, session_id=session_id)
        def steps():
            return (yield native_callback_call(self.native_bridge, "cancel_sequence",
                registry=self._state, key=(str(req_id), session_id), callback=callback, async_callbacks=True))
        return await run_async(steps(), self.native_bridge)
