"""Native-owned IO continuations for explicit async scheduler RPC endpoints.

Compute remains in the scheduler. Only declared asynchronous endpoint bodies
are submitted to the shared owner loop; replies follow every participating
worker's physical drain. Pipeline management admission remains separately gated.
"""


def node_local_rpc(callback):
    """Declare an OmniFlow callback safe for external frontend protocol v2."""
    callback._sglang_rpc_node_local = True
    return callback


def _collective_transport(engine):
    from sglang.srt.integration.rpc import validate_collective_rpc_pipeline
    from sglang.srt.arg_groups.overrides import resolving_view
    args = resolving_view(engine.server_args)
    validate_collective_rpc_pipeline(args.pp_size,
        disaggregation_mode=getattr(args, "disaggregation_mode", None),
        stage_local=bool(getattr(args, "async_rpc_adapter", None)))
    return engine._native_rpc_transport


async def collective_rpc_exchange(engine, method, **parameters):
    """Await this request's physical reply without serializing other requests."""
    import omni_flow_data_flow_v2_native as native
    transport = _collective_transport(engine)
    await transport._request_async(native.exchange_llm_control_async,
        rpc=transport._actor, operation=method,
        parameters=parameters)


async def prepare_workspace_exchange(engine, *, workspaces=None, **parameters):
    """Native worker preparation joins rollback before reporting settled failure."""
    import omni_flow_data_flow_v2_native as native
    transport = _collective_transport(engine)
    await transport._request_async(native.prepare_llm_workspace_async,
        rpc=transport._actor, parameters=parameters,
        workspaces=workspaces)


async def release_workspace_exchange(engine, capabilities, workspaces):
    """Keep worker release and original parent retirement in one native Future."""
    import omni_flow_data_flow_v2_native as native
    transport = _collective_transport(engine)
    await transport._request_async(native.release_llm_workspace_async,
        rpc=transport._actor, capabilities=capabilities,
        workspaces=workspaces)


def install_native_rpc(engine):
    """One startup handoff; all subsequent engine RPCs use the native actor."""
    import omni_flow_data_flow_v2_native as native
    from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket, ExclusivelyOwnedSocket
    if getattr(engine, "_native_rpc_transport", None) is not None:
        raise RuntimeError("engine RPC transport was already transferred")
    if engine.send_to_rpc is None:
        raise RuntimeError("native preparation RPC requires the engine's RPC leader")
    engine._native_rpc_transport = NativeRpcSocket(native, engine.send_to_rpc,
        peer_ready_timeout_ms=30_000 if getattr(engine, "_native_rpc_participants", ()) else 0)
    engine.send_to_rpc = ExclusivelyOwnedSocket()
    engine._native_worker_shutdown_required = True


class AsyncSchedulerRpc:
    def __init__(self, scheduler, *, loop=None):
        import omni_flow_data_flow_v2_native as native
        self.scheduler = scheduler
        self.loop = loop if loop is not None else native.NativeAsyncLoop()
        self.embedding = native.NativeEmbeddingControl(progress=self.loop)
        from .native_collective import bind_original_cpu_group
        group = getattr(scheduler, "frontend_rpc_group", None)
        if group is None:
            group = scheduler.tp_group
        members, rank, collective = bind_original_cpu_group(group)
        self._is_rpc_leader = (rank == 0)
        self.completions = native.NativeRpcCompletions(members, rank, collective,
            pipeline_stages=getattr(getattr(scheduler, "pp_group", None), "world_size", 1))
        socket = scheduler.ipc_channels.recv_from_rpc
        sender_fn = getattr(socket, "sender_service", None) if socket is not None else None
        self.completions.bind_sender(sender_fn() if callable(sender_fn) else None, progress=self.loop)
        self.embedding.bind_collective(self.completions,
            pipeline_stages=getattr(getattr(scheduler, "pp_group", None), "world_size", 1))
        from functools import partial
        self._embedding_numerics = partial(compute_prepared_embedding, scheduler)
        self._native_owner = native.NativeSchedulerRpc(self, scheduler)

    def __bool__(self):
        return bool(self._native_owner)

    def close(self):
        self._native_owner.close()

    def submit(self, request, callback):
        from omni_flow.compute_flow.utils.resource_program import capture_compute_context
        # Parameter binding errors must join the same peer drain as successful
        # submissions, not escape into a different scheduler collective.
        async def invoke():
            return await callback(**(request.parameters or {}))
        # A native submission/notification failure may follow acceptance of
        # physical work. Leave it fatal; never manufacture a completed Future
        # or send a settled reply without the original native completion.
        with capture_compute_context():
            self.completions.submit_business(request, invoke())

    def submit_native_completion(self, request, completion):
        """Project one SDK-owned completion into the existing RPC reply FIFO."""
        import omni_flow_data_flow_v2_native as native
        if type(completion) is not native.NativeEndpointCompletion or completion.version != 1:
            raise native.NativeRpcUnconfirmed("compute endpoint did not return its typed native completion")
        self.completions.submit(request, completion)

    def poll(self):
        self._native_owner.poll()


def bind_embedding_endpoint(scheduler, control):
    """Capture immutable worker identity once; requests enter Rust directly."""
    from omni_flow.compute_flow.llm.backends.sglang.adapter import participant_info
    import torch
    cache = scheduler.tp_worker.model_runner.request_cache
    if cache is None:
        raise ValueError("embedding endpoint requires the original request cache")
    participants = participant_info(scheduler)
    if not participants:
        raise ValueError("embedding endpoint requires its original worker identity")
    device = torch.device(cache.run_device)
    from omni_flow.compute_flow.utils.device import resolve_device_ordinal
    ordinal = resolve_device_ordinal(device) if device.type != "cpu" else None
    from sglang.srt.distributed.parallel_state import get_attn_tensor_model_parallel_rank
    return control.bind_request_endpoint(cache.params_manager._native_client,
        participant=participants[0]["participant"],
        writer=get_attn_tensor_model_parallel_rank() == 0, ordinal=ordinal)


def compute_prepared_embedding(scheduler, request):
    """Only the original synchronous model computation consumes these views.

    Phase completion and grant closing belong to NativeEmbeddingControl after
    this call returns; neither Future/result nor MM IO is driven here.
    """
    cache = scheduler.tp_worker.model_runner.request_cache
    import torch
    output, failure = {}, None
    with scheduler.forward_stream_ctx:
        try:
            output = cache.embedding_tensors(request.rid, request.input_ids_list, request.aux_info)
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
        # Capture the actual compute stream before restoring the prior context.
        # Native completion records this stream's frontier on this same thread.
        device = torch.device(cache.run_device)
        from omni_flow.compute_flow.utils.device import resolve_stream_ptr
        stream = (resolve_stream_ptr(device=device) or 0) if device.type != "cpu" else 0
        return output, stream, failure


from sglang.srt.integration.rpc import AsyncRpcAdapter


class NativeAsyncRpcAdapter(AsyncRpcAdapter):
    """Single native owner shared with any installed external request bridge."""
    native_completion_version = 1
    native_transport_version = 1

    @property
    def native_request_type(self):
        import omni_flow_data_flow_v2_native as native
        return native.NativeRpcRequest

    @property
    def native_completions_type(self):
        import omni_flow_data_flow_v2_native as native
        return native.NativeRpcCompletions

    @staticmethod
    def bind_transport_socket(socket, *, duplex):
        from omni_flow.utils.native_runtime.scheduler_transport import bind_scheduler_socket
        return bind_scheduler_socket(socket, duplex=duplex)

    @staticmethod
    def bind_ingress(scheduler):
        import omni_flow_data_flow_v2_native as native
        from .native_collective import bind_original_cpu_group
        group = getattr(scheduler, "frontend_rpc_group", None)
        if group is None:
            group = scheduler.tp_group
        members, rank, collective = bind_original_cpu_group(group)
        return native.NativeSchedulerRpcIngress(members, rank,
            scheduler.ipc_channels.recv_from_rpc, collective,
            stage_local=True)

    @staticmethod
    def bind_response_sender(scheduler):
        # This runs after the embedded frontend exists and before scheduler
        # request dispatch. Nonleaders own no duplicate transport endpoint.
        rpc = NativeAsyncRpcAdapter._scheduler_rpc(scheduler)
        if (
            not getattr(rpc, "_is_rpc_leader", True)
            or getattr(getattr(scheduler, "pp_group", None), "rank_in_group", 0) != 0
        ):
            sender = None
        elif getattr(scheduler, "rust_server", None) is not None:
            sender = scheduler.rust_server.control_sender_service()
        else:
            socket = scheduler.ipc_channels.send_to_tokenizer.socket
            sender = socket.sender_service() if socket is not None else None
        rpc.embedding.bind_sender(sender)
        from sglang.srt.integration.rpc import bind_native_rpc_endpoints
        bind_native_rpc_endpoints(scheduler, rpc.completions)

    def validate_native_completion_scope(self, scheduler, group):
        actual = getattr(scheduler, "frontend_rpc_group", None)
        if actual is None:
            actual = scheduler.tp_group
        # Bind the actual transport scope, including its ProcessGroup/membership
        # implementation. Never construct another group from a rank list.
        if group is not actual and (group.cpu_group is not actual.cpu_group
                                   or group.world_size != actual.world_size):
            raise ValueError("native completion RPC requires the original completion ProcessGroup")
        self._scheduler_rpc(scheduler)

    @staticmethod
    def _scheduler_rpc(scheduler):
        bridge = getattr(scheduler, "rpc_bridge", None)
        if bridge is None:
            bridge = getattr(scheduler, "request_bridge", None)
        rpc = getattr(bridge, "rpc", bridge)
        if not isinstance(rpc, AsyncSchedulerRpc):
            raise TypeError("native completion RPC requires the installed shared scheduler adapter")
        return rpc

    def submit_native_completion(self, scheduler, request, completion):
        self._scheduler_rpc(scheduler).submit_native_completion(request, completion)

    def native_completion_failed(self, failure):
        import omni_flow_data_flow_v2_native as native
        raise native.NativeRpcUnconfirmed("native endpoint completion acceptance unconfirmed: " + failure)

    def create_scheduler_rpc(self, scheduler):
        return AsyncSchedulerRpc(scheduler)

    def install_engine_rpc(self, engine):
        install_native_rpc(engine)

    async def exchange(self, engine, method, parameters):
        import pickle
        import omni_flow_data_flow_v2_native as native
        from sglang.srt.integration.rpc import StageRpcResult
        from sglang.srt.arg_groups.overrides import resolving_view
        transport = engine._native_rpc_transport
        args = resolving_view(engine.server_args)
        nnodes = max(1, int(getattr(args, "nnodes", 1) or 1))
        local_tp = max(1, int(args.tp_size) // nnodes) if nnodes > 1 else int(args.tp_size)
        replies, failure = await transport._request_async(native.exchange_llm_control_async,
            rpc=transport._actor, operation=method,
            parameters=parameters,
            participants=list(engine._native_rpc_participants),
            tp_size=local_tp)
        # The original native actor and ControlClient have confirmed every
        # participant and TP envelope. Only opaque business values cross here.
        try:
            results = tuple(StageRpcResult(stage, tuple(pickle.loads(value) for value in values))
                            for stage, values in replies)
        except Exception as error:
            raise native.NativeRpcUnconfirmed("stage RPC result could not be decoded") from error
        if failure is not None:
            raise native.NativeOperationFailed(failure)
        return results


NATIVE_ASYNC_RPC_ADAPTER = NativeAsyncRpcAdapter()
