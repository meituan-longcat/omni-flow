"""SGLang scheduler adapters for generation and direct model forward.

Both entry points belong to the LLM engine integration. RequestCache adapts
request data; Rust retains MM ownership, IO and physical completion authority.
"""


class SchedulerBridge:
    """RPC-only default; generation extends this contract below.

    Generation hooks have no resources to act on because admit rejects token
    requests. RPC cancellation/completion follows the endpoint's native owner.
    """
    version = 1

    def __init__(self, scheduler):
        self.scheduler = scheduler
        import omni_flow_data_flow_v2_native as native
        from sglang.srt.runtime_context import get_parallel, get_mm
        self.input_transport_cleanup = native.NativeTransportCleanup(
            get_parallel().tp_rank, cuda_ipc=get_mm().mm_feature_transport == "cuda_ipc")
        from omni_flow.compute_flow.llm.backends.sglang.async_rpc import AsyncSchedulerRpc
        self.rpc = AsyncSchedulerRpc(scheduler)
        from .async_rpc import bind_embedding_endpoint
        self.handle_embedding_lookup = bind_embedding_endpoint(scheduler, self.rpc.embedding)
        from .worker_shutdown import bind_worker_shutdown
        prepare, close = bind_worker_shutdown(self)
        from sglang.srt.integration.rpc import install_native_rpc_endpoints
        install_native_rpc_endpoints(scheduler, self.rpc.completions, (
            ("prepare_native_shutdown", "worker.prepare_shutdown", prepare),
            ("close_native_resources", "worker.close_resources", close),
        ))
        self.prepare_native_shutdown = scheduler.prepare_native_shutdown
        self.close_native_resources = scheduler.close_native_resources
        scheduler.control_native_profile = self.control_native_profile

    from .async_rpc import node_local_rpc

    @node_local_rpc
    def control_native_profile(self, *, start, **options):
        """Run SGLang's profiler on its scheduler thread via the owned RPC."""
        from sglang.srt.managers.io_struct import ProfileReq, ProfileReqType
        if type(start) is not bool:
            raise ValueError("profiler start must be boolean")
        result = self.scheduler.profiler_manager._profile(ProfileReq(
            req_type=ProfileReqType.START_PROFILE if start else ProfileReqType.STOP_PROFILE,
            **options))
        if not result.success:
            raise RuntimeError(result.message)

    @property
    def _shutdown_started(self):
        return self.prepare_native_shutdown.started

    def serving_participants(self):
        from omni_flow.compute_flow.llm.backends.sglang.adapter import participant_info
        return participant_info(self.scheduler)

    @property
    def pending(self):
        return bool(self.rpc)

    def poll(self):
        # Independent stage RPCs only poll their original local native owner.
        if self.rpc:
            self.rpc.poll()

    def wait_for_progress(self):
        if self.pending:
            # Both kinds of continuation use this one native owner. Release
            # the GIL even when only an external-forward RPC is pending.
            self.rpc.loop.wait_for_progress(timeout_ms=1)

    def close(self):
        """Close the shared owner only after preparation and RPC both drain."""
        if self.pending:
            raise RuntimeError("scheduler bridge must drain before close")
        self.rpc.close()

    def admit(self, request):
        self.scheduler._reject_prepared_request(
            request, "this request adapter supports external forward RPCs only", 400)
        self._release_input_proxies(request)
        return False

    @staticmethod
    def _release_input_proxies(request):
        # Returning False takes ownership of the scheduler's input transport
        # cleanup. A terminal rejection will never reconstruct these features.
        from sglang.srt.managers.req_types import MultimodalProcessorOutput
        from sglang.srt.managers.schedule_batch import MultimodalInputs
        inputs = getattr(request, "mm_inputs", None)
        if isinstance(inputs, (MultimodalInputs, MultimodalProcessorOutput)):
            for item in inputs.mm_items:
                item.release_transport_proxies()

    def borrow(self, request, transport):
        raise ValueError("this request adapter does not support generation handoff")

    def reject(self, request, output):
        self.scheduler.ipc_channels.send_to_tokenizer.send_output(output, request)

    def abort(self, request, groups):
        pass

    def ready_outputs(self, requests):
        return requests

    def publish_outputs(self, requests):
        pass

    def log_output(self, request, logger):
        pass

    def submit_rpc(self, request, callback):
        self.rpc.submit(request, callback)




def validate_preparation_contract(cache):
    """Startup validation only; resource transactions never call Python hooks."""
    # The old default resource methods are gone. Any inherited, instance,
    # synchronous or asynchronous Python definition is an actual framework
    # override and must not be silently ignored by the native owner.
    for name in ("plan_request", "bind_prepared_request", "record_native_request_completion",
                 "_close_request_plan", "_complete_request_close",
                 "patch_req_info", "patch_req_info_async", "close_native_requests",
                 "close_native_requests_async", "close_native_request",
                 "close_native_request_async", "drain_session_writer",
                 "release_session_writer", "release_session_buffers"):
        if getattr(cache, name, None) is not None:
            raise TypeError(f"{name} Python override is unsupported; bind a native resource implementation at startup")


def validate_generation_readiness(scheduler):
    if getattr(getattr(scheduler, "pp_group", None), "world_size", 1) > 1:
        args = getattr(scheduler, "server_args", None)
        if getattr(args, "async_rpc_adapter", None):
            return
        raise ValueError(
            "async external generation resources require the pipeline resource-ready protocol; "
            "this adapter currently supports one pipeline stage. Stage-local RPC alone "
            "does not establish asynchronous PP generation readiness")


def bind_generation_scheduler(scheduler, cache):
    """Startup-only binding; runtime generation hooks are the Rust class.

    AsyncSchedulerRpc remains a separately recorded management migration item.
    This factory does not advertise the complete mixed bridge as NATIVE.
    """
    validate_generation_readiness(scheduler)
    validate_preparation_contract(cache)
    import omni_flow_data_flow_v2_native as native
    from .input_preparation import InputPreparation
    from .adapter import participant_info

    rpc_bridge = SchedulerBridge(scheduler)
    rpc_bridge.cache = cache
    # These typed bindings submit Rust Futures over the original retained
    # workers/registry and return the same native completion protocol.
    from sglang.srt.integration.rpc import RpcExecutionScope
    from sglang.srt.runtime_context import get_parallel
    parallel = get_parallel()
    dp_rank = (
        parallel.attn_dp_rank
        if getattr(parallel, "attn_dp_enabled", False)
        else (getattr(parallel, "dp_rank", 0) or 0)
    )
    bindings = native.bind_session_management(
        cache.params_manager._native_client, cache.request_rank,
        RpcExecutionScope.STAGE_LOCAL, int(dp_rank))
    from sglang.srt.integration.rpc import install_native_rpc_endpoints
    install_native_rpc_endpoints(scheduler, rpc_bridge.rpc.completions, zip(
        ("drain_session_writer", "release_session_writer", "release_session_buffers"),
        ("session.drain", "session.release_writer", "session.release_buffers"),
        bindings, strict=True))
    preparation = None
    try:
        from sglang.srt.runtime_context import get_parallel
        parallel = get_parallel()
        # The non-overlap, single-stage scheduler computes on schedule_stream.
        # Overlap and pipeline stages enter forward_stream_ctx instead. Bind
        # the actual numerical stream before native grants capture their fence.
        compute_stream = (scheduler.forward_stream
                          if scheduler.enable_overlap or parallel.pp_size > 1
                          else scheduler.schedule_stream)
        preparation = InputPreparation(cache, cache.tp_group, request_cache=cache,
            loop=rpc_bridge.rpc.loop, compute_stream=compute_stream)
        # Actual startup topology, not missing-object fallback. RustServer has
        # already been initialized before this factory is called.
        emits_output = (parallel.pp_rank == 0 and parallel.attn_tp_rank == 0
                        and parallel.attn_cp_rank == 0)
        if not hasattr(scheduler, "rust_server"):
            raise RuntimeError("bind generation sender after original RustServer startup")
        if scheduler._hosts_rust_server():
            if scheduler.rust_server is None:
                raise RuntimeError("actual generation emitter is missing its original RustServer")
            sender = scheduler.rust_server.generation_sender_service()
        elif emits_output:
            socket = scheduler.ipc_channels.send_to_tokenizer.socket
            if not isinstance(socket, native.NativeSchedulerSocket):
                raise TypeError("generation emitter requires its original native tokenizer PUSH")
            sender = socket.sender_service()
        else:
            sender = None
        from .native_driver_binding import bind_numerical_slot_release
        numerical_slots = bind_numerical_slot_release(cache.model_runner.req_to_token_pool)
        intake_ready_wait_ms = getattr(
            getattr(scheduler, "server_args", None),
            "omni_native_intake_ready_wait_ms",
            None,
        )
        prefill_batch_max_wait_ms = getattr(
            getattr(scheduler, "server_args", None),
            "prefill_batch_max_wait_ms",
            None,
        )
        prefill_batch_min_tokens = getattr(
            getattr(scheduler, "server_args", None),
            "prefill_batch_min_tokens",
            None,
        )
        bridge = native.NativeGenerationScheduler(preparation.control, scheduler,
            rpc_bridge, participant_info(scheduler), preparation.members,
            preparation.rank, preparation.collective_service,
            emits_output=emits_output, generation_sender=sender,
            numerical_slots=numerical_slots,
            intake_ready_wait_ms=intake_ready_wait_ms,
            prefill_batch_max_wait_ms=prefill_batch_max_wait_ms,
            prefill_batch_min_tokens=prefill_batch_min_tokens,
            pipeline_stages=int(parallel.pp_size))
        rpc_bridge.preparation = bridge
        return bridge
    except BaseException as primary:
        # No request loop is running. The original control refuses cleanup if
        # any resource is unconfirmed; cleanup never force-clears that owner.
        errors = [primary]
        if preparation is not None:
            try:
                preparation.control.close()
            except BaseException as cleanup:
                errors.append(cleanup)
        try:
            rpc_bridge.rpc.close()
        except BaseException as cleanup:
            errors.append(cleanup)
        if len(errors) != 1:
            raise BaseExceptionGroup("generation startup and original-owner cleanup failed", errors)
        raise


def merge_callback_outputs(callbacks, output):
    """Merge incremental resource receipts at the external adapter boundary.

    Other metadata are cumulative snapshots and keep the latest value. The
    frontend must not interpret resource fields or merge these lists twice.
    """
    rows = [row for callback in callbacks
            for row in (callback.get("output_extra_info") or {}).get("native_output_rows", [])]
    if not rows:
        return output
    return dict(output, output_extra_info=dict(output.get("output_extra_info") or {}, native_output_rows=rows))
