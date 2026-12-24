"""SGLang serving operations; no MM ownership or Python IO executor."""
import asyncio
from omni_flow.compute_flow.llm.backends.common import (
    BaseEngineAdapter,
    extract_resource_group_geometry,
)


class SglangEngineAdapter(BaseEngineAdapter):
    name = "sglang"

    def __init__(self, engine, *, generate_admission=None):
        self.engine = engine
        self.generate_admission = generate_admission
        self._native_close = self._bind_native_close(engine)

    @staticmethod
    def _bind_native_close(engine):
        transport = getattr(engine, "_native_rpc_transport", None)
        if transport is not None:
            import omni_flow_data_flow_v2_native as native
            from sglang.srt.arg_groups.overrides import resolving_view
            stage_local = getattr(engine, "_async_rpc_adapter", None) is not None
            args = resolving_view(engine.server_args)
            nnodes = max(1, int(getattr(args, "nnodes", 1) or 1))
            local_tp = max(1, int(args.tp_size) // nnodes) if nnodes > 1 else int(args.tp_size)
            return native.NativeSglangBackendClose(
                engine, transport._actor, transport._socket,
                participants=list(engine._native_rpc_participants) if stage_local else None,
                tp_size=local_tp if stage_local else 1)
        return None


    @classmethod
    def create(cls, *, server_args, generate_admission=None, generate_capacity=None):
        from sglang.srt.entrypoints.engine import Engine
        from omni_flow.compute_flow.llm.backends.sglang.async_rpc import install_native_rpc
        initialize = None
        placement = None
        if generate_admission is None and generate_capacity is not None:
            raise ValueError("generate capacity requires a native frontend owner")
        if generate_admission is not None:
            if type(generate_capacity) is not int or not 0 < generate_capacity <= 2147483647:
                raise ValueError("native frontend requires a positive bounded output capacity")
            import omni_flow_data_flow_v2_native as native
            if not isinstance(generate_admission, native.NativeGenerateAdmission):
                raise TypeError("native frontend requires the original NativeGenerateAdmission")
            from sglang.srt.integration.external_frontend import ExternalFrontendLifecycle, ExternalFrontendReady
            from sglang.srt.arg_groups.overrides import resolving_view
            args = resolving_view(server_args)
            if args.nnodes > 1:
                from sglang.srt.integration.external_frontend import ExternalFrontendPlacement
                placement = ExternalFrontendPlacement.from_args(args)

            def initialize(ports, _owned_processes):
                # Startup only. Both sockets and every subsequent generate,
                # abort and drain belong to this same Rust admission/transport.
                generate_admission.bind_transport(
                    ports.scheduler_input_ipc_name, ports.tokenizer_ipc_name,
                    generate_capacity, args.skip_tokenizer_init, args.tokenizer_worker_num)
                return ExternalFrontendReady(ports.scheduler_input_ipc_name, ports.tokenizer_ipc_name,
                    protocol_version=2 if placement is not None else 1,
                    lifecycle=ExternalFrontendLifecycle(
                        generate_admission.close, generate_admission.shutdown_scheduler))

        options = {} if initialize is None else {"external_frontend_init": initialize}
        if placement is not None:
            options['external_frontend_placement'] = placement
        engine = Engine(server_args=server_args, **options)
        adapter = None
        try:
            page_size = cls.resolve_page_size(engine._scheduler_init_result.scheduler_infos)
            if getattr(engine, "_native_rpc_transport", None) is None:
                install_native_rpc(engine)
            adapter = cls(engine, generate_admission=generate_admission)
            adapter.page_size = page_size
            return adapter
        except BaseException as primary:
            import logging
            logging.getLogger(__name__).exception("Engine adapter initialization failed; draining startup resources")
            try:
                cls._shutdown_startup_engine(engine,
                    adapter._native_close if adapter is not None else None)
            except BaseException as cleanup:
                raise BaseExceptionGroup("engine adapter startup and rollback failed", [primary, cleanup]) from None
            raise

    def native_generate_services(self, *, client, provider, registry, publications, resources, config_json, replicas=None, prompt_hook=None, business_hook=None, companion_hook=None):
        """Startup bindings for the Rust graph, release and cancel service ABI.

        Control invokes the exported service directly. This method performs no
        per-request Python work and never creates another transport or MM owner.
        """
        from sglang.srt.sampling.sampling_params import SamplingParams
        if getattr(SamplingParams, "sampling_history_version", None) != 2:
            raise RuntimeError("SGLang native adapter requires sampling history protocol version 2")
        owner = self.generate_admission
        if owner is None:
            raise RuntimeError("engine was not launched with a native generate owner")
        import json
        from omni_flow.compute_flow.llm.input_tokens import agreed_input_token_domain
        config = json.loads(config_json)
        config['input_token_domain'] = agreed_input_token_domain(
            self._serving_descriptors(), config['vocab_size'])
        config_json = json.dumps(config)
        from sglang.srt.arg_groups.overrides import resolving_view
        stage_local = getattr(self.engine, "_async_rpc_adapter", None) is not None
        participants = list(self.engine._native_rpc_participants) if stage_local else None
        args = resolving_view(self.engine.server_args)
        nnodes = max(1, int(getattr(args, "nnodes", 1) or 1))
        tp_size = (max(1, int(args.tp_size) // nnodes) if nnodes > 1 else int(args.tp_size)) if stage_local else 1
        forward, cancellation = owner.history_generate_service(client, provider, registry, publications, resources, config_json, self.engine._native_rpc_transport._actor, replicas, prompt_hook, business_hook, companion_hook,
            rpc_participants=participants, rpc_tp_size=tp_size)
        return forward, owner.release_service(), cancellation

    @staticmethod
    def resolve_page_size(scheduler_infos):
        # .21 resolves automatic page geometry inside worker initialization.
        # History and prefix preparation must consume that actual layout,
        # never infer a default from the parent's still-unresolved arguments.
        sizes = []
        for info in scheduler_infos:
            rows = info.get('serving_participants', [])
            native_sizes = [row.get('kv_page_size') for row in rows]
            if any(size is not None for size in native_sizes):
                if (any(type(size) is not int or size <= 0 for size in native_sizes)
                        or len(set(native_sizes)) != 1):
                    raise ValueError("SGLang workers disagree on registered native KV page size")
                sizes.append(native_sizes[0])
            else:
                sizes.append(info.get('page_size'))
        if (not sizes or any(type(size) is not int or size <= 0 for size in sizes)
                or len(set(sizes)) != 1):
            raise ValueError("SGLang workers did not agree on a resolved KV page size")
        return sizes[0]

    def _serving_descriptors(self):
        infos = self.engine._scheduler_init_result.scheduler_infos
        rows = [row for info in infos for row in info.get('serving_participants', [])]
        if not rows or any(not info.get('serving_participants') for info in infos):
            raise RuntimeError('SGLang workers did not export native serving identities')
        from omni_flow.compute_flow.llm.serving import validate_worker_descriptors
        return validate_worker_descriptors(rows)

    @property
    def data_parallel_size(self):
        from .initialization import SglangStartup
        return SglangStartup.routing_parallel_size(self.engine.server_args)

    @property
    def request_parallel_size(self):
        from sglang.srt.arg_groups.overrides import resolving_view
        args = resolving_view(self.engine.server_args)
        # CP ranks execute the same request too; only the attention-DP axis
        # partitions request ownership inside the shared launch TP group.
        return int(args.tp_size) // int(args.attn_dp_size)

    @property
    def request_io_parallel_size(self):
        from sglang.srt.arg_groups.overrides import resolving_view
        args = resolving_view(self.engine.server_args)
        return self.request_parallel_size * int(args.pp_size)

    def kv_replica_participants(self, dp_rank=None):
        return self._kv_replica_participants_impl(dp_rank=dp_rank)

    def health_detail(self) -> tuple[bool, str]:
        """Inspect SGLang subprocess watchdog without blocking on inference queues."""
        engine = getattr(self, "engine", None)
        if engine is None:
            return True, ""
        try:
            tokenizer_manager = getattr(engine, "tokenizer_manager", None)
            watchdogs = (
                getattr(tokenizer_manager, "_subprocess_watchdog", None),
                getattr(engine, "_subprocess_watchdog", None),
            )
            seen_ids = set()
            for watchdog in watchdogs:
                processes = getattr(watchdog, "_processes", None)
                if not processes:
                    continue
                for process in processes:
                    pid = getattr(process, "pid", id(process))
                    if pid in seen_ids:
                        continue
                    seen_ids.add(pid)
                    if not (process.is_alive() or process.exitcode == 0):
                        return False, f"sglang subprocess pid={process.pid} exited with code {process.exitcode}"
            if getattr(tokenizer_manager, "gracefully_exit", False):
                return False, "sglang tokenizer_manager is shutting down"
        except Exception as error:
            return False, f"sglang health check failed: {type(error).__name__}: {error}"
        return True, ""

    def last_progress_timestamp(self) -> float | None:
        engine = getattr(self, "engine", None)
        if engine is None:
            return None
        tokenizer_manager = getattr(engine, "tokenizer_manager", None)
        stamp = getattr(tokenizer_manager, "last_receive_tstamp", None)
        if isinstance(stamp, (int, float)) and stamp > 0:
            return float(stamp)
        return None

    def _kv_replica_participants_impl(self, dp_rank=None):
        from sglang.srt.arg_groups.overrides import resolving_view
        from sglang.srt.runtime_context import attn_dp_enabled_of, num_dp_ranks_of
        args = resolving_view(self.engine.server_args)
        if num_dp_ranks_of(args) == 1:
            return None
        if type(dp_rank) is not int or not 0 <= dp_rank < num_dp_ranks_of(args):
            raise ValueError('native KV preparation requires an explicit valid DP replica')
        rows = sorted((row for row in self._serving_descriptors()
                       if row['dp_rank'] == dp_rank), key=lambda row: row['world_rank'])
        size = self.request_parallel_size * args.pp_size
        attention_dp = attn_dp_enabled_of(args)
        within_stage = dp_rank * self.request_parallel_size if attention_dp else 0
        launch_offset = getattr(args, 'ep_join_rank_offset', 0)
        world_ranks = [launch_offset + stage * args.tp_size + within_stage + rank
                       for stage in range(args.pp_size) for rank in range(self.request_parallel_size)]
        participant_offset = 0 if attention_dp else dp_rank * size
        if (len(rows) != size or [row['world_rank'] for row in rows] != world_ranks
                or [row['participant'] for row in rows] != [rank + participant_offset for rank in world_ranks]):
            raise ValueError('selected DP replica has incomplete registered worker coverage')
        return tuple(row['participant'] for row in rows)

    @property
    def kv_content_lookahead(self):
        return max((row.get('kv_content_lookahead', 0) for row in self._serving_descriptors()), default=0)

    def native_resource_policy(self, groups):
        """Freeze actual layout/engine capabilities; Rust resolves per-call demand."""
        if not groups:
            return {}
        from sglang.srt.arg_groups.overrides import resolving_view
        from sglang.srt.arg_groups.model_override_base import mamba_extra_buffer_of
        args = resolving_view(self.engine.server_args)
        geometry = extract_resource_group_geometry(groups)
        has_state = any(group['kind'] == 'state_slots' for group in groups)
        if has_state and (args.enable_linear_replayssm or args.enable_linear_replayssm_spec):
            raise ValueError('linear replay buffers are not externally mapped')
        descriptors = self._serving_descriptors()
        draft = max((row.get('decode_workspace_tokens', 0) for row in descriptors), default=0)
        if args.speculative_algorithm and not draft:
            raise ValueError('speculative admission requires the worker reservation bound')
        return dict(groups=geometry, chunk_tokens=max(0, args.chunked_prefill_size or 0),
                    draft_tokens=draft,
                    linear_tracking_slots=((1 if args.disable_overlap_schedule else 2)
                        if has_state and mamba_extra_buffer_of(args) else 0),
                    linear_auxiliary_mapped=all(row.get('state_checkpoint_verify_materialized', False)
                        for row in descriptors if row.get('state_checkpoint_fields')),
                    state_workspace_slots=self._state_workspace_slots(),
                    arena_workspace_slots=self._workspace_slots('arena_workspace_slots'))

    def _workspace_slots(self, field):
        declarations = [row.get(field, {}) for row in self._serving_descriptors()]
        for declaration in declarations:
            if not isinstance(declaration, dict) or any(
                    not isinstance(group, str) or not group
                    or type(count) is not int or count < 0
                    for group, count in declaration.items()):
                raise ValueError(f'{field} requires named nonnegative integer slot counts')
        if declarations and any(value != declarations[0] for value in declarations[1:]):
            raise ValueError(f'{field} differs across serving participants')
        return dict(declarations[0]) if declarations else {}

    def _state_workspace_slots(self):
        return self._workspace_slots('state_workspace_slots')

    def validate_checkpoint_interval(self, stride):
        from sglang.srt.arg_groups.overrides import resolving_view
        args = resolving_view(self.engine.server_args)
        if type(stride) is not int or stride <= 0:
            raise ValueError('sequence_checkpoint_stride must be a positive integer')
        if args.speculative_algorithm and not all(
                row.get('state_checkpoint_verify_materialized', False)
                for row in self._serving_descriptors() if row.get('state_checkpoint_fields')):
            raise ValueError('interval capture requires fully materialized accepted verify states')
        if not args.chunked_prefill_size or args.chunked_prefill_size <= 0:
            raise ValueError('interval capture requires chunked prefill admission')

    @property
    def checkpoint_terminal_slots(self):
        from sglang.srt.arg_groups.overrides import resolving_view
        args = resolving_view(self.engine.server_args)
        width = max(1, args.speculative_num_draft_tokens or 0) if args.speculative_algorithm else 1
        return width * (1 if args.disable_overlap_schedule else 2)

    def checkpoint_output_plan(self, dp_rank=None):
        from .state_checkpoint import checkpoint_output_plan
        rows = self._serving_descriptors()
        participants = self.kv_replica_participants(dp_rank)
        if participants is None:
            participants = tuple(row['participant'] for row in sorted(rows, key=lambda row: row['world_rank']))
        return checkpoint_output_plan(rows, participants)


    async def start_profile(self, **kwargs):
        import time
        from sglang.srt.utils import get_bool_env_var
        from .async_rpc import collective_rpc_exchange
        # TokenizerManager normally supplies this filename identity. Native
        # frontend controls still use the same SGLang profiler request contract.
        kwargs["profile_id"] = kwargs.get("profile_id") or str(time.time())
        kwargs["with_stack"] = kwargs.get("with_stack") is not False and get_bool_env_var("SGLANG_PROFILE_WITH_STACK", "true")
        kwargs["record_shapes"] = kwargs.get("record_shapes") is not False and get_bool_env_var("SGLANG_PROFILE_RECORD_SHAPES", "true")
        await collective_rpc_exchange(self.engine, "control_native_profile", start=True, **kwargs)

    async def stop_profile(self):
        from .async_rpc import collective_rpc_exchange
        await collective_rpc_exchange(self.engine, "control_native_profile", start=False)


    async def close(self):
        """Await original worker/resource, transport and SG-owned exit fences."""
        if self._native_close is None:
            raise RuntimeError("engine close requires its startup-bound native transport")
        from omni_flow.utils.native_runtime.asyncio import call_native
        import omni_flow_data_flow_v2_native as native
        await call_native(self._native_close.close_owned_async, native.NativeCompletionPort)

    def shutdown_startup(self):
        """Synchronous constructor rollback drives the same native async close."""
        self._shutdown_startup_engine(self.engine, self._native_close)

    @staticmethod
    def _shutdown_startup_engine(engine, native_close=None):
        # Engine's own incomplete-startup rollback knows its partial process,
        # socket and frontend handles. It may run before any native actor exists.
        if (getattr(engine, "_startup_cleanup_pending", False)
                or getattr(engine, "_native_rpc_transport", None) is None):
            engine.shutdown()
            return
        if native_close is None:
            try:
                native_close = SglangEngineAdapter._bind_native_close(engine)
            except BaseException:
                # Binding itself can be the constructor failure. Startup may
                # use SG's original synchronous rollback even before that
                # optional adapter exists; request close has no such fallback.
                engine.shutdown()
                return
        async def close():
            from omni_flow.utils.native_runtime.asyncio import call_native_owned
            import omni_flow_data_flow_v2_native as native
            await call_native_owned(native_close.close_async, native.NativeCompletionPort)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(close())
        else:
            # Ray constructs roles on its async actor loop, even though this
            # constructor is synchronous. Startup rollback must still drain
            # the original native RPC/MM Futures before the actor loses MM.
            # This is the existing sync-compute-host bridge, not an executor
            # around synchronous resource IO or a request-time fallback.
            import omni_flow_data_flow_v2_native as native
            from omni_flow.compute_flow.utils.resource_program import capture_compute_context
            owner = native.NativeAsyncLoop()
            try:
                with capture_compute_context():
                    owner.submit(close()).wait()
            finally:
                owner.close()


def load_runtime():
    """Explicit startup bootstrap, including the existing transformers preload."""
    from omni_flow.compute_flow.llm.backends.sglang.runtime import bootstrap_bundled_sglang
    state = bootstrap_bundled_sglang("omni_flow.compute_flow.llm.backends.sglang.request_cache")
    try:
        import transformers
        _ = transformers.PretrainedConfig
    except Exception as exc:
        from omni_flow.utils import logging
        logging.getLogger(__name__).warning("transformers preload failed: %s", exc)
    from sglang.srt.entrypoints.engine import Engine
    from omni_flow.compute_flow.llm.request_schema import parse_cache_name_dtype_dim
    return state, Engine, parse_cache_name_dtype_dim
