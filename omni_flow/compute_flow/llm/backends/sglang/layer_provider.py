"""Numerical model/layer provider for an independently owned compute process.

SRT contributes checkpoint loaders, parallel layers and attention kernels only.
The backend selects groups at deployment; model definitions need no strategy.
This provider binds SRT's process-global layer context once in a fresh process.
"""
from types import SimpleNamespace
from omni_flow.compute_flow.llm.backends.sglang.adapter import configure_sglang_model_layout, load_shared_weights_model
from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager


class ResidentModelResources(SharedKVAndWeightManager):
    load_shared_weights_model = staticmethod(load_shared_weights_model)
    configure_model_layout = configure_sglang_model_layout

    def __init__(self, server_args=None):
        super().__init__()
        self.enable_omni_kv_cache = True
        self.enable_request_cache = False
        self.server_args = server_args

    def build_extend_custom_mask(self, forward_batch, qo_indptr, bs, *,
                                device, mask_indptr_buf, enable_deterministic):
        from types import SimpleNamespace
        from omni_flow.compute_flow.utils.attention_masks import dispatch_custom_mask as dispatch_sglang_custom_mask
        context = SimpleNamespace(device=device, mask_indptr_buf=mask_indptr_buf,
                                  enable_deterministic=enable_deterministic)
        return dispatch_sglang_custom_mask(forward_batch, qo_indptr, bs, context)


class SrtLayerProvider:
    def __init__(self, backend_params, *, rank, rendezvous):
        import torch
        from omni_flow.compute_flow.llm.backends.sglang.initialization import build_server_args_from_backend_params
        from sglang.srt.configs.model_config import ModelConfig, AttentionArch
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.configs.device_config import DeviceConfig
        from sglang.srt.runtime_context import publish, get_parallel, get_schedule, SpawnRanks
        from sglang.srt.distributed import (
            init_distributed_environment, initialize_model_parallel,
        )
        from sglang.srt.layers.dp_attention import initialize_dp_attention
        from sglang.srt.layers.moe.utils import initialize_moe_config
        from sglang.srt.model_loader import get_model_loader
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from omni_flow.compute_flow.llm.backends.sglang.plugin import register_sglang_extensions
        from omni_flow.compute_flow.llm.backends.sglang.attention_backend import (
            OmniExtendAttentionBackend,
        )
        register_sglang_extensions()

        params = dict(backend_params)
        model_compile = params.pop('model_compile', None)
        compile_config = self.compile_policy(model_compile)
        args, self.config_dict = build_server_args_from_backend_params(params)
        if torch.distributed.is_initialized():
            raise RuntimeError('resident layer provider requires a fresh process')
        if args.attention_backend not in ('triton', 'omni_extend', 'ascend') or args.pp_size != 1 or args.dp_size != 1:
            raise NotImplementedError('resident provider currently requires Triton/Ascend attention and PP=DP=1')
        if (args.kv_cache_dtype != 'auto' or args.speculative_algorithm is not None
                or args.dllm_algorithm is not None):
            raise NotImplementedError('resident provider requires model-dtype KV without speculative execution')
        self.server_args = args
        self.tp_rank, self.tp_size = int(rank), int(args.tp_size)
        self.gpu_id = int(args.base_gpu_id) + self.tp_rank * int(args.gpu_id_step)
        from omni_flow.compute_flow.utils.device import (
            default_accelerator_type,
            get_device_backend,
        )
        configured_device = getattr(args, 'device', None)
        device_type = (
            str(configured_device).split(':', 1)[0].lower()
            if configured_device not in (None, '', 'auto')
            else (default_accelerator_type() or 'cuda')
        )
        if device_type == 'cpu':
            device_type = default_accelerator_type() or 'cuda'
        self._device_type = device_type
        self._device_backend = get_device_backend(device_type)
        self.device = f'{device_type}:{self.gpu_id}'
        self._device_obj = torch.device(self.device)
        self._device_backend.activate(self._device_obj)
        torch.set_num_threads(1)
        before_bytes = self._device_backend.mem_get_info(self._device_obj)[0]
        self.model_config = ModelConfig.from_server_args(args)
        cfg = self.model_config
        if cfg.attention_arch != AttentionArch.MHA or cfg.is_encoder_decoder:
            raise NotImplementedError('resident provider requires MHA self-attention')
        publish(args, role='scheduler',
            ranks=SpawnRanks(world_rank=self.tp_rank, gpu_id=self.gpu_id))
        initialize_moe_config()
        init_distributed_environment(backend=self._device_backend.distributed_backend(), world_size=self.tp_size,
            rank=self.tp_rank, local_rank=self.gpu_id, distributed_init_method=rendezvous,
            timeout=args.dist_timeout, moe_a2a_backend=args.moe_a2a_backend)
        initialize_model_parallel()
        initialize_dp_attention(server_args=args)
        self.tp_group = get_parallel().tp_group
        self.attention_tp_group = get_parallel().attn_tp_group
        self.use_mla_backend = False
        self.resources = ResidentModelResources.get_instance(args)
        from omni_flow.compute_flow.llm.backends.sglang.adapter import kv_data_parallel_rank
        configure_sglang_model_layout(self.resources, cfg, self, data_parallel_rank=kv_data_parallel_rank())
        self.resources.attn_tp_group = get_parallel().attn_tp_group
        loader = get_model_loader(load_config=LoadConfig(load_format=args.load_format,
            download_dir=args.download_dir, model_loader_extra_config=args.model_loader_extra_config,
            tp_rank=self.tp_rank), model_config=cfg)
        from omni_flow.compute_flow.utils.modeling.backend import get_model_backend, ModelParallelBinding
        from omni_flow.compute_flow.utils.modeling.parallel import TensorParallelContext
        self.model_backend = get_model_backend()
        self.model_binding = ModelParallelBinding(TensorParallelContext(
            world_size=self.tp_size, rank=self.tp_rank,
            process_group=self.tp_group.device_group))
        self.model = self.model_backend.build_model(
            lambda: loader.load_model(model_config=cfg,
                device_config=DeviceConfig(self._device_type, self.gpu_id)), self.model_binding)
        # Owner publishes processed weights through the existing MM loader;
        # followers bind its exact shared tensors rather than repacking them.
        self._device_backend.synchronize(self._device_obj)
        page_size = int(args.page_size)
        start_layer = int(getattr(self.model, 'start_layer', 0))
        end_layer = int(getattr(self.model, 'end_layer',
            max(cfg.num_hidden_layers, cfg.num_attention_layers)))
        layers = end_layer - start_layer
        if start_layer < 0 or layers <= 0:
            raise ValueError('invalid numerical model layer coverage')
        heads = int(cfg.get_num_kv_heads(self.tp_size))
        cell_bytes = 2 * layers * heads * int(cfg.head_dim) * torch.empty((), dtype=cfg.dtype).element_size()
        ResidentModelResources.kv_pool_barrier(device_id=self.gpu_id)
        pages = self.resources.finalized_global_params_page_count(name='kv_cache',
            page_size=page_size, device=self.device, rank=self.tp_rank, tp_size=self.tp_size)
        if pages is None:
            free = self._device_backend.mem_get_info(self._device_obj)[0]
            reserve = int(before_bytes * (1 - get_schedule().mem_fraction_static))
            tokens = max(0, free - reserve) // cell_bytes
            coordinated = ResidentModelResources.negotiate_device_kv_capacity(
                free_bytes=free, bytes_per_token=cell_bytes,
                mem_fraction_static=get_schedule().mem_fraction_static, reserve_bytes=reserve,
                token_share=args.kv_pool_token_share, shared_pool=True,
                rank=self.tp_rank, device_id=self.gpu_id, device_type=self._device_type)
            if coordinated is not None:
                tokens = coordinated
            if args.max_total_tokens is not None:
                tokens = min(tokens, int(args.max_total_tokens))
            if tokens < page_size:
                raise RuntimeError('resident model has no capacity for one KV page')
            pages = self.resources.negotiate_global_params_page_count(name='kv_cache',
                page_size=page_size, device=self.device, proposed_page_count=tokens // page_size,
                participant_id=f'tp{self.tp_rank}')
        if pages <= 0 or (args.max_total_tokens is not None and pages * page_size > args.max_total_tokens):
            raise RuntimeError('finalized KV capacity conflicts with resident configuration')
        from omni_flow.compute_flow.llm.backends.sglang.attention_backend import (
            create_sglang_extend_attention_backend,
            resolve_sglang_mha_kv_pool_cls,
        )
        kv_pool_cls = resolve_sglang_mha_kv_pool_cls(self._device_type)
        self.token_to_kv_pool = kv_pool_cls(pages * page_size, page_size=page_size,
            dtype=cfg.dtype, head_num=heads,
            head_dim=cfg.head_dim, layer_num=layers, device=self.device,
            enable_memory_saver=False, start_layer=start_layer, end_layer=end_layer)
        self.resources.seal_model_pools()
        # Row tables are numerical staging; OmniFlow's plan owns the row ids.
        # No SRT request/slot allocator is created or allowed to allocate KV.
        rows = int(args.max_running_requests or 128)
        self.req_to_token_pool = SimpleNamespace(size=rows, reserved_row_count=1,
            max_context_len=cfg.context_len,
            req_to_token=torch.zeros((rows + 1, cfg.context_len + page_size),
                dtype=torch.int32, device=self.device))
        # Native allocation views already contain physical slots, including
        # the reserved leading page. Adding a second offset corrupts prefixes.
        self.token_to_kv_pool_allocator = SimpleNamespace(
            dummy_page_offset=0, page_size=page_size, hands_out_virtual_ids=False
        )
        self.request_cache = self.resources
        from omni_flow.compute_flow.llm.backends.sglang.padding import install_private_padding
        install_private_padding(self)
        self.page_size = page_size
        self.is_draft_worker = False
        self.kv_cache_dtype = cfg.dtype
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        self.spec_algorithm = SpeculativeAlgorithm.NONE
        self.decode_num_tokens_per_req = lambda: 1
        from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
        self.runner_ids = RunnerIds(
            req_to_token=self.req_to_token_pool.req_to_token,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            token_to_kv_pool=self.token_to_kv_pool, page_size=page_size, device=self.device)
        self.sliding_window_size = None
        self.hybrid_gdn_config = self.kimi_linear_config = None
        self.dtype = cfg.dtype
        self.is_hybrid_swa = False
        self.kv_cache_configurator = SimpleNamespace(modelslim_cache_layout=None)
        self.attn_backend = create_sglang_extend_attention_backend(
            self, device_type=self._device_type
        )
        self.max_total_num_tokens = pages * page_size
        self.graph_regions = None
        if model_compile is not None:
            from omni_flow.compute_flow.utils.compile_config import CompileConfig, CompileMode, FallbackPolicy
            from omni_flow.compute_flow.utils.compile import CUDAGraphBucketRunner
            if compile_config.mode is CompileMode.CUDA_GRAPH:
                if self.tp_size > 1 and compile_config.fallback_policy is not FallbackPolicy.ERROR:
                    raise ValueError('collective graph regions require fail-closed capture on every rank')
                self.graph_regions = self.model_backend.bind_graph_regions(
                    self.model, CUDAGraphBucketRunner(compile_config))

    @staticmethod
    def compile_policy(value):
        from omni_flow.compute_flow.utils.compile_config import CompileConfig, CompileMode
        config = CompileConfig.from_mapping(value) if value is not None else CompileConfig()
        if config.mode is CompileMode.REGIONAL:
            raise NotImplementedError("resident SRT regional compile requires a registered lowering; use eager or cuda_graph")
        return config

    def decode_num_tokens_per_req(self):
        # This provider rejects speculative and diffusion-language scheduling;
        # a decode row is exactly one token in its numerical batch contract.
        return 1

    def forward(self, batch):
        """Pure synchronous numerical boundary; the caller owns native IO."""
        import torch
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
        staged_ctx = self._maybe_staged_prefill_session(batch)
        with staged_ctx, torch.inference_mode(), forward_context(ForwardContext(attn_backend=self.attn_backend)):
            self.attn_backend.init_forward_metadata(batch)
            kwargs = {} if batch.input_embeds is None else {'input_embeds': batch.input_embeds}
            out = self.model_backend.forward(self.model, batch.input_ids, batch.positions, batch, **kwargs)
            if hasattr(staged_ctx, "commit"):
                staged_ctx.commit()
            return out

    def _maybe_staged_prefill_session(self, batch):
        """Arm a ``StagedPrefillSession`` for forward-only prefill batches when configured."""
        from contextlib import nullcontext
        emitter = getattr(self.resources, "_stage_emitter", None)
        schedule = getattr(self.resources, "_stage_schedule", None)
        dispatcher = getattr(self.resources, "_stage_wave_dispatcher", None)
        if emitter is None or schedule is None or not callable(dispatcher):
            return nullcontext()
        forward_mode = getattr(batch, "forward_mode", None)
        is_extend = bool(
            getattr(forward_mode, "is_extend", lambda: False)()
            if callable(getattr(forward_mode, "is_extend", None))
            else False
        )
        if not is_extend:
            return nullcontext()
        page_ids = getattr(batch, "staged_preload_page_ids", None)
        stream_id = int(getattr(batch, "staged_preload_stream_id", 0) or 0)
        if not page_ids or stream_id <= 0:
            return nullcontext()
        from omni_flow.compute_flow.llm.staged_transfer import StagedPrefillSession
        return StagedPrefillSession(
            emitter=emitter,
            schedule=schedule,
            stream_id=stream_id,
            page_ids=page_ids,
            is_terminal_chunk=bool(getattr(batch, "staged_preload_terminal_chunk", True)),
            dispatch_wave=dispatcher,
        )
