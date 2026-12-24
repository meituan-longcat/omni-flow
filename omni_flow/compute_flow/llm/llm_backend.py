# =============================================================================
# llm_backend.py — LlmBackend 核心推理后端
# =============================================================================
# 见 SGLANG_BACKEND_DESIGN.md
# =============================================================================


from datetime import datetime
import os
import time
import torch
import json
import math
from typing import Any, Dict, Mapping, Optional, Tuple
from omni_flow.utils import logging

from omni_flow.data_flow.client.protocol.sequence import sequence_io
from omni_flow.control_flow import native as _control_native
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.data_flow.client.protocol.sequence_schema import next_decode_input_names
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_IDS_KEY,
    SEQUENCE_INPUT_HASH_IDS_KEY,
    SEQUENCE_INPUT_EMBS_KEY,
)
from omni_flow.compute_flow.llm.request_schema import (
    native_dtype_name,
    parse_positive_int_param,
    register_request_cache_param,
    remove_request_cache_param,
    resolve_request_cache_placeholders,
)

from omni_flow.compute_flow.defaults import (
    DEFAULT_CHECKPOINT_KV_RATIO_MULTIPLIER,
    DEFAULT_MAX_POSITION_EMBEDDINGS,
    DEFAULT_SESSION_HOLD_GROWTH_ALLOC_TIMEOUT_MS,
    DEFAULT_SESSION_HOLD_IDLE_TIMEOUT_S,
    DEFAULT_SESSION_HOLD_INITIAL_ALLOC_TIMEOUT_MS,
)
from omni_flow.compute_flow.utils.request_cancellation import (
    await_uninterruptible as _await_uninterruptible,
)

logger = logging.getLogger(__name__)


def _native_dtype_bytes(dtype_name: str) -> int:
    sizes = {
        "bool": 1, "u8": 1, "i8": 1, "f8_e4m3fn": 1, "f8_e5m2": 1,
        "u16": 2, "i16": 2, "f16": 2, "bf16": 2,
        "u32": 4, "i32": 4, "f32": 4,
        "u64": 8, "i64": 8, "f64": 8,
    }
    if dtype_name not in sizes:
        raise ValueError(f"unsupported native dtype for checkpoint stride sizing: {dtype_name!r}")
    return sizes[dtype_name]


def derive_auto_checkpoint_stride(
    *,
    checkpoint_bytes: int,
    kv_bytes_per_token: int,
    page_size: int,
    multiplier: int = DEFAULT_CHECKPOINT_KV_RATIO_MULTIPLIER,
) -> int:
    """Derive a generic token stride so checkpoint storage stays <= 1/multiplier of KV storage."""
    if checkpoint_bytes <= 0 or kv_bytes_per_token <= 0:
        raise ValueError("auto sequence_checkpoint_stride requires positive checkpoint and per-token KV byte sizes")
    if multiplier <= 0:
        raise ValueError("sequence_checkpoint_kv_ratio_multiplier must be a positive integer")
    page = max(1, int(page_size))
    numerator = int(checkpoint_bytes) * int(multiplier)
    raw_tokens = (numerator + int(kv_bytes_per_token) - 1) // int(kv_bytes_per_token)
    return max(page, int(math.ceil(raw_tokens / page)) * page)


def validate_sequence_checkpoint_config(config: Dict[str, Any]) -> None:
    """Reject invalid deployment policy before starting engine resources."""
    stride = config.get("sequence_checkpoint_stride", 0)
    if stride != "auto" and (type(stride) is not int or stride < 0):
        raise ValueError("sequence_checkpoint_stride must be a non-negative integer or 'auto'")
    multiplier = config.get("sequence_checkpoint_kv_ratio_multiplier", DEFAULT_CHECKPOINT_KV_RATIO_MULTIPLIER)
    if type(multiplier) is not int or multiplier <= 0:
        raise ValueError("sequence_checkpoint_kv_ratio_multiplier must be a positive integer")
    if type(config.get("sequence_checkpoint_bounded_staging", False)) is not bool:
        raise ValueError("sequence_checkpoint_bounded_staging must be a boolean")
    if "sequence_checkpoint_storage_pages" in config:
        pages = config["sequence_checkpoint_storage_pages"]
        if type(pages) is not int or pages <= 0:
            raise ValueError("sequence_checkpoint_storage_pages must be a positive integer")
    arena = config.get("sequence_checkpoint_storage_arena")
    if arena is not None and not isinstance(arena, dict):
        raise ValueError("sequence_checkpoint_storage_arena must be an object")


def validate_history_embedding_storage(config: Dict[str, Any]) -> bool:
    """Validate both caller declarations and model-authored schema additions."""
    store_embeddings = config.get("history_store_embeddings", True)
    if not isinstance(store_embeddings, bool):
        raise ValueError("history_store_embeddings must be a boolean")
    if not store_embeddings:
        declared = parse_request_cache_layout_declarations(
            config.get("request_cache_name_dtype_dim", []))
        if SEQUENCE_INPUT_EMBS_KEY in declared or any(
            SEQUENCE_INPUT_EMBS_KEY in config.get(key, ())
            for key in ("request_cache_input_names", "request_cache_output_names",
                        "request_cache_server_output_names", "request_cache_sparse_input_names")
        ):
            raise ValueError("history_store_embeddings=False conflicts with an embedding field declaration")
    return store_embeddings


def register_history_cache_fields(config: Dict[str, Any], dtype: str, hidden_size: int) -> None:
    """Register history layout without inventing model sample outputs.

    IDs/hashes are framework-authored identity fields. Embeddings are model
    inputs; only an explicit output declaration makes them sample outputs.
    Token-only callers may set history_store_embeddings=False to omit that
    axis entirely. This cannot be combined with embedding field declarations.
    """
    store_embeddings = validate_history_embedding_storage(config)
    inputs = config.setdefault("request_cache_input_names", [])
    outputs = config.setdefault("request_cache_output_names", [])
    for name, field_dtype, width in (
        (SEQUENCE_INPUT_IDS_KEY, "int32", 1),
        (SEQUENCE_INPUT_HASH_IDS_KEY, "int32", 1),
        (SEQUENCE_INPUT_EMBS_KEY, dtype, hidden_size),
    ):
        if name == SEQUENCE_INPUT_EMBS_KEY and not store_embeddings:
            continue
        register_request_cache_param(config, name, field_dtype, width)
        # Token-only history supplies canonical engine input_ids through the
        # prepared sequence; it does not need a duplicate typed forward axis.
        if store_embeddings and name not in inputs:
            inputs.append(name)
        if name != SEQUENCE_INPUT_EMBS_KEY and name not in outputs:
            outputs.append(name)


def parse_request_cache_layout_declarations(entries: Any) -> Dict[str, Tuple[str, int]]:
    """Parse the authored RequestCache layout without filling missing fields."""

    if not isinstance(entries, (list, tuple)):
        raise ValueError("request_cache_name_dtype_dim must be a list or tuple")
    parsed: Dict[str, Tuple[str, int]] = {}
    for entry in entries:
        parts = (
            list(entry)
            if isinstance(entry, (list, tuple))
            else str(entry).split(",")
        )
        if len(parts) != 3:
            raise ValueError(
                "request_cache_name_dtype_dim entries must be name,dtype,dim"
            )
        name, dtype, raw_dim = (str(part).strip() for part in parts)
        if not name or not dtype:
            raise ValueError("request-cache field name and dtype must not be empty")
        try:
            dim = int(raw_dim)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"request-cache field {name!r} has invalid dim {raw_dim!r}"
            ) from exc
        if dim <= 0:
            raise ValueError(
                f"request-cache field {name!r} has non-positive dim {dim}"
            )
        if name in parsed:
            raise ValueError(f"duplicate request-cache layout field {name!r}")
        parsed[name] = (dtype.lower().removeprefix("torch."), dim)
    return parsed


def validate_request_cache_authoring(
    request_cache_config: Mapping[str, Any],
) -> None:
    """Validate the resolved shared input/output/history declaration."""

    next_decode_input_names(request_cache_config)
    required_sections = (
        "request_cache_name_dtype_dim",
        "request_cache_input_names",
        "request_cache_output_names",
        "request_cache_server_output_names",
    )
    missing = [name for name in required_sections if name not in request_cache_config]
    if missing:
        raise ValueError(
            "request_cache_config requires a self-contained schema; "
            f"missing sections: {missing}"
        )
    layout = set(
        parse_request_cache_layout_declarations(
            request_cache_config["request_cache_name_dtype_dim"]
        )
    )
    inputs = request_cache_config["request_cache_input_names"]
    outputs = request_cache_config["request_cache_output_names"]
    for section_name, values in (
        ("request_cache_input_names", inputs),
        ("request_cache_output_names", outputs),
        (
            "request_cache_server_output_names",
            request_cache_config["request_cache_server_output_names"],
        ),
    ):
        if not isinstance(values, (list, tuple)) or any(
            not isinstance(name, str) or not name for name in values
        ):
            raise ValueError(
                f"{section_name} must be a list or tuple of non-empty field names"
            )
    undeclared = {
        section_name: sorted(set(values) - set(layout))
        for section_name, values in (
            ("request_cache_input_names", inputs),
            ("request_cache_output_names", outputs),
            (
                "request_cache_server_output_names",
                request_cache_config["request_cache_server_output_names"],
            ),
        )
        if set(values) - set(layout)
    }
    if undeclared:
        raise ValueError(
            "request-cache input/output fields require dtype/dim declarations: "
            f"{undeclared}"
        )
    server_only = set(request_cache_config["request_cache_server_output_names"]) - set(
        outputs
    )
    if server_only:
        raise ValueError(
            "request_cache_server_output_names must be a subset of "
            f"request_cache_output_names: {sorted(server_only)}"
        )


class LlmBackendException(Exception):
    def __init__(self, message, data=None):
        super().__init__(message)
        self.status = message
        self.data = data

    def __str__(self) -> str:
        """Expose the actionable backend detail to transports and UIs."""

        detail = self.data.get("__backend_msg") if isinstance(self.data, dict) else None
        if detail and str(detail) != str(self.status):
            return f"{self.status}: {detail}"
        return str(self.status)


class LlmBackend(RoleImpl):
    _supports_held_writers = True
    _DEFAULT_HEALTH_STALL_TIMEOUT_S = 180.0
    worker_python_env = 'OMNI_FLOW_LLM_PYTHON'
    worker_pythonpath_env = 'OMNI_FLOW_LLM_PYTHONPATH'
    worker_environment = (
        'OMNI_FLOW_LLM_ENGINE',
        'OMNI_FLOW_SGLANG_PYTHON',
        'OMNI_FLOW_LLM_PYTHONPATH',
    )

    _interface_loadbalance = _control_native().RustImplementation("load_balance.requests_kv_cache_aware.v1")

    async def _release_admitted_resources(self, request, handle, *, generation=None, terminal=False, cancelled=False):
        await super()._release_admitted_resources(
            request, handle, generation=generation, terminal=terminal, cancelled=cancelled
        )
        if terminal and handle is not None and handle.request_id is not None:
            await self._release_mm_request_resources(
                handle.request_id,
                verify_global_integrity=not cancelled,
                release_request=True,
            )

    @property
    def engine(self):
        """Legacy raw-engine access for model hooks; orchestration uses the adapter."""
        adapter = getattr(self, "_engine_adapter", None)
        return None if adapter is None else adapter.engine

    @engine.setter
    def engine(self, engine):
        if engine is None:
            self._engine_adapter = None
            return
        if hasattr(engine, "native_generate_services") and hasattr(engine, "close"):
            self._engine_adapter = engine
            return
        from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter
        self._engine_adapter = SglangEngineAdapter(engine)


    def _configure_server_args_before_model_metadata(self) -> None:
        """Allow a model backend to adjust ``ServerArgs`` before inspection.

        The shared builder deliberately starts in language-only mode because
        split-tower models normally inject embeddings through RequestCache.
        Encoder-decoder models that use SGLang's native multimodal scheduling
        metadata (for example Whisper cross-attention) can opt back in here.
        The hook runs before ``get_model_config()`` and before Engine creation.
        """
        return None

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        """Apply model-owned RequestCache schema substitutions, if any."""


    def __init__(self, name: str, graph_path: str, config: Dict,
            *, engine_startup=None, **kwargs) -> None:
        validate_sequence_checkpoint_config(config)
        from omni_flow.compute_flow.llm.engine import select_llm_engine
        from omni_flow.compute_flow.llm.engine import create_engine_startup
        # Explicit startup injection changes the numerical backend only. Schema,
        # graph bindings and per-request preparation retain this original owner.
        startup = engine_startup
        if startup is None:
            self.engine_kind = select_llm_engine()
            startup = create_engine_startup(self.engine_kind)
        else:
            self.engine_kind = startup.name
        self._engine_startup = startup
        self._supports_held_writers = startup.supports_held_writers
        parse_cache_name_dtype_dim = startup.parse_cache_name_dtype_dim
        from omni_flow.utils.startup import startup_gc_enabled
        freeze_on_start = startup_gc_enabled(config)
        backend_params = config["backend_params"]

        startup.prepare_backend_params(
            backend_params, master_addr=kwargs.get("master_addr"),
            master_port=kwargs.get("master_port"),
            node_rank=kwargs.get("node_rank"),
            node_world_size=kwargs.get("node_world_size"),
        )

        # ── pop LLM-specific keys before delegating to the shared builder.
        # The shared builder (sglang_init.build_server_args_from_backend_params)
        # only handles the generic CLI / multinode / model_config flow that
        # the diffusion backbone also needs. RequestCache + history-info
        # plumbing and trigger-token map stay here.
        request_cache_config = backend_params.pop("request_cache_config", {})
        if not isinstance(request_cache_config, Mapping):
            raise ValueError("request_cache_config must be a mapping")
        self._use_sglang_radix_cache = bool(
            backend_params.pop("use_sglang_radix_cache", False)
        )
        # Reject removed history_info sizing configs cleanly.
        for legacy_key in (
            "history_info_page_size",
            "history_info_page_count",
            "history_info_capacity_ratio",
            "ephemeral_history_bypass",
        ):
            if backend_params.pop(legacy_key, None) is not None:
                raise ValueError(
                    f"{legacy_key} has been removed along with history_info; "
                    "use full messages, session_hold, or example-local replay tokens"
                )
        # ``trigger_token_map`` (optional, default empty): generic dispatch
        # mechanism — when a sampled token id matches a key, the per-step
        # output frame gets the mapped field name attached. Graph DSL wires
        # ``inputs_or`` against that named edge to route the request to a
        # downstream role.
        #
        # YAML accepts two shapes (mix freely):
        #   trigger_token_map:
        #     128000: to_some_edge          # single id → field name
        #     ranges:                       # ranges (inclusive) → field name
        #       - { start: 128044, end: 128076, field: to_diffusion }
        #       - { start: 130103, end: 130106, field: to_diffusion }
        #
        # For HunyuanImage-3 the actual cot stop tokens are the image-ratio
        # tokens emitted right before image generation (see HF
        # ``modeling_hunyuan_image_3.py:3301`` —
        # ``final_stop_tokens = list(range(start_ratio_token_id, end_ratio_token_id + 1))``
        # plus ``ratio_token_other_slices`` — i.e. <img_ratio_0..32> = 128044..128076
        # and <img_ratio_33..36> = 130103..130106). We expand any provided ranges
        # into a flat int → field-name dict at init time.
        raw_trigger_map = backend_params.pop("trigger_token_map", {}) or {}
        flat_trigger_map: Dict[int, str] = {}
        for k, v in raw_trigger_map.items():
            if k == "ranges":
                for spec in (v or []):
                    start = int(spec["start"])
                    end = int(spec["end"])
                    field = str(spec["field"])
                    for tid in range(start, end + 1):
                        flat_trigger_map[tid] = field
            else:
                flat_trigger_map[int(k)] = str(v)
        self._trigger_token_map: Dict[int, str] = flat_trigger_map
        # When a trigger fires we abort the engine request and surface a
        # synthetic finish_reason_type so the rest of generate's finally /
        # publish path runs unchanged. Cached here for the per-token loop.
        self._trigger_finish_reason_prefix = "trigger_to_"

        # ── delegate generic ServerArgs construction.
        server_args, model_config = startup.build_configuration(backend_params)
        dp_size = startup.routing_parallel_size(server_args)
        self.server_args = server_args
        self.model_config = model_config

        self._configure_server_args_before_model_metadata()

        (
            self._runtime_model_config,
            MODEL_HIDDEN_SIZE,
            dtype,
        ) = startup.model_metadata(server_args, self.model_config)
        self._engine_hidden_output_layout = (self._runtime_model_config.dtype, MODEL_HIDDEN_SIZE)

        # ── super().__init__ 先跑：它内部解析图（self.graph_parsers），之后才能按
        # 本 Role 在图里声明的 ``global_parameters`` 派生开关。RoleImpl.__init__
        # 不读取 server_args.request_cache_config / enable_request_cache，且 Engine
        # 在本方法末尾（line ~302）才构造，所以把 RC-config 装配挪到 super 之后、
        # Engine 之前是安全的。
        self._local_dp_routes = startup.local_dp_ranks(server_args)
        import omni_flow_data_flow_v2_native as native
        self._native_generate_admission = native.NativeGenerateAdmission()
        super().__init__(
            name, graph_path, config,
            dp_size=dp_size, local_dp_ranks=self._local_dp_routes,
            compute_service=self._native_generate_admission.release_service(), **kwargs)

        # 外部 KV 开关（见 _bound_global_param_names）：
        #   _has_kv_cache: 图里本 Role 是否绑定 ``kv_cache`` GlobalParameter。
        #       决定是否开 sglang MM-backed KV（enable_omni_kv_cache=True，驱动 sglang
        #       各 ``if RequestCache:`` 门）+ 后端是否申请 KV slot。关掉后 sglang
        #       用自带 RadixCache/allocator 维持内部 KV 管理。
        #   （已移除 history_info；若旧图仍绑定则启动期 fail-closed 拒绝。）
        _bound_gp = self._bound_global_param_names()
        _history_binding = self._bound_global_param_name("history_info")
        if _history_binding is not None:
            raise ValueError(
                f"LlmBackend {name!r} binds removed GlobalParameter 'history_info' "
                f"({_history_binding!r}); remove history_info from the graph"
            )
        _kv_binding = self._bound_global_param_name("kv_cache")
        self._has_kv_cache = (_kv_binding is not None) and (not self._use_sglang_radix_cache)

        # Omni Flow owns request KV/history lifetime itself.  Native SGLang PD,
        # asynchronous decode-KV offload, and HiCache introduce additional
        # per-request transfers for which this embedded API exposes no join.
        # Refuse those combinations rather than opening the local fence on an
        # acknowledgement that does not cover all memory users.
        native_disagg_mode = str(
            getattr(server_args, "disaggregation_mode", "null") or "null"
        ).lower()
        if (native_disagg_mode not in ("null", "none", "")
                and not getattr(startup, "supports_original_request_pd", lambda _: False)(server_args)):
            raise ValueError(
                "LlmBackend does not support native SGLang disaggregation; "
                "use Omni Flow's graph-level prefill/decode roles"
            )
        if bool(getattr(
            server_args, "disaggregation_decode_enable_offload_kvcache", False,
        )):
            raise ValueError(
                "LlmBackend cannot safely join asynchronous decode KV offload"
            )
        if self._has_kv_cache and bool(
            getattr(server_args, "enable_hierarchical_cache", False)
        ):
            raise ValueError(
                "external Omni KV cache cannot be combined with SGLang HiCache"
            )
        logger.info(
            f"[LlmBackend {name}] bound global_parameters={sorted(_bound_gp)} "
            f"has_kv_cache={self._has_kv_cache}"
        )

        request_cache_config.setdefault("request_cache_name_dtype_dim", [])
        request_cache_config.setdefault("request_cache_input_names", [])
        request_cache_config.setdefault("request_cache_output_names", [])
        request_cache_config.setdefault("request_cache_server_output_names", [])
        request_cache_config.setdefault("request_cache_input_defaults", {})

        # ``*_key`` 属性无条件设置，供原生请求输入组装读取。
        self.sequence_input_ids_key = SEQUENCE_INPUT_IDS_KEY
        self.sequence_hash_ids_key = SEQUENCE_INPUT_HASH_IDS_KEY
        self.input_embs_key = SEQUENCE_INPUT_EMBS_KEY
        self._configure_request_cache_config(
            request_cache_config,
            model_hidden_size=MODEL_HIDDEN_SIZE,
            model_dtype=dtype,
        )
        resolve_request_cache_placeholders(
            request_cache_config,
            model_hidden_size=MODEL_HIDDEN_SIZE,
            model_dtype=dtype,
        )
        # Hash IDs identify persisted history/KV rows; no current model reads
        # them as a forward tensor. Older configs put every history field in
        # both lists, which unnecessarily captured hash storage into graphs.
        request_cache_config["request_cache_input_names"] = [
            field_name
            for field_name in request_cache_config["request_cache_input_names"]
            if field_name != self.sequence_hash_ids_key
        ]

        from omni_flow.data_flow.client.protocol.sequence_schema import validate_sequence_storage_config
        validate_sequence_storage_config(request_cache_config,
            identity_fields=(self.sequence_input_ids_key, self.sequence_hash_ids_key))
        validate_request_cache_authoring(request_cache_config)
        _has_param_buffers = bool(
            request_cache_config.get("request_cache_input_names")
            or request_cache_config.get("request_cache_output_names")
        )
        from omni_flow.compute_flow.llm.request_schema import declare_transport_token_input
        declare_transport_token_input(request_cache_config)

        # RequestCache staging follows the engine's own prefill budget; it no
        # longer carries an independent chunk-size setting.
        request_cache_config_str = json.dumps(request_cache_config)
        # 两个由图绑定派生的开关：
        #   enable_request_cache (0/1): SGLang 请求准入与输入/输出准备机制。
        #     history、param buffers 和外部 KV 的请求交接均需要该入口。
        #   enable_omni_kv_cache (bool): 外部 MM-backed 全局 KV pool（跨 role 共享前缀
        #     KV，走 OmniFlowRadixCache + OmniPagedTokenToKVPoolAllocator）。
        #     有 kv_cache 时开启；否则 sglang 用自带 RadixCache/allocator。
        # Backend preparation registers native resources before admission,
        # including KV-only requests with no history/parameter buffers.
        # History ownership remains independently controlled by graph bindings.
        enable_rc = bool(
            self._has_kv_cache
            or _has_param_buffers
            or getattr(server_args, "enable_return_hidden_states", False)
            or getattr(server_args, "enable_return_routed_experts", False)
        )
        configure_rc = getattr(startup, "configure_request_cache", None)
        if callable(configure_rc):
            configure_rc(
                self.server_args,
                enable_request_cache=enable_rc,
                enable_external_kv=bool(self._has_kv_cache),
                request_cache_config_json=request_cache_config_str,
                skip_tokenizer_init=True,
            )
        else:
            self.server_args.enable_request_cache = 1 if enable_rc else 0
            self.server_args.enable_omni_kv_cache = bool(self._has_kv_cache)
            self.server_args.request_cache_config = request_cache_config_str
            self.server_args.skip_tokenizer_init = True
        self.request_cache_config = json.loads(request_cache_config_str)
        startup.bind_resources(self.server_args, self.memory_manager, has_kv=self._has_kv_cache)
        startup.validate_configuration(self.server_args)
        self._validate_server_args()
        self._validate_native_generate_contract()
        self._engine_adapter = startup.create_engine(self.server_args,
            generate_admission=self._native_generate_admission,
            generate_capacity=self.max_running_requests)
        if self._has_kv_cache and not getattr(self._engine_adapter, "supports_external_kv_pool", True):
            logger.info(
                "[LlmBackend %s] engine adapter declares supports_external_kv_pool=False; "
                "falling back to engine-managed KV capacity and DP token budget",
                getattr(self, "role_name", "llm"),
            )
            self._has_kv_cache = False
        self.running_limiter.limit = self.max_running_requests

        request_cache_config = self.request_cache_config
        self.all_cache_info = parse_cache_name_dtype_dim(request_cache_config["request_cache_name_dtype_dim"])
        self.input_keys = request_cache_config["request_cache_input_names"]
        self.output_keys = request_cache_config["request_cache_output_names"]
        self.server_output_keys = request_cache_config["request_cache_server_output_names"]
        self.request_cache_input_defaults = dict(
            request_cache_config.get("request_cache_input_defaults", {})
        )
        # assert "input_embs" in self.input_keys and "input_embs" in self.output_keys, f"input_embs must in input_keys and output_keys: {self.input_keys} {self.output_keys}"

        try:
            self.__init_storage()
            self._state_checkpoint_storage = None
            self._resolved_sequence_checkpoint_stride = 0
            checkpoint_declaration = getattr(self._engine_adapter, "checkpoint_output_plan", None)
            if checkpoint_declaration is not None and self._local_dp_routes:
                declaration = checkpoint_declaration(self._local_dp_routes[0]
                    if self._engine_adapter.data_parallel_size > 1 else None)
                if declaration["fields"]:
                    stride = self._resolve_sequence_checkpoint_stride(declaration)
                    self._resolved_sequence_checkpoint_stride = stride
                    if stride:
                        self._engine_adapter.validate_checkpoint_interval(stride)
                    from omni_flow.data_flow.client.checkpoints import register_storage
                    self._state_checkpoint_storage = register_storage(self.memory_manager, declaration,
                        pages=self.config.get("sequence_checkpoint_storage_pages", max(2, self.max_running_requests * 2)),
                        arena=self.config.get("sequence_checkpoint_storage_arena"))
                    logger.info("Sequence checkpoint policy: stride=%s bounded_staging=%s pages=%s",
                        stride, self.config.get("sequence_checkpoint_bounded_staging", False),
                        self.config.get("sequence_checkpoint_storage_pages", max(2, self.max_running_requests * 2)))
            # Physical admission, shared pins and COW reservations are owned by
            # the daemon's original atomic allocation jobs, not a Python ledger.

            # Hook for model-specific post-Engine setup (lazy tokenizer
            # caches, architecture detection, etc.). Default is a no-op.
            self._post_engine_init()
            # Freeze the real worker identities before capturing the Rust
            # generate factory. Held requests reuse this native serving owner.
            if getattr(self._engine_adapter, "supports_external_kv_pool", True):
                from .serving import initialize_serving_binding
                self._serving_binding = initialize_serving_binding(
                    self.memory_manager, self._engine_adapter)
            else:
                self._serving_binding = None
            self._install_native_generate()

            self._configure_startup_gc(freeze_on_start)
            self.start()
        except BaseException as startup_error:
            # Cleanup can itself wait for peer/native drain. Preserve the
            # initiating failure before that wait obscures it with peer exits.
            logger.exception("Backend initialization failed; draining engine resources")
            # The engine already owns live native grants. Drain it while the
            # caller's MM is still available, using the same physical fence as
            # normal shutdown. A failed drain retains ownership; never force
            # release or kill workers after losing contact with the daemon.
            try:
                self._engine_adapter.shutdown_startup()
            except BaseException as cleanup_error:
                raise BaseExceptionGroup(
                    "backend initialization and engine shutdown failed",
                    [startup_error, cleanup_error],
                ) from None
            raise

    def _validate_native_generate_contract(self):
        """Reject deferred business/resource contracts before launching workers."""
        hold = self.config.get("session_hold", False)
        if type(hold) is not bool:
            raise ValueError("session_hold must be a boolean")
        if getattr(self, "generate", None) is not None:
            raise NotImplementedError("Python generate overrides must migrate to a Rust forward binding")
        if getattr(self, "cancel_generate", None) is not None:
            raise NotImplementedError("cancel_generate overrides must migrate to a Rust cancel binding")
        chunk = self.config.get("allocation_chunk_tokens", 0)
        if type(chunk) is not int or chunk < 0:
            raise ValueError("allocation_chunk_tokens must be a non-negative integer")
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        hooks = ("_resolve_hash_plan", "_prepare_generate_input_params", "_augment_generation_frame",
                 "_engine_generate_extra_kwargs", "_engine_output_fields",
                 "_intermediate_prefill_completion_frame", "_adjust_matched_prefix_len",
                 "_build_prefill_atomic_ranges", "_build_request_cache_request_metadata",
                 "_select_kv_clip_source", "_build_join_aux_inputs", "_finalize_join_sequence",
                 "_on_trigger_token", "_complete_history_tensors", "_build_history_session_metadata",
                 "_assemble_generate_input", "_additional_kv_page_admission_demand",
                 "_after_kv_capacity_reserved", "_parse_engine_output",
                 "_create_output_tensors", "_create_output_tensors_steps",
                 "_pump_engine_stream", "_prefill_deferred_output")
        # An async-only override is real business logic even when its former
        # synchronous counterpart remains inherited. Never silently skip it.
        unsupported = [candidate for name in hooks for candidate in (name, name + "_async")
            if not is_default_hook(getattr(self, candidate, None), getattr(LlmBackend, candidate, None))]
        # These old orchestration overrides have no default Python body anymore.
        unsupported.extend(name for name in ("_generate_with_inputs", "_generate_integrated", "_generate_admitted")
                           if getattr(self, name, None) is not None)
        if unsupported:
            raise NotImplementedError("native generate business adapters pending: " + ", ".join(unsupported))

    def _native_prompt_hook(self):
        """Startup-only optional (schema declaration, native service capsule)."""
        return None

    def _native_companion_hook(self):
        """Startup-only native planning for a dependent generate operation."""
        return None

    def _native_business_hook(self):
        """Startup-only native input/output and cleanup service capsule."""
        return None

    def _input_embedding_lookup_hook(self, prompt_hook, business_hook):
        """Optionally supply dense current text rows through the existing facet.

        ``input_embedding_lookup`` defaults to False. When True, each admitted
        request must supply unique full_text_ids and no modality/preassembled
        identity fields. The native adapter looks up only those current rows,
        preserves token/hash identity, and checks actual dtype/width against the
        persisted history schema. Lookup and its GPU-to-CPU completion are part
        of TTFT. Existing sample, history IO, publication and release stay intact.
        Appended inputs with a repeated BOS still obey the original facet guard;
        callers must not request text-only BOS stripping of a dense facet.
        """
        enabled = self.config.get("input_embedding_lookup", False)
        verify = self.config.get("input_embedding_lookup_verify", False)
        if type(enabled) is not bool:
            raise ValueError("input_embedding_lookup must be a boolean")
        if type(verify) is not bool or (verify and not enabled):
            raise ValueError("input_embedding_lookup_verify requires a boolean and enabled input_embedding_lookup")
        if not enabled:
            return business_hook
        if prompt_hook is not None or business_hook is not None:
            raise ValueError("input_embedding_lookup conflicts with an existing native prompt/business hook")
        if self.config.get("scheduler_multimodal_inputs"):
            raise ValueError("input_embedding_lookup conflicts with declared scheduler multimodal inputs")
        raise ValueError("input_embedding_lookup has been removed along with history_info")

    def _prepare_native_kv_and_history_bindings(self, provider):
        """Freeze startup KV replica layouts and resource policies."""
        from omni_flow.utils.native_runtime.calls import run
        # Role.dp_size is this frontend's local admission width. Resource
        # identities retain the engine's global DP labels across nodes.
        engine_dp_size = self._engine_adapter.data_parallel_size
        if not self._has_kv_cache:
            provider.config.update(kv=None, kv_page_size=self.kv_page_size, participants=[])
        # Startup discovery/registration only. Per-request IO stays in Rust.
        replicas = {}
        kv_bindings = {}
        native_provider = None
        if self._has_kv_cache:
            for rank in self._local_dp_routes:
                members = self._engine_adapter.kv_replica_participants(rank if engine_dp_size > 1 else None)
                run(provider._ensure_kv_steps(members))
                schema = provider._request_kv_config(members)
                kv_bindings[rank] = dict(config=schema["kv"], page_size=schema["kv_page_size"])
        resource_policies = {}
        if self._has_kv_cache:
            for rank in self._local_dp_routes:
                members = self._engine_adapter.kv_replica_participants(rank if engine_dp_size > 1 else None)
                resource_policies[rank] = self._engine_adapter.native_resource_policy(
                    provider.resource_layouts_for_replica(members))
        return native_provider, replicas, kv_bindings, resource_policies

    def _compute_checkpoint_and_kv_bytes(self, declaration: Dict[str, Any]) -> Tuple[int, int, int]:
        checkpoint_bytes = 0
        for _name, dtype, shape in declaration.get("fields", ()):
            numel = 1
            for dim in shape:
                numel *= int(dim)
            checkpoint_bytes += numel * torch.empty((), dtype=dtype).element_size()
        kv_bytes_per_token = 0
        page_size = max(1, int(self.kv_page_size or 1))
        if self._has_kv_cache:
            from omni_flow.utils.native_runtime.calls import run
            provider = sequence_io(self).provider
            engine_dp_size = self._engine_adapter.data_parallel_size
            rank = self._local_dp_routes[0]
            members = self._engine_adapter.kv_replica_participants(rank if engine_dp_size > 1 else None)
            run(provider._ensure_kv_steps(members))
            groups = provider.resource_layouts_for_replica(members)
            for group in groups:
                if group.get("kind") != "token_pages":
                    continue
                for comp in group.get("components", ()):
                    layout = comp.get("layout", {})
                    tensor = layout.get("tensor", {})
                    comp_page = max(1, int(tensor.get("page_size") or page_size))
                    page_size = comp_page
                    elems = 1
                    for axis in layout.get("sub_axes", ()):
                        elems *= max(1, len(axis))
                    for axis in layout.get("slice_axes", ()):
                        elems *= max(1, len(axis))
                    for dim in tensor.get("mid_shape", ()):
                        elems *= int(dim)
                    for dim in tensor.get("post_shape", ()):
                        elems *= int(dim)
                    kv_bytes_per_token += elems * _native_dtype_bytes(str(tensor.get("dtype")))
        return checkpoint_bytes, kv_bytes_per_token, page_size

    def _resolve_sequence_checkpoint_stride(self, declaration: Dict[str, Any]) -> int:
        raw_stride = self.config.get("sequence_checkpoint_stride", 0)
        multiplier = int(
            self.config.get("sequence_checkpoint_kv_ratio_multiplier", DEFAULT_CHECKPOINT_KV_RATIO_MULTIPLIER)
        )
        checkpoint_bytes, kv_bytes_per_token, page_size = self._compute_checkpoint_and_kv_bytes(declaration)
        if raw_stride == "auto":
            if checkpoint_bytes <= 0:
                return 0
            if kv_bytes_per_token <= 0:
                raise ValueError(
                    "sequence_checkpoint_stride='auto' requires registered token_pages KV layouts to compute per-token KV bytes"
                )
            stride = derive_auto_checkpoint_stride(
                checkpoint_bytes=checkpoint_bytes,
                kv_bytes_per_token=kv_bytes_per_token,
                page_size=page_size,
                multiplier=multiplier,
            )
        else:
            stride = int(raw_stride or 0)
        macro_tokens = self._resolve_macro_page_tokens(page_size)
        if macro_tokens > page_size and checkpoint_bytes > 0 and stride != macro_tokens:
            logger.info(
                "Macro-page storage active (macro_page_tokens=%d, page_size=%d): "
                "aligning periodic Linear/SWA checkpoint anchor stride %d -> %d "
                "(1 combined checkpoint small-page mounted per macro page; "
                "PD handoff terminal Linear/SWA transfer preserved)",
                macro_tokens, page_size, stride, macro_tokens,
            )
            stride = macro_tokens
        if checkpoint_bytes > 0 and kv_bytes_per_token > 0:
            breakeven_tokens = checkpoint_bytes / kv_bytes_per_token
            recommended_stride = derive_auto_checkpoint_stride(
                checkpoint_bytes=checkpoint_bytes,
                kv_bytes_per_token=kv_bytes_per_token,
                page_size=page_size,
                multiplier=multiplier,
            )
            if stride > 0:
                kv_per_stride_bytes = stride * kv_bytes_per_token
                overhead_pct = (checkpoint_bytes / kv_per_stride_bytes) * 100.0
                logger.info(
                    "Sequence checkpoint storage ratio: stride=%d tokens (config=%s), state=%.2f MiB/ckpt, "
                    "kv=%.2f KiB/tok (%.2f MiB/stride), state/kv_per_stride=%.2f%%, "
                    "1x_breakeven=%.1f tokens, recommended_%dx_stride=%d tokens (page_size=%d)",
                    stride, raw_stride, checkpoint_bytes / (1024 * 1024),
                    kv_bytes_per_token / 1024.0, kv_per_stride_bytes / (1024 * 1024),
                    overhead_pct, breakeven_tokens, multiplier, recommended_stride, page_size,
                )
            else:
                logger.info(
                    "Sequence checkpoint storage ratio: stride=0 (terminal-only), state=%.2f MiB/ckpt, "
                    "kv=%.2f KiB/tok, 1x_breakeven=%.1f tokens, recommended_%dx_stride=%d tokens (page_size=%d)",
                    checkpoint_bytes / (1024 * 1024), kv_bytes_per_token / 1024.0,
                    breakeven_tokens, multiplier, recommended_stride, page_size,
                )
        return stride

    @staticmethod
    def _resolve_macro_page_tokens(page_size: int) -> int:
        page = max(1, int(page_size or 1))
        raw_count = os.environ.get("OMNI_FLOW_REDIS_MACRO_PAGE_COUNT", "").strip()
        if raw_count.isdigit():
            count = int(raw_count)
            if count > 1:
                return count * page
        raw_tokens = os.environ.get("OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS", "").strip()
        if raw_tokens.isdigit():
            tokens = int(raw_tokens)
            if tokens > page and tokens % page == 0:
                return tokens
        return 0

    def _build_native_checkpoint_configs(self):
        """Project registered state-checkpoint storage plans per local DP rank."""
        from omni_flow.data_flow.client.resources import _spec
        engine_dp_size = self._engine_adapter.data_parallel_size
        checkpoints = {}
        storage = self._state_checkpoint_storage
        raw_stride = self.config.get('sequence_checkpoint_stride', 0)
        resolved_stride = getattr(self, "_resolved_sequence_checkpoint_stride", 0 if raw_stride == "auto" else int(raw_stride or 0))
        if (
            storage is None
            and raw_stride not in (0, None, "auto")
            and getattr(self._engine_adapter, "supports_external_kv_pool", True)
            and callable(getattr(self._engine_adapter, "checkpoint_output_plan", None))
        ):
            raise ValueError('checkpoint interval requires registered state capture fields')
        if storage is not None:
            if not self._has_kv_cache:
                raise ValueError("checkpoint capture requires registered execution resources")
            terminal_slots = self._engine_adapter.checkpoint_terminal_slots
            for rank in self._local_dp_routes:
                declaration = self._engine_adapter.checkpoint_output_plan(rank if engine_dp_size > 1 else None)
                checkpoints[rank] = dict(
                    storage={key: storage[key] for key in ('parameter', 'chain', 'fields')},
                    names=declaration['names_by_rank'],
                    fields=[dict(name=name, dtype=_spec(shape, dtype)['dtype'], post_shape=list(shape),
                                 producer_ranks=list(declaration['producers'][name]))
                            for name, dtype, shape in declaration['fields']],
                    stride=resolved_stride, terminal_slots=terminal_slots,
                    bounded=self.config.get('sequence_checkpoint_bounded_staging', False))
        return checkpoints

    def _install_native_generate(self):
        """Freeze startup schemas and bind the existing Rust streaming service."""
        from omni_flow.data_flow.client.resources import _spec
        provider = sequence_io(self).provider
        engine_dp_size = self._engine_adapter.data_parallel_size
        (
            native_provider,
            replicas,
            kv_bindings,
            resource_policies,
        ) = self._prepare_native_kv_and_history_bindings(provider)
        checkpoints = self._build_native_checkpoint_configs()
        workers = self._request_io_parallel_size
        names = [name for name, _, _ in self.all_cache_info if name in self.output_keys]
        producers = self._output_field_producers(names) or {name: list(range(workers)) for name in names}
        fields = []
        for name, dtype, dim in self.all_cache_info:
            if name in names:
                spec = _spec((1, dim), dtype)
                fields.append(dict(name=name, dtype=spec["dtype"], post_shape=[dim],
                    producer_ranks=list(producers[name]), server=name in self.server_output_keys))
        scheduler_options = dict(self.config.get("scheduler_options", {}))
        def auxiliary_layout(name, dtype, shape):
            key = "engine_output:" + name
            ranks = self._output_field_producers([key]) or {key: list(range(workers))}
            return dict(name=name, dtype=_spec(shape, dtype)["dtype"], post_shape=list(shape),
                        producer_ranks=list(ranks[key]), server=True)
        auxiliary = [auxiliary_layout(name, dtype, shape) for name, dtype, shape in
                     self._native_auxiliary_output_fields(engine_kwargs=dict(scheduler_options,
                         return_hidden_states=scheduler_options.get("return_hidden_states", "none") != "none"))]
        forward_output = None
        supports_hidden = getattr(self._engine_startup, "supports_forward_only_hidden_states", None)
        can_forward_hidden = (
            supports_hidden(self.server_args)
            if callable(supports_hidden)
            else bool(
                getattr(self.server_args, "enable_return_hidden_states", False)
                and not getattr(self.server_args, "speculative_algorithm", None)
            )
        )
        if can_forward_hidden:
            dtype, width = self._engine_hidden_output_layout
            forward_output = auxiliary_layout("hidden_states", dtype, (width,))
        hf = self._runtime_model_config.hf_text_config
        cache_layout = json.loads(self.server_args.request_cache_config)
        # Export exactly the effective decoder Entry uses, including tokenizer
        # normalization and added tokens. This is startup-only Python work;
        # request decoding and optional first-use JSON parsing remain in Rust.
        from omni_flow.compute_flow.entry.output_codec import source_decoder_asset
        tok_params_fn = getattr(self._engine_startup, "tokenizer_source_params", None)
        tok_params = (
            tok_params_fn(self.server_args)
            if callable(tok_params_fn)
            else {
                "tokenizer_path": self.server_args.tokenizer_path or self.server_args.model_path,
                "tokenizer_mode": self.server_args.tokenizer_mode,
                "trust_remote_code": self.server_args.trust_remote_code,
                "tokenizer_revision": getattr(self.server_args, "tokenizer_revision", None),
                "revision": self.server_args.revision,
            }
        )
        text_stop_tokenizer = source_decoder_asset(
            {"native_decoder_asset": self.config.get("native_decoder_asset"), "backend_params": tok_params},
            required=False,
        )
        pp_fn = getattr(self._engine_startup, "pipeline_parallel_size", None)
        pp_size = pp_fn(self.server_args) if callable(pp_fn) else int(getattr(self.server_args, "pp_size", 1) or 1)
        sparse_state_plan = None
        plan_fn = getattr(self._engine_adapter, "sparse_state_plan", None)
        if callable(plan_fn):
            sparse_overrides = dict(self.config.get("sparse_state_overrides") or {})
            if "publish_swa" not in sparse_overrides and "publish_swa" in self.config:
                sparse_overrides["publish_swa"] = bool(self.config["publish_swa"])
            if (
                "mamba_track_interval" not in sparse_overrides
                and getattr(self, "_resolved_sequence_checkpoint_stride", 0) > 0
            ):
                sparse_overrides["mamba_track_interval"] = int(
                    self._resolved_sequence_checkpoint_stride
                )
            sparse_state_plan = plan_fn(
                hf,
                overrides=sparse_overrides or None,
            )
        config = dict(vocab_size=int(self._runtime_model_config.vocab_size),
            context_len=int(self._runtime_model_config.context_len),
            service=self.name,
            device=self._native_generate_device(), pp=pp_size, tp=self._engine_adapter.request_parallel_size,
            input_devices=self._native_generate_devices(),
            io_workers=workers, dp_size=engine_dp_size,
            local_dp_ranks=list(self._local_dp_routes),
            session_hold=self.config.get("session_hold", False),
            passthrough_inputs=list(self.config.get("passthrough_inputs", [])),
            allocation_chunk=self.config.get("allocation_chunk_tokens", 0),
            serving=((self._serving_binding.request, self._serving_binding.epoch)
                     if getattr(self, "_serving_binding", None) is not None else None),
            session_hold_idle_timeout_s=self.config.get(
                "session_hold_idle_timeout_s", DEFAULT_SESSION_HOLD_IDLE_TIMEOUT_S
            ),
            session_hold_initial_allocation_timeout_ms=self.config.get(
                "session_hold_initial_allocation_timeout_ms",
                DEFAULT_SESSION_HOLD_INITIAL_ALLOC_TIMEOUT_MS,
            ),
            session_hold_growth_allocation_timeout_ms=self.config.get(
                "session_hold_growth_allocation_timeout_ms",
                DEFAULT_SESSION_HOLD_GROWTH_ALLOC_TIMEOUT_MS,
            ),
            output_content_references=self.config.get("output_content_references", []),
            request_metadata_output_fields=self.config.get("request_metadata_output_fields", {}),
            prefill_input_export=self.config.get("prefill_input_export"),
            kv_page_size=int(getattr(self, "kv_page_size", 0) or getattr(self.server_args, "page_size", 1) or 1),
            sparse_inputs=list(cache_layout.get("request_cache_sparse_input_names", ())),
            kv_capacity_output_field=self.config.get("kv_capacity_output_field"),
            completion_metadata_output_fields=self.config.get("completion_metadata_output_fields", {}),
            output_after_completion=self.config.get("output_after_completion", False),
            completion_page_ids_output_field=self.config.get("completion_page_ids_output_field"),
            completion_input_exports=self.config.get("completion_input_exports", {}),
            auxiliary_output_controls=self.config.get("auxiliary_output_controls", {}),
            scheduler_options=scheduler_options, auxiliary_fields=auxiliary, forward_only_output=forward_output,
            scheduler_multimodal_inputs=self.config.get("scheduler_multimodal_inputs", []),
            # Input-only history columns share their declared decode defaults
            # with the numerical input buffers; identity/output columns do not.
            history_defaults={name: cache_layout.get("request_cache_input_defaults", {}).get(name, 0)
                              for name in dict.fromkeys((*cache_layout.get("request_cache_input_names", ()),
                                                        *cache_layout.get("request_cache_sparse_input_names", ())))
                              if name not in self.output_keys
                              and name not in (self.sequence_input_ids_key, self.sequence_hash_ids_key)},
            identity_fields=(self.sequence_input_ids_key, self.sequence_hash_ids_key),
            kv_bindings=kv_bindings, resource_policies=resource_policies, checkpoints=checkpoints,
            append_inputs=self.config.get("append_inputs", False),
            held_publication=self.config.get("held_publication", {}),
            direct_inputs=[dict(name=name, dtype=_spec((1, dim), dtype)["dtype"], post_shape=[dim])
                           for name, dtype, dim in self.all_cache_info
                           if name in self.input_keys and name not in (self.sequence_input_ids_key, self.sequence_hash_ids_key)],
            bos_token_id=getattr(hf, "bos_token_id", None), output_fields=fields,
            text_stop_tokenizer=text_stop_tokenizer,
            trigger_token_map=self._trigger_token_map,
            sparse_state_plan=sparse_state_plan)
        # These are schema roles, not architecture/model selection.
        schema_names = {field["name"] for field in config["direct_inputs"]}
        if self.input_embs_key in schema_names:
            config["prompt_embedding_field"] = self.input_embs_key
        config["token_page_capacity"] = int(getattr(self, "page_count", 0))
        hook = self._native_prompt_hook()
        if hook is not None:
            config["prompt_hook"] = hook[0]
        business_hook = self._input_embedding_lookup_hook(hook, self._native_business_hook())
        if not getattr(self._engine_adapter, "supports_native_generate_service", True):
            self._install_adapter_async_generate(kv_bindings=kv_bindings)
            return
        forward, release, cancellation = self._engine_adapter.native_generate_services(
            client=self.memory_manager._native_client, provider=native_provider, replicas=replicas,
            registry=provider._state, publications=provider._native_publications,
            resources=self.memory_manager._resources, config_json=json.dumps(config),
            prompt_hook=hook[1] if hook is not None else None,
            business_hook=business_hook,
            companion_hook=self._native_companion_hook())
        if vars(self).get("_native_lifecycle") is not None:
            raise RuntimeError("generate services must be bound before Role lifecycle startup")
        self._compute_service = release
        self.generate = self.bind_rust_implementation("native_service.forward", forward_service=forward)
        self.cancel_generate = self.bind_rust_implementation("native_service.cancel", forward_service=cancellation)
        metrics_getter = getattr(self._native_generate_admission, "metrics_service", None)
        if callable(metrics_getter):
            try:
                self.register_interface_metrics_service("generate", metrics_getter())
            except Exception:
                logger.debug("[LlmBackend] failed registering native generate metrics service", exc_info=True)
        self._prepare_forward_fns()

    def _install_adapter_async_generate(self, *, kv_bindings: Optional[Dict[int, Dict[str, Any]]] = None):
        """Bind an async generator forwarding to ``adapter.generate_stream`` with native async MM KV."""
        from transformers import AutoTokenizer
        import uuid
        import omni_flow_data_flow_v2_native as df_native
        from omni_flow.utils.native_runtime.asyncio import call_native

        tokenizer = AutoTokenizer.from_pretrained(
            self.server_args.model_path,
            trust_remote_code=getattr(self.server_args, "trust_remote_code", False),
        )
        adapter = self._engine_adapter
        dp_budget = getattr(self, "_dp_token_budget", None)
        routes = tuple(getattr(self, "_local_dp_routes", (0,)) or (0,))
        kv_bindings = dict(kv_bindings or {})
        native_client = getattr(getattr(self, "memory_manager", None), "_native_client", None)
        has_kv_cache = bool(getattr(self, "_has_kv_cache", False))

        def _flatten_int_list(raw) -> list[int]:
            if raw is None:
                return []
            if isinstance(raw, list) and len(raw) == 1 and hasattr(raw[0], "tolist"):
                raw = raw[0]
            if hasattr(raw, "tolist"):
                raw = raw.tolist()
            if raw and isinstance(raw[0], list):
                flat: list[int] = []
                for part in raw:
                    if hasattr(part, "tolist"):
                        part = part.tolist()
                    flat.extend(int(tok) for tok in part)
                return flat
            return [int(tok) for tok in raw]

        active_adapter_rids: Dict[str, str] = {}
        active_session_rids: Dict[str, set[str]] = {}
        kv_cfg_json_by_route: Dict[Any, str] = {}
        for route_key, binding in kv_bindings.items():
            if isinstance(binding, Mapping) and "config" in binding:
                kv_cfg_json_by_route[route_key] = json.dumps(binding["config"])
        def _record_adapter_metrics(
            *,
            is_prefill: bool,
            ttft_ms: Optional[float],
            tpot_ms: Optional[float],
            prompt_len: int,
            cached_len: int,
            out_len: int,
        ) -> None:
            sample: Dict[str, float] = {}
            if ttft_ms is not None:
                sample["ttft_ms"] = ttft_ms
            if prompt_len > 0:
                sample["input_tokens"] = float(prompt_len)
                if is_prefill or cached_len > 0:
                    sample["cached_tokens"] = float(cached_len)
                    sample["cache_hit_pct"] = 100.0 * min(cached_len, prompt_len) / prompt_len
            if not is_prefill:
                if tpot_ms is not None:
                    sample["tpot_ms"] = tpot_ms
                if out_len > 0:
                    sample["output_tokens"] = float(out_len)
            if sample:
                self.record_interface_metrics("generate", sample)

        async def _adapter_generate(meta, raw_inputs):
            cfg_from_graph = (getattr(meta, "config_from_graph", None) if meta is not None else None) or {}
            as_prefill = bool(cfg_from_graph.get("as_llm_prefill", False))
            if not getattr(adapter, "supports_custom_attention_mask", True) and (
                raw_inputs.get("attention_mask") is not None
                or raw_inputs.get("custom_mask_required", False)
            ):
                raise ValueError(
                    f"{adapter.name} backend does not support custom or local bidirectional attention masks"
                )
            inputs = await self.memory_manager.get_real_tensor_async(raw_inputs, flatten=True)
            try:
                raw_ids = inputs.get("input_ids")
                if raw_ids is None:
                    raw_ids = inputs.get("full_text_ids")
                input_ids = _flatten_int_list(raw_ids)
                append_ids = _flatten_int_list(inputs.get("append_input_ids"))
                if append_ids:
                    input_ids.extend(append_ids)
                raw_hash_ids = inputs.get("joined_hash_ids")
                if raw_hash_ids is None:
                    raw_hash_ids = inputs.get("sequence_hash_ids")
                if raw_hash_ids is None:
                    raw_hash_ids = inputs.get("hash_ids")
                parsed_hash_ids = _flatten_int_list(raw_hash_ids) if raw_hash_ids is not None else []
                if parsed_hash_ids:
                    if append_ids and len(parsed_hash_ids) + len(append_ids) == len(input_ids):
                        parsed_hash_ids.extend(append_ids)
                    if len(parsed_hash_ids) != len(input_ids):
                        raise ValueError(
                            f"joined_hash_ids length ({len(parsed_hash_ids)}) does not match input_ids length ({len(input_ids)})"
                        )
                hash_ids_arg = tuple(parsed_hash_ids)
                max_new = inputs.get("max_new_tokens")
                if isinstance(max_new, list) and max_new:
                    max_new = max_new[0]
                if hasattr(max_new, "item"):
                    max_new = max_new.item()
                if max_new is None:
                    max_new = 128
                requested_max_new = max(0, int(max_new))
                effective_max_new = 1 if as_prefill else requested_max_new
                sampling_params = inputs.get("sampling_params")
                if sampling_params is None:
                    sampling_params = {}
                if isinstance(sampling_params, list) and sampling_params:
                    sampling_params = sampling_params[0]
                if isinstance(sampling_params, str):
                    sampling_params = json.loads(sampling_params)
                sampling_params = dict(sampling_params)
                rid = inputs.get("request_id") or (getattr(meta, "gc_id", None) if meta is not None else None)
                session_id = (getattr(meta, "session_id", None) if meta is not None else None) or inputs.get("session_id") or rid or "default"
                raw_dp = getattr(meta, "dp_room", None) if meta is not None else inputs.get("dp_room")
                prefill_handoff_text = inputs.get("prefill_output_text")
                if isinstance(prefill_handoff_text, list):
                    prefill_handoff_text = "".join(str(x) for x in prefill_handoff_text if x is not None)
                elif prefill_handoff_text is not None:
                    prefill_handoff_text = str(prefill_handoff_text)
                prefill_handoff_tokens = list(append_ids)
                raw_kv_end = inputs.get("kv_prefix_len")
                if isinstance(raw_kv_end, list) and raw_kv_end:
                    raw_kv_end = raw_kv_end[0]
                if hasattr(raw_kv_end, "item"):
                    raw_kv_end = raw_kv_end.item()
                raw_kv_end_int = int(raw_kv_end) if raw_kv_end is not None else 0
                has_pd_handoff_kv_end = (
                    not as_prefill
                    and raw_kv_end is not None
                    and 0 < raw_kv_end_int < len(input_ids)
                )
                kv_end_len_arg = (
                    raw_kv_end_int
                    if has_pd_handoff_kv_end
                    else max(0, len(input_ids) - 1)
                )
                strict_pd_decode_handoff = bool(
                    has_pd_handoff_kv_end
                    and (prefill_handoff_text is not None or bool(prefill_handoff_tokens))
                )
            finally:
                del inputs, raw_ids, append_ids, max_new
            local_dp = int(raw_dp) if isinstance(raw_dp, int) and 0 <= raw_dp < len(routes) else 0
            global_dp = routes[local_dp] if len(routes) > 1 else None
            budget_lease = (
                dp_budget.reserve(local_dp, len(input_ids))
                if dp_budget is not None
                else None
            )

            # Native async Data Flow KV sequence preparation (cold/warm prefix + PD handoff).
            kv_route_key = routes[local_dp] if routes else 0
            kv_binding = kv_bindings.get(kv_route_key) if (has_kv_cache and native_client is not None) else None
            # Use an independent Data Flow sub-request name so releasing the KV lease
            # never prematurely retires Control Flow's outer gc_id transaction.
            kv_req_name = f"ts-kv-{uuid.uuid4().hex}"
            if rid:
                active_adapter_rids[str(rid)] = kv_req_name
            kv_session = str(session_id)
            active_session_rids.setdefault(kv_session, set()).add(kv_req_name)
            kv_request_id = None
            kv_lease = None
            kv_producer_guards: list[tuple[str, Any, Optional[str], Optional[str]]] = []
            kv_slots_by_pool: Dict[str, list[int]] = {}
            pending_publish_receipts: list[Any] = []
            kv_hit_len = 0
            kv_page_size = int(kv_binding["page_size"]) if kv_binding else int(getattr(self, "kv_page_size", 16) or 16)
            kv_content_page_ids: tuple[int, ...] = ()
            kv_slots: list[int] = []
            kv_prefix_pages = 0
            kv_completed = False
            kv_published = False
            window_tokens: list[int] = []
            window_prefix_text = ""
            step = 0
            generated_tokens: list[int] = []
            try:
                if not as_prefill and effective_max_new == 0 and (prefill_handoff_text or prefill_handoff_tokens):
                    yield {
                        "output_text": prefill_handoff_text or "",
                        "output_tokens": list(prefill_handoff_tokens),
                        "step": 0,
                    }
                    kv_completed = True
                    return
                alloc_budget = max(0, effective_max_new)
                if kv_binding is not None and input_ids:
                    kv_cfg = kv_binding["config"]
                    try:
                        kv_request_id = await call_native(
                            native_client.begin_request_async,
                            df_native.NativeCompletionPort,
                            name=kv_req_name,
                            session=kv_session,
                        )
                        kv_cfg_json = kv_cfg_json_by_route.get(kv_route_key)
                        if kv_cfg_json is None:
                            kv_cfg_json = json.dumps(kv_cfg)
                            kv_cfg_json_by_route[kv_route_key] = kv_cfg_json
                        prepare_kv_end_len = kv_end_len_arg
                        if not strict_pd_decode_handoff and len(input_ids) > 0:
                            # External adapters must compute at least 1 token in extend
                            # and cannot overwrite read-only external cached pages.
                            max_non_strict = ((len(input_ids) - 1) // max(1, kv_page_size)) * max(1, kv_page_size)
                            if prepare_kv_end_len is None or prepare_kv_end_len >= len(input_ids):
                                prepare_kv_end_len = max_non_strict
                        alloc_budget = max(1, effective_max_new)
                        kv_lease, snap = await call_native(
                            native_client.kv_prepare_lease_async,
                            df_native.NativeCompletionPort,
                            config_json=kv_cfg_json,
                            request=int(kv_request_id),
                            input_ids=tuple(input_ids),
                            hash_ids=hash_ids_arg,
                            page_size=kv_page_size,
                            budget=alloc_budget,
                            kv_end_len=prepare_kv_end_len,
                            require_complete=strict_pd_decode_handoff,
                        )
                        kv_hit_len = int(snap["kv_hit_len"])
                        if strict_pd_decode_handoff and kv_hit_len < int(kv_end_len_arg):
                            raise RuntimeError(
                                f"PD decode KV transfer incomplete for rid={kv_req_name}: "
                                f"matched={kv_hit_len}, required={int(kv_end_len_arg)}"
                            )
                        kv_content_page_ids = tuple(int(p) for p in snap["content_page_ids"])
                        components = list(kv_cfg.get("components") or ())
                        pools = list(dict.fromkeys(row["pool"] for row in components))
                        if pools:
                            for pool_name in pools:
                                kv_slots_by_pool[pool_name] = [
                                    int(s)
                                    for s in json.loads(kv_lease.local_binding_json(pool_name))["slots"]
                                ]
                            kv_slots = kv_slots_by_pool[pools[0]]
                            kv_prefix_pages = kv_hit_len // max(1, kv_page_size)
                            writable_slots = kv_slots[kv_prefix_pages:]
                            # For PD prefill handoff, stream & publish both
                            # complete KV pages and any partial tail page
                            # (`len(input_ids) % kv_page_size != 0`) with its
                            # exact `valid_tokens` bound so Decode hits 100% of
                            # the prompt with zero redundant byte transfer.
                            if as_prefill:
                                publishable_pages = (len(input_ids) + max(1, kv_page_size) - 1) // max(1, kv_page_size)
                            else:
                                publishable_pages = len(input_ids) // max(1, kv_page_size)
                            publishable_pages = min(publishable_pages, len(kv_content_page_ids), len(kv_slots))
                            staged_page_ids = (
                                list(kv_content_page_ids[:publishable_pages])
                                if publishable_pages > kv_prefix_pages
                                else []
                            )
                            staged_valid_tokens: list[list[int]] = []
                            if (
                                as_prefill
                                and staged_page_ids
                                and len(input_ids) % max(1, kv_page_size) != 0
                                and publishable_pages == (len(input_ids) + max(1, kv_page_size) - 1) // max(1, kv_page_size)
                            ):
                                staged_valid_tokens.append(
                                    [int(staged_page_ids[-1]), int(len(input_ids) % kv_page_size), int(kv_page_size)]
                                )
                            state_page_index = (
                                max(0, (kv_hit_len - 1) // max(1, kv_page_size))
                                if kv_hit_len > 0
                                else max(0, (len(input_ids) - 1) // max(1, kv_page_size))
                            )
                            pools_by_rank: Dict[str, list[str]] = {}
                            for row in components:
                                r_key = str(int(row["rank"]["rank"]))
                                pools_by_rank.setdefault(r_key, []).append(row["pool"])
                            kv_meta: Dict[str, Any] = {
                                "page_slots": kv_slots,
                                "page_slots_by_pool": dict(kv_slots_by_pool),
                                "pools_by_rank": pools_by_rank,
                                "prefix_len": kv_hit_len,
                                "state_page_index": state_page_index,
                                "staged_request_id": int(kv_request_id) if staged_page_ids else 0,
                                "staged_stream_id": int(kv_request_id) if staged_page_ids else 0,
                                "staged_owner": list(native_client.owner) if hasattr(native_client, "owner") else None,
                                "content_page_ids": staged_page_ids,
                                "page_valid_tokens": staged_valid_tokens,
                                "async_complete_on_forward": bool(as_prefill and effective_max_new <= 1),
                            }
                            writer_groups: list[tuple[str, list[str], list[int], Optional[str], Optional[str]]] = []
                            if hasattr(kv_lease, "forward_groups_json"):
                                for row in json.loads(kv_lease.forward_groups_json):
                                    group_pools = list(
                                        dict.fromkeys(
                                            str(comp["pool"])
                                            for comp in (row.get("components") or ())
                                            if isinstance(comp, Mapping) and comp.get("pool")
                                        )
                                    )
                                    group_writable = [int(s) for s in (row.get("slots") or ())]
                                    if not group_pools or not group_writable:
                                        continue
                                    rg = row.get("resource_group")
                                    group_id = str(rg["group_id"]) if isinstance(rg, Mapping) and rg.get("group_id") else None
                                    group_kind = str(rg["kind"]) if isinstance(rg, Mapping) and rg.get("kind") else None
                                    writer_groups.append((group_pools[0], group_pools, group_writable, group_id, group_kind))
                            else:
                                for pool_name in pools:
                                    pool_writable = kv_slots_by_pool[pool_name][kv_prefix_pages:]
                                    if pool_writable:
                                        writer_groups.append((pool_name, [pool_name], pool_writable, None, None))
                            if writer_groups:
                                tickets_by_pool: Dict[str, Any] = {}
                                capabilities_by_pool: Dict[str, Any] = {}
                                for anchor_pool, group_pools, group_writable, group_id, group_kind in writer_groups:
                                    guard = native_client.forward_producer_guard(
                                        kv_lease,
                                        group_writable,
                                        anchor_pool,
                                    )
                                    await call_native(
                                        guard.prepare_async,
                                        df_native.NativeCompletionPort,
                                    )
                                    kv_producer_guards.append((anchor_pool, guard, group_id, group_kind))
                                    for pool_name in group_pools:
                                        tickets_by_pool[pool_name] = guard.ticket_json
                                        capabilities_by_pool[pool_name] = guard.capabilities_json
                                primary_guard = kv_producer_guards[0][1]
                                kv_meta.update(
                                    authority=kv_lease.export_forward(),
                                    ticket=primary_guard.ticket_json,
                                    capabilities=primary_guard.capabilities_json,
                                    tickets_by_pool=tickets_by_pool,
                                    capabilities_by_pool=capabilities_by_pool,
                                )
                            custom_params = dict(sampling_params.get("custom_params") or {})
                            custom_params["omni_external_kv"] = kv_meta
                            sampling_params["custom_params"] = custom_params
                            logger.info(
                                "[ExternalKV] rid=%s as_prefill=%s input_len=%d kv_hit_len=%d page_size=%d slots=%s pools=%s",
                                kv_req_name,
                                as_prefill,
                                len(input_ids),
                                kv_hit_len,
                                kv_page_size,
                                kv_slots,
                                list(kv_slots_by_pool.values()),
                            )
                    except Exception:
                        logger.exception("[ExternalKV] prepare failed rid=%s", kv_req_name)
                        raise
                # Keep a small sliding decode window (context prefix + new tokens)
                # so UTF-8 / BPE spacing stays exact in O(1) per step instead of
                # O(N^2) re-decoding all generated tokens on every step.
                if not as_prefill and (prefill_handoff_text or prefill_handoff_tokens):
                    if prefill_handoff_tokens:
                        window_tokens = list(prefill_handoff_tokens)
                        window_prefix_text = tokenizer.decode(window_tokens, skip_special_tokens=True)
                    yield {
                        "output_text": prefill_handoff_text or "",
                        "output_tokens": list(prefill_handoff_tokens),
                        "step": step,
                    }
                    step += 1
                stream_started_at = time.perf_counter()
                first_token_at: Optional[float] = None
                last_token_at: Optional[float] = None
                async for new_tokens, finish_reason in adapter.generate_stream(
                    input_ids=input_ids,
                    max_new_tokens=effective_max_new,
                    sampling_params=sampling_params,
                    rid=kv_req_name,
                    dp_rank=global_dp,
                ):
                    if new_tokens:
                        now_ts = time.perf_counter()
                        if first_token_at is None:
                            first_token_at = now_ts
                        last_token_at = now_ts
                        generated_tokens.extend(int(tok) for tok in new_tokens)
                        if budget_lease is not None:
                            budget_lease.grow(len(new_tokens))
                        if not as_prefill:
                            window_tokens.extend(new_tokens)
                            decoded = tokenizer.decode(window_tokens, skip_special_tokens=True)
                            delta = decoded[len(window_prefix_text):]
                            if len(window_tokens) > 16 and not delta.endswith("\ufffd"):
                                keep = window_tokens[-8:]
                                window_tokens = keep
                                window_prefix_text = tokenizer.decode(keep, skip_special_tokens=True)
                            else:
                                window_prefix_text = decoded
                            yield {
                                "output_text": delta,
                                "output_tokens": list(new_tokens),
                                "step": step,
                            }
                            step += 1
                    if finish_reason is not None and not as_prefill and step == 0:
                        yield {"output_text": "", "output_tokens": [], "step": 0}
                kv_completed = True
                if first_token_at is not None:
                    ttft_ms = (first_token_at - stream_started_at) * 1000.0
                    out_len = len(generated_tokens)
                    tpot_ms = (
                        ((last_token_at - first_token_at) * 1000.0) / (out_len - 1)
                        if (not as_prefill and last_token_at is not None and out_len > 1)
                        else None
                    )
                    _record_adapter_metrics(
                        is_prefill=as_prefill,
                        ttft_ms=ttft_ms,
                        tpot_ms=tpot_ms,
                        prompt_len=len(input_ids),
                        cached_len=int(locals().get("kv_hit_len", 0) or 0),
                        out_len=out_len,
                    )
                if kv_lease is not None and kv_producer_guards and kv_content_page_ids:
                    if as_prefill:
                        target_pages = (len(input_ids) + max(1, kv_page_size) - 1) // max(1, kv_page_size)
                    else:
                        target_pages = len(input_ids) // max(1, kv_page_size)
                    for pool_name, guard, group_id, group_kind in kv_producer_guards:
                        if group_kind and group_kind != "token_pages":
                            continue
                        pool_slots = kv_slots_by_pool.get(pool_name, kv_slots)
                        publish_count = min(target_pages, len(kv_content_page_ids), len(pool_slots))
                        if publish_count > kv_prefix_pages:
                            pub_slots = pool_slots[kv_prefix_pages:publish_count]
                            pub_pages = list(kv_content_page_ids[kv_prefix_pages:publish_count])
                            if group_id and hasattr(kv_lease, "publish_group_queued"):
                                receipt = kv_lease.publish_group_queued(
                                    group_id,
                                    [guard.producer],
                                    pub_slots,
                                    pub_pages,
                                )
                            else:
                                receipt = kv_lease.publish_complete_queued(
                                    [guard.producer],
                                    pub_slots,
                                    pub_pages,
                                )
                            pending_publish_receipts.append((receipt, pub_pages, pub_slots))
                if as_prefill:
                    prefill_text = tokenizer.decode(generated_tokens, skip_special_tokens=True) if generated_tokens else ""
                    remaining = max(0, requested_max_new - len(generated_tokens))
                    yield {
                        "output_text": prefill_text,
                        "output_tokens": list(generated_tokens),
                        "step": 0,
                        "prefill_len": len(input_ids),
                        "max_new_tokens": remaining,
                    }
                for receipt, pub_pages, pub_slots in pending_publish_receipts:
                    await call_native(
                        receipt.result_async,
                        df_native.NativeCompletionPort,
                        timeout=None,
                    )
                    kv_published = True
                    logger.info(
                        "[ExternalKV] published rid=%s pages=%d slots=%s",
                        kv_req_name,
                        len(pub_pages),
                        pub_slots,
                    )
                pending_publish_receipts.clear()
                if as_prefill:
                    yield {"kv_prefix_len": len(input_ids)}
            finally:
                try:
                    if rid:
                        active_adapter_rids.pop(str(rid), None)
                    sess_set = active_session_rids.get(kv_session)
                    if sess_set is not None:
                        sess_set.discard(kv_req_name)
                        if not sess_set:
                            active_session_rids.pop(kv_session, None)
                    for receipt, _pub_pages, _pub_slots in pending_publish_receipts:
                        try:
                            await _await_uninterruptible(
                                call_native(
                                    receipt.result_async,
                                    df_native.NativeCompletionPort,
                                    timeout=None,
                                )
                            )
                        except Exception:
                            logger.warning("[ExternalKV] pending publish drain failed rid=%s", kv_req_name, exc_info=True)
                    pending_publish_receipts.clear()
                    if not kv_completed:
                        abort_fn = getattr(adapter, "abort_request", None)
                        if callable(abort_fn):
                            try:
                                await _await_uninterruptible(abort_fn(kv_req_name))
                            except Exception:
                                logger.debug("[ExternalKV] abort_request failed rid=%s", kv_req_name, exc_info=True)
                        if (
                            as_prefill
                            and kv_request_id is not None
                            and native_client is not None
                            and hasattr(native_client, "notify_staged_preload_wave_compact_async")
                        ):
                            try:
                                await _await_uninterruptible(
                                    call_native(
                                        native_client.notify_staged_preload_wave_compact_async,
                                        df_native.NativeCompletionPort,
                                        request=int(kv_request_id),
                                        stream_id=int(kv_request_id),
                                        stage_id=0,
                                        total_stages=1,
                                        parameter=str(kv_binding["config"].get("resource") or "kv_cache") if kv_binding else "kv_cache",
                                        revision=str(kv_binding["config"].get("revision") or "default") if kv_binding else "default",
                                        schema=str(kv_binding["config"].get("schema") or "native-paged-v2") if kv_binding else "native-paged-v2",
                                        components=[],
                                        page_ids=[],
                                        commit=False,
                                        abort=True,
                                    )
                                )
                            except Exception:
                                logger.debug("[ExternalKV] staged preload abort notify skipped rid=%s", kv_req_name, exc_info=True)
                    for _pool_name, guard, _group_id, _group_kind in kv_producer_guards:
                        try:
                            await _await_uninterruptible(
                                call_native(
                                    guard.close_async,
                                    df_native.NativeCompletionPort,
                                    cancel=not kv_published,
                                )
                            )
                        except Exception:
                            logger.warning("[ExternalKV] producer guard close failed rid=%s", kv_req_name, exc_info=True)
                    if kv_lease is not None:
                        try:
                            await _await_uninterruptible(
                                call_native(
                                    kv_lease.close_async,
                                    df_native.NativeCompletionPort,
                                )
                            )
                        except Exception:
                            logger.warning("[ExternalKV] lease close failed rid=%s", kv_req_name, exc_info=True)
                    if kv_request_id is not None and native_client is not None:
                        try:
                            await _await_uninterruptible(
                                call_native(
                                    native_client.end_request_named_async,
                                    df_native.NativeCompletionPort,
                                    name=kv_req_name,
                                    session=kv_session,
                                    cancel=not kv_completed,
                                )
                            )
                        except Exception:
                            logger.warning("[ExternalKV] end_request failed rid=%s", kv_req_name, exc_info=True)
                finally:
                    if budget_lease is not None:
                        budget_lease.release()

        async def _adapter_cancel(session_or_request, gc_id=None):
            abort = getattr(adapter, "abort_request", None)
            if not callable(abort):
                return
            if gc_id is not None:
                mapped = active_adapter_rids.get(str(gc_id))
                await abort(str(mapped or gc_id))
                return
            if isinstance(session_or_request, dict):
                rid = session_or_request.get("gc_id") or session_or_request.get("request_id")
                sess = session_or_request.get("session_id")
            else:
                rid = getattr(session_or_request, "gc_id", None) or getattr(session_or_request, "request_id", None)
                sess = getattr(session_or_request, "session_id", None)
                if rid is None and sess is None and isinstance(session_or_request, str):
                    if session_or_request in active_adapter_rids:
                        rid = session_or_request
                    else:
                        sess = session_or_request
            if rid:
                mapped = active_adapter_rids.get(str(rid))
                await abort(str(mapped or rid))
                return
            if sess:
                for active_rid in tuple(active_session_rids.get(str(sess), ())):
                    await abort(active_rid)

        self.generate = _adapter_generate
        self.cancel_generate = _adapter_cancel
        self._prepare_forward_fns()

    def _configure_startup_gc(self, enabled: bool) -> None:
        """Freeze the initialized actor heap before request admission opens.

        This is process-wide and lasts until process exit. New allocations
        continue to participate in normal GC. Do not propagate to SGLang
        workers: each process requires its own performance validation.
        """
        from omni_flow.utils.startup import freeze_startup_heap
        freeze_engine_gc = (getattr(self, "config", None) or {}).get(
            "freeze_engine_gc_on_start", False
        )
        if not isinstance(freeze_engine_gc, bool):
            raise ValueError("freeze_engine_gc_on_start must be a boolean")
        counts = freeze_startup_heap(enabled)
        if counts is not None:
            import gc
            before, after = counts
            self._gc_frozen_by_control = True
            logger.info(
                "[LlmBackend.gc] scope=backend lifetime=process "
                "reason=startup frozen_before=%d frozen_after=%d enabled=%s",
                before, after, gc.isenabled(),
            )
        if freeze_engine_gc:
            engine = getattr(self, "engine", None)
            freeze_fn = getattr(engine, "freeze_gc", None)
            if callable(freeze_fn):
                freeze_fn()
                logger.info("[LlmBackend.gc] scope=engine lifetime=process reason=startup frozen=True")

    def _native_generate_devices(self) -> list[str]:
        """Role-local accelerator devices owned by this LLM engine with tmp pools."""
        if self.server_args is None or self.memory_manager is None:
            return []
        has_pool = getattr(self.memory_manager, "has_local_tmp_pool", None)
        if not callable(has_pool):
            return []
        tp_size = int(getattr(self._engine_adapter, "request_parallel_size", 1) or 1)
        pp_size = int(getattr(self.server_args, "pp_size", 1) or 1)
        local_dp = max(1, len(getattr(self, "_local_dp_routes", ()) or ()))
        world = max(1, tp_size * pp_size * local_dp)
        base_gpu = int(getattr(self.server_args, "base_gpu_id", 0) or 0)
        gpu_step = int(getattr(self.server_args, "gpu_id_step", 1) or 1)
        if gpu_step <= 0:
            gpu_step = 1
        from omni_flow.compute_flow.utils.device import default_accelerator_type
        accel = default_accelerator_type() or "cuda"
        devices = []
        for rank in range(world):
            candidate = f"{accel}:{base_gpu + rank * gpu_step}"
            if has_pool(candidate):
                devices.append(candidate)
        return devices

    def _native_generate_device(self) -> str:
        raw = self.config.get("forward_input_device", "cpu")
        if raw is None or raw == "cpu":
            env_raw = os.environ.get("OMNI_FLOW_LLM_NATIVE_INPUT_DEVICE")
            if env_raw:
                raw = env_raw
        if raw is None or raw == "cpu":
            return "cpu"
        if not isinstance(raw, str):
            raise ValueError(f"unsupported forward_input_device: {raw!r}")
        text = raw.strip().lower()
        if text == "cpu":
            return "cpu"
        if text == "auto":
            tp_size = int(getattr(self._engine_adapter, "request_parallel_size", 1) or 1)
            pp_size = int(getattr(self.server_args, "pp_size", 1) or 1)
            base_gpu = int(getattr(self.server_args, "base_gpu_id", 0) or 0)
            from omni_flow.compute_flow.utils.device import default_accelerator_type
            accel = default_accelerator_type() or "cuda"
            candidate = f"{accel}:{base_gpu}"
            if (
                tp_size == 1
                and pp_size == 1
                and int(self._request_io_parallel_size) == 1
                and self.memory_manager.has_local_tmp_pool(candidate)
            ):
                return candidate
            accel_devices = self._native_generate_devices()
            if len(accel_devices) > 1:
                return accel_devices[0]
            return "cpu"
        if text in ("cuda", "npu"):
            tp_size = int(getattr(self._engine_adapter, "request_parallel_size", 1) or 1)
            if tp_size != 1:
                raise ValueError(
                    f"forward_input_device={text!r} requires tp_size == 1 or an explicit '{text}:N' device"
                )
            base_gpu = int(getattr(self.server_args, "base_gpu_id", 0) or 0)
            return f"{text}:{base_gpu}"
        if text.startswith(("cuda:", "npu:")):
            prefix, ordinal = text.split(":", 1)
            if not ordinal.isdigit():
                raise ValueError(f"invalid forward_input_device: {raw!r}")
            return f"{prefix}:{int(ordinal)}"
        raise ValueError(f"unsupported forward_input_device: {raw!r}")

    def _validate_server_args(self) -> None:
        """Hook: validate model-specific launch constraints before Engine start."""
        return None


    def _post_engine_init(self) -> None:
        """Hook: model-specific setup after the Engine is constructed.
        Default: no-op."""
        return None


    async def _stop_backend_before_infrastructure(self) -> None:
        """Stop SGLang and KV lanes at Role's post-request drain boundary.

        Active control-flow engines must cancel/join generate first: that path
        signals a blocked MM allocation through native asynchronous control.
        The generic Role shutdown joins request cleanup before infrastructure.
        Conversely, MemoryManager/HTTP infrastructure must remain alive until
        both lanes have joined.  Role invokes this hook at exactly that middle
        boundary for synchronous and asynchronous shutdown alike.
        """

        if hasattr(self, 'engine') and self.engine is not None:
            provider = getattr(getattr(self, "memory_manager", None), "_sequence_provider", None)
            state = getattr(provider, "_state", None) if provider is not None else None
            sessions = getattr(state, "compute_sessions", None) if state is not None else None
            try:
                if sessions is not None:
                    import omni_flow_data_flow_v2_native as native
                    from omni_flow.utils.native_runtime.asyncio import call_native_owned
                    await call_native_owned(sessions.close_async, native.NativeCompletionPort)
            finally:
                await self._engine_adapter.close()

    def stop(self):
        """Drain graph calls, then stop SGLang/KV workers and infrastructure."""

        shutdown = getattr(self, "_shutdown", None)
        if shutdown is not None and shutdown.status == "stopped":
            return
        if not getattr(self, "_started", False):
            # Construction can create SGLang/KV resources before Role.start().
            # Preserve the historical ability to clean up that partial state.
            adapter = getattr(self, "_engine_adapter", None)
            if adapter is not None:
                self._engine_adapter = None
                adapter.shutdown_startup()
            return
        super().stop()

    async def stop_async(self) -> None:
        """Async counterpart of :meth:`stop`, including partial construction.

        Role.stop_async() intentionally returns immediately when Role.start()
        never completed.  LlmBackend is different: model-engine and KV
        executor construction precedes that lifecycle flag, so startup failure
        can leave real processes/threads behind even though ``_started`` is
        false.  Mirror the synchronous partial-state fallback here; once the
        role is started, delegate to Role so active graph calls are drained
        before this backend's shutdown hook runs.
        """

        shutdown = getattr(self, "_shutdown", None)
        if shutdown is not None and shutdown.status == "stopped":
            return
        if not getattr(self, "_started", False):
            adapter = getattr(self, "_engine_adapter", None)
            if adapter is not None:
                self._engine_adapter = None
                if getattr(adapter, "engine", None) is not None:
                    await adapter.close()
            return
        await super().stop_async()

    @property
    def kv_page_size(self) -> int:
        """Resolved engine geometry, independent of immutable operator input."""
        adapter = getattr(self, "_engine_adapter", None)
        size = getattr(adapter, "page_size", None)
        if size is None:
            size = self.server_args.page_size
        if type(size) is not int or size <= 0:
            raise ValueError("engine did not resolve a positive KV page size")
        return size

    def _get_kv_page_count_for_storage(self) -> int:
        """Read capacity from the immutable native model registration."""
        kind = getattr(getattr(self, "_engine_adapter", None), "capacity_resource_kind", None)
        options = {} if kind is None else {"resource_kind": kind}
        return self.memory_manager.model_page_count("kv_cache", **options)

    def __init_storage(self):
        """Continuation of __init__: allocate MemoryManager storage pools."""
        configure_projection = getattr(self.memory_manager, 'configure_sequence_resource_projection', None)
        if callable(configure_projection):
            from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
            configure_projection(KvResourceProjection)
        if self._has_kv_cache:
            self.page_count = self._get_kv_page_count_for_storage()
        else:
            fallback_fn = getattr(getattr(self, "_engine_adapter", None), "fallback_total_tokens", None)
            if callable(fallback_fn):
                total_tokens = int(fallback_fn(self.server_args, self.model_config))
            else:
                total_tokens = int(getattr(self.server_args, "max_total_tokens", 0) or 0)
                if total_tokens <= 0:
                    total_tokens = int(
                        self.model_config.get(
                            "max_position_embeddings", DEFAULT_MAX_POSITION_EMBEDDINGS
                        )
                    )
            self.page_count = max(
                1, math.ceil(total_tokens / self.kv_page_size)
            )
        # Registered token pages define capacity. Query-context parallelism can
        # replicate the entire KV token axis (e.g. zigzag prefill); its compute
        # degree must not multiply physical capacity. Sharded token geometries
        # require an explicit native sequence mapping, not a CP-size heuristic.
        self.kv_capacity_tokens = int(self.page_count) * self.kv_page_size
        self._dp_token_budget = None
        self._dp_token_load_service = None
        if not self._has_kv_cache:
            from omni_flow.compute_flow.llm.dp_token_budget import DpTokenBudget
            dp_size = max(1, int(getattr(getattr(self, "_engine_adapter", None), "data_parallel_size", 1) or 1))
            self._dp_token_budget = DpTokenBudget.uniform(dp_size, self.kv_capacity_tokens)
            admission = getattr(self, "_native_generate_admission", None)
            configure = getattr(admission, "configure_dp_token_budget", None)
            if callable(configure):
                self._dp_token_load_service = configure(dp_size, self.kv_capacity_tokens)
                if (
                    isinstance(getattr(self, "server_register", None), _control_native().NativeServiceRegistry)
                    and self._dp_token_load_service is not None
                ):
                    self.server_register.bind_load_source(
                        self._admission,
                        self._dp_token_load_service,
                        (self.config or {}).get("load_reporting"),
                        getattr(self, "_interface_loadbalance", None),
                    )
        # History is CPU-backed and has a different pressure model from GPU
        # KV.  In particular, realtime sessions replace a dirty tail page on
        # every frame; the old immutable versions remain cache candidates
        self.history_capacity_tokens = 0

    def _add_http_route_path(self, http_server):
        # Profiler setup/flush can block for seconds and interacts with the
        # tokenizer manager's role loop.  Keep it off the ZMQ IO loop so
        # heartbeat, status, and unrelated control requests remain responsive.
        http_server.register_route('/profiler/control', self._handle_profiler_control, run_in_worker=True)
        http_server.register_route(
            '/start_profile', self.start_profile, run_in_worker=True,
        )
        http_server.register_route(
            '/stop_profile', self.stop_profile, run_in_worker=True,
        )
        http_server.register_route(
            '/freeze_gc', self.freeze_gc, run_in_worker=True,
        )

    async def freeze_gc(self, request) -> dict:
        """Freeze this drained backend's long-lived heap until process exit.

        ``gc.unfreeze()`` is deliberately not attempted during Role shutdown:
        CPython can only thaw the whole permanent generation, including objects
        frozen by another library before this control action.  The actor process
        boundary is therefore the ownership and cleanup boundary.
        """
        from omni_flow.control_flow.sdk.timeline_collector import _process_identity
        process = _process_identity()
        body = await self._request_body(request)
        body = body if isinstance(body, dict) else {}
        if body.get('scope') != 'backend':
            return {'success': False, 'error': 'invalid_scope',
                    'process': process}
        if body.get('expected_process_id') != process['process_id']:
            return {'success': False, 'error': 'actor_identity_mismatch',
                    'process': process}
        with self._active_lock:
            active = self.running_limiter.active_request_count
            active += len(self._active_graph_calls) + len(self._active_handles)
            if active:
                return {
                    'success': False,
                    'error': 'requests_active',
                    'active_requests': active,
                    'process': process,
                }
            if getattr(self, '_gc_frozen_by_control', False):
                import gc
                return {
                    'success': True,
                    'status': 'already_frozen',
                    'scope': 'backend',
                    'process': process,
                    'lifetime': 'process',
                    'frozen_count': gc.get_freeze_count(),
                }
            import gc
            import psutil
            before_rss = psutil.Process().memory_info().rss
            before_frozen = gc.get_freeze_count()
            # The observed long gen2 scan was in the backend process. Hold
            # role admission across this synchronous control operation; no
            # request can start after the idle check and before the freeze.
            gc.freeze()
            after_rss = psutil.Process().memory_info().rss
            self._gc_frozen_by_control = True
            return {
                'success': True,
                'status': 'frozen',
                'scope': 'backend',
                'process': process,
                'lifetime': 'process',
                'gc_enabled': gc.isenabled(),
                'gc_threshold': list(gc.get_threshold()),
                'rss_before_bytes': before_rss,
                'rss_after_bytes': after_rss,
                'frozen_before': before_frozen,
                'frozen_after': gc.get_freeze_count(),
                'preexisting_frozen_objects': before_frozen > 0,
            }

    async def _profiler_backend_control(self, body):
        """Also profile the SGLang scheduler subprocesses, not just this Role."""
        from types import SimpleNamespace
        session = body['session']
        active = getattr(self, '_native_backend_profiler_session', None)
        if body['action'] == 'start':
            if active == session:
                return
            if active is not None:
                raise RuntimeError('stop the previous backend profiler session first')
            async def options():
                return {**body, 'with_stack': False, 'record_shapes': False,
                        'profile_prefix': session + '-' + self.instance_id.replace('/', '_').replace(':', '_')}
            self._native_backend_profiler_session = session
            try:
                await self.start_profile(SimpleNamespace(json=options))
            except Exception:
                try:
                    await self.stop_profile(None)
                except Exception:
                    logger.exception("failed to stop backend profiler after start error")
                finally:
                    self._native_backend_profiler_session = None
                raise
        elif body['action'] == 'stop' and active == session:
            await self.stop_profile(None)
            self._native_backend_profiler_session = None

    async def start_profile(self, request) -> dict:
        """Start profiling."""
        try:
            body = await self._request_body(request)
        except Exception:
            body = {}
        body = body if isinstance(body, dict) else {}
        from omni_flow.control_flow.sdk.timeline_collector import _process_identity
        await self._engine_adapter.start_profile(
            output_dir=body.get("output_dir"),
            start_step=body.get("start_step"),
            num_steps=body.get("num_steps"),
            activities=body.get("activities"),
            with_stack=body.get("with_stack"),
            record_shapes=body.get("record_shapes"),
            profile_by_stage=bool(body.get("profile_by_stage", False)),
            merge_profiles=bool(body.get("merge_profiles", False)),
            profile_prefix=body.get("profile_prefix"),
            profile_stages=body.get("profile_stages"),
        )
        return {
                'success': True,
                'status': 'start_profile',
                'process': _process_identity(),
                'timestamp': datetime.now().isoformat(),
            }
    async def stop_profile(self, request) -> dict:
        """Stop profiling."""
        from omni_flow.control_flow.sdk.timeline_collector import _process_identity
        await self._engine_adapter.stop_profile()
        return {
                'success': True,
                'status': 'stop_profile',
                'process': _process_identity(),
                'timestamp': datetime.now().isoformat(),
            }


    @property
    def _request_io_parallel_size(self):
        return getattr(self._engine_adapter, 'request_io_parallel_size',
                       self._engine_adapter.request_parallel_size)

    def _output_field_producers(self, names):
        declaration = getattr(self._engine_adapter, 'output_field_producers', None)
        return None if declaration is None else declaration(tuple(names))


    def _native_auxiliary_output_fields(self, *, engine_kwargs):
        """Startup projection of declared scheduler outputs into native schemas."""
        fields = []
        if engine_kwargs.get("return_hidden_states"):
            dtype, width = self._engine_hidden_output_layout
            fields.append(("hidden_states", dtype, (width,)))
        if engine_kwargs.get("return_routed_experts"):
            config = self._runtime_model_config.hf_text_config
            fields.append(("routed_experts", torch.int32,
                           (config.num_hidden_layers, config.num_experts_per_tok)))
        return fields

    def _request_global_dp_rank(self, meta):
        """Translate the role-local admission index for every engine resource consumer."""
        routes = self._local_dp_routes
        local_dp = meta.dp_room
        if local_dp is None and len(routes) == 1:
            local_dp = 0
        if type(local_dp) is not int or not 0 <= local_dp < len(routes):
            raise ValueError("request DP index is not served by this node")
        return routes[local_dp] if self._engine_adapter.data_parallel_size > 1 else None

    def _check_backend_health(self):
        tracker = self._get_health_tracker()
        adapter = getattr(self, "_engine_adapter", None)
        external_fatal = None
        if adapter is not None:
            health_detail = getattr(adapter, "health_detail", None)
            if callable(health_detail):
                healthy, detail = health_detail()
                if not healthy:
                    external_fatal = detail or "LLM engine unhealthy"
            else:
                is_healthy = getattr(adapter, "is_healthy", None)
                if callable(is_healthy) and not is_healthy():
                    external_fatal = "LLM engine unhealthy"
            last_ts_fn = getattr(adapter, "last_progress_timestamp", None)
            if callable(last_ts_fn):
                stamp = last_ts_fn()
                previous = getattr(self, "_last_engine_progress_ts", None)
                if stamp is not None and (previous is None or stamp > previous):
                    self._last_engine_progress_ts = stamp
                    tracker.record_progress()
        self._observe_runtime_progress(tracker)
        running = int(getattr(getattr(self, "_admission", None), "active_request_count", 0) or 0)
        return tracker.evaluate(external_active=running, external_fatal=external_fatal).to_dict()


# Source compatibility for existing model subclasses and serialized imports.
SglangBackend = LlmBackend
SglangBackendException = LlmBackendException
