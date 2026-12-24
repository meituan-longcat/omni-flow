"""Shared LLM engine startup and runtime adapter protocols.

All LLM serving backends (SGLang, TokenSpeed, ...) implement these interfaces
so ``LlmBackend`` remains engine-agnostic while keeping Data Flow MM as the
single resource and lifecycle authority.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Protocol, Sequence, Tuple, runtime_checkable


@runtime_checkable
class LlmEngineStartup(Protocol):
    """Startup-only engine configuration, validation and construction boundary."""

    name: str
    supports_held_writers: bool
    parse_cache_name_dtype_dim: Callable[[Sequence[Any]], Any]

    def prepare_backend_params(
        self,
        backend_params: Dict[str, Any],
        *,
        master_addr: Optional[str],
        master_port: Optional[int],
        node_rank: Optional[int] = None,
        node_world_size: Optional[int] = None,
    ) -> None: ...

    def build_configuration(
        self, backend_params: Dict[str, Any]
    ) -> Tuple[Any, Dict[str, Any]]: ...

    def routing_parallel_size(self, server_args: Any) -> int: ...

    def local_dp_ranks(self, server_args: Any) -> Tuple[int, ...]: ...

    def model_metadata(
        self, server_args: Any, raw_model_config: Dict[str, Any]
    ) -> Tuple[Any, int, str]: ...

    def configure_request_cache(
        self,
        server_args: Any,
        *,
        enable_request_cache: bool,
        enable_external_kv: bool,
        request_cache_config_json: str,
        skip_tokenizer_init: bool = True,
    ) -> None: ...

    def tokenizer_source_params(self, server_args: Any) -> Dict[str, Any]: ...

    def supports_forward_only_hidden_states(self, server_args: Any) -> bool: ...

    def pipeline_parallel_size(self, server_args: Any) -> int: ...

    def bind_resources(
        self, server_args: Any, memory_manager: Any, *, has_kv: bool
    ) -> None: ...

    def validate_configuration(self, server_args: Any) -> None: ...

    def create_engine(
        self,
        server_args: Any,
        *,
        generate_admission: Any = None,
        generate_capacity: Optional[int] = None,
    ) -> "LlmEngineAdapter": ...


@runtime_checkable
class LlmEngineAdapter(Protocol):
    """Serving-time engine adapter bound to an already-started engine."""

    name: str
    engine: Any
    page_size: int
    grouped_native_handoff: bool
    native_embedding_fence: bool
    capacity_resource_kind: str

    @property
    def data_parallel_size(self) -> int: ...

    @property
    def request_parallel_size(self) -> int: ...

    @property
    def kv_content_lookahead(self) -> int: ...

    def fallback_total_tokens(self, server_args: Any, model_config: Dict[str, Any]) -> int: ...

    def serving_participants(self) -> list[dict[str, Any]]: ...

    def kv_replica_participants(self, dp_rank: Optional[int] = None) -> Optional[Tuple[int, ...]]: ...

    def serving_bundle_keys(self) -> Any: ...

    def native_resource_policy(self, groups: Any) -> Dict[str, Any]: ...

    def sparse_state_plan(
        self,
        raw_model_config: Any,
        *,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]: ...

    def native_generate_services(
        self,
        *,
        client: Any,
        provider: Any,
        registry: Any,
        publications: Any,
        resources: Any,
        config_json: str,
        replicas: Any = None,
        prompt_hook: Any = None,
        business_hook: Any = None,
        companion_hook: Any = None,
    ) -> Tuple[Any, Any, Any]: ...

    def is_healthy(self) -> bool: ...

    def health_detail(self) -> Tuple[bool, str]: ...

    def last_progress_timestamp(self) -> Optional[float]: ...

    async def start_profile(self, **kwargs: Any) -> None: ...

    async def stop_profile(self) -> None: ...

    async def close(self) -> None: ...

    def shutdown_startup(self) -> None: ...
