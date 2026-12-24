"""Shared startup and serving adapter bases for LLM backends (SGLang, TokenSpeed).

Centralizes engine-agnostic configuration validation, rendezvous wiring,
resource-group geometry projection, sparse-state planning, and serving metadata
so each concrete backend implements only its engine-specific bridge.

Importing this module does NOT import SGLang, TokenSpeed, or native extensions.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def canonicalize_backend_param_keys(backend_params: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize CLI hyphens to underscores and reject conflicting spellings."""
    normalized: Dict[str, Any] = {}
    for key, value in backend_params.items():
        canonical = key.replace("-", "_")
        if canonical in normalized and normalized[canonical] != value:
            raise ValueError(f"conflicting backend parameter spellings for {canonical}")
        normalized[canonical] = value
    return normalized


def apply_replica_dist_init_addr(
    backend_params: Dict[str, Any],
    *,
    master_addr: Optional[str],
    master_port: Optional[int],
) -> None:
    """Bind every node of an embedded engine to its launch-owned replica port."""
    if not master_addr or master_port is None:
        return
    port = int(master_port)
    if not 1 <= port <= 65535:
        raise ValueError(f"invalid replica master_port: {port}")
    backend_params["dist_init_addr"] = f"{master_addr}:{port}"


def validate_and_apply_launch_placement(
    backend_params: Dict[str, Any],
    *,
    master_addr: Optional[str],
    master_port: Optional[int],
    node_rank: Optional[int] = None,
    node_world_size: Optional[int] = None,
) -> None:
    """Validate flat launch topology and bind rendezvous address."""
    if node_world_size is not None:
        if (
            type(node_world_size) is not int
            or node_world_size < 1
            or type(node_rank) is not int
            or not 0 <= node_rank < node_world_size
        ):
            raise ValueError("engine launch requires valid node rank and world size")
        if "multinode_params" in backend_params:
            raise ValueError("launch-owned engines require flat topology parameters")
        configured = backend_params.get("nnodes", node_world_size)
        if isinstance(configured, str):
            try:
                configured = int(configured)
            except ValueError as error:
                raise ValueError("engine nnodes must be an integer") from error
        if type(configured) is not int or configured != node_world_size:
            raise ValueError("engine nnodes differs from allocated node count")
        backend_params["nnodes"] = configured
        if node_world_size > 1 and (not master_addr or master_port is None):
            raise ValueError("multi-node engine requires launch-owned rendezvous")
        backend_params["node_rank"] = node_rank
    apply_replica_dist_init_addr(
        backend_params, master_addr=master_addr, master_port=master_port
    )


def load_model_config_json(
    model_path: str,
    *,
    config_file: Optional[str] = None,
    override_args: Any = None,
) -> Dict[str, Any]:
    """Read checkpoint config JSON (supporting custom config file & overrides)."""
    config_name = config_file or "config.json"
    config_path = Path(config_name)
    if not config_path.is_absolute():
        config_path = Path(model_path) / config_path
    with config_path.open("r", encoding="utf-8") as fh:
        model_config = json.load(fh)
    if override_args:
        if isinstance(override_args, str):
            override_args = json.loads(override_args)
        if isinstance(override_args, dict):
            model_config.update(override_args)
    return model_config


def extract_resource_group_geometry(groups: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Validate and project MM resource-group tensor layouts for native policies."""
    geometry: List[Dict[str, Any]] = []
    for group in groups:
        tensors = [item["layout"]["tensor"] for item in group["components"]]
        sizes = {item["page_size"] for item in tensors}
        if len(sizes) != 1:
            raise ValueError("resource group has inconsistent logical slot units")
        size = next(iter(sizes))
        if type(size) is not int or size <= 0:
            raise ValueError("resource group page size must be positive")
        windows = {item.get("sliding_window") for item in tensors}
        window = None
        if group["kind"] == "window_pages":
            if len(windows) != 1:
                raise ValueError("resource group has inconsistent windows")
            window = next(iter(windows))
            if type(window) is not int or window <= 0:
                raise ValueError("resource group requires its actual window")
        geometry.append(
            dict(
                group_id=group["group_id"],
                kind=group["kind"],
                page_size=size,
                sliding_window=window,
            )
        )
    return geometry


class BaseEngineStartup:
    """Common startup helpers shared by concrete ``LlmEngineStartup`` backends."""

    supports_held_writers: bool = True

    @staticmethod
    def configure_request_cache(
        server_args: Any,
        *,
        enable_request_cache: bool,
        enable_external_kv: bool,
        request_cache_config_json: str,
        skip_tokenizer_init: bool = True,
    ) -> None:
        server_args.enable_request_cache = 1 if enable_request_cache else 0
        server_args.enable_omni_kv_cache = bool(enable_external_kv)
        server_args.request_cache_config = request_cache_config_json
        server_args.skip_tokenizer_init = bool(skip_tokenizer_init)

    @staticmethod
    def tokenizer_source_params(server_args: Any) -> Dict[str, Any]:
        return {
            "tokenizer_path": getattr(server_args, "tokenizer_path", None)
            or getattr(server_args, "model_path", None),
            "tokenizer_mode": getattr(server_args, "tokenizer_mode", "auto"),
            "trust_remote_code": bool(getattr(server_args, "trust_remote_code", False)),
            "tokenizer_revision": getattr(server_args, "tokenizer_revision", None),
            "revision": getattr(server_args, "revision", None),
        }

    @staticmethod
    def pipeline_parallel_size(server_args: Any) -> int:
        return int(getattr(server_args, "pp_size", 1) or 1)


class BaseEngineAdapter:
    """Common serving adapter logic shared across SGLang and TokenSpeed."""

    grouped_native_handoff: bool = False
    native_embedding_fence: bool = True
    capacity_resource_kind: str = "token_pages"

    @staticmethod
    def select_prefix(prefix_len: int) -> int:
        return prefix_len

    def _resolved_server_args(self) -> Any:
        return getattr(self, "server_args", None) or getattr(
            getattr(self, "engine", None), "server_args", None
        )

    def serving_participants(self) -> List[Dict[str, Any]]:
        return [
            dict(participant=row["participant"], owner=row["owner"])
            for row in self._serving_descriptors()
        ]

    def serving_bundle_keys(self):
        from omni_flow.compute_flow.llm.serving import serving_bundle_keys
        return serving_bundle_keys(self._serving_descriptors())

    def is_healthy(self) -> bool:
        return self.health_detail()[0]

    @staticmethod
    def fallback_total_tokens(server_args: Any, model_config: Dict[str, Any]) -> int:
        total = int(getattr(server_args, "max_total_tokens", 0) or 0)
        if total <= 0:
            total = int(model_config.get("max_position_embeddings", 128 * 1024))
        return total

    def sparse_state_plan(
        self,
        raw_model_config: Any,
        *,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        from omni_flow.compute_flow.llm.sparse_state import derive_sparse_state_plan

        merged = dict(overrides or {})
        server_args = self._resolved_server_args()
        track_interval = getattr(server_args, "mamba_track_interval", None)
        if track_interval and "mamba_track_interval" not in merged:
            merged["mamba_track_interval"] = int(track_interval)
        return derive_sparse_state_plan(
            raw_model_config,
            page_size=self.page_size,
            overrides=merged,
        ).to_dict()


__all__ = [
    "BaseEngineAdapter",
    "BaseEngineStartup",
    "apply_replica_dist_init_addr",
    "canonicalize_backend_param_keys",
    "extract_resource_group_geometry",
    "load_model_config_json",
    "validate_and_apply_launch_placement",
]
