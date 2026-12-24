"""OmniFlow-owned DataFlow V2 KV/state pool geometry and capacity negotiation binding.

Consumes readonly ``TokenPoolGeometry`` / ``CapacityProfile`` DTOs produced by
SGLang's thin ``sglang.srt.integration`` boundary so DataFlow V2 resource-group,
slot-group, page-stripe, and padding-view bookkeeping lives inside OmniFlow.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def _remember_pool_fields(cache: Any, pool: Any, fields: List[str]) -> None:
    if not hasattr(cache, "_native_pool_fields"):
        cache._native_pool_fields = []
    cache._native_pool_fields.append((pool, tuple(fields)))


def _remember_padding_view(cache: Any, group_id: str, tensor: Any) -> None:
    if not hasattr(cache, "_native_padding_views"):
        cache._native_padding_views = []
    cache._native_padding_views.append((group_id, tensor))


def bind_token_pool_geometry(cache: Any, pool: Any, geometry: Any) -> Dict[str, List[Any]]:
    """Map a readonly ``TokenPoolGeometry`` descriptor onto DataFlow V2 MM grants."""
    sliding_window = geometry.sliding_window
    is_window = sliding_window is not None
    page_stripe = None if geometry.dcp_replicated else getattr(cache, "kv_page_stripe", None)
    dcp_width = 1 if page_stripe is None else int(page_stripe["stride"])
    logical_page = int(geometry.page_size)
    physical_storage_page = int(geometry.page_size)
    if geometry.size % physical_storage_page:
        raise ValueError(
            f"external KV capacity ({geometry.size}) must contain whole storage pages ({physical_storage_page})"
        )
    pages = geometry.size // physical_storage_page
    physical_rows = geometry.size + physical_storage_page
    base_group_id = "full" if not is_window else f"window:{sliding_window}"
    kind = "window_pages" if is_window else "token_pages"
    project_group = getattr(cache, "resource_group_id", None)
    projected_group_id = (
        project_group(base_group_id, kind) if callable(project_group) else base_group_id
    )
    slot_group = base_group_id if geometry.has_explicit_subpool else None

    buffers: Dict[str, List[Any]] = {}
    for name, width in geometry.fields:
        values = []
        for layer in geometry.layers:
            tensor, actual_pages = cache.alloc_global_params(
                "kv_cache",
                [name],
                [layer],
                pages,
                logical_page,
                list(geometry.heads),
                (width,),
                geometry.dtype,
                geometry.device,
                first_n_token_for_dummy_output=logical_page,
                sliding_window_size=sliding_window,
                reuse=True,
                resource_group=dict(same_slots=True, group_id=base_group_id, kind=kind),
                slot_group=slot_group,
                **({} if page_stripe is None else {"page_stripe": page_stripe}),
            )
            if actual_pages != pages:
                raise RuntimeError("external KV capacity differs from startup negotiation")
            tensor = tensor.view(physical_rows, len(geometry.heads), width)
            pool.external_resource_group = projected_group_id
            _remember_padding_view(cache, projected_group_id, tensor)
            if is_window:
                if page_stripe is not None:
                    raise ValueError("window checkpoint requires an explicit unsharded token plane")
                if not hasattr(cache, "_native_window_checkpoint_views"):
                    cache._native_window_checkpoint_views = {}
                key = f"window.{sliding_window}.layer.{layer}.{name}"
                if key in cache._native_window_checkpoint_views:
                    raise ValueError("duplicate window checkpoint plane")
                window_group = getattr(cache, "attn_tp_group", None)
                stripe_info = getattr(cache, "kv_page_stripe", None)
                window_dcp_width = int(stripe_info["stride"]) if stripe_info is not None else 1
                effective_head_world = (
                    1
                    if window_group is None
                    else max(1, window_group.world_size // window_dcp_width)
                )
                replicated = (window_dcp_width > 1) or (
                    effective_head_world > geometry.total_kv_heads
                )
                cache._native_window_checkpoint_views[key] = dict(
                    tensor=tensor,
                    window=sliding_window,
                    page_size=logical_page,
                    group=projected_group_id,
                    heads=list(geometry.heads),
                    total_heads=geometry.total_kv_heads,
                    replicated=replicated,
                )
            values.append(tensor)
        buffers[name] = values

    pool.external_physical_token_capacity = physical_rows
    pool.external_physical_page_size = physical_storage_page
    pool.external_reserved_tokens = physical_storage_page
    pool.external_logical_page_size = logical_page
    pool.external_index_token_capacity = (pages + 1) * logical_page * dcp_width
    pool.external_reserved_index_tokens = logical_page * dcp_width
    _remember_pool_fields(cache, pool, [name for name, _ in geometry.fields])
    return buffers


def prepare_capacity_profile(cache: Any, profile: Any) -> Optional[int]:
    """Resolve finalized MM KV capacity and restored state-slot overrides from a readonly profile."""
    storage_page = int(profile.page_size)
    negotiation_rank = getattr(cache, "_request_rank", profile.tp_rank)
    negotiation_width = getattr(cache, "tp_size", profile.tp_size)
    reconcile_bounds: Dict[str, Any] = {}
    if profile.max_total_tokens is not None and storage_page > 0:
        reconcile_bounds["max_token_slots"] = int(profile.max_total_tokens) // storage_page
    reconcile_bounds["has_state_slots"] = bool(profile.has_mamba_config)
    if profile.has_mamba_config and profile.configured_max_mamba_cache_size is not None and profile.attn_dp_size:
        reconcile_bounds["expected_state_slots"] = (
            int(profile.configured_max_mamba_cache_size) // int(profile.attn_dp_size)
        )
    try:
        pages = cache.finalized_global_params_page_count(
            name="kv_cache",
            page_size=storage_page,
            device=profile.device,
            rank=negotiation_rank,
            tp_size=negotiation_width,
            **reconcile_bounds,
        )
    except TypeError:
        pages = cache.finalized_global_params_page_count(
            name="kv_cache",
            page_size=storage_page,
            device=profile.device,
            rank=negotiation_rank,
            tp_size=negotiation_width,
        )
    if pages is None:
        return None
    if isinstance(pages, bool) or not isinstance(pages, int) or pages <= 0:
        raise RuntimeError("finalized shared KV page count must be positive")
    tokens = pages * storage_page
    if profile.max_total_tokens is not None and tokens > profile.max_total_tokens:
        raise RuntimeError("finalized shared KV capacity exceeds configured token limit")
    project = getattr(cache, "restored_global_params_resource_capacities", None)
    if project is not None:
        groups = project(name="kv_cache", device=profile.device)
        state_capacities = {
            item["slots"] for item in groups if item["kind"] == "state_slots"
        }
        if state_capacities:
            if len(state_capacities) != 1 or not profile.has_mamba_config:
                raise RuntimeError(
                    "sealed linear state geometry differs from the requested engine"
                )
            slots = state_capacities.pop()
            if (
                profile.configured_max_mamba_cache_size is not None
                and profile.configured_max_mamba_cache_size // profile.attn_dp_size != slots
            ):
                raise RuntimeError(
                    "sealed linear state capacity differs from configured max_mamba_cache_size"
                )
            if callable(profile.restore_state_slots):
                profile.restore_state_slots(slots)
    return tokens


def negotiate_capacity_profile(cache: Any, profile: Any) -> int:
    """Negotiate shared MM page count for one participant from a readonly ``CapacityProfile``."""
    storage_page = int(profile.page_size)
    proposed = int(profile.proposed_tokens) // storage_page
    if proposed <= 0:
        raise RuntimeError("post-load memory cannot fit one shared KV page")
    participant_id = (
        f"pp{profile.pp_rank}_tp{profile.tp_rank}"
        if profile.pp_size > 1
        else f"tp{profile.tp_rank}"
    )
    pages = cache.negotiate_global_params_page_count(
        name="kv_cache",
        page_size=storage_page,
        device=profile.device,
        proposed_page_count=proposed,
        participant_id=participant_id,
    )
    if isinstance(pages, bool) or not isinstance(pages, int) or not 0 < pages <= proposed:
        raise RuntimeError("shared KV page count exceeds the locally safe proposal")
    return pages * storage_page
