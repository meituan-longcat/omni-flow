"""Shared distributed hybrid (Full / SWA / Linear) parallel domain & packed-state planner.

Engine-agnostic shared Compute Flow abstraction for SGLang backends:
  - Derives per-component parallel domains (`full_attention`, `linear_state`,
    `sliding_window`) from generic runtime topology attributes (TP, attn_tp,
    CP/DCP, CP-TP group sharing, PP stage/size);
  - Aligns SWA / Linear checkpoint strides and publish-owner deduplication to
    Full-Attention logical page size (`compute_page_size`) entirely within
    Compute Flow while Data Flow manages uniform `L1Block(P)` pages only;
  - Builds Data Flow `PackedContainerManifest` descriptors and compiles generic
    same-topology fast-path / canonical-merge / TP-reshard plans via Rust.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class DistributedParallelTopology:
    """Engine-agnostic distributed coordinates for one worker rank."""

    tp_size: int = 1
    tp_rank: int = 0
    attn_tp_size: int = 1
    attn_tp_rank: int = 0
    attn_cp_size: int = 1
    attn_cp_rank: int = 0
    attn_dcp_size: int = 1
    attn_dcp_rank: int = 0
    pp_size: int = 1
    pp_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    enable_cp_tp_group_sharing: bool = False
    attn_head_tp_size: Optional[int] = None
    attn_head_tp_rank: Optional[int] = None
    linear_tp_size: Optional[int] = None
    linear_tp_rank: Optional[int] = None
    kvp_replica_size: int = 1
    kvp_replica_rank: int = 0

    def effective_attn_head_tp_size(self) -> int:
        return int(self.attn_head_tp_size) if self.attn_head_tp_size is not None else int(self.attn_tp_size)

    def effective_attn_head_tp_rank(self) -> int:
        if self.attn_head_tp_rank is not None:
            return int(self.attn_head_tp_rank)
        head_size = self.effective_attn_head_tp_size()
        return 0 if head_size <= 1 else int(self.attn_tp_rank) % head_size

    def effective_linear_tp_size(self) -> int:
        if self.linear_tp_size is not None:
            return int(self.linear_tp_size)
        return int(self.tp_size) if self.enable_cp_tp_group_sharing else int(self.attn_tp_size)

    def effective_linear_tp_rank(self) -> int:
        if self.linear_tp_rank is not None:
            return int(self.linear_tp_rank)
        return int(self.tp_rank) if self.enable_cp_tp_group_sharing else int(self.attn_tp_rank)

    def validate(self) -> None:
        for name, size, rank in (
            ("tp", self.tp_size, self.tp_rank),
            ("attn_tp", self.attn_tp_size, self.attn_tp_rank),
            ("attn_cp", self.attn_cp_size, self.attn_cp_rank),
            ("attn_dcp", self.attn_dcp_size, self.attn_dcp_rank),
            ("pp", self.pp_size, self.pp_rank),
            ("dp", self.dp_size, self.dp_rank),
            ("kvp_replica", self.kvp_replica_size, self.kvp_replica_rank),
        ):
            if size <= 0 or not 0 <= rank < size:
                raise ValueError(f"invalid {name} coordinates: rank={rank}, size={size}")
        if self.attn_head_tp_size is not None:
            head_rank = self.effective_attn_head_tp_rank()
            if self.attn_head_tp_size <= 0 or not 0 <= head_rank < self.attn_head_tp_size:
                raise ValueError(f"invalid attn_head_tp coordinates: rank={head_rank}, size={self.attn_head_tp_size}")
        if self.linear_tp_size is not None:
            lin_rank = self.effective_linear_tp_rank()
            if self.linear_tp_size <= 0 or not 0 <= lin_rank < self.linear_tp_size:
                raise ValueError(f"invalid linear_tp coordinates: rank={lin_rank}, size={self.linear_tp_size}")

    def to_parallel_strategy(
        self,
        *,
        num_kv_heads: Optional[int] = None,
        linear_num_heads: Optional[int] = None,
        config: Optional[Mapping[str, Any]] = None,
        token_interleave_size: int = 1,
    ) -> Dict[str, Any]:
        """Export explicit Data Flow ``ModelParallelStrategy`` JSON dict including
        hybrid per-component parallel domains (`full_attention`, `linear_state`,
        `sliding_window`)."""
        self.validate()
        domains = resolve_component_parallel_domains(
            self,
            num_kv_heads=num_kv_heads,
            linear_num_heads=linear_num_heads,
            config=config,
            token_interleave_size=token_interleave_size,
        )
        return {
            "tp_size": int(self.tp_size),
            "tp_rank": int(self.tp_rank),
            "attn_tp_size": int(self.attn_tp_size),
            "attn_tp_rank": int(self.attn_tp_rank),
            "attn_cp_size": int(self.attn_cp_size),
            "attn_cp_rank": int(self.attn_cp_rank),
            "attn_dcp_size": int(self.attn_dcp_size),
            "attn_dcp_rank": int(self.attn_dcp_rank),
            "pp_size": int(self.pp_size),
            "pp_rank": int(self.pp_rank),
            "dp_size": int(self.dp_size),
            "dp_rank": int(self.dp_rank),
            "component_domains": domains,
        }

    def participant_rank(self) -> int:
        """Participant-global rank matching Data Flow ``ModelPipelineMembership``."""
        return (
            self.dp_rank * (self.pp_size * self.tp_size)
            + self.pp_rank * self.tp_size
            + self.tp_rank
        )

    def page_stripe(self) -> Optional[Dict[str, int]]:
        """Return Data Flow per-page ownership stripe ``{"stride": D, "first": r}`` when DCP > 1."""
        if self.attn_dcp_size > 1:
            return {
                "stride": int(self.attn_dcp_size),
                "first": int(self.attn_dcp_rank),
            }
        return None

    @classmethod
    def from_server_args(
        cls,
        server_args: Any,
        *,
        tp_rank: int = 0,
        pp_rank: int = 0,
        dp_rank: int = 0,
        attn_tp_rank: Optional[int] = None,
        attn_cp_rank: Optional[int] = None,
        attn_dcp_rank: Optional[int] = None,
    ) -> "DistributedParallelTopology":
        mapping = getattr(server_args, "mapping", None)
        mapping_attn = getattr(mapping, "attn", None)
        mapping_linear = getattr(mapping, "linear_attn", None)
        tp_size = int(
            getattr(server_args, "tp_size", None)
            or getattr(mapping_attn, "tp_size", None)
            or getattr(server_args, "attn_tp_size", None)
            or getattr(server_args, "world_size", None)
            or 1
        )
        pp_size = int(
            getattr(server_args, "pp_size", None)
            or getattr(server_args, "pipeline_parallel_size", None)
            or getattr(mapping, "pp_size", None)
            or 1
        )
        dp_size = int(
            getattr(server_args, "dp_size", None)
            or getattr(server_args, "data_parallel_size", None)
            or getattr(mapping_attn, "dp_size", None)
            or 1
        )
        attn_cp_size = int(
            getattr(server_args, "attn_cp_size", None)
            or getattr(server_args, "cp_size", None)
            or getattr(server_args, "query_context_parallel_size", None)
            or getattr(mapping_attn, "qcp_size", None)
            or 1
        )
        attn_dcp_size = int(
            getattr(server_args, "attn_dcp_size", None)
            or getattr(server_args, "dcp_size", None)
            or getattr(server_args, "decode_context_parallel_size", None)
            or getattr(server_args, "kv_parallel_size", None)
            or getattr(mapping_attn, "kvp_size", None)
            or 1
        )
        has_ts_mapping = mapping_attn is not None and (
            hasattr(mapping_attn, "kvp_size") or hasattr(mapping_attn, "qcp_size")
        )
        enable_sharing = bool(getattr(server_args, "enable_cp_tp_group_sharing", False))
        resolved_dcp_rank = (
            int(attn_dcp_rank)
            if attn_dcp_rank is not None
            else (
                int(getattr(mapping_attn, "kvp_rank"))
                if has_ts_mapping and getattr(mapping_attn, "kvp_rank", None) is not None
                else (int(tp_rank) % attn_dcp_size if attn_dcp_size > 1 else 0)
            )
        )
        if has_ts_mapping:
            attn_tp_size = int(getattr(mapping_attn, "tp_size", None) or tp_size)
            resolved_cp_rank = (
                int(attn_cp_rank)
                if attn_cp_rank is not None
                else (
                    int(getattr(mapping_attn, "qcp_rank"))
                    if getattr(mapping_attn, "qcp_rank", None) is not None
                    else (int(tp_rank) % attn_cp_size if attn_cp_size > 1 else 0)
                )
            )
            resolved_attn_tp_rank = (
                int(attn_tp_rank)
                if attn_tp_rank is not None
                else int(tp_rank) % attn_tp_size
            )
            raw_head_tp_size = getattr(mapping_attn, "head_tp_size", None)
            if raw_head_tp_size is not None:
                attn_head_tp_size = int(raw_head_tp_size)
            elif attn_cp_size > 1 and attn_tp_size % attn_cp_size == 0:
                attn_head_tp_size = max(1, attn_tp_size // attn_cp_size)
            else:
                attn_head_tp_size = max(1, attn_tp_size // max(1, attn_dcp_size))
            raw_head_tp_rank = getattr(mapping_attn, "head_tp_rank", None)
            attn_head_tp_rank = (
                int(raw_head_tp_rank)
                if raw_head_tp_rank is not None
                else (0 if attn_head_tp_size <= 1 else int(tp_rank) % attn_head_tp_size)
            )
            effective_kv_world = max(1, attn_head_tp_size) * max(1, attn_dcp_size)
            raw_kvp_replica_size = getattr(mapping_attn, "kvp_replica_size", None)
            if raw_kvp_replica_size is not None:
                kvp_replica_size = max(1, int(raw_kvp_replica_size))
            elif attn_tp_size > effective_kv_world and attn_tp_size % effective_kv_world == 0:
                kvp_replica_size = attn_tp_size // effective_kv_world
            else:
                kvp_replica_size = 1
            raw_kvp_replica_rank = getattr(mapping_attn, "kvp_replica_rank", None)
            kvp_replica_rank = (
                int(raw_kvp_replica_rank) % kvp_replica_size
                if raw_kvp_replica_rank is not None
                else (0 if kvp_replica_size <= 1 else (int(tp_rank) // effective_kv_world) % kvp_replica_size)
            )
        else:
            cp_total = attn_cp_size * attn_dcp_size
            raw_attn_tp = getattr(server_args, "attn_tp_size", None) or getattr(mapping_attn, "tp_size", None)
            if raw_attn_tp is not None:
                attn_tp_size = int(raw_attn_tp)
            elif cp_total > 1 and tp_size % cp_total == 0:
                attn_tp_size = tp_size // cp_total
            elif attn_dcp_size > 1 and tp_size % attn_dcp_size == 0:
                attn_tp_size = tp_size // attn_dcp_size
            elif attn_cp_size > 1 and tp_size % attn_cp_size == 0:
                attn_tp_size = tp_size // attn_cp_size
            else:
                attn_tp_size = tp_size
            resolved_cp_rank = (
                int(attn_cp_rank)
                if attn_cp_rank is not None
                else (
                    (int(tp_rank) // attn_dcp_size) % attn_cp_size
                    if attn_cp_size > 1
                    else 0
                )
            )
            resolved_attn_tp_rank = (
                int(attn_tp_rank)
                if attn_tp_rank is not None
                else (
                    (int(tp_rank) // cp_total) % attn_tp_size
                    if cp_total > 1
                    else int(tp_rank) % attn_tp_size
                )
            )
            attn_head_tp_size = None
            attn_head_tp_rank = None
            kvp_replica_size = 1
            kvp_replica_rank = 0
        linear_tp_size = None
        linear_tp_rank = None
        if mapping_linear is not None and getattr(mapping_linear, "tp_size", None) is not None:
            linear_tp_size = int(mapping_linear.tp_size)
            raw_lin_rank = getattr(mapping_linear, "tp_rank", None)
            linear_tp_rank = (
                int(raw_lin_rank)
                if raw_lin_rank is not None
                else (int(tp_rank) % linear_tp_size if linear_tp_size > 0 else 0)
            )
        topo = cls(
            tp_size=tp_size,
            tp_rank=int(tp_rank),
            attn_tp_size=attn_tp_size,
            attn_tp_rank=resolved_attn_tp_rank,
            attn_cp_size=attn_cp_size,
            attn_cp_rank=resolved_cp_rank,
            attn_dcp_size=attn_dcp_size,
            attn_dcp_rank=resolved_dcp_rank,
            pp_size=pp_size,
            pp_rank=int(pp_rank),
            dp_size=dp_size,
            dp_rank=int(dp_rank),
            enable_cp_tp_group_sharing=enable_sharing,
            attn_head_tp_size=attn_head_tp_size,
            attn_head_tp_rank=attn_head_tp_rank,
            linear_tp_size=linear_tp_size,
            linear_tp_rank=linear_tp_rank,
            kvp_replica_size=kvp_replica_size,
            kvp_replica_rank=kvp_replica_rank,
        )
        topo.validate()
        return topo


def resolve_component_parallel_domains(
    topology: DistributedParallelTopology,
    *,
    num_kv_heads: Optional[int] = None,
    linear_num_heads: Optional[int] = None,
    config: Optional[Mapping[str, Any]] = None,
    token_interleave_size: int = 1,
) -> Dict[str, Dict[str, Any]]:
    """Resolve per-component parallel domains for Full / Linear / SWA.

    Returns dicts matching Rust `ComponentParallelDomain` JSON schema.
    """
    topology.validate()
    dist_cfg = dict((config or {}).get("distributed_layout") or {})
    full_cfg = dict(dist_cfg.get("full_attention") or {})
    linear_cfg = dict(dist_cfg.get("linear_state") or {})
    swa_cfg = dict(dist_cfg.get("sliding_window") or {})

    # 1. Full Attention domain.
    full_mode = str(full_cfg.get("parallel_mode", "auto"))
    if full_mode not in ("auto", "tp", "cp_gather", "dcp_cyclic"):
        raise ValueError(f"unsupported full_attention.parallel_mode: {full_mode!r}")
    if full_mode == "auto":
        use_dcp = topology.attn_dcp_size > 1
    elif full_mode == "dcp_cyclic":
        if topology.attn_dcp_size <= 1:
            raise ValueError("full_attention.parallel_mode='dcp_cyclic' requires attn_dcp_size > 1")
        use_dcp = True
    else:
        use_dcp = False
    if isinstance(token_interleave_size, bool) or not isinstance(token_interleave_size, int) or token_interleave_size <= 0:
        raise ValueError(f"token_interleave_size must be a positive integer, got {token_interleave_size!r}")
    full_token_shard: Dict[str, Any] = (
        {
            "kind": "cyclic",
            "stride": topology.attn_dcp_size,
            "first": topology.attn_dcp_rank,
            **({"interleave_size": int(token_interleave_size)} if token_interleave_size > 1 else {}),
        }
        if use_dcp
        else {"kind": "full"}
    )
    full_head_tp_size = topology.effective_attn_head_tp_size()
    full_head_tp_rank = topology.effective_attn_head_tp_rank()
    full_replicated_policy = str(full_cfg.get("replicated_publish_policy", "rank0_only"))
    if full_replicated_policy not in ("rank0_only", "all_ranks"):
        raise ValueError(
            f"unsupported full_attention.replicated_publish_policy: {full_replicated_policy!r}"
        )
    if num_kv_heads is not None and (
        isinstance(num_kv_heads, bool) or not isinstance(num_kv_heads, int) or num_kv_heads <= 0
    ):
        raise ValueError(f"num_kv_heads must be a positive integer, got {num_kv_heads!r}")
    kvp_owner = (
        True
        if (topology.kvp_replica_size <= 1 or full_replicated_policy == "all_ranks")
        else (topology.kvp_replica_rank == 0)
    )
    gqa_owner = True
    if (
        num_kv_heads is not None
        and full_replicated_policy != "all_ranks"
        and full_head_tp_size > num_kv_heads
        and full_head_tp_size % num_kv_heads == 0
    ):
        gqa_replica_group = full_head_tp_size // num_kv_heads
        gqa_owner = (full_head_tp_rank % gqa_replica_group) == 0
    full_domain = {
        "pp_stage": topology.pp_rank,
        "pp_size": topology.pp_size,
        "head_tp_rank": full_head_tp_rank,
        "head_tp_size": full_head_tp_size,
        "token_shard": full_token_shard,
        "publish_owner": True if full_replicated_policy == "all_ranks" else (kvp_owner and gqa_owner),
    }

    # 2. Linear State domain (never cyclic-token-sharded).
    linear_mode = str(linear_cfg.get("parallel_mode", "auto"))
    if linear_mode not in ("auto", "tp_over_world_tp", "attn_tp_replicated"):
        raise ValueError(f"unsupported linear_state.parallel_mode: {linear_mode!r}")
    replicated_policy = str(linear_cfg.get("replicated_publish_policy", "rank0_only"))
    if replicated_policy not in ("rank0_only", "all_ranks"):
        raise ValueError(f"unsupported linear_state.replicated_publish_policy: {replicated_policy!r}")

    cp_width = topology.attn_dcp_size if topology.attn_dcp_size > 1 else topology.attn_cp_size
    cp_rank = topology.attn_dcp_rank if topology.attn_dcp_size > 1 else topology.attn_cp_rank

    if linear_mode == "auto" and topology.linear_tp_size is not None:
        lin_tp_size = int(topology.linear_tp_size)
        lin_tp_rank = topology.effective_linear_tp_rank()
        if linear_num_heads is not None and linear_num_heads % lin_tp_size != 0:
            raise ValueError(
                f"linear_num_heads={linear_num_heads} is not divisible by explicit linear_tp_size={lin_tp_size}"
            )
        lin_replica_rank = int(topology.tp_rank) // lin_tp_size
        linear_domain = {
            "pp_stage": topology.pp_rank,
            "pp_size": topology.pp_size,
            "head_tp_rank": lin_tp_rank,
            "head_tp_size": lin_tp_size,
            "token_shard": {"kind": "full"},
            "publish_owner": True if replicated_policy == "all_ranks" else (lin_replica_rank == 0),
        }
    elif linear_mode == "auto":
        if topology.enable_cp_tp_group_sharing:
            linear_mode = "tp_over_world_tp"
        elif cp_width > 1 and linear_num_heads is not None:
            if linear_num_heads % topology.tp_size == 0:
                linear_mode = "tp_over_world_tp"
            elif linear_num_heads % topology.attn_tp_size == 0:
                linear_mode = "attn_tp_replicated"
            else:
                raise ValueError(
                    f"linear_num_heads={linear_num_heads} is divisible by neither "
                    f"tp_size={topology.tp_size} nor attn_tp_size={topology.attn_tp_size}"
                )
        elif cp_width > 1:
            linear_mode = "attn_tp_replicated"
        else:
            linear_mode = "tp_over_world_tp"

    if not (linear_mode == "auto" and topology.linear_tp_size is not None):
        if linear_mode == "tp_over_world_tp":
            if linear_num_heads is not None and linear_num_heads % topology.tp_size != 0:
                raise ValueError(
                    f"linear_state.parallel_mode='tp_over_world_tp' requires "
                    f"linear_num_heads ({linear_num_heads}) % tp_size ({topology.tp_size}) == 0"
                )
            linear_domain = {
                "pp_stage": topology.pp_rank,
                "pp_size": topology.pp_size,
                "head_tp_rank": topology.tp_rank,
                "head_tp_size": topology.tp_size,
                "token_shard": {"kind": "full"},
                "publish_owner": True,
            }
        else:
            if linear_num_heads is not None and linear_num_heads % topology.attn_tp_size != 0:
                raise ValueError(
                    f"linear_state.parallel_mode='attn_tp_replicated' requires "
                    f"linear_num_heads ({linear_num_heads}) % attn_tp_size ({topology.attn_tp_size}) == 0"
                )
            linear_domain = {
                "pp_stage": topology.pp_rank,
                "pp_size": topology.pp_size,
                "head_tp_rank": topology.attn_tp_rank,
                "head_tp_size": topology.attn_tp_size,
                "token_shard": {"kind": "full"},
                "publish_owner": True if replicated_policy == "all_ranks" else (cp_rank == 0),
            }

    # 3. Sliding Window domain.
    swa_mode = str(swa_cfg.get("parallel_mode", "follow_full"))
    if swa_mode not in ("follow_full", "replicated_tail"):
        raise ValueError(f"unsupported sliding_window.parallel_mode: {swa_mode!r}")
    if swa_mode == "follow_full":
        swa_domain = dict(full_domain)
    else:
        swa_domain = {
            "pp_stage": topology.pp_rank,
            "pp_size": topology.pp_size,
            "head_tp_rank": full_head_tp_rank,
            "head_tp_size": full_head_tp_size,
            "token_shard": {"kind": "full"},
            "publish_owner": cp_rank == 0,
        }

    return {
        "full_attention": full_domain,
        "linear_state": linear_domain,
        "sliding_window": swa_domain,
    }


def should_publish_component_kind(
    parallel_strategy: Optional[Mapping[str, Any]],
    kind: str,
) -> bool:
    """Return whether this local rank is a ``publish_owner`` for ``kind``."""
    if not isinstance(parallel_strategy, Mapping):
        return True
    domains = parallel_strategy.get("component_domains")
    if not isinstance(domains, Mapping):
        return True
    domain = domains.get(str(kind))
    if not isinstance(domain, Mapping):
        return True
    return bool(domain.get("publish_owner", True))


def align_hybrid_state_geometry(
    *,
    compute_page_size: int,
    dcp_size: int = 1,
    sliding_window_tokens: Optional[int] = None,
    checkpoint_stride_tokens: int = 0,
) -> Dict[str, Any]:
    """Compute-Flow alignment of Full-KV, SWA window, and Linear checkpoint geometry.

    Under pure `L1Block(P)` per-page ownership, Data Flow tracks uniform logical
    pages (`logical_page_tokens = compute_page_size`). Compute Flow aligns SWA
    window pages and Linear/SWA checkpoint strides onto integer multiples of
    `logical_page_tokens` so P/D handoff and cross-topology DCP/TP transfers
    never disagree on page size.
    """
    comp_page = int(compute_page_size)
    dcp = max(1, int(dcp_size))
    if comp_page <= 0:
        raise ValueError(f"compute_page_size must be positive, got {compute_page_size!r}")
    logical_page = comp_page
    aligned_window = None
    swa_pages_per_window = 0
    if sliding_window_tokens is not None and int(sliding_window_tokens) > 0:
        win = int(sliding_window_tokens)
        swa_pages_per_window = max(1, (win + logical_page - 1) // logical_page)
        aligned_window = swa_pages_per_window * logical_page
    stride = int(checkpoint_stride_tokens or 0)
    if stride < 0:
        raise ValueError(f"checkpoint_stride_tokens must be non-negative, got {checkpoint_stride_tokens!r}")
    aligned_stride = (
        0 if stride == 0 else max(logical_page, ((stride + logical_page - 1) // logical_page) * logical_page)
    )
    return {
        "compute_page_tokens": comp_page,
        "dcp_size": dcp,
        "logical_page_tokens": logical_page,
        "aligned_window_tokens": aligned_window,
        "swa_pages_per_window": swa_pages_per_window,
        "aligned_checkpoint_stride_tokens": aligned_stride,
        "pages_per_checkpoint": (aligned_stride // logical_page) if aligned_stride > 0 else 0,
    }


def build_packed_container_manifest(
    *,
    rank: int,
    container_bytes: int,
    fields: Sequence[Tuple[str, Sequence[int], int, Mapping[str, Any]]],
    field_align_bytes: int = 16,
) -> Dict[str, Any]:
    """Build a `PackedContainerManifest` dict matching Data Flow's packed_state schema.

    Each element of `fields` is `(field_id, local_shape, element_bytes, partition_dict)`.
    """
    if field_align_bytes <= 0 or (field_align_bytes & (field_align_bytes - 1)) != 0:
        raise ValueError("field_align_bytes must be a positive power of two")
    mask = field_align_bytes - 1
    offset = 0
    packed: List[Dict[str, Any]] = []
    for field_id, local_shape, elem_bytes, partition in fields:
        offset = (offset + mask) & ~mask
        size = int(elem_bytes)
        for dim in local_shape:
            if int(dim) <= 0:
                raise ValueError(f"invalid dimension {dim} for field {field_id!r}")
            size *= int(dim)
        packed.append(
            {
                "field_id": str(field_id),
                "container_offset": offset,
                "local_shape": [int(d) for d in local_shape],
                "element_bytes": int(elem_bytes),
                "partition": dict(partition),
            }
        )
        offset += size
    if offset > int(container_bytes):
        raise ValueError(
            f"packed fields payload ({offset} B) exceeds container_bytes ({container_bytes} B)"
        )
    return {
        "rank": int(rank),
        "container_bytes": int(container_bytes),
        "payload_bytes": offset,
        "fields": packed,
    }


def plan_packed_state_transform(
    sources: Sequence[Mapping[str, Any]],
    targets: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compile a generic shard <-> canonical / TP-N <-> TP-M packed-state copy plan."""
    import omni_flow_data_flow_v2_native as _native

    return json.loads(
        _native.plan_packed_state_transform(
            json.dumps([dict(s) for s in sources]),
            json.dumps([dict(t) for t in targets]),
        )
    )


def derive_canonical_packed_state(
    sources: Sequence[Mapping[str, Any]],
    *,
    field_align_bytes: int = 16,
    container_align_bytes: int = 4096,
) -> Dict[str, Any]:
    """Derive the canonical rank-0 packed container manifest for a set of shard manifests."""
    import omni_flow_data_flow_v2_native as _native

    return json.loads(
        _native.derive_canonical_packed_state(
            json.dumps([dict(s) for s in sources]),
            int(field_align_bytes),
            int(container_align_bytes),
        )
    )


def pack_linear_layer_groups(
    rank: int,
    container_prefix: str,
    policy: Mapping[str, Any],
    fields: Sequence[Mapping[str, Any]],
    *,
    field_align_bytes: int = 16,
    container_align_bytes: int = 4096,
) -> List[Dict[str, Any]]:
    """Pack layered linear-state fields into self-describing containers via Rust.

    Preserves exact per-container layer composition (`layers`) and per-field
    shard partitions (`manifest.fields`) so downstream consumers with arbitrary
    TP, PP, or layer-group policies can reassemble complete states.
    """
    import omni_flow_data_flow_v2_native as _native

    return json.loads(
        _native.pack_linear_layer_groups(
            int(rank),
            str(container_prefix),
            json.dumps(dict(policy)),
            json.dumps([dict(field_item) for field_item in fields]),
            int(field_align_bytes),
            int(container_align_bytes),
        )
    )


def plan_grouped_packed_state_transform(
    sources: Sequence[Mapping[str, Any]],
    targets: Sequence[Mapping[str, Any]],
    *,
    allow_target_subset: bool = False,
) -> Dict[str, Any]:
    """Compile a cross-grouping, cross-TP, cross-PP packed-state copy plan via Rust."""
    import omni_flow_data_flow_v2_native as _native

    return json.loads(
        _native.plan_grouped_packed_state_transform(
            json.dumps([dict(src) for src in sources]),
            json.dumps([dict(dst) for dst in targets]),
            bool(allow_target_subset),
        )
    )


@dataclass(frozen=True)
class LinearLayerFieldSpec:
    """Generic per-layer recurrent/linear state tensor specification."""

    field_suffix: str
    canonical_shape: Tuple[int, ...]
    element_bytes: int
    shard_axis: Optional[int] = 0


@dataclass(frozen=True)
class HybridModelLayerSpec:
    """Engine-agnostic hybrid attention layer composition & KV geometry."""

    full_layers: Tuple[int, ...] = ()
    swa_layers: Tuple[int, ...] = ()
    linear_layers: Tuple[int, ...] = ()
    num_kv_heads: int = 1
    compute_page_size: int = 64
    sliding_window_tokens: Optional[int] = None
    linear_fields: Tuple[LinearLayerFieldSpec, ...] = ()

    def validate(self) -> None:
        if self.compute_page_size <= 0:
            raise ValueError(f"compute_page_size must be positive, got {self.compute_page_size}")
        if self.num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {self.num_kv_heads}")
        full_set = set(self.full_layers)
        swa_set = set(self.swa_layers)
        lin_set = set(self.linear_layers)
        if (
            len(full_set) != len(self.full_layers)
            or len(swa_set) != len(self.swa_layers)
            or len(lin_set) != len(self.linear_layers)
        ):
            raise ValueError("duplicate layer IDs inside HybridModelLayerSpec")
        if (full_set & swa_set) or (full_set & lin_set) or (swa_set & lin_set):
            raise ValueError("full_layers, swa_layers, and linear_layers must be disjoint")
        if self.linear_layers and not self.linear_fields:
            raise ValueError("linear_fields must be declared when linear_layers is non-empty")
        for spec in self.linear_fields:
            if not spec.field_suffix or spec.element_bytes <= 0 or not spec.canonical_shape:
                raise ValueError(f"invalid LinearLayerFieldSpec: {spec!r}")
            if any(dim <= 0 for dim in spec.canonical_shape):
                raise ValueError(f"non-positive dimension in {spec!r}")
            if spec.shard_axis is not None and not (0 <= spec.shard_axis < len(spec.canonical_shape)):
                raise ValueError(f"invalid shard_axis in {spec!r}")

    def all_layers(self) -> Tuple[int, ...]:
        return tuple(sorted(set(self.full_layers) | set(self.swa_layers) | set(self.linear_layers)))


@dataclass(frozen=True)
class ClusterRankPlacement:
    """Physical node placement + distributed topology + PP layer assignment for one rank."""

    node_id: str
    topology: DistributedParallelTopology
    pp_layers: Optional[Tuple[int, ...]] = None


@dataclass(frozen=True)
class DistributedRequestLayoutPlan:
    """Complete distributed layout plan for one role (Prefill or Decode) across nodes."""

    role_name: str
    model_spec: HybridModelLayerSpec
    placements: Tuple[ClusterRankPlacement, ...]
    pp_stage_layers: Dict[int, Tuple[int, ...]]
    rank_domains: Dict[int, Dict[str, Dict[str, Any]]]
    macro_pages: int
    macro_page_tokens: int
    macro_mounting_mode: str
    complete_stripe_nodes: Tuple[str, ...]
    linear_packing_policy: Dict[str, Any]
    linear_containers: Tuple[Dict[str, Any], ...]
    linear_container_composition: Dict[str, Tuple[int, ...]]


@dataclass(frozen=True)
class AttentionTransferTask:
    """One coalesced cross-rank KV transfer covering exact layers, head range, and pages."""

    component_kind: str
    discovery_channel: str
    src_node: str
    src_participant: int
    dst_node: str
    dst_participant: int
    layers: Tuple[int, ...]
    src_head_start: int
    dst_head_start: int
    head_count: int
    logical_pages: Tuple[int, ...]


@dataclass(frozen=True)
class CrossTopologyReassemblyPlan:
    """Verified request-side decomposition & reassembly plan from Producer to Consumer."""

    total_tokens: int
    logical_page_tokens: int
    total_logical_pages: int
    macro_block_count: int
    macro_boundary_pages: Tuple[int, ...]
    fine_tail_pages: Tuple[int, ...]
    producer_macro_mode: str
    full_attention_tasks: Tuple[AttentionTransferTask, ...]
    sliding_window_tasks: Tuple[AttentionTransferTask, ...]
    linear_checkpoint_boundaries: Tuple[int, ...]
    linear_stage_plans: Dict[int, Dict[str, Any]]
    producer_linear_composition: Dict[str, Tuple[int, ...]]
    consumer_linear_composition: Dict[str, Tuple[int, ...]]
    verified_full_coverage_units: int
    verified_swa_coverage_units: int
    verified_linear_fields: int


def _resolve_head_slice(num_heads: int, head_tp_size: int, head_tp_rank: int) -> Tuple[int, int]:
    """Return `(start_head, head_count)` owned by `head_tp_rank` under standard or GQA-replicated TP."""
    if num_heads <= 1 or head_tp_size <= 1:
        return (0, num_heads)
    if num_heads >= head_tp_size and num_heads % head_tp_size == 0:
        per_rank = num_heads // head_tp_size
        return (head_tp_rank * per_rank, per_rank)
    if head_tp_size > num_heads and head_tp_size % num_heads == 0:
        replicas_per_head = head_tp_size // num_heads
        return (head_tp_rank // replicas_per_head, 1)
    raise ValueError(
        f"num_heads={num_heads} is incompatible with head_tp_size={head_tp_size}"
    )


def _default_pp_stage_layers(all_layers: Sequence[int], pp_size: int) -> Dict[int, Tuple[int, ...]]:
    ordered = list(all_layers)
    base = len(ordered) // pp_size
    rem = len(ordered) % pp_size
    result: Dict[int, Tuple[int, ...]] = {}
    cursor = 0
    for stage in range(pp_size):
        count = base + (1 if stage < rem else 0)
        result[stage] = tuple(ordered[cursor : cursor + count])
        cursor += count
    return result


def _build_rank_linear_fields(
    layer_ids: Sequence[int],
    field_specs: Sequence[LinearLayerFieldSpec],
    linear_tp_size: int,
    linear_tp_rank: int,
) -> List[Dict[str, Any]]:
    fields: List[Dict[str, Any]] = []
    for layer_id in layer_ids:
        for spec in field_specs:
            field_id = f"layer.{layer_id}.{spec.field_suffix}"
            if spec.shard_axis is None or linear_tp_size <= 1:
                fields.append(
                    {
                        "field_id": field_id,
                        "layer_id": int(layer_id),
                        "local_shape": list(spec.canonical_shape),
                        "element_bytes": int(spec.element_bytes),
                        "partition": {"kind": "replicated"},
                    }
                )
            else:
                axis = int(spec.shard_axis)
                full_size = int(spec.canonical_shape[axis])
                start, length = _resolve_head_slice(full_size, linear_tp_size, linear_tp_rank)
                local_shape = list(spec.canonical_shape)
                local_shape[axis] = length
                partition: Dict[str, Any] = (
                    {"kind": "replicated"}
                    if start == 0 and length == full_size
                    else {
                        "kind": "sharded",
                        "axis": axis,
                        "full_size": full_size,
                        "ranges": [{"start": start, "length": length}],
                    }
                )
                fields.append(
                    {
                        "field_id": field_id,
                        "layer_id": int(layer_id),
                        "local_shape": local_shape,
                        "element_bytes": int(spec.element_bytes),
                        "partition": partition,
                    }
                )
    return fields


def plan_distributed_request_layout(
    *,
    role_name: str,
    model_spec: HybridModelLayerSpec,
    placements: Sequence[ClusterRankPlacement],
    macro_page_tokens: int = 0,
    linear_packing_policy: Optional[Mapping[str, Any]] = None,
    config: Optional[Mapping[str, Any]] = None,
    field_align_bytes: int = 16,
    container_align_bytes: int = 4096,
) -> DistributedRequestLayoutPlan:
    """Build a unified, validated distributed layout plan for one role cluster.

    Unifies KV redundancy (`QCP/KVP/DCP` replicas across nodes), independent
    `full_attention` / `sliding_window` / `linear_state` TP domains, flexible
    small-layer linear container packing (`PerLayer` / `FixedLayers` /
    `ByteBudget`) with preserved layer composition, and multi-node macro-page
    mounting semantics aligned with Data Flow `ranks.rs` and `runtime.rs`.
    """
    model_spec.validate()
    if not role_name or not placements:
        raise ValueError("role_name and placements must be non-empty")
    pp_sizes = {item.topology.pp_size for item in placements}
    dcp_sizes = {item.topology.attn_dcp_size for item in placements}
    if len(pp_sizes) != 1 or len(dcp_sizes) != 1:
        raise ValueError("all placements in a role cluster must agree on pp_size and attn_dcp_size")
    pp_size = next(iter(pp_sizes))
    dcp_size = next(iter(dcp_sizes))

    default_pp = _default_pp_stage_layers(model_spec.all_layers(), pp_size)
    pp_stage_layers: Dict[int, Tuple[int, ...]] = {}
    seen_participants: set[int] = set()
    for item in placements:
        item.topology.validate()
        pid = item.topology.participant_rank()
        if pid in seen_participants:
            raise ValueError(f"duplicate participant_rank {pid} in role {role_name!r}")
        seen_participants.add(pid)
        stage = item.topology.pp_rank
        declared = item.pp_layers if item.pp_layers is not None else default_pp[stage]
        if stage in pp_stage_layers and pp_stage_layers[stage] != tuple(declared):
            raise ValueError(f"PP stage {stage} ranks disagree on layer assignment")
        pp_stage_layers[stage] = tuple(declared)
    covered_layers = sorted(layer for layers in pp_stage_layers.values() for layer in layers)
    if covered_layers != list(model_spec.all_layers()):
        raise ValueError("PP stage layer assignments do not form a disjoint cover of model layers")

    comp_page = model_spec.compute_page_size
    if macro_page_tokens < 0:
        raise ValueError(f"macro_page_tokens must be non-negative, got {macro_page_tokens}")
    if macro_page_tokens > 0 and macro_page_tokens % comp_page != 0:
        raise ValueError(
            f"macro_page_tokens ({macro_page_tokens}) must be a multiple of compute_page_size ({comp_page})"
        )
    macro_pages = (macro_page_tokens // comp_page) if macro_page_tokens > 0 else 1

    rank_domains: Dict[int, Dict[str, Dict[str, Any]]] = {}
    token_interleave = comp_page if dcp_size > 1 else 1
    linear_heads: Optional[int] = None
    for spec in model_spec.linear_fields:
        if spec.shard_axis is not None:
            linear_heads = int(spec.canonical_shape[spec.shard_axis])
            break
    for item in placements:
        rank_domains[item.topology.participant_rank()] = resolve_component_parallel_domains(
            item.topology,
            num_kv_heads=model_spec.num_kv_heads,
            linear_num_heads=linear_heads,
            config=config,
            token_interleave_size=token_interleave,
        )

    # Classify macro-page mounting mode matching Rust `requests/ranks.rs` & `daemon/runtime.rs`.
    stripes_by_stage_node: Dict[Tuple[int, str], set[int]] = {}
    nodes_by_stage: Dict[int, set[str]] = {}
    for item in placements:
        stage = item.topology.pp_rank
        nodes_by_stage.setdefault(stage, set()).add(item.node_id)
        stripes_by_stage_node.setdefault((stage, item.node_id), set()).add(item.topology.attn_dcp_rank)
    complete_nodes = sorted(
        {
            node_id
            for (_, node_id), stripe_set in stripes_by_stage_node.items()
            if len(stripe_set) == dcp_size
        }
    )
    if macro_pages <= 1:
        macro_mode = "fine_only"
    elif dcp_size > 1:
        all_stages_have_complete_node = all(
            any(len(stripes_by_stage_node.get((stage, node), set())) == dcp_size for node in nodes)
            for stage, nodes in nodes_by_stage.items()
        )
        macro_mode = "node_local_macro" if all_stages_have_complete_node else "multinode_split_dcp_fine_fallback"
    else:
        head_tp_split_across_nodes = False
        for stage, nodes in nodes_by_stage.items():
            if len(nodes) > 1:
                for node in nodes:
                    node_heads: set[int] = set()
                    for item in placements:
                        if item.topology.pp_rank == stage and item.node_id == node:
                            start, length = _resolve_head_slice(
                                model_spec.num_kv_heads,
                                item.topology.effective_attn_head_tp_size(),
                                item.topology.effective_attn_head_tp_rank(),
                            )
                            node_heads.update(range(start, start + length))
                    if len(node_heads) < model_spec.num_kv_heads:
                        head_tp_split_across_nodes = True
        macro_mode = "multinode_head_tp_macro" if head_tp_split_across_nodes else "node_local_macro"

    policy_dict: Dict[str, Any] = (
        dict(linear_packing_policy) if linear_packing_policy is not None else {"kind": "per_layer"}
    )
    linear_containers: List[Dict[str, Any]] = []
    linear_composition: Dict[str, Tuple[int, ...]] = {}
    linear_layer_set = set(model_spec.linear_layers)
    for item in placements:
        pid = item.topology.participant_rank()
        stage_linear = [lid for lid in pp_stage_layers[item.topology.pp_rank] if lid in linear_layer_set]
        if not stage_linear:
            continue
        lin_domain = rank_domains[pid]["linear_state"]
        rank_fields = _build_rank_linear_fields(
            stage_linear,
            model_spec.linear_fields,
            int(lin_domain["head_tp_size"]),
            int(lin_domain["head_tp_rank"]),
        )
        prefix = f"{role_name}.pp{item.topology.pp_rank}.lin"
        packed = pack_linear_layer_groups(
            rank=pid,
            container_prefix=prefix,
            policy=policy_dict,
            fields=rank_fields,
            field_align_bytes=field_align_bytes,
            container_align_bytes=container_align_bytes,
        )
        for container in packed:
            cid = str(container["container_id"])
            layers_tuple = tuple(int(lid) for lid in container["layers"])
            if cid in linear_composition and linear_composition[cid] != layers_tuple:
                raise ValueError(f"inconsistent layer composition for container {cid!r}")
            linear_composition[cid] = layers_tuple
            linear_containers.append(container)

    return DistributedRequestLayoutPlan(
        role_name=role_name,
        model_spec=model_spec,
        placements=tuple(placements),
        pp_stage_layers=pp_stage_layers,
        rank_domains=rank_domains,
        macro_pages=macro_pages,
        macro_page_tokens=macro_pages * comp_page if macro_pages > 1 else comp_page,
        macro_mounting_mode=macro_mode,
        complete_stripe_nodes=tuple(complete_nodes),
        linear_packing_policy=policy_dict,
        linear_containers=tuple(linear_containers),
        linear_container_composition=linear_composition,
    )


def _plan_attention_component_tasks(
    *,
    component_kind: str,
    target_layers: Sequence[int],
    logical_pages: Sequence[int],
    macro_page_set: set[int],
    producer_plan: DistributedRequestLayoutPlan,
    consumer_plan: DistributedRequestLayoutPlan,
    preferred_node_id: Optional[str],
) -> Tuple[Tuple[AttentionTransferTask, ...], int]:
    if not target_layers or not logical_pages:
        return ((), 0)
    layer_set = set(target_layers)
    num_kv_heads = producer_plan.model_spec.num_kv_heads
    use_macro_channel = producer_plan.macro_mounting_mode in ("node_local_macro", "multinode_head_tp_macro")

    # Index producer ranks by (layer_id, token_shard_stripe_or_none, head_id).
    src_by_layer: Dict[int, List[Tuple[ClusterRankPlacement, Dict[str, Any], int, int]]] = {}
    for src_item in producer_plan.placements:
        src_pid = src_item.topology.participant_rank()
        domain = producer_plan.rank_domains[src_pid][component_kind]
        head_start, head_count = _resolve_head_slice(
            num_kv_heads, int(domain["head_tp_size"]), int(domain["head_tp_rank"])
        )
        for lid in producer_plan.pp_stage_layers[src_item.topology.pp_rank]:
            if lid in layer_set:
                src_by_layer.setdefault(lid, []).append((src_item, domain, head_start, head_count))

    # Accumulate atomic (channel, src_node, src_pid, dst_node, dst_pid, src_head, dst_head, layer) -> pages.
    grouped_by_transfer: Dict[
        Tuple[str, str, int, str, int, int, int, int], List[int]
    ] = {}
    expected_units = 0
    covered_units: set[Tuple[int, int, int, int]] = set()

    for dst_item in consumer_plan.placements:
        dst_pid = dst_item.topology.participant_rank()
        dst_domain = consumer_plan.rank_domains[dst_pid][component_kind]
        dst_head_start, dst_head_count = _resolve_head_slice(
            num_kv_heads, int(dst_domain["head_tp_size"]), int(dst_domain["head_tp_rank"])
        )
        dst_shard = dst_domain["token_shard"]
        if dst_shard["kind"] == "cyclic":
            dst_stride = int(dst_shard["stride"])
            dst_first = int(dst_shard["first"])
            dst_pages = [page_idx for page_idx in logical_pages if page_idx % dst_stride == dst_first]
        else:
            dst_pages = list(logical_pages)
        dst_layers = [lid for lid in consumer_plan.pp_stage_layers[dst_item.topology.pp_rank] if lid in layer_set]
        target_node_pref = preferred_node_id or dst_item.node_id

        for lid in dst_layers:
            candidates = src_by_layer.get(lid, ())
            if not candidates:
                raise ValueError(f"producer cluster missing layer {lid} for {component_kind}")
            for page_idx in dst_pages:
                channel = (
                    "macro_redis"
                    if (use_macro_channel and page_idx in macro_page_set)
                    else "peer_fine"
                )
                for local_head_offset in range(dst_head_count):
                    global_head = dst_head_start + local_head_offset
                    expected_units += 1
                    matching: List[Tuple[ClusterRankPlacement, Dict[str, Any], int]] = []
                    for src_item, src_domain, src_head_start, src_head_count in candidates:
                        if not (src_head_start <= global_head < src_head_start + src_head_count):
                            continue
                        src_shard = src_domain["token_shard"]
                        if src_shard["kind"] == "cyclic":
                            if page_idx % int(src_shard["stride"]) != int(src_shard["first"]):
                                continue
                        matching.append((src_item, src_domain, global_head - src_head_start))
                    if not matching:
                        raise ValueError(
                            f"incomplete producer coverage for {component_kind} "
                            f"layer={lid} head={global_head} page={page_idx}"
                        )
                    # Deterministic single-replica selection: prefer requested/local node,
                    # then publish_owner, then lowest kvp_replica_rank and participant_rank.
                    matching.sort(
                        key=lambda entry: (
                            0 if entry[0].node_id == target_node_pref else 1,
                            0 if entry[1].get("publish_owner", True) else 1,
                            int(entry[0].topology.kvp_replica_rank),
                            entry[0].node_id,
                            entry[0].topology.participant_rank(),
                        )
                    )
                    chosen_src, _, src_local_head = matching[0]
                    unit_key = (dst_pid, lid, global_head, page_idx)
                    if unit_key in covered_units:
                        raise ValueError(f"duplicate coverage for {component_kind} unit {unit_key}")
                    covered_units.add(unit_key)
                    transfer_key = (
                        channel,
                        chosen_src.node_id,
                        chosen_src.topology.participant_rank(),
                        dst_item.node_id,
                        dst_pid,
                        src_local_head,
                        local_head_offset,
                        lid,
                    )
                    grouped_by_transfer.setdefault(transfer_key, []).append(page_idx)

    if len(covered_units) != expected_units:
        raise ValueError(
            f"{component_kind} coverage mismatch: covered={len(covered_units)}, expected={expected_units}"
        )

    # Coalesce contiguous head ranges across identical (channel, src, dst, layer, pages),
    # then coalesce layers across identical (channel, src, dst, head_range, pages).
    by_head_run: Dict[
        Tuple[str, str, int, str, int, int, Tuple[int, ...]], List[Tuple[int, int]]
    ] = {}
    for (channel, src_node, src_pid, dst_node, dst_pid, src_h, dst_h, lid), pages in grouped_by_transfer.items():
        by_head_run.setdefault(
            (channel, src_node, src_pid, dst_node, dst_pid, lid, tuple(sorted(pages))), []
        ).append((src_h, dst_h))

    by_layer_group: Dict[
        Tuple[str, str, int, str, int, int, int, int, Tuple[int, ...]], List[int]
    ] = {}
    for (channel, src_node, src_pid, dst_node, dst_pid, lid, pages_tuple), head_pairs in by_head_run.items():
        head_pairs.sort()
        run_src, run_dst = head_pairs[0]
        run_len = 1
        for next_src, next_dst in head_pairs[1:]:
            if next_src == run_src + run_len and next_dst == run_dst + run_len:
                run_len += 1
            else:
                by_layer_group.setdefault(
                    (channel, src_node, src_pid, dst_node, dst_pid, run_src, run_dst, run_len, pages_tuple), []
                ).append(lid)
                run_src, run_dst, run_len = next_src, next_dst, 1
        by_layer_group.setdefault(
            (channel, src_node, src_pid, dst_node, dst_pid, run_src, run_dst, run_len, pages_tuple), []
        ).append(lid)

    tasks = tuple(
        AttentionTransferTask(
            component_kind=component_kind,
            discovery_channel=channel,
            src_node=src_node,
            src_participant=src_pid,
            dst_node=dst_node,
            dst_participant=dst_pid,
            layers=tuple(sorted(layers)),
            src_head_start=src_head_start,
            dst_head_start=dst_head_start,
            head_count=head_count,
            logical_pages=pages_tuple,
        )
        for (
            channel,
            src_node,
            src_pid,
            dst_node,
            dst_pid,
            src_head_start,
            dst_head_start,
            head_count,
            pages_tuple,
        ), layers in sorted(by_layer_group.items())
    )
    return (tasks, expected_units)


def plan_cross_topology_reassembly(
    producer_plan: DistributedRequestLayoutPlan,
    consumer_plan: DistributedRequestLayoutPlan,
    *,
    total_tokens: int,
    preferred_node_id: Optional[str] = None,
) -> CrossTopologyReassemblyPlan:
    """Compile & verify complete request-side decomposition across arbitrary P->D topologies.

    Aligns:
    1. Macro-indexed prefix blocks (Redis `:gb:`) vs sub-macro fine tail
       (`session_routing` + live-MM endpoint fallback), honoring multi-node split
       DCP fine-page fallback (`multinode_split_dcp_fine_fallback`).
    2. Full Attention (`token_pages`): deterministic KVP/QCP redundant-replica
       deduplication, arbitrary `DCP/KVP` re-striping, arbitrary `head_tp`
       resharding (including MLA/GQA head replication), and arbitrary `PP` splits.
    3. Sliding Window (`window_pages`): tail-window range extraction with
       replicated-tail deduplication/broadcast or cyclic stripe alignment.
    4. Linear State (`state_slots` / `IndexedPackedContainer`): macro-boundary
       checkpoint alignment + native Rust `plan_grouped_packed_state_transform`
       handling arbitrary `linear_tp` resharding, flexible small-layer container
       re-bucketing (`PerLayer <-> FixedLayers <-> ByteBudget`), redundant
       replica deduplication, and per-PP-stage layer subset extraction.
    """
    if producer_plan.model_spec != consumer_plan.model_spec:
        raise ValueError("producer and consumer plans must describe the same HybridModelLayerSpec")
    if total_tokens < 0:
        raise ValueError(f"total_tokens must be non-negative, got {total_tokens}")

    spec = producer_plan.model_spec
    page_tokens = spec.compute_page_size
    total_pages = total_tokens // page_tokens
    macro_k = producer_plan.macro_pages
    macro_enabled = (
        macro_k > 1
        and producer_plan.macro_mounting_mode in ("node_local_macro", "multinode_head_tp_macro")
    )
    macro_blocks = (total_pages // macro_k) if macro_enabled else 0
    macro_covered_pages = macro_blocks * macro_k
    macro_boundaries = tuple((idx + 1) * macro_k - 1 for idx in range(macro_blocks))
    macro_page_set = set(range(macro_covered_pages))
    fine_tail_pages = tuple(range(macro_covered_pages, total_pages))

    full_tasks, full_units = _plan_attention_component_tasks(
        component_kind="full_attention",
        target_layers=spec.full_layers,
        logical_pages=list(range(total_pages)),
        macro_page_set=macro_page_set,
        producer_plan=producer_plan,
        consumer_plan=consumer_plan,
        preferred_node_id=preferred_node_id,
    )

    swa_tasks: Tuple[AttentionTransferTask, ...] = ()
    swa_units = 0
    if spec.swa_layers and total_pages > 0:
        geom = align_hybrid_state_geometry(
            compute_page_size=page_tokens,
            sliding_window_tokens=spec.sliding_window_tokens or page_tokens,
        )
        win_pages = int(geom["swa_pages_per_window"])
        tail_start = max(0, total_pages - win_pages)
        swa_tasks, swa_units = _plan_attention_component_tasks(
            component_kind="sliding_window",
            target_layers=spec.swa_layers,
            logical_pages=list(range(tail_start, total_pages)),
            macro_page_set=macro_page_set,
            producer_plan=producer_plan,
            consumer_plan=consumer_plan,
            preferred_node_id=preferred_node_id,
        )

    linear_boundaries: List[int] = []
    linear_stage_plans: Dict[int, Dict[str, Any]] = {}
    verified_linear_fields = 0
    if spec.linear_layers and total_pages > 0:
        for idx in range(macro_blocks):
            linear_boundaries.append((idx + 1) * macro_k * page_tokens)
        terminal_end = total_pages * page_tokens
        if not linear_boundaries or linear_boundaries[-1] != terminal_end:
            linear_boundaries.append(terminal_end)
        consumer_pids_by_stage: Dict[int, set[int]] = {}
        for dst_item in consumer_plan.placements:
            consumer_pids_by_stage.setdefault(dst_item.topology.pp_rank, set()).add(
                dst_item.topology.participant_rank()
            )
        for stage, stage_pids in sorted(consumer_pids_by_stage.items()):
            stage_targets = [
                container
                for container in consumer_plan.linear_containers
                if int(container["manifest"]["rank"]) in stage_pids
            ]
            if not stage_targets:
                continue
            stage_plan = plan_grouped_packed_state_transform(
                producer_plan.linear_containers,
                stage_targets,
                allow_target_subset=True,
            )
            linear_stage_plans[stage] = stage_plan
            verified_linear_fields += len(stage_plan["field_sources"])

    return CrossTopologyReassemblyPlan(
        total_tokens=total_tokens,
        logical_page_tokens=page_tokens,
        total_logical_pages=total_pages,
        macro_block_count=macro_blocks,
        macro_boundary_pages=macro_boundaries,
        fine_tail_pages=fine_tail_pages,
        producer_macro_mode=producer_plan.macro_mounting_mode,
        full_attention_tasks=full_tasks,
        sliding_window_tasks=swa_tasks,
        linear_checkpoint_boundaries=tuple(linear_boundaries),
        linear_stage_plans=linear_stage_plans,
        producer_linear_composition=dict(producer_plan.linear_container_composition),
        consumer_linear_composition=dict(consumer_plan.linear_container_composition),
        verified_full_coverage_units=full_units,
        verified_swa_coverage_units=swa_units,
        verified_linear_fields=verified_linear_fields,
    )


# Generic attention-kernel page_size constraints for attention backends. Entries specify either an explicit allowed set (`allowed`) or
# power-of-two bounds (`min`/`max`), plus whether the kernel currently supports
# page-cyclic DCP (`interleave_size > 1`).
ATTENTION_BACKEND_PAGE_CONSTRAINTS: Dict[str, Dict[str, Any]] = {
    "flashmla": {"allowed": (64,), "max_page_size": 64, "page_dcp_supported": True},
    "trtllm_mla": {"allowed": (32, 64), "max_page_size": 64, "page_dcp_supported": True},
    "cutedsl_mla": {"allowed": (32, 64), "max_page_size": 64, "page_dcp_supported": False},
    "dsa": {"allowed": (64,), "max_page_size": 64, "page_dcp_supported": True},
    "hpc_ops": {"allowed": (64,), "max_page_size": 64, "page_dcp_supported": False},
    "trtllm_mha": {"allowed": (16, 32, 64, 128), "max_page_size": 128, "page_dcp_supported": True},
    "fa4": {"allowed": (128,), "max_page_size": 128, "page_dcp_supported": True},
    "fa3": {"power_of_two": True, "min_page_size": 1, "max_page_size": 1024, "page_dcp_supported": True},
    "flashinfer": {"power_of_two": True, "min_page_size": 1, "max_page_size": 1024, "page_dcp_supported": True},
    "triton": {"power_of_two": True, "min_page_size": 1, "max_page_size": 1024, "page_dcp_supported": True},
    "ascend_mla": {"allowed": (64, 128), "max_page_size": 128, "page_dcp_supported": True},
    "ascend_dsa": {"allowed": (128,), "max_page_size": 128, "page_dcp_supported": True},
    "msa": {"allowed": (128,), "max_page_size": 128, "page_dcp_supported": True},
    "gluon_mha": {"allowed": (64,), "max_page_size": 64, "page_dcp_supported": True},
}


def validate_hybrid_page_and_dcp_constraints(
    *,
    attention_backend: Optional[str],
    compute_page_size: int,
    dcp_size: int = 1,
    dcp_interleave_size: int = 1,
    has_linear_state: bool = False,
    linear_chunk_size: int = 64,
    checkpoint_stride_tokens: int = 0,
    linear_packed_target_page_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate Attention kernel page_size limits, Linear state alignment, and
    page-level DCP geometry at startup.

    Raises ``ValueError`` if combining Linear state padding/packing with Full
    Attention would force a ``page_size`` beyond what the configured attention
    kernel supports, or if DCP interleave / Linear chunk divisibility fails.
    """
    if isinstance(compute_page_size, bool) or not isinstance(compute_page_size, int) or compute_page_size <= 0:
        raise ValueError(f"compute_page_size must be a positive integer, got {compute_page_size!r}")
    if isinstance(dcp_size, bool) or not isinstance(dcp_size, int) or dcp_size < 1:
        raise ValueError(f"dcp_size must be a positive integer, got {dcp_size!r}")
    if isinstance(dcp_interleave_size, bool) or not isinstance(dcp_interleave_size, int) or dcp_interleave_size < 1:
        raise ValueError(f"dcp_interleave_size must be a positive integer, got {dcp_interleave_size!r}")
    if dcp_size == 1 and dcp_interleave_size > 1:
        raise ValueError(f"dcp_interleave_size={dcp_interleave_size} requires dcp_size > 1")
    if dcp_size > 1 and dcp_interleave_size > 1 and compute_page_size % dcp_interleave_size != 0:
        raise ValueError(
            f"dcp_interleave_size ({dcp_interleave_size}) must divide compute_page_size ({compute_page_size})"
        )
    if dcp_size > 1 and dcp_interleave_size != compute_page_size:
        raise ValueError(
            f"Omni Data Flow requires page-level DCP (dcp_interleave_size == compute_page_size == "
            f"{compute_page_size}) under dcp_size={dcp_size}, got dcp_interleave_size={dcp_interleave_size}; "
            f"pass --dcp-interleave-size {compute_page_size} (or omit to default to page_size)."
        )

    backend_key = str(attention_backend).strip().lower() if attention_backend else ""
    constraint = ATTENTION_BACKEND_PAGE_CONSTRAINTS.get(backend_key)
    max_supported_page_size: Optional[int] = None
    if constraint is not None:
        max_supported_page_size = int(constraint["max_page_size"])
        allowed = constraint.get("allowed")
        if allowed is not None:
            if compute_page_size not in allowed:
                raise ValueError(
                    f"attention_backend={backend_key!r} only supports compute_page_size in "
                    f"{list(allowed)}, got {compute_page_size}"
                )
        else:
            min_ps = int(constraint.get("min_page_size", 1))
            if compute_page_size < min_ps or compute_page_size > max_supported_page_size:
                raise ValueError(
                    f"attention_backend={backend_key!r} supports compute_page_size in "
                    f"[{min_ps}, {max_supported_page_size}], got {compute_page_size}"
                )
            if constraint.get("power_of_two") and (compute_page_size & (compute_page_size - 1)) != 0:
                raise ValueError(
                    f"attention_backend={backend_key!r} requires power-of-two compute_page_size, "
                    f"got {compute_page_size}"
                )
        if dcp_size > 1 and dcp_interleave_size > 1 and not constraint.get("page_dcp_supported", True):
            raise ValueError(
                f"attention_backend={backend_key!r} does not support page-level DCP "
                f"(dcp_interleave_size={dcp_interleave_size} > 1)"
            )

    # Under Pure L1Block(P) Per-Page Ownership, every page in Data Flow has
    # exact size `compute_page_size` (owned cyclically by rank `k % dcp_size`).
    logical_page_tokens = compute_page_size
    if has_linear_state:
        if isinstance(linear_chunk_size, bool) or not isinstance(linear_chunk_size, int) or linear_chunk_size <= 0:
            raise ValueError(f"linear_chunk_size must be a positive integer, got {linear_chunk_size!r}")
        if max(linear_chunk_size, compute_page_size) % min(linear_chunk_size, compute_page_size) != 0:
            raise ValueError(
                f"Linear state chunk_size ({linear_chunk_size}) and compute_page_size ({compute_page_size}) "
                f"must divide one another"
            )
        if checkpoint_stride_tokens > 0 and checkpoint_stride_tokens % logical_page_tokens != 0:
            raise ValueError(
                f"Linear checkpoint_stride_tokens ({checkpoint_stride_tokens}) must be a multiple of "
                f"logical_page_tokens ({logical_page_tokens})"
            )
        if linear_packed_target_page_tokens is not None:
            target_ps = int(linear_packed_target_page_tokens)
            if target_ps <= 0:
                raise ValueError(f"linear_packed_target_page_tokens must be positive, got {target_ps!r}")
            if max_supported_page_size is not None and target_ps > max_supported_page_size:
                raise ValueError(
                    f"Combining Linear state into a merged attention page of {target_ps} tokens "
                    f"exceeds attention_backend={backend_key!r} max supported page_size ({max_supported_page_size}); "
                    f"keep Full Attention at compute_page_size={compute_page_size} and pack Linear states "
                    f"in an independent state_slots/PackedState container."
                )

    zero_copy_direct_slice = dcp_size == 1 or dcp_interleave_size == compute_page_size
    return {
        "attention_backend": backend_key or None,
        "compute_page_size": compute_page_size,
        "dcp_size": dcp_size,
        "dcp_interleave_size": dcp_interleave_size,
        "logical_page_tokens": logical_page_tokens,
        "max_supported_page_size": max_supported_page_size,
        "zero_copy_direct_slice": zero_copy_direct_slice,
    }


