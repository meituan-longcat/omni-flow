"""Generic Cache-Aware routing helper for Entry graph nodes (`entry.cache_route`).

Shared across text-only and multimodal pipelines (no model-specific branching):
1. Expands placeholder `pad_token_id` spans in `full_text_ids` using
   encoder-returned `(hash_id, token_len)` pairs (repeating `hash_id` `len`
   times) to construct canonical `sequence_hash_ids` aligned with `kv_cache`.
2. Queries Data Flow via native async `ServiceRegistry.query_cache_affinity_async`
   to obtain per-role Top-K matched token summaries (no page IDs returned;
   empty list `[]` when no replica has a prefix hit).
3. Decides `to_short_prefill` vs `to_long_prefill` (preferring high-hit warm
   short Prefill over cold long Prefill) so downstream independent Prefill roles
   are activated directly through graph `inputs_or`.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from omni_flow.utils.native_runtime import asyncio as bridge_asyncio
from omni_flow.compute_flow.defaults import (
    CACHE_ROUTE_DEFAULT_PAGE_TOKENS,
    CACHE_ROUTE_DEFAULT_PROBE_TIMEOUT_MS,
    CACHE_ROUTE_DEFAULT_REVISION,
    CACHE_ROUTE_DEFAULT_SHORT_MAX_UNCACHED_TOKENS,
    CACHE_ROUTE_DEFAULT_TOP_K,
    CACHE_ROUTE_DEFAULT_WARM_HIT_RATIO_THRESHOLD,
)


@dataclass(frozen=True)
class CacheRoutePolicy:
    short_prefill_role: str = "llm_prefill"
    long_prefill_role: Optional[str] = "llm_prefill_long"
    decode_role: str = "llm"
    parameter: str = "kv_cache"
    revision: str = CACHE_ROUTE_DEFAULT_REVISION
    schema: str = "native-paged-v2"
    component: str = "*"
    page_tokens: int = CACHE_ROUTE_DEFAULT_PAGE_TOKENS
    macro_page_tokens: int = 0
    session_routing_enabled: bool = True
    top_k: int = CACHE_ROUTE_DEFAULT_TOP_K
    probe_timeout_ms: int = CACHE_ROUTE_DEFAULT_PROBE_TIMEOUT_MS
    short_max_uncached_tokens: int = CACHE_ROUTE_DEFAULT_SHORT_MAX_UNCACHED_TOKENS
    warm_max_primary_uncached_tokens: Optional[int] = None
    warm_hit_ratio_threshold: float = CACHE_ROUTE_DEFAULT_WARM_HIT_RATIO_THRESHOLD
    secondary_feedback_to_primary: bool = False
    branch_rules: Tuple[Mapping[str, Any], ...] = ()
    default_branch: str = "short"

    @classmethod
    def from_config(cls, cfg: Optional[Mapping[str, Any]]) -> "CacheRoutePolicy":
        cfg = cfg or {}
        raw_rules = cfg.get("rules")
        rules = (
            tuple(r for r in raw_rules if isinstance(r, Mapping))
            if isinstance(raw_rules, (list, tuple))
            else ()
        )
        env_macro_tokens = os.environ.get("OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS")
        default_macro_tokens = (
            max(0, int(env_macro_tokens))
            if env_macro_tokens and env_macro_tokens.strip().isdigit()
            else cls.macro_page_tokens
        )
        return cls(
            short_prefill_role=str(cfg.get("short_prefill_role", cls.short_prefill_role)),
            long_prefill_role=(
                None
                if "long_prefill_role" in cfg and not cfg.get("long_prefill_role")
                else str(cfg.get("long_prefill_role", cls.long_prefill_role))
            ),
            decode_role=str(cfg.get("decode_role", cls.decode_role)),
            parameter=str(cfg.get("global_parameter", cfg.get("parameter", cls.parameter))),
            revision=str(cfg.get("revision", cls.revision)),
            schema=str(cfg.get("schema", cls.schema)),
            component=str(cfg.get("component", cls.component)),
            page_tokens=max(1, int(cfg.get("page_tokens", cls.page_tokens))),
            macro_page_tokens=max(0, int(cfg.get("macro_page_tokens", default_macro_tokens))),
            session_routing_enabled=bool(
                cfg.get("session_routing_enabled", cls.session_routing_enabled)
            ),
            top_k=max(1, int(cfg.get("top_k", cls.top_k))),
            probe_timeout_ms=max(1, int(cfg.get("probe_timeout_ms", cls.probe_timeout_ms))),
            short_max_uncached_tokens=max(
                0,
                int(
                    cfg.get(
                        "short_max_uncached_tokens",
                        cfg.get("max_primary_uncached_tokens", cls.short_max_uncached_tokens),
                    )
                ),
            ),
            warm_max_primary_uncached_tokens=(
                max(0, int(cfg["warm_max_primary_uncached_tokens"]))
                if cfg.get("warm_max_primary_uncached_tokens") is not None
                else None
            ),
            warm_hit_ratio_threshold=float(
                cfg.get("warm_hit_ratio_threshold", cls.warm_hit_ratio_threshold)
            ),
            secondary_feedback_to_primary=bool(
                cfg.get("secondary_feedback_to_primary", cls.secondary_feedback_to_primary)
            ),
            branch_rules=rules,
            default_branch=str(cfg.get("default_branch", cls.default_branch) or "short"),
        )


def _normalize_hash_int(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text, 0)
        except ValueError:
            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
            return int.from_bytes(digest, "little", signed=False) & 0x7FFFFFFF
    if hasattr(value, "item"):
        return int(value.item())
    raise TypeError(f"unsupported modality hash_id type: {type(value).__name__}")


def build_sequence_hash_ids(
    full_text_ids: Sequence[int],
    *,
    pad_token_id: Optional[int] = None,
    modality_hash_ids: Sequence[Any] = (),
    modality_token_lens: Sequence[int] = (),
    modality_offsets: Sequence[int] = (),
    modality_source_lengths: Sequence[int] = (),
) -> List[int]:
    """Expand `full_text_ids` by replacing each `pad_token_id` span with
    `modality_hash_id` repeated `modality_token_len` times.

    Supports two upstream conventions:
    1. One `pad_token_id` sentinel per modality item in `full_text_ids`
       (replaced with `[hash_i] * len_i`).
    2. Pre-expanded `pad_token_id` runs of length `len_i` (each run replaced
       in-place with `[hash_i] * len_i`).
    For text-only requests (`modality_hash_ids` empty), returns `full_text_ids`
    verbatim as ints.
    """
    tokens = [int(t) for t in full_text_ids]
    if not modality_hash_ids:
        return tokens
    if len(modality_hash_ids) != len(modality_token_lens):
        raise ValueError(
            f"modality_hash_ids ({len(modality_hash_ids)}) and "
            f"modality_token_lens ({len(modality_token_lens)}) length mismatch"
        )
    hashes = [_normalize_hash_int(h) for h in modality_hash_ids]
    lens = [max(0, int(n)) for n in modality_token_lens]

    runs: List[Tuple[int, int]] = []
    if len(modality_offsets) == len(hashes) and len(modality_source_lengths) == len(hashes):
        spans = [(int(o), int(l)) for o, l in zip(modality_offsets, modality_source_lengths)]
        cursor = 0
        for offset, length in spans:
            if offset < cursor or length <= 0 or offset + length > len(tokens):
                raise ValueError(
                    f"invalid modality span ({offset}, {length}) for token sequence "
                    f"length {len(tokens)} (cursor={cursor})"
                )
            runs.append((offset, offset + length))
            cursor = offset + length
    elif modality_offsets or modality_source_lengths:
        if len(modality_offsets) != len(modality_source_lengths) or len(modality_offsets) != len(hashes):
            raise ValueError(
                f"modality_offsets ({len(modality_offsets)}) and modality_source_lengths "
                f"({len(modality_source_lengths)}) must match modality count ({len(hashes)})"
            )
    if not runs:
        if pad_token_id is None:
            raise ValueError("pad_token_id is required when modality items are present")
        pad = int(pad_token_id)
        idx = 0
        total = len(tokens)
        while idx < total:
            if tokens[idx] == pad:
                start = idx
                while idx < total and tokens[idx] == pad:
                    idx += 1
                runs.append((start, idx))
            else:
                idx += 1
        if len(runs) != len(hashes):
            raise ValueError(
                f"pad_token_id runs ({len(runs)}) do not match modality count ({len(hashes)})"
            )

    expanded: List[int] = []
    cursor = 0
    for (start, end), hash_val, target_len in zip(runs, hashes, lens):
        expanded.extend(tokens[cursor:start])
        expanded.extend(
            (hash_val ^ (pos * 2654435761)) & 0x7FFFFFFF
            for pos in range(target_len)
        )
        cursor = end
    expanded.extend(tokens[cursor:])
    return expanded


def decide_prefill_branch(
    total_tokens: int,
    affinity_by_role: Mapping[str, Sequence[Mapping[str, Any]]],
    policy: CacheRoutePolicy,
    *,
    primary_available: bool = True,
    long_prefill_available: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    """Choose `"short"` or `"long"` Prefill role based on cached/uncached tokens.

    Priority:
    1. If `long_prefill_role` is absent or unavailable -> `"short"`.
    2. Prefer warm/mostly-cached requests on `short_prefill_role`: if the best
       short candidate satisfies `matched_tokens / total_tokens >= warm_hit_ratio_threshold`
       OR `uncached_tokens <= short_max_uncached_tokens`, route to `"short"`.
    3. Otherwise if minimum uncached tokens across short/long exceeds
       `short_max_uncached_tokens`, route to `"long"`.
    """
    short_hits = list(affinity_by_role.get(policy.short_prefill_role) or ())
    long_hits = (
        list(affinity_by_role.get(policy.long_prefill_role) or ())
        if policy.long_prefill_role
        else []
    )
    best_short = short_hits[0] if short_hits else None
    best_long = long_hits[0] if long_hits else None

    short_matched = int(best_short.get("matched_tokens", 0)) if best_short else 0
    short_uncached = max(0, total_tokens - short_matched)
    short_hit_ratio = (short_matched / total_tokens) if total_tokens > 0 else 0.0

    long_matched = int(best_long.get("matched_tokens", 0)) if best_long else 0
    long_uncached = max(0, total_tokens - long_matched)
    long_hit_ratio = (long_matched / total_tokens) if total_tokens > 0 else 0.0

    metrics = {
        "total_tokens": total_tokens,
        "short_matched_tokens": short_matched,
        "short_uncached_tokens": short_uncached,
        "short_hit_ratio": short_hit_ratio,
        "long_matched_tokens": long_matched,
        "long_uncached_tokens": long_uncached,
        "long_hit_ratio": long_hit_ratio,
    }

    def _matches_rule(rule: Mapping[str, Any]) -> bool:
        when = rule.get("when")
        if not isinstance(when, Mapping):
            return True
        for key, cond in when.items():
            if key == "min_total_tokens" and total_tokens < int(cond):
                return False
            elif key == "max_total_tokens" and total_tokens > int(cond):
                return False
            elif key == "min_uncached_tokens" and short_uncached < int(cond):
                return False
            elif key == "max_uncached_tokens" and short_uncached > int(cond):
                return False
            elif key == "min_short_hit_ratio" and short_hit_ratio < float(cond):
                return False
            elif key == "max_short_hit_ratio" and short_hit_ratio > float(cond):
                return False
            elif key == "min_long_hit_ratio" and long_hit_ratio < float(cond):
                return False
            elif key == "long_matched_gt_short" and bool(cond) != (long_matched > short_matched):
                return False
            elif key in metrics and isinstance(cond, Mapping):
                val = float(metrics[key])
                if "gt" in cond and not (val > float(cond["gt"])):
                    return False
                if "gte" in cond and not (val >= float(cond["gte"])):
                    return False
                if "lt" in cond and not (val < float(cond["lt"])):
                    return False
                if "lte" in cond and not (val <= float(cond["lte"])):
                    return False
        return True

    if not primary_available and (not policy.long_prefill_role or not long_prefill_available):
        raise RuntimeError(
            f"no routable replica available for primary role '{policy.short_prefill_role}'"
            + (
                f" or secondary role '{policy.long_prefill_role}'"
                if policy.long_prefill_role
                else ""
            )
        )
    if not primary_available and policy.long_prefill_role and long_prefill_available:
        branch = "long"
        reason = "primary_role_unavailable"
    elif not policy.long_prefill_role or not long_prefill_available:
        branch = "short"
        reason = "long_prefill_unavailable"
    elif policy.branch_rules:
        branch = policy.default_branch if policy.default_branch in ("short", "long") else "short"
        reason = "json_default_branch"
        for idx, rule in enumerate(policy.branch_rules):
            target = str(rule.get("branch") or "").strip()
            if target not in ("short", "long"):
                continue
            if _matches_rule(rule):
                branch = target
                reason = str(rule.get("name") or f"json_rule_{idx}")
                break
    elif best_short is not None and (
        (
            short_hit_ratio >= policy.warm_hit_ratio_threshold
            and short_uncached
            <= max(
                policy.short_max_uncached_tokens,
                policy.warm_max_primary_uncached_tokens
                if policy.warm_max_primary_uncached_tokens is not None
                else policy.short_max_uncached_tokens,
            )
        )
        or short_uncached <= policy.short_max_uncached_tokens
    ):
        branch = "short"
        reason = "warm_short_cache_hit"
    elif total_tokens <= policy.short_max_uncached_tokens:
        branch = "short"
        reason = "short_prompt"
    elif best_long is not None and long_matched > short_matched and long_uncached > policy.short_max_uncached_tokens:
        branch = "long"
        reason = "long_prefill_cache_hit"
    elif short_uncached > policy.short_max_uncached_tokens:
        branch = "long"
        reason = "long_cold_uncached_prompt"
    else:
        branch = "short"
        reason = "default_short"

    hints = build_cache_route_hints(
        branch=branch,
        reason=reason,
        total_tokens=total_tokens,
        affinity_by_role=affinity_by_role,
        policy=policy,
    )
    return branch, hints


def build_cache_route_hints(
    *,
    branch: str,
    reason: str,
    total_tokens: int,
    affinity_by_role: Mapping[str, Sequence[Mapping[str, Any]]],
    policy: CacheRoutePolicy,
) -> Dict[str, Any]:
    """Construct canonical `cache_affinity_hints/v1` and per-role `GlobalParameters`
    subscription tables for a chosen `"short"` / `"long"` producer branch.

    Shared by `decide_prefill_branch` and derived `EntryImpl.decide_cache_route_branch`
    overrides so subclasses only customize branch selection without re-implementing
    hint/subscription schemas.
    """
    selected_producer = (
        policy.long_prefill_role
        if (branch == "long" and policy.long_prefill_role)
        else policy.short_prefill_role
    )
    active_roles = [selected_producer]
    if policy.decode_role and policy.decode_role not in active_roles:
        active_roles.append(policy.decode_role)
    logical_gp = policy.parameter.rsplit(":", 1)[-1]
    active_param_roles: Dict[str, List[str]] = {logical_gp: list(active_roles)}
    if logical_gp != policy.parameter:
        active_param_roles[policy.parameter] = list(active_roles)
    role_subscriptions: Dict[str, Dict[str, List[Dict[str, str]]]] = {}
    secondary_upstream: List[Dict[str, str]] = (
        [{"role": policy.short_prefill_role, "placement": "below_l1"}]
        if (
            branch == "long"
            and policy.secondary_feedback_to_primary
            and policy.short_prefill_role
            and policy.short_prefill_role != selected_producer
        )
        else []
    )
    if policy.decode_role and policy.decode_role != selected_producer:
        role_subscriptions[selected_producer] = {
            "upstream": secondary_upstream,
            "downstream": [{"role": policy.decode_role}],
            "peers": [],
        }
        role_subscriptions[policy.decode_role] = {
            "upstream": [{"role": selected_producer}],
            "downstream": [],
            "peers": [],
        }
    else:
        role_subscriptions[selected_producer] = {
            "upstream": secondary_upstream,
            "downstream": [],
            "peers": [],
        }
    parameter_subscriptions: Dict[str, Any] = {logical_gp: role_subscriptions}
    if logical_gp != policy.parameter:
        parameter_subscriptions[policy.parameter] = role_subscriptions

    return {
        "schema": "cache_affinity_hints/v1",
        "parameter": policy.parameter,
        "global_parameter": logical_gp,
        "page_tokens": policy.page_tokens,
        "macro_page_tokens": policy.macro_page_tokens,
        "total_tokens": total_tokens,
        "branch": branch,
        "reason": reason,
        "selected_producer_role": selected_producer,
        "secondary_dispatched": branch == "long",
        "active_parameter_roles": active_param_roles,
        "parameter_subscriptions": parameter_subscriptions,
        "by_role": {
            role: [dict(item) for item in rows]
            for role, rows in affinity_by_role.items()
        },
    }


def resolve_data_flow_namespace(
    config: Optional[Mapping[str, Any]],
    resource_config: Optional[Mapping[str, Any]] = None,
) -> str:
    import os

    env_fp = (
        os.environ.get("OMNI_FLOW_CACHE_FINGERPRINT")
        or os.environ.get("OMNI_FLOW_MODEL_VERSION")
        or ""
    ).strip()
    if env_fp:
        return env_fp
    if isinstance(resource_config, Mapping):
        ver_cfg = (resource_config.get("resources") or {}).get("version")
        if isinstance(ver_cfg, Mapping) and ver_cfg.get("model_version"):
            return str(ver_cfg["model_version"]).strip()
    if isinstance(resource_config, Mapping):
        groups = (resource_config.get("resources") or {}).get("resource_groups") or ()
        for group in groups:
            mm = group.get("memory_manager") if isinstance(group, Mapping) else None
            if not isinstance(mm, Mapping):
                continue
            ns = mm.get("global_params_namespace")
            if ns:
                return str(ns)
            model = mm.get("global_params_model_path")
            if model:
                return "dfv2-" + hashlib.sha256(str(model).encode("utf-8")).hexdigest()[:32]
    if isinstance(config, Mapping):
        ns = config.get("global_params_namespace")
        if ns:
            return str(ns)
        model = config.get("global_params_model_path") or config.get("model_path")
        if model:
            return "dfv2-" + hashlib.sha256(str(model).encode("utf-8")).hexdigest()[:32]
    return "dfv2-default"


def resolve_data_flow_parameter_identity(
    *,
    policy: CacheRoutePolicy,
    backend_config: Optional[Mapping[str, Any]] = None,
    resource_config: Optional[Mapping[str, Any]] = None,
    native_revision: Optional[str] = None,
) -> Tuple[str, str, str, str]:
    """Resolve canonical Data Flow `(parameter, revision, schema, component)` for KV prefix lookup."""
    import os

    model_root = None
    if isinstance(resource_config, Mapping):
        groups = (resource_config.get("resources") or {}).get("resource_groups") or ()
        for group in groups:
            mm = group.get("memory_manager") if isinstance(group, Mapping) else None
            if isinstance(mm, Mapping):
                model_root = mm.get("global_params_model_path") or mm.get("global_params_namespace")
                if model_root:
                    break
    if not model_root and isinstance(backend_config, Mapping):
        model_root = backend_config.get("global_params_model_path") or backend_config.get("model_path")

    parameter = policy.parameter
    if ":" not in parameter and model_root:
        parameter = f"{model_root}:{parameter}"

    revision = (
        policy.revision
        or native_revision
        or os.environ.get("OMNI_FLOW_V2_NATIVE_REVISION")
        or os.environ.get("OMNI_FLOW_CACHE_FINGERPRINT")
        or os.environ.get("OMNI_FLOW_MODEL_VERSION")
        or "v1"
    )
    schema = policy.schema or "native-paged-v2"
    component = policy.component or "*"
    return str(parameter), str(revision), str(schema), str(component)


async def route_cache_aware_async(
    *,
    registry: Any,
    namespace: str,
    full_text_ids: Sequence[int],
    policy: CacheRoutePolicy,
    pad_token_id: Optional[int] = None,
    modality_hash_ids: Sequence[Any] = (),
    modality_token_lens: Sequence[int] = (),
    modality_offsets: Sequence[int] = (),
    modality_source_lengths: Sequence[int] = (),
    primary_available: bool = True,
    long_prefill_available: bool = True,
    session_id: Optional[str] = None,
    branch_decider: Optional[Callable[..., Tuple[str, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Full async cache-aware routing execution for `entry.cache_route`."""
    decider = branch_decider or decide_prefill_branch
    sequence_hash_ids = build_sequence_hash_ids(
        full_text_ids,
        pad_token_id=pad_token_id,
        modality_hash_ids=modality_hash_ids,
        modality_token_lens=modality_token_lens,
        modality_offsets=modality_offsets,
        modality_source_lengths=modality_source_lengths,
    )
    target_roles = [policy.short_prefill_role, policy.decode_role]
    if policy.long_prefill_role:
        target_roles.append(policy.long_prefill_role)

    affinity_by_role: Dict[str, List[Dict[str, Any]]] = {r: [] for r in target_roles}
    effective_primary_available = bool(primary_available)
    effective_long_available = bool(policy.long_prefill_role and long_prefill_available)
    if registry is not None and hasattr(registry, "query_cache_affinity_async"):
        from omni_flow.control_flow import native as cf_native
        native_kwargs: Dict[str, Any] = dict(
            namespace=namespace,
            parameter=policy.parameter,
            revision=policy.revision,
            schema=policy.schema,
            component=policy.component,
            sequence_hash_ids=sequence_hash_ids,
            page_tokens=policy.page_tokens,
            target_roles=target_roles,
            top_k=policy.top_k,
            timeout_ms=policy.probe_timeout_ms,
            macro_page_tokens=policy.macro_page_tokens if policy.macro_page_tokens > 0 else None,
            session_routing_enabled=policy.session_routing_enabled,
        )
        if session_id:
            native_kwargs["session_id"] = str(session_id)
        try:
            res = await bridge_asyncio.call_native(
                registry.query_cache_affinity_async,
                cf_native().NativeCompletionPort,
                **native_kwargs,
            )
        except Exception:
            res = None
        if isinstance(res, Mapping) and isinstance(res.get("by_role"), Mapping):
            affinity_by_role = {
                str(k): list(v or ()) for k, v in res["by_role"].items()
            }

    async def _probe_role_route(role_name: str, *, fresh: bool = False):
        """Probe route availability directly through the routing function with
        `save_decision=False` (no separate liveness interface, no side effects)."""
        if registry is None:
            return None, None
        from omni_flow.control_flow import native as cf_native
        from omni_flow.control_flow.sdk.graph import RoundRobinLoadBalance
        spec_map = {role_name: {f"{role_name}.interface.generate": (RoundRobinLoadBalance(), 1)}}
        sid = str(session_id or "")
        probe_meta = {"cache_affinity_hints": {"by_role": affinity_by_role}}
        decision = None
        if hasattr(registry, "get_route_candidates_async"):
            decision = await bridge_asyncio.call_native(
                registry.get_route_candidates_async,
                cf_native().NativeCompletionPort,
                session_id=sid,
                role_interface_strategy_and_count_map=spec_map,
                session_role_level_only=True,
                request_meta=probe_meta,
                fresh=fresh,
                save_decision=False,
            )
        elif hasattr(registry, "get_route_candidates"):
            try:
                decision = registry.get_route_candidates(
                    sid, spec_map, True, probe_meta, fresh=fresh, save_decision=False
                )
            except TypeError:
                decision = registry.get_route_candidates(sid, spec_map, True, probe_meta, fresh=fresh)
        else:
            return None, None
        routes = decision.routes if hasattr(decision, "routes") else decision
        candidates = ((routes or {}).get(role_name) or {}).get(f"{role_name}.interface.generate") or []
        return (candidates[0] if candidates else None), (decision if hasattr(decision, "commit") else None)

    primary_cand = None
    primary_decision = None
    long_cand = None
    long_decision = None
    if registry is not None and (
        hasattr(registry, "get_route_candidates_async") or hasattr(registry, "get_route_candidates")
    ):
        primary_cand, primary_decision = await _probe_role_route(policy.short_prefill_role)
        effective_primary_available = primary_cand is not None
        if policy.long_prefill_role and not effective_primary_available:
            long_cand, long_decision = await _probe_role_route(policy.long_prefill_role)
            effective_long_available = long_cand is not None
            if not effective_long_available:
                primary_cand, primary_decision = await _probe_role_route(policy.short_prefill_role, fresh=True)
                effective_primary_available = primary_cand is not None
                if not effective_primary_available:
                    long_cand, long_decision = await _probe_role_route(policy.long_prefill_role, fresh=True)
                    effective_long_available = long_cand is not None
        elif not policy.long_prefill_role and not effective_primary_available:
            primary_cand, primary_decision = await _probe_role_route(policy.short_prefill_role, fresh=True)
            effective_primary_available = primary_cand is not None
        elif policy.long_prefill_role:
            branch_preview, _ = decider(
                total_tokens=len(sequence_hash_ids),
                affinity_by_role=affinity_by_role,
                policy=policy,
                primary_available=True,
                long_prefill_available=True,
            )
            if branch_preview == "long":
                long_cand, long_decision = await _probe_role_route(policy.long_prefill_role)
                effective_long_available = long_cand is not None

    branch, hints = decider(
        total_tokens=len(sequence_hash_ids),
        affinity_by_role=affinity_by_role,
        policy=policy,
        primary_available=effective_primary_available,
        long_prefill_available=effective_long_available,
    )
    selected_producer = (
        policy.long_prefill_role
        if (branch == "long" and policy.long_prefill_role)
        else policy.short_prefill_role
    )
    chosen_cand, chosen_decision = (
        (long_cand, long_decision)
        if (branch == "long" and policy.long_prefill_role)
        else (primary_cand, primary_decision)
    )
    if chosen_cand is None and registry is not None and (
        hasattr(registry, "get_route_candidates_async") or hasattr(registry, "get_route_candidates")
    ):
        chosen_cand, chosen_decision = await _probe_role_route(selected_producer)
    eval_committed = False
    if chosen_decision is not None:
        if hasattr(chosen_decision, "commit_async"):
            from omni_flow.control_flow import native as cf_native
            await bridge_asyncio.call_native(
                chosen_decision.commit_async,
                cf_native().NativeCompletionPort,
            )
            eval_committed = True
        elif hasattr(chosen_decision, "commit"):
            chosen_decision.commit()
            eval_committed = True
    if chosen_cand is not None and isinstance(hints, dict):
        pin_entry = {
            "instance_id": str(chosen_cand.get("instance_id") if isinstance(chosen_cand, Mapping) else getattr(chosen_cand, "instance_id", "")),
            "boot_id": str(chosen_cand.get("boot_id") if isinstance(chosen_cand, Mapping) else getattr(chosen_cand, "boot_id", "")),
            "ip": str(chosen_cand.get("ip") if isinstance(chosen_cand, Mapping) else getattr(chosen_cand, "ip", "")),
            "port": int(chosen_cand.get("port") if isinstance(chosen_cand, Mapping) else getattr(chosen_cand, "port", 0)),
            "dp_idx": int(chosen_cand.get("dp_idx") if isinstance(chosen_cand, Mapping) else getattr(chosen_cand, "dp_idx", 0)),
        }
        if eval_committed:
            pin_entry["eval_noted"] = True
            pin_entry["eval_committed"] = True
        if modality_hash_ids:
            pin_entry["strict"] = True
        if pin_entry["instance_id"]:
            pinned_targets = hints.setdefault("pinned_targets", {})
            if isinstance(pinned_targets, dict):
                pinned_targets[selected_producer] = pin_entry
    payload: Dict[str, Any] = {
        "joined_hash_ids": sequence_hash_ids,
        "cache_affinity_hints": hints,
        "route_branch": branch,
    }
    if branch == "long":
        payload["to_long_prefill"] = True
    else:
        payload["to_short_prefill"] = True
    return payload
