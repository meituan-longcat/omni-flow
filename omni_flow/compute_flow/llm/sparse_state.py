"""Shared Compute Flow sparse-state auto-derivation for SGLang and TokenSpeed.

Derives Data Flow sparse attachment policies strictly from HuggingFace
`config.json` structural attributes (layer_types, sliding_window, linear/mamba
config) and runtime pool geometry—never branching on model or checkpoint names.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional


@dataclass(frozen=True)
class SparseAttachmentConfig:
    name: str
    stride: Optional[int] = None
    window_tokens: Optional[int] = None
    attach_to_terminal_page: bool = True
    publish_scope: str = "checkpoint_stride"
    prefill_on_missing: str = "rollback_to_anchor"
    decode_on_missing: str = "error"
    allow_semantic_absence: bool = False

    def required_slots(self, page_size: int) -> int:
        page = max(1, int(page_size))
        if self.window_tokens is not None and self.window_tokens > 0:
            return max(1, int(math.ceil(self.window_tokens / page)))
        return 1

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "attach_to_terminal_page": self.attach_to_terminal_page,
            "publish_scope": self.publish_scope,
            "prefill_on_missing": self.prefill_on_missing,
            "decode_on_missing": self.decode_on_missing,
            "allow_semantic_absence": self.allow_semantic_absence,
        }
        if self.stride is not None:
            out["stride"] = int(self.stride)
        if self.window_tokens is not None:
            out["window_tokens"] = int(self.window_tokens)
        return out


@dataclass(frozen=True)
class SparseStatePlan:
    page_size: int
    allow_partial_cow: bool = True
    attachments: tuple[SparseAttachmentConfig, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_size": int(self.page_size),
            "allow_partial_cow": bool(self.allow_partial_cow),
            "attachments": [att.to_dict() for att in self.attachments],
        }


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _resolve_text_config(raw_config: Any) -> Any:
    if raw_config is None:
        return {}
    text_cfg = _get_field(raw_config, "text_config")
    if text_cfg is not None:
        return text_cfg
    thinker = _get_field(raw_config, "thinker_config")
    if thinker is not None:
        nested = _get_field(thinker, "text_config")
        return nested if nested is not None else thinker
    return raw_config


def _detect_sliding_window(cfg: Any) -> Optional[int]:
    for key in ("sliding_window_size", "sliding_window", "window_size"):
        value = _get_field(cfg, key)
        if isinstance(value, int) and value > 0:
            return value
    return None


def _detect_linear_state(cfg: Any) -> bool:
    layer_types = _get_field(cfg, "layer_types") or ()
    if any(t in ("linear_attention", "mamba", "ssm", "gated_deltanet") for t in layer_types):
        return True
    if isinstance(_get_field(cfg, "linear_attn_config"), Mapping):
        return True
    if _get_field(cfg, "mamba_d_state") is not None or _get_field(cfg, "ssm_state_size") is not None:
        return True
    if _get_field(cfg, "linear_num_heads") is not None and _get_field(cfg, "linear_head_dim") is not None:
        return True
    return False


def derive_sparse_state_plan(
    raw_model_config: Any,
    *,
    page_size: int,
    overrides: Optional[Mapping[str, Any]] = None,
) -> SparseStatePlan:
    """Auto-derive the engine-agnostic `SparseStatePlan` from `config.json`.

    Shared by both SGLang and TokenSpeed adapters. Optional generic runtime
    overrides (`mamba_track_interval`, `swa_publish_scope`,
    `allow_partial_cow`, `decode_on_missing`) remain
    supported without any model-identity branching.
    """
    cfg = _resolve_text_config(raw_model_config)
    opts = dict(overrides or {})
    page = max(1, int(page_size))
    allow_partial_cow = bool(opts.get("allow_partial_cow", True))
    decode_policy = str(opts.get("decode_on_missing", "error"))
    attachments: List[SparseAttachmentConfig] = []
    raw_macro_tokens = opts.get("macro_page_tokens")
    if raw_macro_tokens is None:
        env_count = os.environ.get("OMNI_FLOW_REDIS_MACRO_PAGE_COUNT", "").strip()
        env_tokens = os.environ.get("OMNI_FLOW_REDIS_MACRO_PAGE_TOKENS", "").strip()
        if env_count.isdigit() and int(env_count) > 1:
            raw_macro_tokens = int(env_count) * page
        elif env_tokens.isdigit() and int(env_tokens) > page and int(env_tokens) % page == 0:
            raw_macro_tokens = int(env_tokens)
    macro_tokens = int(raw_macro_tokens or 0)
    if macro_tokens <= page or macro_tokens % page != 0:
        macro_tokens = 0

    has_linear = _detect_linear_state(cfg)
    if has_linear:
        raw_interval = opts.get("mamba_track_interval")
        if raw_interval == "auto" or raw_interval is None:
            raw_interval = _get_field(cfg, "mamba_track_interval") or page
        stride = (
            macro_tokens
            if macro_tokens > 0
            else max(page, int(math.ceil(int(raw_interval) / page)) * page)
        )
        attachments.append(
            SparseAttachmentConfig(
                name="linear_state",
                stride=stride,
                window_tokens=None,
                attach_to_terminal_page=True,
                publish_scope=str(opts.get("linear_publish_scope", "checkpoint_stride")),
                prefill_on_missing=str(opts.get("prefill_on_missing", "rollback_to_anchor")),
                decode_on_missing=decode_policy,
            )
        )

    window_size = _detect_sliding_window(cfg)
    if window_size is not None and window_size > 0:
        aligned_window = max(page, int(math.ceil(window_size / page)) * page)
        default_scope = "checkpoint_stride"
        if "publish_swa" in opts and opts["publish_swa"] is not None:
            publish_swa = bool(opts["publish_swa"])
            derived_from_bool = "checkpoint_stride" if publish_swa else "pd_handoff_only"
            if "swa_publish_scope" in opts and str(opts["swa_publish_scope"]) != derived_from_bool:
                raise ValueError(
                    f"conflicting SWA publication settings: publish_swa={publish_swa!r} vs "
                    f"swa_publish_scope={opts['swa_publish_scope']!r}"
                )
            swa_scope = derived_from_bool
        else:
            swa_scope = str(opts.get("swa_publish_scope", default_scope))
        if swa_scope not in ("all_pages", "checkpoint_stride", "pd_handoff_only"):
            raise ValueError(f"unsupported swa_publish_scope: {swa_scope!r}")
        attachments.append(
            SparseAttachmentConfig(
                name="swa_kv",
                stride=macro_tokens if macro_tokens > 0 else None,
                window_tokens=aligned_window,
                attach_to_terminal_page=True,
                publish_scope=swa_scope,
                prefill_on_missing=str(opts.get("prefill_on_missing", "rollback_to_anchor")),
                # PD handoff / Decode strictly requires SWA transmission even when
                # ordinary cache publication disables SWA (`publish_swa=False`).
                decode_on_missing="error",
            )
        )

    return SparseStatePlan(
        page_size=page,
        allow_partial_cow=allow_partial_cow,
        attachments=tuple(attachments),
    )
