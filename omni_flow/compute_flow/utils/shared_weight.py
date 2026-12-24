# SPDX-License-Identifier: Apache-2.0
"""Load 期判别的多进程权重共享（v2）。

设计文档见同目录 ``SHARED_WEIGHT_LOAD_TIME_DISCRIMINATION.md``。核心要点：

* **构造期给真显存**（不再纯 meta）——保证模型 ``__init__`` 里对计算型张量的
  赋值/运算不失效。
* **load 期才判别**真权重 vs 服务特有/临时变量——普通 Parameter 用
  **内容校验和**：load + post-process 前后各算一次，变了=被 checkpoint
  写过=真权重；最终化产生的 flattenable wrapper Parameter 递归发布真实
  packed leaves，而不是共享无 storage 的外壳。
  纯只读、与 Parameter 子类类型无关、对所有写法（含 TP shard ``narrow().copy_``）
  全覆盖；失败方向偏安全（碰撞→判未写→不共享→正确但不省）。
* **owner / follower 严格串行**（哨兵复用 MM ``alloc_shared_weight`` 抢占语义）。
* **禁止 2× 峰值**：owner 逐 param 搬远端即释放本地；follower 对"已确认权重"
  的 name 构造期落 meta、其余真显存。

铁律：复用的必须是权重，绝不错共享；漏判可后补（退化为各实例本地一份，正确）。
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import inspect
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

from omni_flow.utils import logging

logger = logging.getLogger(__name__)


def is_shared_weight_enabled(*, default=False) -> bool:
    """Resolve the global switch against an explicitly supplied policy.

    Engine-specific defaults belong to their adapter. Reading this helper must
    never import an engine or inspect process-global SRT state. A
    caller-supplied default callback is evaluated only without an explicit
    environment choice; it must return the same boolean policy as a value.
    """
    import os
    env_val = os.environ.get("OMNI_FLOW_SHARED_WEIGHT", "").strip().lower()
    if env_val in ("0", "false", "no", "off"):
        return False
    if env_val in ("1", "true", "yes", "on"):
        return True
    return bool(default() if callable(default) else default)


# ---------------------------------------------------------------------------
# 拓扑探测、设备规整、IPC 命名（从 shared_kv_and_weight 迁入；权重共享专用）
# ---------------------------------------------------------------------------


def _detect_tp_size_rank() -> Tuple[int, int]:
    """Read explicitly bound TP; missing topology is never guessed as TP=1."""
    from omni_flow.compute_flow.utils.modeling.backend import active_parallel_binding
    context = active_parallel_binding(required=True).tensor
    return context.world_size, context.rank


def _detect_ep_size_rank() -> Tuple[int, int]:
    """An explicit binding without an expert axis means replicated experts."""
    from omni_flow.compute_flow.utils.modeling.backend import active_parallel_binding
    from omni_flow.compute_flow.utils.modeling.parallel import TensorParallelContext
    context = active_parallel_binding(required=True).expert
    if context is None:
        return 1, 0
    if not isinstance(context, TensorParallelContext):
        raise TypeError("shared expert weights require a rank-local parallel context")
    return context.world_size, context.rank


def _declared_param_axis(param, axis, fallback):
    from omni_flow.compute_flow.utils.modeling.backend import active_parallel_binding
    from omni_flow.compute_flow.utils.modeling.parallel import TensorParallelContext
    binding = active_parallel_binding()
    context = getattr(param, f"_omni_flow_{axis}_context", None)
    size = getattr(param, f"_omni_flow_{axis}_world_size", None)
    rank = getattr(param, f"_omni_flow_{axis}_rank", None)
    if context is not None:
        if not isinstance(context, TensorParallelContext) or binding is None:
            raise ValueError(f"parameter {axis} requires an explicit typed deployment context")
        default = binding.tensor if axis == "tp" else binding.expert
        alternatives = binding.parameter_tensor if axis == "tp" else binding.parameter_expert
        if context != default and context not in alternatives:
            raise ValueError(f"parameter {axis} context is not authorized by deployment binding")
        if (size is not None or rank is not None) and (size, rank) != (context.world_size, context.rank):
            raise ValueError(f"parameter {axis} shard topology differs from its typed context")
        return context.world_size, context.rank
    if size is None and rank is None:
        return fallback()
    if type(size) is not int or type(rank) is not int or size < 1 or not 0 <= rank < size:
        raise ValueError(f"parameter {axis} shard topology must be complete and valid")
    if binding is not None and (size, rank) != fallback():
        raise ValueError(f"parameter {axis} shard topology differs from deployment binding")
    return size, rank


def make_shared_weight_name(param_fqn: str, param: torch.nn.Parameter) -> str:
    """生成 Parameter 的 IPC 唯一名。

    编码格式::

        ``{fqn}.dim{D}_off{S}_len{L}``     # TP 切分时
        ``{fqn}.dim{D}_rank{R}_of{N}``     # 通用/packed TP 参数
        ``...ep_off{R}_len1``               # EP 切分时（MoE expert）
        bare fqn                            # 既不 TP 也不 EP

    不同 TP/EP 拓扑产生不同名称，自动避免拓扑不一致的两个 role 撞名。
    """
    suffix_parts: List[str] = []

    tp_dim: Optional[int] = None
    if hasattr(param, "output_dim"):
        tp_dim = int(param.output_dim)
    elif hasattr(param, "input_dim"):
        tp_dim = int(param.input_dim)

    if tp_dim is not None:
        # Parameters may carry their immutable construction topology. Other
        # engine layers use the binding held across build/load/postprocess/share.
        tp_size, tp_rank = _declared_param_axis(param, "tp", _detect_tp_size_rank)
        if tp_size > 1:
            if hasattr(param, "_omni_flow_shard"):
                # Packed QKV/gate-up shards are not one contiguous source
                # interval, so encode rank/topology rather than a false offset.
                suffix_parts.append(f"dim{tp_dim}_rank{tp_rank}_of{tp_size}")
            else:
                shard_size = int(param.shape[tp_dim])
                start = tp_rank * shard_size
                suffix_parts.append(f"dim{tp_dim}_off{start}_len{shard_size}")

    if "experts." in param_fqn:
        ep_size, ep_rank = _declared_param_axis(param, "ep", _detect_ep_size_rank)
        if ep_size > 1:
            suffix_parts.append(f"ep_off{ep_rank}_len1")

    if suffix_parts:
        return f"{param_fqn}." + ".".join(suffix_parts)
    return param_fqn


def _empty_accelerator_cache(device: str) -> None:
    dev_type = str(device).split(":", 1)[0].lower()
    if dev_type in ("cpu", "ssd", ""):
        return
    from omni_flow.compute_flow.utils.device import get_device_backend

    try:
        get_device_backend(dev_type).empty_cache()
    except ValueError:
        pass


def normalize_device(device) -> str:
    """规整为 ``cpu`` / ``ssd`` / ``cuda:{local_index}`` / ``npu:{local_index}``。

    裸 ``cuda`` 字符串会让 MM 在 server 端回退到默认 GPU，把跨 rank shard
    全聚到一张卡上、KV 池估算炸掉；强制带索引。
    """
    from omni_flow.compute_flow.utils.device import normalize_accelerator_device

    if isinstance(device, torch.device):
        if device.type in ("cuda", "npu"):
            return normalize_accelerator_device(device)
        return str(device)
    s = str(device)
    if s in ("cuda", "npu"):
        return normalize_accelerator_device(s)
    return s


def _sanitize(s: str) -> str:
    """把路径等做成适合当 IPC name 片段的形式（去掉分隔符歧义）。"""
    return str(s).strip().replace("/", "_").replace(":", "_").replace(" ", "_")


@dataclasses.dataclass(frozen=True)
class SharedWeightStrategy:
    """Generic per-deployment parallel + layout context for parameter-granular weight reuse."""

    backend: Optional[str] = None
    tp_size: int = 1
    tp_rank: int = 0
    attn_tp_size: Optional[int] = None
    attn_tp_rank: Optional[int] = None
    ep_size: int = 1
    ep_rank: int = 0
    pp_size: int = 1
    pp_rank: int = 0
    moe_tp_size: Optional[int] = None
    moe_tp_rank: Optional[int] = None
    layout_signature: Optional[str] = None

    def model_layout_prefix(self) -> str:
        """Shared non-sharding prefix (engine/pp/dtype/quant) across compatible parallel shapes."""
        parts: List[str] = []
        if self.backend:
            parts.append(f"eng_{_sanitize(self.backend)}")
        if int(self.pp_size) > 1 or int(self.pp_rank) > 0:
            parts.append(f"pp{int(self.pp_size)}_r{int(self.pp_rank)}")
        if self.layout_signature:
            parts.append(f"sig_{_sanitize(self.layout_signature)}")
        return "__".join(parts) if parts else "default"


_EXPERT_LEAF_NAMES = frozenset({
    "w13_weight",
    "w2_weight",
    "w13_weight_scale",
    "w2_weight_scale",
    "w13_weight_scale_inv",
    "w2_weight_scale_inv",
    "w13_weight_bias",
    "w2_weight_bias",
    "w13_input_scale",
    "w2_input_scale",
    "w13_scale",
    "w2_scale",
    "w13_scale_inv",
    "w2_scale_inv",
})


def _owner_module_for_fqn(model: Optional[nn.Module], fqn: str) -> Optional[nn.Module]:
    if model is None or "." not in fqn:
        return model
    parent_name = fqn.rsplit(".", 1)[0]
    try:
        return model.get_submodule(parent_name)
    except Exception:
        return None


def _is_expert_param(
    param_fqn: str,
    param: torch.nn.Parameter,
    owner_module: Optional[nn.Module] = None,
) -> bool:
    if getattr(param, "_omni_flow_ep_context", None) is not None:
        return True
    if getattr(param, "_omni_flow_ep_world_size", None) is not None:
        return True
    if bool(getattr(param, "is_expert", False)):
        return True
    if owner_module is not None and (
        hasattr(owner_module, "moe_ep_size")
        or hasattr(owner_module, "ep_size")
        or bool(getattr(owner_module, "is_moe_experts", False))
    ):
        return True
    if "experts." in param_fqn or ".experts." in param_fqn:
        return True
    leaf = param_fqn.rsplit(".", 1)[-1]
    return leaf in _EXPERT_LEAF_NAMES


def _param_shape_dtype_tag(param: torch.nn.Parameter) -> str:
    dims = "x".join(str(int(d)) for d in param.shape) if len(param.shape) > 0 else "scalar"
    dtype_tok = _sanitize(str(param.dtype).replace("torch.", ""))
    return f"sh{dims}_{dtype_tok}"


_MISSING = object()


def _read_group_size_rank(group: Any) -> Optional[Tuple[int, int]]:
    if group is None:
        return None
    raw_size = getattr(group, "world_size", None)
    if raw_size is None or isinstance(raw_size, bool):
        return None
    try:
        size = int(raw_size)
    except (TypeError, ValueError):
        return None
    if size < 1:
        return None
    raw_rank = getattr(group, "rank_in_group", None)
    if raw_rank is None:
        raw_rank = getattr(group, "rank", None)
    if raw_rank is None or isinstance(raw_rank, bool):
        rank = 0 if size == 1 else None
    else:
        try:
            rank = int(raw_rank)
        except (TypeError, ValueError):
            rank = None
    if rank is None or not (0 <= rank < size):
        return None
    return size, rank


def _resolve_module_tp_group(owner_module: Optional[nn.Module]) -> Optional[Tuple[int, int]]:
    if owner_module is None:
        return None
    explicit_tp_size = getattr(owner_module, "tp_size", None)
    tp_group = getattr(owner_module, "tp_group", _MISSING)
    if tp_group is not _MISSING:
        if tp_group is None:
            if isinstance(explicit_tp_size, int) and not isinstance(explicit_tp_size, bool) and explicit_tp_size > 1:
                return None
            return 1, 0
        resolved = _read_group_size_rank(tp_group)
        if resolved is not None:
            return resolved
    if getattr(owner_module, "parallel_group", None) == "replicated":
        return 1, 0
    cls_name = type(owner_module).__name__
    if "Replicated" in cls_name:
        return 1, 0
    return None


def _resolve_weight_loader_sharding(
    param: torch.nn.Parameter,
) -> Optional[Tuple[Optional[int], int, Optional[int], Optional[str]]]:
    """Inspect closure-captured shard topology from sharded weight loaders (SGLang & TokenSpeed)."""
    loader = getattr(param, "weight_loader", None)
    if loader is None or not callable(loader):
        return None
    try:
        nonlocals = inspect.getclosurevars(loader).nonlocals
    except (TypeError, ValueError):
        return None
    if not nonlocals:
        return None
    raw_size = nonlocals.get("tp_size")
    raw_rank = nonlocals.get("tp_rank")
    raw_axis = nonlocals.get("shard_axis")
    shard_axis = (
        int(raw_axis)
        if isinstance(raw_axis, int) and not isinstance(raw_axis, bool)
        else None
    )
    spec_tag: Optional[str] = None
    if "shard_spec" in nonlocals and nonlocals["shard_spec"] is not None:
        spec_tag = hashlib.blake2b(
            repr(nonlocals["shard_spec"]).encode("utf-8"), digest_size=4
        ).hexdigest()
    if (
        isinstance(raw_size, int)
        and not isinstance(raw_size, bool)
        and isinstance(raw_rank, int)
        and not isinstance(raw_rank, bool)
        and raw_size >= 1
        and 0 <= raw_rank < raw_size
    ):
        return int(raw_size), int(raw_rank), shard_axis, spec_tag
    # TokenSpeed sharded_weight_loader(shard_axis, tp_rank) captures only shard_axis & tp_rank.
    if (
        shard_axis is not None
        and isinstance(raw_rank, int)
        and not isinstance(raw_rank, bool)
        and raw_rank >= 0
    ):
        return None, int(raw_rank), shard_axis, spec_tag
    return None


def _has_custom_non_default_weight_loader(param: torch.nn.Parameter) -> bool:
    loader = getattr(param, "weight_loader", None)
    if loader is None or not callable(loader):
        return False
    name = getattr(loader, "__name__", "")
    return name != "default_weight_loader"


def _resolve_param_tp_axis(
    param: torch.nn.Parameter,
    owner_module: Optional[nn.Module],
    strategy_context: SharedWeightStrategy,
    *,
    is_expert: bool,
    loader_sharding: Optional[Tuple[Optional[int], int, Optional[int], Optional[str]]] = None,
) -> Tuple[int, int]:
    ctx = getattr(param, "_omni_flow_tp_context", None)
    if ctx is not None:
        return int(ctx.world_size), int(ctx.rank)
    p_size = getattr(param, "_omni_flow_tp_world_size", None)
    p_rank = getattr(param, "_omni_flow_tp_rank", None)
    if p_size is not None and p_rank is not None:
        return int(p_size), int(p_rank)
    if is_expert:
        if owner_module is not None and getattr(owner_module, "moe_tp_size", None) is not None:
            m_size = int(getattr(owner_module, "moe_tp_size"))
            raw_rank = getattr(owner_module, "moe_tp_rank", None)
            m_rank = int(raw_rank) if raw_rank is not None else int(strategy_context.moe_tp_rank or 0)
            return m_size, m_rank
        if owner_module is not None:
            moe_grp = _read_group_size_rank(getattr(owner_module, "moe_tp_group", None))
            if moe_grp is not None:
                return moe_grp
        if strategy_context.moe_tp_size is not None:
            return int(strategy_context.moe_tp_size), int(strategy_context.moe_tp_rank or 0)
        if int(strategy_context.ep_size) > 1:
            derived = max(1, int(strategy_context.tp_size) // int(strategy_context.ep_size))
            return derived, int(strategy_context.tp_rank) % derived
        return int(strategy_context.tp_size), int(strategy_context.tp_rank)
    if loader_sharding is not None and loader_sharding[0] is not None:
        return loader_sharding[0], loader_sharding[1]
    group_tp = _resolve_module_tp_group(owner_module)
    if group_tp is not None:
        if loader_sharding is not None:
            return group_tp[0], loader_sharding[1]
        return group_tp
    if owner_module is not None and getattr(owner_module, "tp_size", None) is not None:
        m_size = int(getattr(owner_module, "tp_size"))
        if loader_sharding is not None:
            return m_size, loader_sharding[1]
        raw_rank = getattr(owner_module, "tp_rank", None)
        if raw_rank is None:
            if strategy_context.attn_tp_size is not None and m_size == int(strategy_context.attn_tp_size):
                m_rank = int(strategy_context.attn_tp_rank or 0)
            elif m_size == 1:
                m_rank = 0
            else:
                m_rank = int(strategy_context.tp_rank) % m_size
        else:
            m_rank = int(raw_rank)
        return m_size, m_rank
    if loader_sharding is not None:
        fallback_size = (
            int(strategy_context.attn_tp_size)
            if strategy_context.attn_tp_size is not None
            else int(strategy_context.tp_size)
        )
        return max(fallback_size, loader_sharding[1] + 1), loader_sharding[1]
    return int(strategy_context.tp_size), int(strategy_context.tp_rank)


def _resolve_param_ep_axis(
    param: torch.nn.Parameter,
    owner_module: Optional[nn.Module],
    strategy_context: SharedWeightStrategy,
) -> Tuple[int, int]:
    ctx = getattr(param, "_omni_flow_ep_context", None)
    if ctx is not None:
        return int(ctx.world_size), int(ctx.rank)
    p_size = getattr(param, "_omni_flow_ep_world_size", None)
    p_rank = getattr(param, "_omni_flow_ep_rank", None)
    if p_size is not None and p_rank is not None:
        return int(p_size), int(p_rank)
    if owner_module is not None:
        for size_attr, rank_attr in (("moe_ep_size", "moe_ep_rank"), ("ep_size", "ep_rank")):
            raw_size = getattr(owner_module, size_attr, None)
            if raw_size is not None:
                e_size = int(raw_size)
                raw_rank = getattr(owner_module, "_expert_storage_rank", None)
                if raw_rank is None:
                    raw_rank = getattr(owner_module, rank_attr, None)
                e_rank = int(raw_rank) if raw_rank is not None else (0 if e_size == 1 else int(strategy_context.ep_rank))
                return e_size, e_rank
    return int(strategy_context.ep_size), int(strategy_context.ep_rank)


def build_share_name(
    weight_root: str,
    fqn: str,
    param: torch.nn.Parameter,
    *,
    strategy_prefix: Optional[str] = None,
    strategy_context: Optional[SharedWeightStrategy] = None,
    owner_module: Optional[nn.Module] = None,
) -> str:
    """构造**跨模型类稳定**的 IPC 共享权重 name。

    与旧的 ``f"{model_class}.{fqn}"`` 前缀相比：用 ``weight_root``（**ckpt 路径**）
    作为前缀而非模型类名，使**不同模型类加载同一份 checkpoint 的重叠权重**得到
    **相同 share_name** → 在 MM 端命中同一块 IPC → 真正跨类共享（交集 Y 不翻倍）。

    再叠加 TP/EP 拓扑后缀（``make_shared_weight_name``），保证不同切分不撞名。

    Args:
        weight_root: 跨类稳定的权重来源标识，通常是 checkpoint 路径（model_path）。
        fqn:         参数在模型内的全限定名（``named_parameters`` 的 key）。
        strategy_prefix: 可选的策略前缀（包含分布式策略与布局签名）；提供时所有
                         权重均落在 ``{scope}.{strategy_prefix}.{fqn}...`` 下，
                         便于策略切换时按前缀一次性回收旧权重。
    """
    root_token = _sanitize(weight_root)
    if strategy_context is not None:
        layout_prefix = strategy_context.model_layout_prefix()
        is_expert = _is_expert_param(fqn, param, owner_module=owner_module)
        tp_dim: Optional[int] = None
        if hasattr(param, "output_dim"):
            tp_dim = int(param.output_dim)
        elif hasattr(param, "input_dim"):
            tp_dim = int(param.input_dim)
        loader_sharding = None if is_expert else _resolve_weight_loader_sharding(param)
        axis_parts: List[str] = []
        if is_expert:
            ep_size, ep_rank = _resolve_param_ep_axis(param, owner_module, strategy_context)
            axis_parts.append(f"ep{ep_size}_r{ep_rank}" if ep_size > 1 else "ep1")
            mtp_size, mtp_rank = _resolve_param_tp_axis(
                param, owner_module, strategy_context, is_expert=True
            )
            if mtp_size > 1:
                dim_tok = f"_d{tp_dim}" if tp_dim is not None else ""
                axis_parts.append(f"mtp{mtp_size}_r{mtp_rank}{dim_tok}")
            else:
                axis_parts.append("mtp1")
        elif (
            tp_dim is not None
            or hasattr(param, "_omni_flow_shard")
            or getattr(param, "_omni_flow_tp_world_size", None) is not None
            or loader_sharding is not None
        ):
            tp_size, tp_rank = _resolve_param_tp_axis(
                param,
                owner_module,
                strategy_context,
                is_expert=False,
                loader_sharding=loader_sharding,
            )
            eff_dim = tp_dim
            if eff_dim is None and loader_sharding is not None:
                eff_dim = loader_sharding[2]
            if tp_size > 1:
                dim_tok = f"_d{eff_dim}" if eff_dim is not None else ""
                if hasattr(param, "_omni_flow_shard"):
                    axis_parts.append(f"tp{tp_size}_r{tp_rank}{dim_tok}_packed")
                elif loader_sharding is not None and loader_sharding[3] is not None:
                    axis_parts.append(f"tp{tp_size}_r{tp_rank}{dim_tok}_spec{loader_sharding[3]}")
                elif eff_dim is not None and eff_dim < len(param.shape):
                    shard_size = int(param.shape[eff_dim])
                    axis_parts.append(
                        f"tp{tp_size}_r{tp_rank}{dim_tok}_off{tp_rank * shard_size}_len{shard_size}"
                    )
                else:
                    axis_parts.append(f"tp{tp_size}_r{tp_rank}{dim_tok}")
            else:
                axis_parts.append("tp1")
        else:
            group_tp = _resolve_module_tp_group(owner_module)
            mod_tp = group_tp[0] if group_tp is not None else (
                getattr(owner_module, "tp_size", None) if owner_module is not None else None
            )
            if (
                isinstance(mod_tp, int)
                and mod_tp > 1
                and (bool(getattr(param, "is_sharded", False)) or _has_custom_non_default_weight_loader(param))
            ):
                tp_size, tp_rank = _resolve_param_tp_axis(
                    param, owner_module, strategy_context, is_expert=False
                )
                axis_parts.append(f"tp{tp_size}_r{tp_rank}")
            else:
                axis_parts.append("rep")
        axis_parts.append(_param_shape_dtype_tag(param))
        return f"{root_token}.{layout_prefix}.{fqn}." + ".".join(axis_parts)
    if strategy_prefix:
        share_fqn = f"{root_token}.{_sanitize(strategy_prefix)}.{fqn}"
    else:
        share_fqn = f"{root_token}.{fqn}"
    return make_shared_weight_name(share_fqn, param)


def build_strategy_prefix(
    *,
    backend: Optional[str] = None,
    tp_size: int = 1,
    tp_rank: int = 0,
    ep_size: int = 1,
    ep_rank: int = 0,
    pp_size: int = 1,
    pp_rank: int = 0,
    moe_tp_size: Optional[int] = None,
    moe_tp_rank: Optional[int] = None,
    layout_signature: Optional[str] = None,
) -> str:
    """构造标准的分布式策略 + 布局前缀，用于权重复用匹配与失效全量回收。"""
    parts = []
    if backend:
        parts.append(f"eng_{_sanitize(backend)}")
    parts.append(f"tp{int(tp_size)}_r{int(tp_rank)}")
    if int(ep_size) > 1 or int(ep_rank) > 0:
        parts.append(f"ep{int(ep_size)}_r{int(ep_rank)}")
    if int(pp_size) > 1 or int(pp_rank) > 0:
        parts.append(f"pp{int(pp_size)}_r{int(pp_rank)}")
    if moe_tp_size is not None and (int(moe_tp_size) != int(tp_size) or (moe_tp_rank is not None and int(moe_tp_rank) != int(tp_rank))):
        parts.append(f"mtp{int(moe_tp_size)}_r{int(moe_tp_rank or 0)}")
    if layout_signature:
        parts.append(f"sig_{_sanitize(layout_signature)}")
    return "__".join(parts)


def _scope_prefix(weight_root: str) -> str:
    return f"{_sanitize(weight_root)}."


def _strategy_keep_prefix(weight_root: str, strategy_prefix: Optional[str]) -> Optional[str]:
    if not strategy_prefix:
        return None
    return f"{_sanitize(weight_root)}.{_sanitize(strategy_prefix)}."


def reconcile_strategy_weights(
    manager,
    weight_root: str,
    device: str,
    strategy_prefix: Optional[str],
    *,
    keep_names: Optional[Iterable[str]] = None,
    busy_retry_timeout_s: float = 15.0,
    busy_retry_interval_s: float = 0.25,
    reclaim_orphaned_models: bool = True,
) -> Optional[Tuple[int, int]]:
    """在持有 per-device 锁且 build_model 之前，回收同模型下策略不匹配的旧权重。

    仅当底层 params_manager 提供 ``reconcile_shared_weights`` 且调用方显式提供
    ``strategy_prefix`` 时执行。
    - 对同模型策略变更（``scope_prefix`` 非空）：若旧策略 reader 正在退出（Busy），
      在 ``busy_retry_timeout_s`` 窗口内轮询等待其物理断开后再回收，避免双份权重 OOM。
    - 若 ``reclaim_orphaned_models=True``，额外执行设备级无主权重清理（``scope_prefix=""``），
      回收跨模型角色转换后已无活跃 reader 的旧模型权重，同时保留仍在活跃使用的共卡模型。
    """
    if not strategy_prefix and keep_names is None:
        return None
    params_manager = getattr(manager, "params_manager", None)
    reconcile = getattr(params_manager, "reconcile_shared_weights", None)
    if not callable(reconcile):
        return None
    import time
    scope = _scope_prefix(weight_root)
    keep = _strategy_keep_prefix(weight_root, strategy_prefix) if strategy_prefix else None
    keep_list = sorted(set(keep_names)) if keep_names is not None else None

    def _invoke(scope_arg: str):
        if keep_list is not None:
            try:
                return reconcile(
                    scope_prefix=scope_arg,
                    device=device,
                    keep_prefix=keep,
                    keep_names=keep_list,
                )
            except TypeError:
                if keep is None:
                    return 0, 0
        return reconcile(scope_prefix=scope_arg, device=device, keep_prefix=keep)

    total_evicted = 0
    last_kept = 0
    deadline = time.monotonic() + max(0.0, float(busy_retry_timeout_s))
    while True:
        try:
            evicted, kept = _invoke(scope)
            total_evicted += int(evicted)
            last_kept = int(kept)
            break
        except Exception as exc:
            is_busy = "busy" in str(exc).lower() or "active reader" in str(exc).lower()
            if is_busy and time.monotonic() < deadline:
                time.sleep(max(0.02, float(busy_retry_interval_s)))
                continue
            logger.warning(
                "reconcile_strategy_weights: skipped eviction for root=%r device=%s strategy=%r (%s: %s)",
                weight_root, device, strategy_prefix, type(exc).__name__, exc,
            )
            return None
    if reclaim_orphaned_models:
        try:
            orphan_evicted, orphan_kept = _invoke("")
            total_evicted += int(orphan_evicted)
            last_kept = max(last_kept, int(orphan_kept))
        except Exception as exc:
            logger.debug(
                "reconcile_strategy_weights: device-wide orphan sweep skipped on %s (%s: %s)",
                device, type(exc).__name__, exc,
            )
    logger.info(
        "reconcile_strategy_weights: root=%r device=%s strategy=%r evicted=%d kept=%d",
        weight_root, device, strategy_prefix, total_evicted, last_kept,
    )
    return total_evicted, last_kept


# ---------------------------------------------------------------------------
# SkipWriteParameter：follower 进程的 nn.Parameter，吞掉对 IPC 共享显存的所有写
# ---------------------------------------------------------------------------

# follower 上需要变 no-op 的 in-place 方法全集。穷尽枚举而非靠 ``__imul__``
# 一族魔术方法——见类 docstring "为什么枚举而非魔术方法"。只保留真正 in-place 的
# 下划线版本；非下划线纯函数（mul/add）不吞。冷门 op 将来加一行即可。
_SKIP_INPLACE_METHODS: Tuple[str, ...] = (
    "copy_", "mul_", "add_", "sub_", "div_",
    "fill_", "zero_", "normal_", "uniform_", "random_",
    "clamp_", "clamp_min_", "clamp_max_", "round_", "trunc_", "floor_",
    "ceil_", "exp_", "log_", "neg_", "abs_", "sqrt_", "rsqrt_",
    "reciprocal_", "pow_", "sign_", "erfinv_", "addcmul_", "addcdiv_",
    "masked_fill_", "index_copy_", "index_add_", "scatter_", "scatter_add_",
)


class SkipWriteParameter(torch.nn.Parameter):
    """follower 进程的 Parameter：吞掉一切对 IPC 共享显存的"重复写"，零热路径开销。

    owner 已把 checkpoint 写入共享 IPC 显存，follower 任何写都是冗余甚至有害
    （二次缩放 ``param.data *= scale`` 会被 N follower 各乘一次 → 放大 ``scale^N``
    → attention 错位 → 直出 EOS）。

    为什么"枚举 in-place 方法 + ``.data`` 返回 self"
    ------------------------------------------------
    * 只 override ``__imul__`` 一族：``x.mul_(y)`` / ``x.data.mul_(y)`` 漏网。
    * ``__torch_function__`` 统一拦：forward 每算子进 Python，热路径不可接受。
    * **本方案**：枚举 in-place 方法逐个 no-op + ``.data`` getter 返回 self
      （让 ``param.data.mul_()`` 落到本类 no-op）。读路径（matmul 等纯函数）零开销。

    覆盖边界：``param.data.narrow(...).copy_()`` 取裸 view 再写无法拦——依赖
    MM preemptive lock（follower 在 owner 写完后才到达）+ 哨兵串行保障幂等。
    """

    @staticmethod
    def __new__(cls, base: torch.Tensor) -> "SkipWriteParameter":
        return torch.Tensor._make_subclass(cls, base, require_grad=False)

    # 增广赋值魔术方法：返回 self 保持 ``x *= y`` 的 rebind 语义。
    def __imul__(self, other):  # type: ignore[override]
        return self

    def __iadd__(self, other):  # type: ignore[override]
        return self

    def __isub__(self, other):  # type: ignore[override]
        return self

    def __itruediv__(self, other):  # type: ignore[override]
        return self

    def __ifloordiv__(self, other):  # type: ignore[override]
        return self


def _make_noop_inplace(name: str) -> Callable:
    def _noop(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        return self
    _noop.__name__ = name
    return _noop


for _m in _SKIP_INPLACE_METHODS:
    setattr(SkipWriteParameter, _m, _make_noop_inplace(_m))


def _skip_write_data_get(self):
    return self


def _skip_write_data_set(self, value):
    # 阻止 setter，让 nn.Module._apply 等无法把我们的子类还原成普通 Parameter。
    pass


SkipWriteParameter.data = property(_skip_write_data_get, _skip_write_data_set)


# ---------------------------------------------------------------------------
# 内容校验和判别器
# ---------------------------------------------------------------------------


# 校验和二元组：(abs和, 平方和)。两个统计量同时被一次写入保持不变的概率天文级低；
# 任一变化即判"被写过"。纯只读，不改 tensor、不包装子类。
# 注：去掉原来的 nnz（非零计数）——
#   1. torch.count_nonzero 内部会先产生与输入等大的中间 tensor（bool mask / int cast），
#      在大模型参数上引发额外显存峰值，严重时导致 OOM；
#   2. t.detach().float() 同样会产生整份 float32 副本（bf16 → fp32 翻倍），
#      已是历史上 snapshot_checksums 的直接 OOM 根因。
#   两个 fused-reduction 统计量已足够判别参数是否被 checkpoint 写过。
ChecksumTriple = Tuple[float, float]


def param_checksum(t: torch.Tensor) -> ChecksumTriple:
    """计算 tensor 内容的廉价校验和二元组。

    全程使用 fused reduction kernel，**不产生任何与参数等大的中间 tensor**，
    既不会引发显存峰值/OOM，也不会引入额外的 GPU→CPU 搬运延迟。

    - ``abs_sum``：d.abs().sum(dtype=float32)——单 pass reduction，内部以
      float32 累加器收集，无副本。
    - ``sq_sum``：d.norm(2, dtype=float32) ** 2——fused L2-norm kernel，同样
      无须先 pow(2) 再 sum，不产生中间 tensor。
      两个统计量组合碰撞概率远低于 1/2^64，对"是否被写过"判别完全足够。
    """
    if t.numel() == 0:
        return (0.0, 0.0)
    with torch.no_grad():
        d = t.detach()
        chunk_elements = 4 * 1024 * 1024
        need_fp32_cast = d.is_floating_point() and d.element_size() == 1
        if need_fp32_cast or d.numel() > chunk_elements:
            # Bounded-chunk reduction avoids float8 reduction gaps and
            # prevents d.abs() from allocating a full parameter-sized temporary
            # on multi-GiB parameters (CUDA or NPU).
            abs_sum = 0.0
            sq_sum = 0.0
            if d.is_contiguous():
                chunks = d.view(-1).split(chunk_elements)
            elif d.ndim == 0:
                chunks = (d.reshape(1),)
            else:
                row_elements = max(1, d[0].numel())
                rows_per_chunk = max(1, chunk_elements // row_elements)
                chunks = d.split(rows_per_chunk, dim=0)
            for raw_chunk in chunks:
                chunk = raw_chunk.float() if need_fp32_cast else raw_chunk
                abs_sum += float(chunk.abs().sum(dtype=torch.float32).item())
                chunk_norm = float(chunk.norm(2, dtype=torch.float32).item())
                sq_sum += chunk_norm * chunk_norm
        else:
            abs_sum = d.abs().sum(dtype=torch.float32).item()
            sq_sum = float(d.norm(2, dtype=torch.float32).item()) ** 2
    return (abs_sum, sq_sum)


def _is_packed_tensor(tensor: torch.Tensor) -> bool:
    """Return whether ``tensor`` is a flattenable wrapper subclass.

    torchao quantized Parameters deliberately have no ordinary storage (their
    outer ``data_ptr`` is zero).  Their ``__tensor_flatten__`` contract exposes
    ordinary packed-data/scale tensors, which are suitable for the existing
    MemoryManager shared-weight allocator.
    """

    return (
        type(tensor) not in (torch.Tensor, nn.Parameter, SkipWriteParameter)
        and callable(getattr(tensor, "__tensor_flatten__", None))
        and callable(getattr(type(tensor), "__tensor_unflatten__", None))
    )


def _packed_leaf_items(
    tensor: torch.Tensor,
    prefix: Tuple[str, ...] = (),
) -> List[Tuple[Tuple[str, ...], torch.Tensor]]:
    if not _is_packed_tensor(tensor):
        return [(prefix, tensor)]
    names, _attributes = tensor.__tensor_flatten__()
    leaves: List[Tuple[Tuple[str, ...], torch.Tensor]] = []
    for name in names:
        child = getattr(tensor, name)
        if child is None:
            continue
        if not isinstance(child, torch.Tensor):
            raise TypeError(
                f"packed tensor child {'.'.join(prefix + (name,))!r} "
                f"is not a Tensor: {type(child).__name__}"
            )
        leaves.extend(_packed_leaf_items(child, prefix + (name,)))
    return leaves


def _packed_schema(tensor: torch.Tensor) -> str:
    """Stable layout token preventing incompatible packed formats colliding."""

    parts: List[str] = []

    def visit(value: torch.Tensor, prefix: Tuple[str, ...]) -> None:
        cls = type(value)
        parts.append(f"{'.'.join(prefix)}:{cls.__module__}.{cls.__qualname__}")
        if _is_packed_tensor(value):
            names, attributes = value.__tensor_flatten__()
            # torchao metadata (block size, quant bounds, zero-point domain,
            # layout and dynamic activation function) controls dispatch even
            # when leaf shape/dtype is equal. Function repr includes a
            # process-local address, so use a structural token instead.
            parts.append(f"attributes={_stable_metadata_token(attributes)!r}")
            for name in names:
                child = getattr(value, name)
                if child is not None:
                    visit(child, prefix + (name,))
            return
        parts.append(f"{tuple(value.shape)}:{value.dtype}")

    visit(tensor, ())
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _stable_metadata_token(value):
    """Return a cross-process identity for tensor-flatten metadata."""

    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, enum.Enum):
        cls = type(value)
        return ("enum", cls.__module__, cls.__qualname__, value.name)
    if isinstance(value, torch.Size):
        return ("torch.Size", tuple(value))
    if isinstance(value, (torch.dtype, torch.device, torch.layout)):
        return (type(value).__name__, str(value))
    if isinstance(value, type):
        return ("type", value.__module__, value.__qualname__)
    if callable(value):
        module = getattr(value, "__module__", type(value).__module__)
        qualname = getattr(value, "__qualname__", None)
        if qualname is not None:
            return ("callable", module, qualname)
    if isinstance(value, dict):
        items = tuple(
            (
                _stable_metadata_token(key),
                _stable_metadata_token(item),
            )
            for key, item in value.items()
        )
        return (
            "dict",
            tuple(sorted(items, key=lambda item: repr(item[0]))),
        )
    if isinstance(value, (list, tuple)):
        return (
            type(value).__name__,
            tuple(_stable_metadata_token(item) for item in value),
        )
    cls = type(value)
    class_token = (cls.__module__, cls.__qualname__)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (
            "dataclass",
            *class_token,
            tuple(
                (
                    field.name,
                    _stable_metadata_token(getattr(value, field.name)),
                )
                for field in dataclasses.fields(value)
            ),
        )
    state = vars(value) if hasattr(value, "__dict__") else None
    if state:
        return ("object", *class_token, _stable_metadata_token(state))
    rendered = repr(value)
    if re.search(r"\bat 0x[0-9a-fA-F]+", rendered):
        raise TypeError(
            "packed tensor metadata has no stable cross-process identity: "
            f"{cls.__module__}.{cls.__qualname__}"
        )
    return ("value", *class_token, rendered)


def _rebuild_packed_tensor(
    template: torch.Tensor,
    leaves: Dict[Tuple[str, ...], torch.Tensor],
    prefix: Tuple[str, ...] = (),
) -> torch.Tensor:
    if not _is_packed_tensor(template):
        return leaves[prefix]
    names, attributes = template.__tensor_flatten__()
    children = {
        name: _rebuild_packed_tensor(
            getattr(template, name), leaves, prefix + (name,)
        )
        for name in names
        if getattr(template, name) is not None
    }
    return type(template).__tensor_unflatten__(children, attributes, None, None)


def _copy_packed_parameter_attributes(
    source: torch.Tensor,
    target: torch.Tensor,
) -> None:
    """Copy runtime metadata without restoring the source's packed children."""

    child_names, _attributes = source.__tensor_flatten__()
    structural = set(child_names)
    structural.add("tensor_impl")
    for key, value in vars(source).items():
        if key in structural:
            continue
        try:
            setattr(target, key, value)
        except Exception:
            pass


def _packed_leaf_share_name(
    weight_root: str,
    fqn: str,
    param: torch.nn.Parameter,
    path: Tuple[str, ...],
    *,
    strategy_prefix: Optional[str] = None,
    strategy_context: Optional[SharedWeightStrategy] = None,
    owner_module: Optional[nn.Module] = None,
) -> str:
    base = build_share_name(
        weight_root,
        fqn,
        param,
        strategy_prefix=strategy_prefix,
        strategy_context=strategy_context,
        owner_module=owner_module,
    )
    return (
        f"{base}.__packed_{_packed_schema(param)}__."
        + ".".join(_sanitize(part) for part in path)
    )


def snapshot_checksums(
    model: nn.Module,
    *,
    target_device_type: Optional[str] = None,
) -> Dict[str, ChecksumTriple]:
    """load 前：对所有 param 算校验和，返回 {fqn: triple}。

    只覆盖 ``named_parameters``（权重候选）；buffer 不在判别范围（buffer 的
    persistent/non-persistent 语义已由 PyTorch 维护，不需要校验和判别）。
    """
    out: Dict[str, ChecksumTriple] = {}
    for fqn, p in model.named_parameters():
        if target_device_type is not None and p.device.type != target_device_type:
            continue
        out[fqn] = param_checksum(p)
    return out


def diff_written_params(
    model: nn.Module,
    before: Dict[str, ChecksumTriple],
    *,
    target_device_type: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    """load + post-process 后：重算校验和，与 before 比，返回 (写过, 未写过)。

    * **写过**（after != before，或 before 里没有=新 param）：判为真权重，应共享。
    * **未写过**（after == before）：判为非权重（服务特有/构造期计算量），保留本地。

    形状变化（量化 post-process repack）也会让校验和变 → 正确判为写过。
    """
    written: List[str] = []
    unwritten: List[str] = []
    for fqn, p in model.named_parameters():
        if target_device_type is not None and p.device.type != target_device_type:
            continue
        # A wrapper-subclass Parameter (for example torchao AQT) is itself the
        # result of an explicit finalization pass.  Its outer tensor has no
        # storage and common reductions are intentionally unsupported, while
        # its packed leaves contain the checkpoint-derived value.  Treat the
        # replacement as written; publication below validates every leaf ABI.
        if _is_packed_tensor(p):
            written.append(fqn)
            continue
        after = param_checksum(p)
        prev = before.get(fqn)
        if prev is None or after != prev:
            written.append(fqn)
        else:
            unwritten.append(fqn)
    return written, unwritten


# ---------------------------------------------------------------------------
# per-device 加载锁：同卡严格串行（防跨类并发构造峰值叠加）
# ---------------------------------------------------------------------------


def _load_lock_owner_id(device: str) -> str:
    """本次 acquire 在 (device) 加载锁上的唯一标识。

    用 pid + uuid：pid 区分同机多进程实例；uuid 保证**同进程内多次 acquire**
    （如同进程顺序加载多个模型、或测试）也拿到不同 owner_id，从而真正串行——
    MM 端锁对同一 owner_id 幂等（视为已持锁），若不加 uuid 同进程二次 acquire
    会立即返回，失去串行语义。
    """
    import os
    import uuid
    return f"pid{os.getpid()}:{uuid.uuid4().hex[:8]}:{device}"


def acquire_role(manager, model_class_name: str, device: str) -> object:
    """获取 per-device 权重加载互斥锁，实现**跨模型类**的同卡严格串行。

    与旧 per-class 哨兵的本质区别：
    - 旧哨兵 name 带 model_class → A/B/C 三个独立哨兵 → 跨类**不互斥** →
      并发构造 → 同卡峰值叠加（B、C 交集权重 Y 翻倍）。
    - 本锁按 **device** 加，同卡任一时刻只有一个实例（不论模型类）在构造+发布。
      第二个实例拿到锁时，第一个已把共享权重发布到 registry → 交集权重命中
      registry 走绑定（SkipWriteParameter）→ 交集 Y 只有一份物理显存。

    注意：owner/follower 不再是"整实例级"，而是 **per-weight-name**（见
    ``publish_or_bind_weights``：每个 share_name 用 ``alloc_shared_weight`` 抢占
    决定谁真写）。本函数只负责**串行化**，不决定角色。

    Returns:
        lock_handle：传给 :func:`release_role`。必须在加载完成后释放，否则同卡
        其它实例永久阻塞。
    """
    owner_id = _load_lock_owner_id(device)
    manager.params_manager.acquire_device_load_lock(device=device, owner_id=owner_id)
    logger.info(
        f"acquire_role: model={model_class_name!r} device={device} "
        f"acquired per-device load lock (owner={owner_id})"
    )
    return (device, owner_id)


def release_role(manager, lock_handle) -> None:
    """释放 per-device 加载锁，放行同卡下一个等待实例。"""
    device, owner_id = lock_handle
    manager.params_manager.release_device_load_lock(device=device, owner_id=owner_id)
    logger.info(f"release_role: released per-device load lock on {device} (owner={owner_id})")


# ---------------------------------------------------------------------------
# owner：真显存构造 + 校验和判别 + 逐 param 搬远端即释放本地（no-2×）
# ---------------------------------------------------------------------------


def _collect_multi_param_storages(model: nn.Module) -> set[int]:
    """Identify storages backing multiple distinct parameter slices before swaps."""
    by_storage: Dict[int, set[tuple[int, tuple[int, ...], tuple[int, ...]]]] = {}
    for _, param in model.named_parameters():
        try:
            cdata = param.untyped_storage()._cdata
        except (RuntimeError, NotImplementedError):
            continue
        by_storage.setdefault(cdata, set()).add(
            (param.storage_offset(), tuple(param.shape), tuple(param.stride()))
        )
    return {cdata for cdata, slices in by_storage.items() if len(slices) > 1}


def _parameter_view_bindings(model, parameter, *, multi_param_storages=None):
    """Capture ordinary tensor views retained by modules before storage moves.

    Meta views have distinct Storage objects even though every data pointer is
    zero. Storage identity, byte bounds and exact strides identify aliases;
    model names and parameter names do not select this behavior.
    """
    try:
        storage = parameter.untyped_storage()._cdata
    except (RuntimeError, NotImplementedError):
        return {}  # Storage-less packed wrappers use their explicit leaf schema.
    aliases, visited = {}, set()

    def visit(value):
        if id(value) in visited:
            return
        visited.add(id(value))
        if isinstance(value, torch.Tensor):
            if value is parameter or isinstance(value, nn.Parameter):
                return
            try:
                shared = value.untyped_storage()._cdata == storage
            except (RuntimeError, NotImplementedError):
                return
            if not shared:
                return
            if value.dtype != parameter.dtype or value.layout != torch.strided:
                raise ValueError('shared parameter view requires the same strided dtype')
            offset = value.storage_offset() - parameter.storage_offset()
            bound = offset + sum((size - 1) * stride for size, stride in zip(value.shape, value.stride())) + 1
            if offset < 0 or (value.numel() and bound > parameter.numel()):
                if multi_param_storages and storage in multi_param_storages:
                    # Composite backing tensor spanning multiple distinct
                    # sibling parameter slices (e.g. fused projections): do not
                    # attempt to rebind it into a single slice's IPC buffer.
                    return
                raise ValueError('shared parameter view extends outside its declared tensor')
            aliases[id(value)] = (tuple(value.shape), tuple(value.stride()), offset)
        elif isinstance(value, (dict, list, tuple)):
            for child in (value.values() if isinstance(value, dict) else value):
                visit(child)

    for module in model.modules():
        for name, value in vars(module).items():
            if name not in ('_parameters', '_modules'):
                visit(value)
    return aliases


def _rebind_parameter_views(model, installed, aliases):
    replacements, visited = {}, {}

    def replace(value):
        identity = id(value)
        if identity in aliases:
            if identity not in replacements:
                shape, strides, offset = aliases[identity]
                replacements[identity] = installed.as_strided(
                    shape, strides, installed.storage_offset() + offset)
            return replacements[identity]
        if identity in visited:
            return visited[identity]
        visited[identity] = value
        if isinstance(value, dict):
            for key, child in tuple(value.items()):
                value[key] = replace(child)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                value[index] = replace(child)
        elif isinstance(value, tuple):
            items = tuple(replace(child) for child in value)
            if any(a is not b for a, b in zip(items, value)):
                result = type(value)(*items) if hasattr(value, '_fields') else items
                visited[identity] = result
                return result
        return value

    for module in model.modules():
        for name, value in tuple(vars(module).items()):
            if name not in ('_parameters', '_modules'):
                replacement = replace(value)
                if replacement is not value:
                    setattr(module, name, replacement)


def _contiguous_strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    strides: List[int] = [1] * len(shape)
    running = 1
    for idx in range(len(shape) - 1, -1, -1):
        strides[idx] = running
        running *= max(shape[idx], 1)
    return tuple(strides)


def _swap_or_replace_parameter(
    model, old_param, new_param, fqn, *, multi_param_storages=None, aliases=None
):
    if aliases is None:
        aliases = _parameter_view_bindings(
            model, old_param, multi_param_storages=multi_param_storages
        )
    if aliases and tuple(old_param.stride()) != tuple(new_param.stride()):
        raise ValueError('shared parameter storage move changes retained view strides')
    _install_shared_parameter(model, old_param, new_param, fqn)
    if aliases:
        _rebind_parameter_views(model, model.get_parameter(fqn), aliases)


def _install_shared_parameter(
    model: nn.Module,
    old_param: torch.Tensor,
    new_param: torch.Tensor,
    fqn: str,
) -> None:
    """Install a shared tensor even when PyTorch refuses ``swap_tensors``.

    Parametrizations such as weight norm can retain an additional reference to
    their original parameter. PyTorch 2.9 rejects swapping such tensors based
    on their use count. Replacing every registered reference by identity keeps
    tied parameters tied and is safe because the load path runs before the
    model is exposed to inference workers.
    """

    try:
        torch.utils.swap_tensors(old_param, new_param)
        return
    except RuntimeError as exc:
        # Newer PyTorch's use-count guard attempts get_gradient_edge for a
        # leaf with two TensorImpl references even when gradients are disabled.
        # That rejection also occurs before swap mutates either tensor. Keep
        # this fallback narrow: unrelated swap failures must still propagate.
        no_gradient_edge = (
            str(exc) == "It is not possible to get the gradient edge for a Tensor that does not require gradients"
            and any(not tensor.requires_grad and tensor.is_leaf and tensor._use_count() == 2
                    for tensor in (old_param, new_param))
        )
        if "use_count" not in str(exc) and not no_gradient_edge:
            raise

    replacements = 0
    for module in model.modules():
        for name, value in tuple(module._parameters.items()):
            if value is old_param:
                module._parameters[name] = new_param
                replacements += 1
    if replacements == 0:
        raise RuntimeError(
            f"could not replace shared parameter {fqn!r}: no registered reference"
        )
    logger.debug(
        "parameter %s used registered-reference replacement (%d reference(s))",
        fqn,
        replacements,
    )


def _publish_param(
    manager,
    model: nn.Module,
    param: torch.nn.Parameter,
    fqn: str,
    weight_root: str,
    device: str,
    *,
    strategy_prefix: Optional[str] = None,
    strategy_context: Optional[SharedWeightStrategy] = None,
    multi_param_storages: Optional[set[int]] = None,
) -> bool:
    """把单个 param 发布/绑定到远端 IPC，返回 should_load（本调用是否为该 name 首发者）。

    owner 与 follower 回填共用同一套发布逻辑，避免两处漂移：
    - alloc 抢占 → should_load=True：拷真实数据进 IPC，swap 成 IPC 视图，mark ready；
    - should_load=False（已被别的实例发布）：绑定复用，包 SkipWriteParameter 吞后续写。

    逐 param alloc→swap→del→empty_cache，瞬态额外只有当前一个 param（no-2×）。
    调用前提：param 已持有最终真实数据（load_weights + post-process 之后）。
    """
    if _is_packed_tensor(param):
        return _publish_packed_param(
            manager, model, param, fqn, weight_root, device,
            strategy_prefix=strategy_prefix,
            strategy_context=strategy_context,
        )

    # Validate retained views and stride compatibility before allocating in the
    # native MM so rejected parameters never leave an unfinished Loading entry
    # behind under the per-device load lock.
    aliases = _parameter_view_bindings(
        model, param, multi_param_storages=multi_param_storages
    )
    if aliases and tuple(param.stride()) != _contiguous_strides(tuple(param.shape)):
        raise ValueError('shared parameter storage move changes retained view strides')

    share_name = build_share_name(
        weight_root,
        fqn,
        param,
        strategy_prefix=strategy_prefix,
        strategy_context=strategy_context,
        owner_module=_owner_module_for_fqn(model, fqn),
    )
    shared, should_load = manager.params_manager.alloc_shared_weight(
        name=share_name, shape=tuple(param.shape),
        dtype=param.dtype, device=device,
    )
    if tuple(shared.shape) != tuple(param.shape) or shared.dtype != param.dtype:
        raise RuntimeError(
            f"shared weight mismatch for {fqn} ({share_name}): "
            f"got {tuple(shared.shape)}/{shared.dtype}, "
            f"expected {tuple(param.shape)}/{param.dtype}"
        )
    if should_load:
        shared.copy_(param.detach())
        manager.params_manager.mark_shared_weight_loaded(name=share_name, device=device)
        new_param = nn.Parameter(shared, requires_grad=param.requires_grad)
    else:
        # 跨类交集/竞态：该 name 已被别的实例发布 → 绑定复用，不重复拷
        new_param = SkipWriteParameter(shared)
    for k, v in vars(param).items():
        try:
            setattr(new_param, k, v)
        except Exception:
            pass
    _swap_or_replace_parameter(
        model,
        param,
        new_param,
        fqn,
        multi_param_storages=multi_param_storages,
        aliases=aliases,
    )
    del new_param
    _empty_accelerator_cache(device)
    return should_load


def _publish_packed_param(
    manager,
    model: nn.Module,
    param: torch.nn.Parameter,
    fqn: str,
    weight_root: str,
    device: str,
    *,
    strategy_prefix: Optional[str] = None,
    strategy_context: Optional[SharedWeightStrategy] = None,
) -> bool:
    """Publish a wrapper-subclass Parameter through ordinary MM allocations."""

    shared_leaves: Dict[Tuple[str, ...], torch.Tensor] = {}
    ownership: List[Tuple[str, bool]] = []
    owner_mod = _owner_module_for_fqn(model, fqn)
    for path, leaf in _packed_leaf_items(param):
        share_name = _packed_leaf_share_name(
            weight_root,
            fqn,
            param,
            path,
            strategy_prefix=strategy_prefix,
            strategy_context=strategy_context,
            owner_module=owner_mod,
        )
        shared, should_load = manager.params_manager.alloc_shared_weight(
            name=share_name,
            shape=tuple(leaf.shape),
            dtype=leaf.dtype,
            device=device,
        )
        if tuple(shared.shape) != tuple(leaf.shape) or shared.dtype != leaf.dtype:
            raise RuntimeError(
                f"packed shared weight mismatch for {fqn}/{'.'.join(path)}: "
                f"got {tuple(shared.shape)}/{shared.dtype}, "
                f"expected {tuple(leaf.shape)}/{leaf.dtype}"
            )
        if should_load:
            shared.copy_(leaf.detach())
        shared_leaves[path] = shared
        ownership.append((share_name, should_load))

    # A packed Parameter is atomically owned by the first publisher because
    # callers hold the per-device load lock. Mixed ownership indicates stale
    # or externally pre-populated state and is rejected before installing an
    # incomplete tensor subclass.
    owner_states = {owned for _name, owned in ownership}
    if len(owner_states) != 1:
        raise RuntimeError(f"partial packed shared weight found for {fqn!r}")
    rebuilt = _rebuild_packed_tensor(param, shared_leaves)
    new_param = nn.Parameter(rebuilt, requires_grad=param.requires_grad)
    _copy_packed_parameter_attributes(param, new_param)
    _swap_or_replace_parameter(model, param, new_param, fqn)
    del rebuilt, new_param
    _empty_accelerator_cache(device)
    for share_name, should_load in ownership:
        if should_load:
            manager.params_manager.mark_shared_weight_loaded(
                name=share_name, device=device
            )
    return owner_states == {True}


def follower_bind_final_weights(
    manager,
    model: nn.Module,
    weight_root: str,
    device: str,
    *,
    strategy_prefix: Optional[str] = None,
    strategy_context: Optional[SharedWeightStrategy] = None,
) -> List[str]:
    """Bind an already-finalized meta model, including packed Parameters.

    This path is used when finalization changes Parameter layout (quantization).
    It intentionally has no local-load fallback: writing a dense checkpoint
    into an already packed tensor is neither valid nor memory-safe. The caller
    must use a profile-specific ``weight_root`` and only skip checkpoint I/O
    after every Parameter has been bound.
    """

    missing: List[str] = []
    multi_param_storages = _collect_multi_param_storages(model)
    for fqn, param in list(model.named_parameters()):
        owner_mod = _owner_module_for_fqn(model, fqn)
        if _is_packed_tensor(param):
            leaves: Dict[Tuple[str, ...], torch.Tensor] = {}
            for path, leaf in _packed_leaf_items(param):
                share_name = _packed_leaf_share_name(
                    weight_root,
                    fqn,
                    param,
                    path,
                    strategy_prefix=strategy_prefix,
                    strategy_context=strategy_context,
                    owner_module=owner_mod,
                )
                remote = manager.params_manager.get_shared_weight(
                    name=share_name, device=device
                )
                if (
                    remote is None
                    or tuple(remote.shape) != tuple(leaf.shape)
                    or remote.dtype != leaf.dtype
                ):
                    missing.append(fqn)
                    leaves = {}
                    break
                leaves[path] = remote
            if not leaves:
                continue
            rebuilt = _rebuild_packed_tensor(param, leaves)
            new_param = nn.Parameter(rebuilt, requires_grad=param.requires_grad)
            _copy_packed_parameter_attributes(param, new_param)
        else:
            share_name = build_share_name(
                weight_root,
                fqn,
                param,
                strategy_prefix=strategy_prefix,
                strategy_context=strategy_context,
                owner_module=owner_mod,
            )
            remote = manager.params_manager.get_shared_weight(
                name=share_name, device=device
            )
            if (
                remote is None
                or tuple(remote.shape) != tuple(param.shape)
                or remote.dtype != param.dtype
            ):
                missing.append(fqn)
                continue
            new_param = SkipWriteParameter(remote)
        _swap_or_replace_parameter(
            model, param, new_param, fqn, multi_param_storages=multi_param_storages
        )
        del new_param
    _empty_accelerator_cache(device)
    return missing


def owner_publish_weights(
    manager,
    model: nn.Module,
    weight_root: str,
    device: str,
    before: Dict[str, ChecksumTriple],
    *,
    strategy_prefix: Optional[str] = None,
    strategy_context: Optional[SharedWeightStrategy] = None,
) -> List[Tuple[str, str]]:
    """owner（本 ckpt+device 首个实例）：判别真权重并逐个搬到远端 IPC 发布。

    在持有 per-device 锁、``load_weights`` + 量化 post-process 之后调用。逐 param
    alloc 远端→拷贝→swap→释放本地（no-2×，全程 ≤ 1×+ε）。

    非真权重（校验和未变：服务特有 / 构造期计算量）保留本地、不共享。
    """
    target_dev_type = torch.device(device).type
    written, unwritten = diff_written_params(
        model, before, target_device_type=target_dev_type
    )
    written_set = set(written)
    logger.info(
        f"owner_publish_weights: root={weight_root!r} "
        f"written(真权重)={len(written)} unwritten(非权重/服务特有)={len(unwritten)}"
    )
    owned: List[Tuple[str, str]] = []
    n_skipped_off_device = 0
    multi_param_storages = _collect_multi_param_storages(model)
    for fqn, param in list(model.named_parameters()):
        if fqn not in written_set:
            continue  # 非权重：保留本地
        if param.device.type != target_dev_type:
            n_skipped_off_device += 1
            continue
        share_name = build_share_name(
            weight_root,
            fqn,
            param,
            strategy_prefix=strategy_prefix,
            strategy_context=strategy_context,
            owner_module=_owner_module_for_fqn(model, fqn),
        )
        should_load = _publish_param(
            manager, model, param, fqn, weight_root, device,
            strategy_prefix=strategy_prefix,
            strategy_context=strategy_context,
            multi_param_storages=multi_param_storages,
        )
        if should_load:
            owned.append((share_name, device))
    logger.info(
        f"owner_publish_weights: published {len(owned)} weights "
        f"(skipped_off_device={n_skipped_off_device})"
    )
    return owned


# ---------------------------------------------------------------------------
# follower：Parameter→meta 构造（省本地权重，防 OOM）+ 绑定远端
# ---------------------------------------------------------------------------


class follower_param_meta_context:
    """follower 构造期上下文：把 ``nn.Parameter`` 的内部 storage 强制落 meta，
    其余张量（buffer / __init__ 计算量 / 临时量）保持真显存。

    **为什么必需（防 OOM）**：follower（同 ckpt 第二个实例，如 diffusion 复用 LLM
    已发布的权重）若真显存构造，会在 owner 已占满卡（如 LLM 75GB 共享权重）之上再
    alloc 整份权重 → OOM（实测 create_weights 的 ``torch.empty`` 直接炸）。构造期把
    Parameter 落 meta（零显存），随后 :func:`follower_bind_weights` swap 成 owner 的
    远端 IPC（0 增量）。

    只 patch ``Parameter.__new__``：权重几乎全是 ``nn.Parameter``；非权重（计算型
    buffer / 服务特有张量）是 non-Parameter → 不 patch → 真显存 → ``__init__`` 赋值
    /运算正常（不踩 meta）。`[已验证]` probe_follower_construct。
    """

    def __init__(self, target_device_type: Optional[str] = None):
        self._target_device_type = target_device_type
        self._orig_new = None
        self._factory_mode = None

    def __enter__(self):
        from torch.overrides import TorchFunctionMode

        class PhysicalFactories(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                kwargs = dict(kwargs or {})
                # Shape-only factory buffers do not depend on parameter values.
                # Preserve their constructor device when the parameter itself
                # is meta for shared-weight binding. Explicit devices still win.
                if func in (torch.ones_like, torch.zeros_like, torch.empty_like, torch.full_like):
                    source = args[0] if args else kwargs.get('input')
                    device = getattr(source, '_shared_weight_constructor_device', None)
                    if device is not None and kwargs.get('device') is None:
                        kwargs['device'] = device
                return func(*args, **kwargs)

        self._orig_new = nn.Parameter.__new__

        def _patched_new(cls, data=None, requires_grad=True):
            if (data is not None and hasattr(data, "device")
                    and data.device.type != "meta"
                    and (self._target_device_type is None
                         or data.device.type == self._target_device_type)):
                device = data.device
                data = torch.empty(data.shape, dtype=data.dtype, device="meta")
                result = self._orig_new(cls, data, requires_grad)
                result._shared_weight_constructor_device = device
                return result
            return self._orig_new(cls, data, requires_grad)

        self._factory_mode = PhysicalFactories()
        self._factory_mode.__enter__()
        nn.Parameter.__new__ = _patched_new  # type: ignore[assignment]
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        nn.Parameter.__new__ = self._orig_new  # type: ignore[assignment]
        return self._factory_mode.__exit__(exc_type, exc_val, exc_tb)


def follower_bind_weights(
    manager,
    model: nn.Module,
    weight_root: str,
    device: str,
    *,
    strategy_prefix: Optional[str] = None,
    strategy_context: Optional[SharedWeightStrategy] = None,
) -> Tuple[List[str], Dict[str, ChecksumTriple]]:
    """follower：meta 构造后调用，把 meta Parameter 绑定到 owner 发布的远端 IPC。

    * registry 命中 → swap 成远端共享（0 增量）+ ``SkipWriteParameter`` 吞后续写。
    * registry 未命中（owner 判为非权重，或本实例独有权重 owner 尚未发布）→
      本地真显存物化（fallback，仍正确，牺牲该 param 的共享收益）。

    非 Parameter（buffer / 计算量）构造期已是真显存，无需处理。
    """
    n_bound = 0
    n_preserved_off_device = 0
    fallback_fqns: List[str] = []
    before: Dict[str, ChecksumTriple] = {}
    target_dev_type = torch.device(device).type
    multi_param_storages = _collect_multi_param_storages(model)
    for fqn, param in list(model.named_parameters()):
        if param.device.type != "meta":
            if param.device.type != target_dev_type:
                n_preserved_off_device += 1
            continue  # 显式真显存构造的 param（罕见，如自管子模块）：不碰
        share_name = build_share_name(
            weight_root,
            fqn,
            param,
            strategy_prefix=strategy_prefix,
            strategy_context=strategy_context,
            owner_module=_owner_module_for_fqn(model, fqn),
        )
        remote = manager.params_manager.get_shared_weight(name=share_name, device=device)
        if remote is not None and tuple(remote.shape) == tuple(param.shape) \
                and remote.dtype == param.dtype:
            new_param = SkipWriteParameter(remote)
            n_bound += 1
        else:
            # owner 未发布（判为非权重，或本实例独有权重）→ 本地物化。
            # 用 zeros 而非 empty：基线 checksum=(0,0,0)，任何非全 0 权重 load 后
            # 必 != 基线 → 回填判别（§9.3）方向绝对偏安全。
            local = torch.zeros(param.shape, dtype=param.dtype, device=device)
            new_param = nn.Parameter(local, requires_grad=param.requires_grad)
            fallback_fqns.append(fqn)
        for k, v in vars(param).items():
            try:
                setattr(new_param, k, v)
            except Exception:
                pass
        _swap_or_replace_parameter(
            model, param, new_param, fqn, multi_param_storages=multi_param_storages
        )
        del new_param
    # fallback param 已 swap 进模型，基线在此按最终对象重算（zeros → (0,0,0)）
    for fqn in fallback_fqns:
        before[fqn] = param_checksum(model.get_parameter(fqn))
    _empty_accelerator_cache(device)
    logger.info(
        f"follower_bind_weights: root={weight_root!r} "
        f"bound(共享)={n_bound} fallback(本地物化)={len(fallback_fqns)} "
        f"preserved_off_device={n_preserved_off_device}"
    )
    return fallback_fqns, before


def follower_backfill_weights(
    manager,
    model: nn.Module,
    weight_root: str,
    device: str,
    fallback_fqns: List[str],
    before: Dict[str, ChecksumTriple],
    *,
    strategy_prefix: Optional[str] = None,
    strategy_context: Optional[SharedWeightStrategy] = None,
) -> None:
    """follower：load_weights + post-process 之后，把**本实例独有的真权重**回填进 IPC。

    对应设计文档 §9（缺口 J 的回填应对）。owner 只发布了自己持有的权重子集；follower
    构造的是超集，差集在 :func:`follower_bind_weights` 里 fallback 成本地 zeros param，
    并在 ``load_weights`` 后被填入真实数据。本函数用校验和判别这些 fallback 中"被写过"
    的（=真权重），复用 :func:`_publish_param` 发布进 IPC，供**后续同卡 follower** 命中
    共享（闭合"独有权重永不进 IPC"缺口）。

    非权重（load 未写、checksum 仍等于 zeros 基线：服务特有 / 构造期计算量）跳过、保留本地。

    调用前提：在 ``load_weights`` + ``postprocess`` **之后**（param 已是最终真实数据）；
    且本实例仍持有 per-device 加载锁（独占该卡，回填无并发竞争）。
    """
    n_backfilled = 0
    n_skipped = 0
    n_failed = 0
    target_dev_type = torch.device(device).type
    multi_param_storages = _collect_multi_param_storages(model)
    for fqn in fallback_fqns:
        param = model.get_parameter(fqn)
        if param.device.type != target_dev_type:
            n_skipped += 1
            continue
        if param_checksum(param) == before.get(fqn):
            n_skipped += 1  # load 未写 → 非权重，保留本地
            continue
        # 回填是纯优化（省后续同卡 follower 显存）。单个 param 发布失败不该阻断其余
        # 回填、更不该炸掉整个模型加载——本地 param 已是完整真实数据，模型可正常用。
        try:
            _publish_param(
                manager, model, param, fqn, weight_root, device,
                strategy_prefix=strategy_prefix,
                strategy_context=strategy_context,
                multi_param_storages=multi_param_storages,
            )
            n_backfilled += 1
        except Exception as e:
            n_failed += 1
            logger.warning(
                f"follower_backfill_weights: publish failed for {fqn!r}, "
                f"保留本地不共享（不影响正确性）: {type(e).__name__}: {e}"
            )
    logger.info(
        f"follower_backfill_weights: root={weight_root!r} "
        f"backfilled(独有真权重→IPC)={n_backfilled} skipped(非权重保留本地)={n_skipped} "
        f"failed(降级保留本地)={n_failed}"
    )


# ---------------------------------------------------------------------------
# 高层编排：fresh 构造路径（主 load / RunAI streamer 共用）
# ---------------------------------------------------------------------------


def _ckpt_sentinel_name(
    weight_root: str,
    strategy_prefix: Optional[str] = None,
    strategy_context: Optional[SharedWeightStrategy] = None,
) -> str:
    """ckpt+strategy+device 级发布哨兵——判定本实例是否该策略在该卡的首个（owner）。

    将哨兵放在 ``{scope}.{strategy_prefix}.__ckpt_published__`` 下，使策略变更执行
    ``reconcile_strategy_weights`` 时旧策略哨兵与旧权重一并被回收，避免错判为 follower。
    """
    if strategy_context is not None:
        return f"{_sanitize(weight_root)}.{strategy_context.model_layout_prefix()}.__ckpt_published__"
    if strategy_prefix:
        return f"{_sanitize(weight_root)}.{_sanitize(strategy_prefix)}.__ckpt_published__"
    return f"__ckpt_published__.{_sanitize(weight_root)}"


def _collect_expected_share_names(
    model: nn.Module,
    weight_root: str,
    *,
    strategy_prefix: Optional[str] = None,
    strategy_context: Optional[SharedWeightStrategy] = None,
    target_device_type: Optional[str] = None,
) -> set[str]:
    names: set[str] = set()
    for fqn, param in model.named_parameters():
        if (
            target_device_type is not None
            and param.device.type not in ("meta", target_device_type)
        ):
            continue
        owner_mod = _owner_module_for_fqn(model, fqn)
        if _is_packed_tensor(param):
            for path, _leaf in _packed_leaf_items(param):
                names.add(
                    _packed_leaf_share_name(
                        weight_root,
                        fqn,
                        param,
                        path,
                        strategy_prefix=strategy_prefix,
                        strategy_context=strategy_context,
                        owner_module=owner_mod,
                    )
                )
        else:
            names.add(
                build_share_name(
                    weight_root,
                    fqn,
                    param,
                    strategy_prefix=strategy_prefix,
                    strategy_context=strategy_context,
                    owner_module=owner_mod,
                )
            )
    return names


def _load_model_shared_bound(
    manager,
    weight_root: str,
    target_device,
    build_model,
    load_weights,
    postprocess=None,
    finalize_before_follower_bind: bool = False,
    strategy_prefix: Optional[str] = None,
    strategy_context: Optional[SharedWeightStrategy] = None,
    skip_load_when_all_bound: bool = False,
    reclaim_orphaned_models: bool = True,
):
    """共享权重的完整 fresh-load 编排（per-device 串行 + owner 真构造 / follower meta）。

    主加载路径与 RunAI streamer 都调本函数。

    时序（全程持 per-device 锁，同卡串行）：
      1. 获取 per-device 加载锁。
      2. ckpt 哨兵抢占决定角色：
         - **owner**（本 ckpt+device 首个）：真显存构造 → load → post-process →
           校验和判别 + 逐 param 发布远端（no-2×）→ mark 哨兵 ready。
         - **follower**（ckpt 已发布）：``follower_param_meta_context`` 下 Parameter→
           meta 构造（**不 alloc 本地权重，防 OOM**）→ 绑定 owner 的远端 IPC。
           follower 仍跑 load+post：绑定的共享 param 被 SkipWrite 吞，本地 fallback
           param 正常写。
      3. 释放 per-device 锁。

    跨类：不同模型类加载**同一 ckpt** → 同 weight_root → 首个 owner 发布、其余
    follower 绑定（交集权重只一份物理显存）。不同 ckpt → 不同 weight_root → 各自
    owner，互不干扰。

    Args:
        weight_root: **ckpt 路径 / model_path**——决定 share_name 前缀 + ckpt 哨兵。
    """
    device = normalize_device(target_device)
    lock_handle = acquire_role(manager, weight_root, device)
    try:
        target_dev_type = torch.device(device).type
        sentinel = _ckpt_sentinel_name(
            weight_root,
            strategy_prefix=strategy_prefix,
            strategy_context=strategy_context,
        )
        if strategy_context is not None and not finalize_before_follower_bind:
            existing_sentinel = manager.params_manager.get_shared_weight(
                name=sentinel, device=device
            )
            if existing_sentinel is not None:
                del existing_sentinel
                with follower_param_meta_context(target_device_type=target_dev_type):
                    model = build_model()
                keep_names = _collect_expected_share_names(
                    model,
                    weight_root,
                    strategy_context=strategy_context,
                    target_device_type=target_dev_type,
                )
                keep_names.add(sentinel)
                reconcile_strategy_weights(
                    manager,
                    weight_root,
                    device,
                    strategy_prefix=None,
                    keep_names=keep_names,
                    reclaim_orphaned_models=reclaim_orphaned_models,
                )
                fallback_fqns, before = follower_bind_weights(
                    manager,
                    model,
                    weight_root,
                    device,
                    strategy_context=strategy_context,
                )
                has_off_device_params = any(
                    p.device.type != target_dev_type for _, p in model.named_parameters()
                )
                if skip_load_when_all_bound and not fallback_fqns and not has_off_device_params:
                    logger.info(
                        "load_model_shared: bound all parameters (100%% reuse) for ckpt=%r on %s; "
                        "skipping duplicate checkpoint load",
                        weight_root,
                        device,
                    )
                    model_post_load = getattr(model, "post_load_weights", None)
                    if callable(model_post_load):
                        model_post_load()
                    if postprocess is not None:
                        postprocess(model)
                else:
                    total_params = sum(1 for _ in model.named_parameters())
                    logger.info(
                        "load_model_shared: partial reuse for ckpt=%r on %s "
                        "(reused_bound=%d, missing_to_load=%d)",
                        weight_root,
                        device,
                        max(0, total_params - len(fallback_fqns)),
                        len(fallback_fqns),
                    )
                    load_weights(model)
                    if postprocess is not None:
                        postprocess(model)
                    try:
                        follower_backfill_weights(
                            manager,
                            model,
                            weight_root,
                            device,
                            fallback_fqns,
                            before,
                            strategy_context=strategy_context,
                        )
                    except Exception as _e:
                        logger.warning(
                            f"load_model_shared: follower_backfill_weights failed (降级保留本地): "
                            f"{type(_e).__name__}: {_e}"
                        )
                release_role(manager, lock_handle)
                from omni_flow.compute_flow.utils.modeling.storage_policy import mark_shared_storage
                mark_shared_storage(model)
                return model
            reconcile_strategy_weights(
                manager,
                weight_root,
                device,
                strategy_prefix=strategy_context.model_layout_prefix(),
                reclaim_orphaned_models=reclaim_orphaned_models,
            )
        else:
            reconcile_strategy_weights(
                manager,
                weight_root,
                device,
                strategy_prefix,
                reclaim_orphaned_models=reclaim_orphaned_models,
            )
        # ckpt 哨兵抢占：should_load=True → 本实例是该 ckpt 在此卡的 owner
        _s, is_owner = manager.params_manager.alloc_shared_weight(
            name=sentinel, shape=(1,), dtype=torch.int8, device=device,
        )
        # The marker's payload is never consumed. Keep only its native owner;
        # profiling/JIT frames may retain Python locals beyond model teardown.
        del _s
        if is_owner:
            logger.info(f"load_model_shared: OWNER for ckpt={weight_root!r} on {device}")
            model = build_model()
            before = snapshot_checksums(model, target_device_type=target_dev_type)
            load_weights(model)
            if postprocess is not None:
                postprocess(model)
            owner_publish_weights(
                manager, model, weight_root, device, before,
                strategy_prefix=strategy_prefix,
                strategy_context=strategy_context,
            )
            # 发布完成，翻 ckpt 哨兵 ready（follower get 到各权重前先看到 owner 完成）
            manager.params_manager.mark_shared_weight_loaded(name=sentinel, device=device)
        else:
            logger.info(f"load_model_shared: FOLLOWER for ckpt={weight_root!r} on {device}")
            # follower：Parameter→meta 构造（不 alloc 本地权重，防 OOM）→ 绑定远端 IPC。
            # 用 follower_param_meta_context（patch Parameter.__new__ + 大块工厂分配），
            # 保证构造期不在 owner 已占满卡的情况下申请大块显存。
            with follower_param_meta_context(target_device_type=target_dev_type):
                model = build_model()
            if finalize_before_follower_bind:
                if postprocess is None:
                    raise ValueError(
                        "finalize_before_follower_bind requires postprocess"
                    )
                # Quantization/layout conversion on meta produces the complete
                # subclass schema without allocating dense device weights.
                postprocess(model)
                missing = follower_bind_final_weights(
                    manager, model, weight_root, device,
                    strategy_prefix=strategy_prefix,
                    strategy_context=strategy_context,
                )
                if missing:
                    raise RuntimeError(
                        "final shared-weight profile is incomplete; cannot "
                        "safely fall back to dense checkpoint loading after "
                        f"layout finalization (missing={missing[:8]!r}, "
                        f"count={len(missing)})"
                    )
                logger.info(
                    "load_model_shared: bound complete finalized profile; "
                    "skipped duplicate checkpoint I/O and postprocess"
                )
            else:
                fallback_fqns, before = follower_bind_weights(
                    manager, model, weight_root, device,
                    strategy_prefix=strategy_prefix,
                    strategy_context=strategy_context,
                )
                has_off_device_params = any(
                    p.device.type != target_dev_type for _, p in model.named_parameters()
                )
                if skip_load_when_all_bound and not fallback_fqns and not has_off_device_params:
                    logger.info(
                        "load_model_shared: bound all parameters for ckpt=%r strategy=%r on %s; "
                        "skipping duplicate checkpoint load",
                        weight_root, strategy_prefix, device,
                    )
                    model_post_load = getattr(model, "post_load_weights", None)
                    if callable(model_post_load):
                        model_post_load()
                    if postprocess is not None:
                        postprocess(model)
                else:
                    load_weights(model)
                    if postprocess is not None:
                        postprocess(model)
                    # follower 回填独有真权重进 IPC（§9），供后续同卡 follower 共享
                    try:
                        follower_backfill_weights(
                            manager, model, weight_root, device, fallback_fqns, before,
                            strategy_prefix=strategy_prefix,
                            strategy_context=strategy_context,
                        )
                    except Exception as _e:
                        logger.warning(
                            f"load_model_shared: follower_backfill_weights failed (降级保留本地): "
                            f"{type(_e).__name__}: {_e}"
                        )
    except BaseException as load_error:
        try:
            release_role(manager, lock_handle)
        except BaseException as release_error:
            # A failed constructor may leave an unfinished native producer.
            # Preserve both causes; never hide the model error or force the
            # load lock open while the native owner still rejects retirement.
            raise BaseExceptionGroup("model loading and native load-lock release failed",
                                     [load_error, release_error]) from None
        raise
    else:
        release_role(manager, lock_handle)
    from omni_flow.compute_flow.utils.modeling.storage_policy import mark_shared_storage
    mark_shared_storage(model)
    return model


def load_model_shared(manager, weight_root, target_device, build_model, load_weights,
                      postprocess=None, finalize_before_follower_bind=False,
                      parallel_binding=None, strategy_prefix=None,
                      strategy_context=None,
                      skip_load_when_all_bound=False,
                      reclaim_orphaned_models=True):
    """Keep deployment topology through both owner and follower publication."""
    from contextlib import nullcontext
    from omni_flow.compute_flow.utils.modeling.backend import construction_binding
    scope = construction_binding(parallel_binding) if parallel_binding is not None else nullcontext()
    with scope:
        return _load_model_shared_bound(manager, weight_root, target_device,
            build_model, load_weights, postprocess, finalize_before_follower_bind,
            strategy_prefix=strategy_prefix,
            strategy_context=strategy_context,
            skip_load_when_all_bound=skip_load_when_all_bound,
            reclaim_orphaned_models=reclaim_orphaned_models)
