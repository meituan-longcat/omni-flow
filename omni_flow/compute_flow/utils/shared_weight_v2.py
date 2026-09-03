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
import re
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from omni_flow.utils import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 拓扑探测、设备规整、IPC 命名（从 shared_kv_and_weight 迁入；权重共享专用）
# ---------------------------------------------------------------------------


def _detect_tp_size_rank() -> Tuple[int, int]:
    """Best-effort TP (size, rank). 优先 sglang.srt（LLM 路径）；其次
    sglang.multimodal_gen（diffusion 路径）。两者都未就绪时返回 (1, 0)。
    """
    try:
        from sglang.srt.distributed.parallel_state import (
            get_tensor_model_parallel_rank as _srt_rank,
            get_tensor_model_parallel_world_size as _srt_size,
        )
        return int(_srt_size()), int(_srt_rank())
    except Exception:
        pass
    try:
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_tensor_model_parallel_rank as _mm_rank,
            get_tensor_model_parallel_world_size as _mm_size,
        )
        return int(_mm_size()), int(_mm_rank())
    except Exception:
        pass
    return 1, 0


def _detect_ep_size_rank() -> Tuple[int, int]:
    """Best-effort EP (size, rank)。仅 sglang.srt 暴露 EP group；
    diffusion 路径返回 (1, 0)。
    """
    try:
        from sglang.srt.distributed.parallel_state import get_moe_ep_group
        g = get_moe_ep_group()
        return int(g.world_size), int(g.rank_in_group)
    except Exception:
        return 1, 0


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
        # Generic encoder/decoder TP layers carry their topology on the
        # parameter.  This avoids depending on SGLang global state and works
        # identically with NCCL/HCCL process groups.  Legacy SGLang parameters
        # keep using the best-effort runtime probe.
        generic_tp_size = getattr(param, "_omni_flow_tp_world_size", None)
        generic_tp_rank = getattr(param, "_omni_flow_tp_rank", None)
        if generic_tp_size is None or generic_tp_rank is None:
            tp_size, tp_rank = _detect_tp_size_rank()
        else:
            tp_size, tp_rank = int(generic_tp_size), int(generic_tp_rank)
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
        ep_size, ep_rank = _detect_ep_size_rank()
        if ep_size > 1:
            suffix_parts.append(f"ep_off{ep_rank}_len1")

    if suffix_parts:
        return f"{param_fqn}." + ".".join(suffix_parts)
    return param_fqn


def normalize_device(device) -> str:
    """规整为 ``cpu`` / ``ssd`` / ``cuda:{local_index}``。

    裸 ``cuda`` 字符串会让 MM 在 server 端回退到默认 GPU，把跨 rank shard
    全聚到一张卡上、KV 池估算炸掉；强制带索引。
    """
    if isinstance(device, torch.device):
        if device.type == "cuda":
            idx = device.index if device.index is not None else torch.cuda.current_device()
            return f"cuda:{idx}"
        return str(device)
    s = str(device)
    if s == "cuda":
        return f"cuda:{torch.cuda.current_device()}"
    return s


def _sanitize(s: str) -> str:
    """把路径等做成适合当 IPC name 片段的形式（去掉分隔符歧义）。"""
    return str(s).strip().replace("/", "_").replace(":", "_").replace(" ", "_")


def build_share_name(
    weight_root: str,
    fqn: str,
    param: torch.nn.Parameter,
) -> str:
    """构造**跨模型类稳定**的 IPC 共享权重 name。

    与旧的 ``f"{model_class}.{fqn}"`` 前缀相比：用 ``weight_root``（**ckpt 路径**）
    作为前缀而非模型类名，使**不同模型类加载同一份 checkpoint 的重叠权重**得到
    **相同 share_name** → 在 MM 端命中同一块 IPC → 真正跨类共享（交集 Y 不翻倍）。

    再叠加 TP/EP 拓扑后缀（``make_shared_weight_name``），保证不同切分不撞名。

    Args:
        weight_root: 跨类稳定的权重来源标识，通常是 checkpoint 路径（model_path）。
        fqn:         参数在模型内的全限定名（``named_parameters`` 的 key）。
    """
    share_fqn = f"{_sanitize(weight_root)}.{fqn}"
    return make_shared_weight_name(share_fqn, param)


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
        if d.is_floating_point() and d.element_size() == 1:
            # CUDA/CPU reductions such as abs/norm do not support every
            # float8 dtype. Convert bounded chunks instead of materialising
            # a full FP32 copy of a model-sized parameter.
            chunk_elements = 4 * 1024 * 1024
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
                # A non-contiguous parameter is sliced before conversion, so
                # no fallback path materializes a full model-sized FP32 copy.
                chunk = raw_chunk.float()
                abs_sum += float(chunk.abs().sum().item())
                chunk_norm = float(chunk.norm(2).item())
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
) -> str:
    base = build_share_name(weight_root, fqn, param)
    return (
        f"{base}.__packed_{_packed_schema(param)}__."
        + ".".join(_sanitize(part) for part in path)
    )


def snapshot_checksums(model: nn.Module) -> Dict[str, ChecksumTriple]:
    """load 前：对所有 param 算校验和，返回 {fqn: triple}。

    只覆盖 ``named_parameters``（权重候选）；buffer 不在判别范围（buffer 的
    persistent/non-persistent 语义已由 PyTorch 维护，不需要校验和判别）。
    """
    out: Dict[str, ChecksumTriple] = {}
    for fqn, p in model.named_parameters():
        out[fqn] = param_checksum(p)
    return out


def diff_written_params(
    model: nn.Module,
    before: Dict[str, ChecksumTriple],
) -> Tuple[List[str], List[str]]:
    """load + post-process 后：重算校验和，与 before 比，返回 (写过, 未写过)。

    * **写过**（after != before，或 before 里没有=新 param）：判为真权重，应共享。
    * **未写过**（after == before）：判为非权重（服务特有/构造期计算量），保留本地。

    形状变化（量化 post-process repack）也会让校验和变 → 正确判为写过。
    """
    written: List[str] = []
    unwritten: List[str] = []
    for fqn, p in model.named_parameters():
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


def _swap_or_replace_parameter(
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
        if "use_count" not in str(exc):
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
            manager, model, param, fqn, weight_root, device
        )

    share_name = build_share_name(weight_root, fqn, param)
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
        new_param = nn.Parameter(shared, requires_grad=param.requires_grad)
    else:
        # 跨类交集/竞态：该 name 已被别的实例发布 → 绑定复用，不重复拷
        new_param = SkipWriteParameter(shared)
    for k, v in vars(param).items():
        try:
            setattr(new_param, k, v)
        except Exception:
            pass
    _swap_or_replace_parameter(model, param, new_param, fqn)
    del new_param
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    if should_load:
        manager.params_manager.mark_shared_weight_loaded(name=share_name, device=device)
    return should_load


def _publish_packed_param(
    manager,
    model: nn.Module,
    param: torch.nn.Parameter,
    fqn: str,
    weight_root: str,
    device: str,
) -> bool:
    """Publish a wrapper-subclass Parameter through ordinary MM allocations."""

    shared_leaves: Dict[Tuple[str, ...], torch.Tensor] = {}
    ownership: List[Tuple[str, bool]] = []
    for path, leaf in _packed_leaf_items(param):
        share_name = _packed_leaf_share_name(weight_root, fqn, param, path)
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
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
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
) -> List[str]:
    """Bind an already-finalized meta model, including packed Parameters.

    This path is used when finalization changes Parameter layout (quantization).
    It intentionally has no local-load fallback: writing a dense checkpoint
    into an already packed tensor is neither valid nor memory-safe. The caller
    must use a profile-specific ``weight_root`` and only skip checkpoint I/O
    after every Parameter has been bound.
    """

    missing: List[str] = []
    for fqn, param in list(model.named_parameters()):
        if _is_packed_tensor(param):
            leaves: Dict[Tuple[str, ...], torch.Tensor] = {}
            for path, leaf in _packed_leaf_items(param):
                share_name = _packed_leaf_share_name(
                    weight_root, fqn, param, path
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
            share_name = build_share_name(weight_root, fqn, param)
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
        _swap_or_replace_parameter(model, param, new_param, fqn)
        del new_param
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return missing


def owner_publish_weights(
    manager,
    model: nn.Module,
    weight_root: str,
    device: str,
    before: Dict[str, ChecksumTriple],
) -> List[Tuple[str, str]]:
    """owner（本 ckpt+device 首个实例）：判别真权重并逐个搬到远端 IPC 发布。

    在持有 per-device 锁、``load_weights`` + 量化 post-process 之后调用。逐 param
    alloc 远端→拷贝→swap→释放本地（no-2×，全程 ≤ 1×+ε）。

    非真权重（校验和未变：服务特有 / 构造期计算量）保留本地、不共享。
    """
    written, unwritten = diff_written_params(model, before)
    written_set = set(written)
    logger.info(
        f"owner_publish_weights: root={weight_root!r} "
        f"written(真权重)={len(written)} unwritten(非权重/服务特有)={len(unwritten)}"
    )
    owned: List[Tuple[str, str]] = []
    for fqn, param in list(model.named_parameters()):
        if fqn not in written_set:
            continue  # 非权重：保留本地
        share_name = build_share_name(weight_root, fqn, param)
        should_load = _publish_param(
            manager, model, param, fqn, weight_root, device
        )
        if should_load:
            owned.append((share_name, device))
    logger.info(f"owner_publish_weights: published {len(owned)} weights")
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

    def __init__(self):
        self._orig_new = None

    def __enter__(self):
        self._orig_new = nn.Parameter.__new__

        def _patched_new(cls, data=None, requires_grad=True):
            if (data is not None and hasattr(data, "device")
                    and data.device.type != "meta"):
                data = torch.empty(data.shape, dtype=data.dtype, device="meta")
            return self._orig_new(cls, data, requires_grad)

        nn.Parameter.__new__ = _patched_new  # type: ignore[assignment]
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        nn.Parameter.__new__ = self._orig_new  # type: ignore[assignment]


def follower_bind_weights(
    manager,
    model: nn.Module,
    weight_root: str,
    device: str,
) -> Tuple[List[str], Dict[str, ChecksumTriple]]:
    """follower：meta 构造后调用，把 meta Parameter 绑定到 owner 发布的远端 IPC。

    * registry 命中 → swap 成远端共享（0 增量）+ ``SkipWriteParameter`` 吞后续写。
    * registry 未命中（owner 判为非权重，或本实例独有权重 owner 尚未发布）→
      本地真显存物化（fallback，仍正确，牺牲该 param 的共享收益）。

    非 Parameter（buffer / 计算量）构造期已是真显存，无需处理。
    """
    n_bound = 0
    fallback_fqns: List[str] = []
    before: Dict[str, ChecksumTriple] = {}
    for fqn, param in list(model.named_parameters()):
        if param.device.type != "meta":
            continue  # 显式真显存构造的 param（罕见，如自管子模块）：不碰
        share_name = build_share_name(weight_root, fqn, param)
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
        _swap_or_replace_parameter(model, param, new_param, fqn)
        del new_param
    # fallback param 已 swap 进模型，基线在此按最终对象重算（zeros → (0,0,0)）
    for fqn in fallback_fqns:
        before[fqn] = param_checksum(model.get_parameter(fqn))
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    logger.info(
        f"follower_bind_weights: root={weight_root!r} "
        f"bound(共享)={n_bound} fallback(本地物化)={len(fallback_fqns)}"
    )
    return fallback_fqns, before


def follower_backfill_weights(
    manager,
    model: nn.Module,
    weight_root: str,
    device: str,
    fallback_fqns: List[str],
    before: Dict[str, ChecksumTriple],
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
    for fqn in fallback_fqns:
        param = model.get_parameter(fqn)
        if param_checksum(param) == before.get(fqn):
            n_skipped += 1  # load 未写 → 非权重，保留本地
            continue
        # 回填是纯优化（省后续同卡 follower 显存）。单个 param 发布失败不该阻断其余
        # 回填、更不该炸掉整个模型加载——本地 param 已是完整真实数据，模型可正常用。
        try:
            _publish_param(manager, model, param, fqn, weight_root, device)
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


def _ckpt_sentinel_name(weight_root: str) -> str:
    """ckpt+device 级发布哨兵——判定本实例是否本 ckpt 在该卡的首个（owner）。"""
    return f"__ckpt_published__.{_sanitize(weight_root)}"


def load_model_shared(
    manager,
    weight_root: str,
    target_device,
    build_model,
    load_weights,
    postprocess=None,
    finalize_before_follower_bind: bool = False,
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
        # ckpt 哨兵抢占：should_load=True → 本实例是该 ckpt 在此卡的 owner
        sentinel = _ckpt_sentinel_name(weight_root)
        _s, is_owner = manager.params_manager.alloc_shared_weight(
            name=sentinel, shape=(1,), dtype=torch.int8, device=device,
        )
        if is_owner:
            logger.info(f"load_model_shared: OWNER for ckpt={weight_root!r} on {device}")
            model = build_model()
            before = snapshot_checksums(model)
            load_weights(model)
            if postprocess is not None:
                postprocess(model)
            owner_publish_weights(manager, model, weight_root, device, before)
            # 发布完成，翻 ckpt 哨兵 ready（follower get 到各权重前先看到 owner 完成）
            manager.params_manager.mark_shared_weight_loaded(name=sentinel, device=device)
        else:
            logger.info(f"load_model_shared: FOLLOWER for ckpt={weight_root!r} on {device}")
            # follower：Parameter→meta 构造（不 alloc 本地权重，防 OOM）→ 绑定远端 IPC。
            # 用 follower_param_meta_context（patch Parameter.__new__ + 大块工厂分配），
            # 保证构造期不在 owner 已占满卡的情况下申请大块显存。
            with follower_param_meta_context():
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
                    manager, model, weight_root, device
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
                    manager, model, weight_root, device)
                load_weights(model)
                if postprocess is not None:
                    postprocess(model)
                # follower 回填独有真权重进 IPC（§9），供后续同卡 follower 共享
                try:
                    follower_backfill_weights(
                        manager, model, weight_root, device, fallback_fqns, before)
                except Exception as _e:
                    logger.warning(
                        f"load_model_shared: follower_backfill_weights failed (降级保留本地): "
                        f"{type(_e).__name__}: {_e}"
                    )
    finally:
        release_role(manager, lock_handle)
    return model
