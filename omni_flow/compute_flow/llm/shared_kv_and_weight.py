# SPDX-License-Identifier: Apache-2.0
"""共享 KV 与权重管理器（``SharedKVAndWeightManager``）。

把"持有 ``MemoryManagerClient`` + 权重 IPC 共享 + KV 池申请释放 + 同 device
同步屏障"四种相关职责凝聚在一个类里。

   ┌──────────────────────────────────────────────────────────────────────┐
   │ 权重共享的**完整设计与实现**（load 期判别 / owner-follower / 哨兵串行 / │
   │ no-2× 显存）见 ``omni_flow.compute_flow.utils.shared_weight`` 与         │
   │ 同目录 ``SHARED_WEIGHT_LOAD_TIME_DISCRIMINATION.md``。                   │
   │ 本文件聚焦"运行期 MM 客户端 + KV 池 + 同步屏障"，以及 follower 进程用的  │
   │ ``SkipWriteParameter``（写拦截实现，详见其类 docstring）。              │
   └──────────────────────────────────────────────────────────────────────┘

为什么集中在这里
----------------

老结构里 ``RequestCache``（在 ``omni_flow.compute_flow.llm.backends.sglang.request_cache``）
同时承担：

* 创建 ``params_manager = MemoryManagerClient()``
* 通过 MM 实现"共享权重"（多个进程同卡共用 IPC 显存）
* 通过 MM 实现"共享 KV 池"（``alloc_global_params("kv_cache", ...)``）
* 请求级 cache buffer 与 history info 等业务逻辑

但 KV/weight 共享是底层基础设施，diffusion-backbone 路径并不想拖进
RequestCache 整套（请求级 buffer、config、cache map 等）只为共享权重。

把基础设施凝聚到 ``SharedKVAndWeightManager``，``RequestCache`` 派生于此并
专注请求级业务逻辑；diffusion-backbone / 单测可以单独 ``get_instance()``
拿到基类，复用同一份共享能力。

公开接口
--------

类方法（单例 / 全局判断）::

    SharedKVAndWeightManager.get_instance() -> instance        # 子类感知单例
    SharedKVAndWeightManager.has_instance() -> bool
    SharedKVAndWeightManager.reset_instance() -> None
    SharedKVAndWeightManager.is_shared_weight_enabled() -> bool

实例方法（构造时已经建立 ``self.params_manager = MemoryManagerClient()``）::

    .alloc_global_params(...)         # KV 池申请；签名沿用 sglang.srt 调用面
    .free_global_params(name, tensors)
    .sync_global_params_page_count(...)
    .kv_pool_barrier(timeout, poll_interval)  # 同 device 同步屏障

权重共享的 owner/follower 编排不在本类——见 ``shared_weight``（它通过
``self.params_manager`` 直接用 MM 的 ``alloc_shared_weight`` /
``mark_shared_weight_loaded`` / ``get_shared_weight``）。
"""

from __future__ import annotations

import json
import math
import threading
from typing import Any, Optional

import torch

from omni_flow.utils import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 主类：SharedKVAndWeightManager
# ---------------------------------------------------------------------------


class SharedKVAndWeightManager:
    """共享 KV 与权重管理器；按真实类做单例，子类感知。

    构造时建立 ``self.params_manager = MemoryManagerClient()``，让继承类
    （如 ``RequestCache``）直接复用，不需要再创建一份。

    单例策略
    --------

    用类级注册表 ``_instances: {cls: instance}`` 区分基类和各子类的单例：

      * ``SharedKVAndWeightManager.get_instance()`` 拿/建基类实例。
      * ``RequestCache.get_instance(...)`` 拿/建 RequestCache 实例。

    两者完全独立。``has_instance()`` / ``reset_instance()`` 只针对调用方
    自身那个 cls。
    """

    # ── 单例注册表 ──────────────────────────────────────────────────

    _instances: "dict[type, SharedKVAndWeightManager]" = {}
    _instances_lock = threading.RLock()

    @classmethod
    def get_instance(cls, *args, **kwargs) -> "SharedKVAndWeightManager":
        """获取/创建当前类的单例。

        - 若已存在，参数应**全部为空**（已创建无需再传）；否则报错。
        - 不存在时按 ``*args, **kwargs`` 调 ``cls(...)`` 创建。
        """
        with cls._instances_lock:
            inst = cls._instances.get(cls)
            if inst is not None:
                if args or kwargs:
                    raise ValueError(
                        f"{cls.__name__}.get_instance: 已创建实例，无需传递参数"
                    )
                return inst
            inst = cls(*args, **kwargs)
            cls._instances[cls] = inst
            return inst

    @classmethod
    def has_instance(cls) -> bool:
        return cls._instances.get(cls) is not None

    @classmethod
    def reset_instance(cls) -> None:
        with cls._instances_lock:
            cls._instances.pop(cls, None)

    # ── 构造 ────────────────────────────────────────────────────────

    def __init__(self, *, model=None, revision=None, params_manager=None):
        if params_manager is None:
            from omni_flow.data_flow.client import manager_class
            params_manager = manager_class()(model=model, revision=revision)
        # The supplied revision view retains its original native authority.
        # No singleton registration, client cloning or Python owner is created.
        self.params_manager = params_manager
        configure_projection = getattr(params_manager, 'configure_sequence_resource_projection', None)
        if callable(configure_projection):
            from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
            configure_projection(KvResourceProjection)

    @property
    def request_rank(self):
        return getattr(self, "_request_rank", self.tp_rank)

    def seal_model_pools(self):
        """Called only after the model has registered every KV layer pool."""
        declarations = self.params_manager.global_params_declarations(rank=self.tp_rank)
        coverage = (self.tp_group.all_gather_object(declarations)
                    if self.tp_size > 1 else [declarations])
        pipeline_group = getattr(self, "registration_pipeline_group", None)
        if pipeline_group is not None:
            coverage = [member for stage in pipeline_group.all_gather_object(coverage)
                        for member in stage]
        self.params_manager.global_params_final_handle(rank=self.tp_rank, coverage=coverage, defer_activation=True)
        deployment_group = getattr(self, "registration_deployment_group", None)
        if deployment_group is not None:
            # The identical collective already gathered this immutable startup
            # declaration, including PP. Only a wider attention-DP group needs
            # a separate gather; group size alone does not prove identity.
            if deployment_group is self.tp_group:
                complete = coverage
            else:
                complete = (deployment_group.all_gather_object(declarations)
                            if deployment_group.world_size > 1 else [declarations])
                if pipeline_group is not None:
                    complete = [member for stage in pipeline_group.all_gather_object(complete)
                                for member in stage]
            # Complete TP (all attention-DP domains) x PP placement. Local
            # describes each DP slot domain, not the whole deployment: distinct
            # domains may use different MMs. Native assembly validates masters.
            self.params_manager.register_local_global_params_management(
                rank=self.tp_rank, coverage=complete)

    def finish_forward(self, forward_batch) -> None:
        """Lifecycle hook called after a successful model forward.

        Request-cache implementations that publish post-forward state may
        override this method. The default is intentionally a no-op.
        """
        return None

    # ── 全局判断 ────────────────────────────────────────────────────

    @classmethod
    def is_shared_weight_enabled(cls, *, default=False) -> bool:
        from omni_flow.compute_flow.utils.shared_weight import is_shared_weight_enabled
        return is_shared_weight_enabled(default=default)

    # ── 同 device 同步屏障 ─────────────────────────────────────────

    @staticmethod
    def has_device_capacity_plan(device_id):
        from omni_flow.compute_flow.utils.kv_pool_barrier import device_capacity_group
        return device_capacity_group(device_id) is not None

    @staticmethod
    def kv_pool_barrier(
        timeout: float = 600.0,
        poll_interval: float = 1.0,
        count: int = 1,
        device_id: Optional[int] = None,
    ) -> None:
        """同 device 同步屏障：评估剩余显存前对齐到所有同卡成员都已加载完权重。

        薄封装 ``kv_pool_barrier.wait``——同步成员集合由 launch driver 在
        启动期推算并通过 ``OMNI_FLOW_KV_BARRIERS`` 环境变量注入；无标记或
        独占 device 时直接返回。

        ``count`` 见 :func:`omni_flow.compute_flow.utils.kv_pool_barrier.wait`：
        sglang.srt 调用方默认 ``count=1`` 即可（spawn 出的 TP rank 子进程每次只
        代表自己一个 rank 抵达）。

        典型调用顺序（权重加载走 ``shared_weight.load_model_shared``）::

            model = shared_weight.load_model_shared(mgr, cls_name, device, ...)
            mgr.kv_pool_barrier()                    # ← 此处对齐
            free, total = torch.cuda.mem_get_info()  # 现在所有成员看到的口径一致
        """
        from omni_flow.compute_flow.utils.kv_pool_barrier import wait as _wait
        _wait(timeout=timeout, poll_interval=poll_interval, count=count, device_id=device_id)

    def resolve_kv_sync_expected(self) -> int:
        """Return the launch-planned participant count for page negotiation.

        SGLang owns the point in its memory-profile lifecycle where the value
        is consumed, but it must not import OmniFlow launch-policy modules.
        Keeping this lookup on the injected RequestCache interface preserves
        that dependency direction: SGLang calls a capability, while OmniFlow
        interprets its own deployment metadata.
        """

        from omni_flow.compute_flow.utils.kv_pool_barrier import (
            resolve_kv_sync_expected,
        )

        return resolve_kv_sync_expected()

    @staticmethod
    def negotiate_device_kv_capacity(
        *, free_bytes: int, bytes_per_token: int,
        mem_fraction_static: float, reserve_bytes: int,
        token_share: Optional[float],
        shared_pool: bool, rank: int,
        device_id: int, device_type: str, fixed_reserve_bytes: int = 0,
    ) -> Optional[int]:
        """Propose co-located KV capacity using a stable physical-device budget.

        SGLang's incoming reserve_bytes is its standalone, pre-load-free-memory
        estimate. Co-located owners must replace that order-dependent estimate:
        each activation/graph reserve is (1 - mem_fraction_static) of the same
        physical device capacity. Actual post-load free memory still bounds KV.
        This is startup profiling only; MM retains pool sealing and ownership.
        """
        import os
        from omni_flow.compute_flow.utils.kv_pool_barrier import (
            device_capacity_group, negotiate_device_capacity,
        )

        if device_capacity_group(device_id) is None:
            return None
        if (isinstance(mem_fraction_static, bool)
                or not isinstance(mem_fraction_static, (int, float))
                or not math.isfinite(mem_fraction_static)
                or not 0 < mem_fraction_static < 1):
            raise ValueError("invalid static memory fraction")
        backend = getattr(torch, device_type, None)
        properties = getattr(backend, "get_device_properties", None)
        if properties is None:
            raise RuntimeError(f"{device_type} does not expose physical memory for KV capacity planning")
        total = properties(device_id).total_memory
        if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
            raise ValueError("invalid physical device memory capacity")
        if type(fixed_reserve_bytes) is not int or fixed_reserve_bytes < 0:
            raise ValueError("fixed KV reserve must be a nonnegative byte count")
        reserve_bytes = math.ceil(total * (1 - mem_fraction_static)) + fixed_reserve_bytes
        logger.info(
            "[kv_capacity] device=%s:%d physical_bytes=%d static_fraction=%s reserve_bytes=%d",
            device_type, device_id, total, mem_fraction_static, reserve_bytes,
        )

        role = os.environ.get("__OMNI_FLOW_ROLE__", os.environ.get("OMNI_FLOW_ACTOR_NAME", "role"))
        instance = os.environ.get("__OMNI_FLOW_INSTANCE_ID__", os.environ.get("__OMNI_FLOW_REPLICA__", "0"))
        member_id = f"{role}:{instance}:tp{rank}"
        if shared_pool:
            v2_config = json.loads(os.environ.get(
                "OMNI_FLOW_V2_CLIENT_CONFIG_JSON", "{}"
            ))
            equivalents = v2_config.get("equivalents") or json.loads(
                os.environ.get("__OMNI_FLOW_GLOBAL_PARAMETER_EQUIVALENTS__", "{}")
            )
            # The graph resource identity, not the SGLang capability alias,
            # determines whether two roles really share one physical pool.
            resource = equivalents.get("kv_cache") or f"{role}:{instance}:kv_cache"
            pool_id = f"shared:{resource}"
        else:
            pool_id = f"private:{role}:{instance}:tp{rank}"
        return negotiate_device_capacity(
            member_id=member_id, pool_id=pool_id,
            free_bytes=free_bytes, bytes_per_token=bytes_per_token,
            mem_fraction_static=mem_fraction_static,
            reserve_bytes=reserve_bytes,
            token_share=token_share, device_total_bytes=total,
            device_id=device_id,
        )

    # ── 共享 KV 池：alloc / free ────────────────────────────────────

    def finalized_global_params_page_count(
        self, *, name, page_size, device, rank, tp_size, **reconcile_bounds
    ):
        from omni_flow.compute_flow.utils.device import normalize_accelerator_device
        if isinstance(device, str) and device in ("cuda", "npu"):
            device = normalize_accelerator_device(device)
        if reconcile_bounds:
            try:
                return self.params_manager.finalized_global_params_page_count(
                    name=name, page_size=page_size, device=device, rank=rank, tp_size=tp_size,
                    **reconcile_bounds,
                )
            except TypeError:
                pass
        return self.params_manager.finalized_global_params_page_count(
            name=name, page_size=page_size, device=device, rank=rank, tp_size=tp_size)

    def restored_global_params_resource_capacities(self, *, name, device):
        from omni_flow.compute_flow.utils.device import normalize_accelerator_device
        if isinstance(device, str) and device in ("cuda", "npu"):
            device = normalize_accelerator_device(device)
        return self.params_manager.restored_global_params_resource_capacities(name=name, device=device)

    def negotiate_global_params_page_count(
        self,
        *,
        name: str,
        page_size: int,
        device: Any,
        proposed_page_count: int,
        participant_id: str,
    ) -> int:
        """Apply OmniFlow launch identity and negotiate one shared page count.

        This is the high-level capability consumed by an embedded model
        runner. Deployment environment names and physical-GP membership stay
        out of that runner's source tree.
        """

        import os

        if not isinstance(participant_id, str) or not participant_id:
            raise ValueError("participant_id must be non-empty")
        role = os.environ.get("__OMNI_FLOW_ROLE__", "unknown_role")
        instance = os.environ.get(
            "__OMNI_FLOW_INSTANCE_ID__",
            os.environ.get("__OMNI_FLOW_REPLICA__", "unknown"),
        )
        member_id = f"{role}:{instance}:{device}:{participant_id}"
        return self.sync_global_params_page_count(
            name=name,
            page_size=page_size,
            device=device,
            proposed_page_count=proposed_page_count,
            expected_member_count=self.resolve_kv_sync_expected(),
            member_id=member_id,
        )

    def sync_global_params_page_count(
        self,
        name: str,
        page_size: int,
        device,
        proposed_page_count: int,
        expected_member_count: int = 1,
        member_id: Optional[str] = None,
        wait_timeout: float = 600.0,
    ) -> Optional[int]:
        """跨 role 协商同一 MM/name 的 page_count（barrier 后调用）。

        MemoryManager 按 ``name`` 共享逻辑 slot 账本；各 ``device`` 是该
        账本的物理分片或副本，不单独协商容量。因此 launch planner
        必须计算共用该 MM/name 的全部参与者数，而 member_id 需包含
        device/participant 身份以避免去重冲突。

        两阶段语义：所有 ``expected_member_count`` 个成员都登记 proposed 后，
        每个 caller 都看到 ``min(proposed_i)`` 作为 final page_count。第一个
        到达的 caller 会阻塞到全员到齐为止 —— 这避免了旧语义里 "先到方拿
        自己的 proposed 就返回，后到方 SHRINK 但先到方的 sglang scheduler
        已用旧值算 max_total_num_tokens" 的 race（导致 KV slot/page 索引越界）。

        典型调用顺序::

            mgr.kv_pool_barrier()
            free, total = torch.cuda.mem_get_info()
            local_pc = compute_local_page_count(...)
            final_pc = mgr.sync_global_params_page_count(
                name="kv_cache", page_size=64, device=device,
                proposed_page_count=local_pc,
                expected_member_count=expected_on_this_mm_name,
                member_id=f"{role_name}:{instance_id}:{device}",
            )

        裸 ``"cuda"`` 会被规整为 ``"cuda:{current_device}"``。

        Returns:
            协商后的 final page_count；RPC 失败时抛出异常。
        """
        from omni_flow.compute_flow.utils.device import normalize_accelerator_device
        if isinstance(device, str) and device in ("cuda", "npu"):
            device = normalize_accelerator_device(device)
        res = self.params_manager.sync_global_params_page_count(
            name=name,
            page_size=page_size,
            device=device,
            proposed_page_count=int(proposed_page_count),
            expected_member_count=int(expected_member_count),
            member_id=member_id,
            wait_timeout=float(wait_timeout),
        )
        if not isinstance(res, dict):
            raise RuntimeError(
                "sync_global_params_page_count returned a non-object response"
            )
        if res.get("finalized") is not True:
            raise RuntimeError(
                "shared KV page-count negotiation did not reach quorum: "
                f"members={res.get('member_count')}/"
                f"{res.get('expected_member_count')}"
            )
        try:
            response_page_size = int(res["page_size"])
            member_count = int(res["member_count"])
            finalized_expected = int(res["expected_member_count"])
            final_pc = int(res["page_count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "shared KV page-count negotiation returned incomplete metadata"
            ) from exc
        if response_page_size != int(page_size):
            raise RuntimeError(
                "shared KV page-size mismatch: "
                f"requested={page_size} finalized={response_page_size}"
            )
        if (
            finalized_expected < int(expected_member_count)
            or member_count < finalized_expected
        ):
            raise RuntimeError(
                "shared KV page-count negotiation finalized with an invalid quorum: "
                f"members={member_count}/{finalized_expected} "
                f"requested_expected={expected_member_count}"
            )
        if final_pc <= 0:
            raise RuntimeError(
                "shared KV page-count negotiation returned a non-positive capacity"
            )
        logger.info(
            f"sync_global_params_page_count: name={name!r} device={device!r} "
            f"proposed={proposed_page_count} final={final_pc} "
            f"was_first={res.get('was_first')} shrunk={res.get('shrunk')} "
            f"already_allocated={res.get('already_allocated')} "
            f"members={res.get('member_count')}/{res.get('expected_member_count')} "
            f"finalized={res.get('finalized')}"
        )
        return final_pc

    def alloc_global_params(
        self,
        name,
        sub_names,
        layer_ids,
        page_count: int,
        page_size: int,
        head_ids,
        shapes,
        dtype,
        device,
        first_n_token_for_dummy_output: int = 0,
        sliding_window_size: int = -1,
        reuse: bool = True,
        slot_group: Optional[str] = None,
        *,
        resource_group,
        page_stripe=None,
    ):
        """通过 MM 申请（或复用）共享分页 KV-cache buffer。

        调用方必须声明资源类型和 slot 对齐契约。返回
        ``(tensor, actual_page_count)``；当 MM 已为同名 buffer 分配过较小
        page_count 时，``actual_page_count`` 可能小于 ``page_count``。

        参数语义沿用 sglang.srt KV-pool 约定，详见
        ``sglang.srt.mem_cache.memory_pool._alloc_kv_cache``。裸 ``"cuda"``
        会被规整为 ``"cuda:{current_device}"``，避免 MM 把多卡 shard 错误
        聚到默认卡。
        """
        from omni_flow.compute_flow.utils.device import normalize_accelerator_device
        if isinstance(device, str) and device in ("cuda", "npu"):
            device = normalize_accelerator_device(device)
        return self.params_manager.alloc_global_params(
            name,
            sub_names_list=[sub_names, layer_ids],
            page_count=page_count,
            page_size=page_size,
            mid_shape=(1,),
            slice_names_list=[head_ids],
            post_shape=shapes,
            dtype=dtype,
            device=device,
            first_n_token_for_dummy_output=first_n_token_for_dummy_output,
            sliding_window_size=sliding_window_size,
            reuse=reuse,
            slot_group=slot_group,
            resource_group=resource_group,
            **({} if page_stripe is None else {"page_stripe": page_stripe}),
        )

    def free_global_params(self, name: str, tensor_list: Any) -> bool:
        """释放共享 KV 张量并透传 MemoryManager 的严格布尔 ACK。"""
        return self.params_manager.free_global_params(name, tensor_list)
