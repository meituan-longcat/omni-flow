"""KV-pool 同步屏障的启动期规划。

为解决"layer co-locate / 共卡部署"下的剩余显存评估不一致问题：
多 role 部署在同一张物理 GPU 上时，加载权重的速率不同；先到 ``mem_get_info()``
的 role 看到的 free HBM 偏大，会超分配 KV pool。

graph 中以 ``needs_kv_pool_barrier=True`` 标记的 role 视为同步成员。本模块
根据 ``resource.yaml`` 推算出的 layout（``role_slices`` + bundle 的
``local_accelerator_ids``）反推出"哪些 (group, bundle, device) 上有 ≥2 个
标记成员"，为每组生成一条 barrier 描述。

barrier 描述会以环境变量 ``OMNI_FLOW_KV_BARRIERS`` 注入到 actor 进程：
格式为以分号分隔的多条 ``name:expected``，例如::

    OMNI_FLOW_KV_BARRIERS=omni_flow:kv_barrier:g0:b0:d0:abcd1234:3

actor 内通过 ``omni_flow.compute_flow.utils.kv_pool_barrier.wait()`` 在评估剩余显存前
统一对齐到所有成员都已加载完权重。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from omni_flow.compute_flow.defaults import (
    ENV_KV_BARRIERS,
    ENV_KV_CAPACITY_GROUPS,
    ENV_KV_SYNC_EXPECTED_AUTO,
)


def has_sglang_kv_config(role_config: Dict[str, Any], role_class: str = "") -> bool:
    """Recognize KV owners in both direct LLM and diffusion backbone config."""
    # The SGLang ServerArgs default can supply mem_fraction_static, so the
    # launch planner must not require an explicit value in YAML.
    sglang_keys = {
        "mem_fraction_static", "request_cache_config", "page_size",
        "chunked_prefill_size", "enable_omni_kv_cache", "kv_pool_token_share",
    }
    direct = any(
        isinstance(role_config.get(key), dict)
        and bool(sglang_keys.intersection(role_config[key]))
        for key in ("backend_params", "llm_backbone_params")
    )
    backend = role_config.get("backend_params") or {}
    aligner = (backend.get("forced_aligner") or {}) if isinstance(backend, dict) else {}
    sglang_role = "sglang" in role_class.lower()
    return direct or sglang_role or (
        isinstance(aligner, dict)
        and aligner.get("enabled") is True
        and isinstance(aligner.get("sglang_params"), dict)
        and bool(aligner["sglang_params"])
    )


@dataclass(frozen=True)
class FlaggedBundleMember:
    """一个带 ``needs_kv_pool_barrier`` 标记的 role-replica 落在某 bundle 上的记录。

    ``incr_per_device`` = 该 replica 在该 bundle 内拿到的 local cuda id 数
    （== sglang 视角下的 TP rank 子进程数）。``devs`` 为该 bundle 的 local
    device id 列表。两个下游规划器（device 维度的 barrier / MM 维度的
    page_count 同步）都基于本记录聚合，只是聚合维度不同。
    """
    group: str
    role: str
    replica_idx: int
    bundle: int
    devs: Tuple[int, ...]
    incr_per_device: int


def iter_flagged_bundle_members(
    groups: List[Dict[str, Any]],
    role_needs_kv_pool_barrier: Dict[str, bool],
    bundle_local_devices: Optional[Dict[Tuple[str, int], List[int]]] = None,
):
    """遍历所有 group，产出每个"标记 role-replica × 它占用的每个 bundle"记录。

    这是 ``plan_kv_barriers``（按 device 聚合）与 ``plan_kv_sync_expected``
    （按 MM 聚合）共用的成员枚举逻辑。

    背景（子进程计数口径）：sglang.srt 用 ``mp.Process(start_method='spawn')``
    为每个 TP rank 起独立 scheduler 子进程，每个子进程在
    ``profile_max_num_token`` 里各调一次 barrier.wait() / sync。因此该 role 在
    本 bundle 上的成员数 = 该 replica 在该 bundle 上拿到的 local cuda id 数。
    """
    for group in groups:
        gname = group['name']
        layout = group.get('_layout') or {}
        acc_per_node = int(layout.get('acc_per_node') or 0)
        if acc_per_node <= 0:
            continue
        role_slices = layout.get('role_slices') or {}
        role_local_ids = layout.get('role_local_ids') or {}
        for role in group.get('roles', []):
            rname = role['name']
            if not role_needs_kv_pool_barrier.get(rname, False):
                continue
            slices = role_slices.get(rname) or []
            local_ids_per_replica = role_local_ids.get(rname) or []
            for replica_idx, bundle_indices in enumerate(slices):
                for bundle_pos, bidx in enumerate(bundle_indices):
                    if bundle_local_devices is not None:
                        devs = bundle_local_devices.get((gname, bidx))
                        if devs is None:
                            continue
                    elif (
                        replica_idx < len(local_ids_per_replica)
                        and bundle_pos < len(local_ids_per_replica[replica_idx])
                    ):
                        devs = local_ids_per_replica[replica_idx][bundle_pos]
                    else:
                        devs = list(range(acc_per_node))
                    # incr_per_device：该 role 在本 bundle 上会跑几个 sglang TP rank
                    # 子进程 → 等于该 replica 在该 bundle 上拿到的本地 cuda id 数。
                    # 缺省（兼容旧 layout / 测试 stub）回退到 acc_per_node。
                    if (
                        replica_idx < len(local_ids_per_replica)
                        and bundle_pos < len(local_ids_per_replica[replica_idx])
                    ):
                        incr_per_device = len(
                            local_ids_per_replica[replica_idx][bundle_pos]
                        ) or 1
                    else:
                        incr_per_device = acc_per_node
                    yield FlaggedBundleMember(
                        group=gname,
                        role=rname,
                        replica_idx=replica_idx,
                        bundle=bidx,
                        devs=tuple(devs),
                        incr_per_device=incr_per_device,
                    )


@dataclass(frozen=True)
class BarrierKey:
    """同步组定位三元组：group 名 + PG bundle 索引 + 该 bundle 的本地 device id。"""
    group: str
    bundle: int
    device: int

    def name(self, epoch: str) -> str:
        return f"omni_flow:kv_barrier:{self.group}:{self.bundle}:{self.device}:{epoch}"


@dataclass
class RoleBarrierAssignment:
    """单个 role 单个 replica 应当参与的 barriers 列表。"""
    role: str
    replica_idx: int
    barriers: List[Tuple[str, int]] = field(default_factory=list)  # (full_name, expected)
    capacity_groups: List[Tuple[str, int]] = field(default_factory=list)

    def env_value(self) -> str:
        """编码为 OMNI_FLOW_KV_BARRIERS 环境变量值。"""
        return ";".join(f"{name}:{exp}" for name, exp in self.barriers)

    def capacity_env_value(self) -> str:
        return ";".join(f"{name}:{exp}" for name, exp in self.capacity_groups)


def plan_kv_capacity_groups(
    groups: List[Dict[str, Any]], kv_role_flags: Dict[str, bool], epoch: str,
) -> Dict[Tuple[str, str, int], RoleBarrierAssignment]:
    """Plan a capacity quorum only for KV-owning roles sharing one device."""
    by_device: Dict[BarrierKey, List[FlaggedBundleMember]] = {}
    for member in iter_flagged_bundle_members(groups, kv_role_flags):
        for device in member.devs:
            by_device.setdefault(
                BarrierKey(member.group, member.bundle, device), []
            ).append(member)
    assignments: Dict[Tuple[str, str, int], RoleBarrierAssignment] = {}
    for key, members in by_device.items():
        if len(members) < 2:
            continue
        name = key.name(epoch).replace("kv_barrier", "kv_capacity")
        for member in members:
            identity = (member.group, member.role, member.replica_idx)
            assignment = assignments.setdefault(
                identity, RoleBarrierAssignment(member.role, member.replica_idx)
            )
            assignment.capacity_groups.append((name, len(members)))
    return assignments


def plan_kv_barriers(
    groups: List[Dict[str, Any]],
    role_needs_kv_pool_barrier: Dict[str, bool],
    epoch: str,
    bundle_local_devices: Optional[Dict[Tuple[str, int], List[int]]] = None,
) -> Dict[Tuple[str, str, int], RoleBarrierAssignment]:
    """推算 (group, role, replica_idx) 应当参与的所有 barriers。

    Args:
        groups:
            ``parse_resource_config`` 返回的 ``resource_groups`` 列表（每项含
            ``name`` / ``roles`` / ``_layout``）。
        role_needs_kv_pool_barrier:
            graph 解析得到的 role -> 是否标记。未在字典中出现视为 False。
        epoch:
            本次启动的唯一标识（如时间戳或 driver pid 的短串），拼到 barrier
            名字里防止历史残留计数干扰。
        bundle_local_devices:
            可选覆盖：(group_name, bundle_idx) -> 该 bundle 的 local device id
            列表。若不传，从 layout 反推（acc_per_node 张卡，id 为 0..N-1）。

    Returns:
        {(group_name, role_name, replica_idx): RoleBarrierAssignment}.
        无 barrier 参与的 role 不出现在 dict 中（调用方对缺失视为 no-op）。
    """
    # 1. 收集每个 (group, bundle, device) 上的标记成员，并记录该成员在该
    #    device 上预计会 INCR 多少次（== 该 role 在本 bundle 上的 TP rank 子进程
    #    数；见 iter_flagged_bundle_members 的口径说明）。
    members_by_key: Dict[BarrierKey, List[Tuple[str, int, int]]] = {}
    for m in iter_flagged_bundle_members(
        groups, role_needs_kv_pool_barrier, bundle_local_devices
    ):
        for dev in m.devs:
            key = BarrierKey(m.group, m.bundle, dev)
            members_by_key.setdefault(key, []).append((m.role, m.replica_idx, 1))

    # 2. 仅保留 ≥2 个成员的 device，作为真正的 barrier
    real_barriers: Dict[BarrierKey, List[Tuple[str, int, int]]] = {
        k: v for k, v in members_by_key.items() if len(v) >= 2
    }

    # 3. 反向汇总：每个 (group, role, replica) 参与的所有 barriers
    assignments: Dict[Tuple[str, str, int], RoleBarrierAssignment] = {}
    for key, members in real_barriers.items():
        full_name = key.name(epoch)
        # expected = Σ(每成员在该 device 上的 incr 次数)。
        expected = sum(incr for _, _, incr in members)
        for rname, rep_idx, _incr in members:
            akey = (key.group, rname, rep_idx)
            asn = assignments.get(akey)
            if asn is None:
                asn = RoleBarrierAssignment(role=rname, replica_idx=rep_idx)
                assignments[akey] = asn
            asn.barriers.append((full_name, expected))

    # 排序保证确定性输出（便于测试与日志）
    for asn in assignments.values():
        asn.barriers.sort()
    return assignments


def align_barrier_launch_orders(
    role_launch_orders: Dict[str, int],
    barrier_assignments: Dict[Tuple[str, str, int], RoleBarrierAssignment],
    *,
    group_name: str,
) -> Dict[str, int]:
    """Put every real barrier participant in one launch batch.

    A lower-order actor cannot finish initialization while waiting for a
    barrier peer that the launcher defers to a higher order.  Align to the
    maximum declared order so non-barrier prerequisites still start first.
    """

    aligned = dict(role_launch_orders)
    participants = {
        role
        for (group, role, _replica), assignment in barrier_assignments.items()
        if group == group_name and assignment.barriers
    }
    if len(participants) < 2:
        return aligned
    target_order = max(aligned.get(role, 0) for role in participants)
    for role in participants:
        aligned[role] = target_order
    return aligned


def plan_kv_sync_expected(
    group: Dict[str, Any],
    role_needs_kv_pool_barrier: Dict[str, bool],
    mm_bundle_groups: List[List[int]],
) -> Dict[int, int]:
    """算出每个 bundle 上共享 KV pool 的预期成员数（page_count 同步用）。

    与 ``plan_kv_barriers`` 共用 ``iter_flagged_bundle_members`` 枚举成员，
    区别只是**聚合维度**：barrier 按 device 聚合（同卡 co-locate），本函数按
    **MM（物理节点）** 聚合。PD 分离场景 ``llm`` / ``llm_prefill`` 落不同卡但
    经 ``launch.launch_mm_actors`` 按物理 node_id 去重共用同一个 MM，因而共享
    同一个 ``LevelStorage(name="kv_cache")``；其
    ``sync_global_params_page_count`` 的 ``expected_member_count`` 就是"共用该
    MM 的、带标记的 role 子进程总数"。用户不再需要手写
    ``OMNI_FLOW_KV_SYNC_EXPECTED``。

    Args:
        group: 单个 resource group（含 ``roles`` 与 ``_layout``）。
        role_needs_kv_pool_barrier: role -> 是否带标记；未出现视为 False。
        mm_bundle_groups: 共享同一个 MM 的 bundle 索引分组。例如单机 PD PACK
            ``[[0, 1]]``；多机 STRICT_SPREAD ``[[0], [1]]``。

    Returns:
        ``{bundle_idx: expected}``，仅含 expected >= 2 的 bundle（单成员 pool
        无需同步，省略等价于缺省 1）。同一 MM 组内所有 bundle 共享同一 expected。
    """
    # 逐 bundle 累加"落在该 bundle 上的、带标记的 role 子进程数"。
    # 本路径按 bundle 聚合，只用 m.bundle / m.incr_per_device；m.devs（device
    # 维度信息）不消费——它是 barrier 路径才需要的字段，这里回退默认值即可。
    members_by_bundle: Dict[int, int] = {}
    for m in iter_flagged_bundle_members([group], role_needs_kv_pool_barrier):
        members_by_bundle[m.bundle] = (
            members_by_bundle.get(m.bundle, 0) + m.incr_per_device
        )

    # 把同一 MM 组内各 bundle 的成员数求和，作为该组共享的 expected。
    expected_by_bundle: Dict[int, int] = {}
    for bundles in mm_bundle_groups:
        total = sum(members_by_bundle.get(b, 0) for b in bundles)
        if total >= 2:
            for b in bundles:
                expected_by_bundle[b] = total
    return expected_by_bundle


def plan_kv_sync_expected_by_role(
    group: Dict[str, Any],
    role_needs_kv_pool_barrier: Dict[str, bool],
    mm_bundle_groups: List[List[int]],
    role_kv_pool_resources: Dict[str, Tuple[str, ...]],
) -> Dict[Tuple[int, str], int]:
    """Plan page-count members by physical GP identity, bundle and role.

    ``needs_kv_pool_barrier`` deliberately has two responsibilities:

    * every marked actor on a device joins the post-weight-load barrier;
    * actors that address the *same* paged GlobalParameters resource negotiate
      one page count.

    Those sets are usually identical, but a multimodal graph may colocate an
    AR reasoner with an UND/diffusion pair.  All three affect free HBM, while
    only the latter two bind ``kv_cache``; the reasoner binds a distinct
    ``reasoner_kv_cache``.  A bundle-only count would deadlock both pools.

    Returns ``{(bundle_idx, role_name): expected}``, including single-member
    pools as ``1`` so callers can explicitly override a broader bundle env.
    """

    members = list(
        iter_flagged_bundle_members([group], role_needs_kv_pool_barrier)
    )
    result: Dict[Tuple[int, str], int] = {}
    for bundles in mm_bundle_groups:
        bundle_set = set(bundles)
        group_members = [m for m in members if m.bundle in bundle_set]
        members_by_resource: Dict[str, int] = {}
        resource_by_member: List[Tuple[FlaggedBundleMember, str]] = []
        for member in group_members:
            resources = tuple(role_kv_pool_resources.get(member.role, ()))
            if not resources and member.role in role_kv_pool_resources:
                # A private-KV engine or a memory-only participant joins the
                # weight-load barrier, but never negotiates a shared GP pool.
                continue
            if not resources:
                # Backward compatibility for graphs produced by an older
                # flag extractor: marked SGLang roles historically implied
                # the canonical kv_cache resource.
                resources = ("kv_cache",)
            if len(resources) != 1:
                raise ValueError(
                    f"role {member.role!r} must bind exactly one KV pool "
                    f"resource, got {resources!r}"
                )
            resource = resources[0]
            members_by_resource[resource] = (
                members_by_resource.get(resource, 0) + member.incr_per_device
            )
            resource_by_member.append((member, resource))

        for member, resource in resource_by_member:
            result[(member.bundle, member.role)] = members_by_resource[resource]
    return result


def mm_bundle_groups_from_mm_by_node(
    mm_by_node: Optional[Dict[int, Any]],
) -> List[List[int]]:
    """从 ``launch.launch_mm_actors`` 的 ``{bundle_idx: MMEndpoint}`` 反推共享分组。

    多个 bundle_index 映射到同一个 MMEndpoint 实例（``id(ep)`` 相同）即视为
    共享一个 MM。返回每组的 bundle 索引列表（组内、组间均按 bundle_idx 升序）。
    """
    if not mm_by_node:
        return []
    groups_by_ep: Dict[int, List[int]] = {}
    for bundle_idx, ep in mm_by_node.items():
        groups_by_ep.setdefault(id(ep), []).append(bundle_idx)
    return sorted((sorted(v) for v in groups_by_ep.values()), key=lambda g: g[0])
