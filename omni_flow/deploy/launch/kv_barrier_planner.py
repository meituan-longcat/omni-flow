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


ENV_KV_BARRIERS = "OMNI_FLOW_KV_BARRIERS"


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

    def env_value(self) -> str:
        """编码为 OMNI_FLOW_KV_BARRIERS 环境变量值。"""
        return ";".join(f"{name}:{exp}" for name, exp in self.barriers)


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
    # 1. 收集每个 (group, bundle, device) 上的标记成员，
    #    并记录该成员在该 device 上预计会 INCR 多少次。
    #
    #    背景：sglang.srt 用 ``mp.Process(start_method='spawn')`` 为每个 TP rank
    #    起独立 scheduler 子进程，每个子进程在 ``profile_max_num_token`` 里调一次
    #    ``kv_pool_barrier.wait()``，而 wait() 会遍历 ``OMNI_FLOW_KV_BARRIERS``
    #    里全部 barrier（含同 actor 其它 rank 占用的 device 上的 barrier）逐条
    #    INCR。也就是说一个 TP=N 的 role 在每个 device barrier 上实际会 INCR N 次
    #    （N 个子进程 × 每子进程 1 次）。
    #
    #    因此每成员在该 device 上的 incr 次数 = 该 role 在 layer-0 bundle 上跨多少
    #    个 device（== sglang 视角下的 TP rank 数）。
    members_by_key: Dict[BarrierKey, List[Tuple[str, int, int]]] = {}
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
                    for dev in devs:
                        key = BarrierKey(gname, bidx, dev)
                        members_by_key.setdefault(key, []).append(
                            (rname, replica_idx, incr_per_device)
                        )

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
