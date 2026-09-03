"""增量分位统计（§4.3）——内置手写 t-digest + RunningStat。

需求：count / avg / min / max / p10/50/90/99，且"本地数据不全量保留、定期合并"、
可跨角色/跨实例无损 ``merge``（回收阶段汇总）。

t-digest 满足全部要求：
  - 增量 ``add``：追加进未压缩缓冲（O(1)），缓冲满后批量 compress（排序 O(k log k)），
    摊还 O(1)。
  - ``merge``：两个 digest 的质心并集后重新压缩——**跨角色汇总的关键**，无损。
  - 有界内存：质心数受 compression δ 约束（默认 δ=100 → 至多 ~几百质心）。
  - 分位误差：尾部（p1/p99）相对误差小，中位数附近略粗——对耗时定位足够。
  - 可序列化：``to_dict`` 导出质心列表（JSON-able），供 §7 zmq 回收传输。

实现是经典 Dunning t-digest 的简化版（scale function k1 的常见近似：质心容量上限
``4 * total_weight * q * (1-q) / δ``）。不依赖第三方，仅用标准库 + bisect。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


class TDigest:
    """可合并的 t-digest。质心以 mean 升序保存在两个平行列表里（bisect 友好）。"""

    __slots__ = ("delta", "_means", "_weights", "_total", "_buf_x", "_buf_w")

    def __init__(self, delta: float = 100.0):
        self.delta = float(delta)
        # 已压缩质心（按 mean 升序）。
        self._means: List[float] = []
        self._weights: List[float] = []
        self._total: float = 0.0
        # 未压缩追加缓冲（append-only，O(1) 入队；compress 时才排序并入质心）。
        # 让 add 摊还 O(1)，不再每点 O(n) 有序插入。
        self._buf_x: List[float] = []
        self._buf_w: List[float] = []

    # ── 写入 ──────────────────────────────────────────────────────────

    def add(self, x: float, weight: float = 1.0) -> None:
        if weight <= 0:
            return
        if math.isnan(x) or math.isinf(x):
            return
        # 追加进缓冲（O(1)）；缓冲够大再统一压缩，摊薄排序成本。
        self._buf_x.append(x)
        self._buf_w.append(weight)
        self._total += weight
        if len(self._buf_x) > max(32, int(self.delta)):
            self._compress()

    # ── 合并（跨角色/跨实例汇总的核心）────────────────────────────────

    def merge(self, other: "TDigest") -> None:
        if other is None:
            return
        # other 已压缩质心 + 其未压缩缓冲都并进本缓冲，统一 compress。
        if other._means:
            self._buf_x.extend(other._means)
            self._buf_w.extend(other._weights)
        if other._buf_x:
            self._buf_x.extend(other._buf_x)
            self._buf_w.extend(other._buf_w)
        self._total += other._total
        self._compress()

    # ── 压缩：缓冲并入质心 → 排序 → 相邻质心在容量上限内归并 ────────────

    def _compress(self) -> None:
        # 把缓冲点并进质心集合，统一排序后线性归并。
        if self._buf_x:
            all_means = self._means + self._buf_x
            all_weights = self._weights + self._buf_w
            self._buf_x = []
            self._buf_w = []
        else:
            all_means = self._means
            all_weights = self._weights
        n = len(all_means)
        if n <= 1:
            self._means = list(all_means)
            self._weights = list(all_weights)
            return
        # 按 mean 升序排序（合并归并前提）。
        order = sorted(range(n), key=lambda i: all_means[i])
        s_means = [all_means[i] for i in order]
        s_weights = [all_weights[i] for i in order]
        total = self._total
        out_means: List[float] = []
        out_weights: List[float] = []
        cum = 0.0
        cur_mean = s_means[0]
        cur_weight = s_weights[0]
        for i in range(1, n):
            m, w = s_means[i], s_weights[i]
            # 当前合并质心中心处的分位 q，容量上限 = 4*total*q*(1-q)/delta。
            q = (cum + cur_weight * 0.5) / total if total > 0 else 0.0
            q_limit = 4.0 * total * q * (1.0 - q) / self.delta
            q_limit = max(q_limit, 1.0)  # 至少能容 1 个单位权重，避免退化
            if cur_weight + w <= q_limit:
                # 归并：加权平均更新中心
                cur_mean = (cur_mean * cur_weight + m * w) / (cur_weight + w)
                cur_weight += w
            else:
                out_means.append(cur_mean)
                out_weights.append(cur_weight)
                cum += cur_weight
                cur_mean = m
                cur_weight = w
        out_means.append(cur_mean)
        out_weights.append(cur_weight)
        self._means = out_means
        self._weights = out_weights

    # ── 查询分位 ──────────────────────────────────────────────────────

    def quantile(self, q: float) -> float:
        """按累积权重线性插值。q ∈ [0, 1]。空 digest 返回 nan。"""
        if self._buf_x:
            self._compress()
        if not self._means:
            return float("nan")
        means, weights = self._means, self._weights
        n = len(means)
        if n == 1:
            return means[0]
        q = min(max(q, 0.0), 1.0)
        target = q * self._total
        # 每个质心视为把权重放在其中心；用"到质心中心的累积权重"做插值锚点。
        cum = 0.0
        for i in range(n):
            centroid_center = cum + weights[i] * 0.5
            if target <= centroid_center:
                if i == 0:
                    return means[0]
                # 在 means[i-1] 与 means[i] 之间插值
                prev_center = cum - weights[i - 1] * 0.5
                span = centroid_center - prev_center
                if span <= 0:
                    return means[i]
                frac = (target - prev_center) / span
                return means[i - 1] + frac * (means[i] - means[i - 1])
            cum += weights[i]
        return means[-1]

    # ── 序列化（§7 zmq 回收传输）──────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        if self._buf_x:
            self._compress()
        return {
            "delta": self.delta,
            "centroids": [[m, w] for m, w in zip(self._means, self._weights)],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TDigest":
        td = cls(delta=d.get("delta", 100.0))
        centroids = d.get("centroids", [])
        td._means = [float(c[0]) for c in centroids]
        td._weights = [float(c[1]) for c in centroids]
        td._total = sum(td._weights)
        return td


# ============================================================================
# RunningStat：count/avg/min/max + 分位（包一层 TDigest）
# ============================================================================

@dataclass
class RunningStat:
    count: int = 0
    total: float = 0.0
    vmin: float = math.inf
    vmax: float = -math.inf
    digest: TDigest = field(default_factory=lambda: TDigest(delta=100.0))

    def add(self, dt: float) -> None:
        if math.isnan(dt) or math.isinf(dt):
            return
        self.count += 1
        self.total += dt
        if dt < self.vmin:
            self.vmin = dt
        if dt > self.vmax:
            self.vmax = dt
        self.digest.add(dt)

    def merge(self, other: "RunningStat") -> None:
        if other is None or other.count == 0:
            return
        self.count += other.count
        self.total += other.total
        if other.vmin < self.vmin:
            self.vmin = other.vmin
        if other.vmax > self.vmax:
            self.vmax = other.vmax
        self.digest.merge(other.digest)

    @property
    def avg(self) -> float:
        return self.total / self.count if self.count else 0.0

    def pct(self, q: float) -> float:
        return self.digest.quantile(q)

    def percentiles(self, qs: Tuple[float, ...] = (0.1, 0.5, 0.9, 0.99)) -> Dict[float, float]:
        return {q: self.digest.quantile(q) for q in qs}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "count": self.count,
            "total": self.total,
            "vmin": self.vmin if self.count else 0.0,
            "vmax": self.vmax if self.count else 0.0,
            "digest": self.digest.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RunningStat":
        st = cls(
            count=int(d.get("count", 0)),
            total=float(d.get("total", 0.0)),
            vmin=float(d.get("vmin", math.inf)),
            vmax=float(d.get("vmax", -math.inf)),
            digest=TDigest.from_dict(d.get("digest", {})),
        )
        if st.count == 0:
            st.vmin, st.vmax = math.inf, -math.inf
        return st
