"""shared_weight_v2 全链路 mock 测试（per-device 串行 + per-weight 发布/绑定 + 跨类共享）。

用进程内 stub MM（含 per-device 锁 + shared_weight 抢占 state 机）跑完整时序，
覆盖统一路径与你指出的**跨类峰值翻倍**缺口修复：

  V1 校验和判别真权重 vs 服务特有（不在 checkpoint 的构造期赋值 param）
  V2 单实例：真权重发布到远端，非权重保留本地
  V3 同 ckpt 第二实例：真权重命中 registry → 绑定远端（SkipWriteParameter，IPC 同源）
  V4 跨类共享：B、C 不同模型类但同 ckpt，交集权重 Y 只发布一份（C 绑 B 的 Y）
  V5 per-device 锁：同一 device 二次 acquire 阻塞/失败，release 后放行
  V6 SkipWriteParameter 穷尽拦截 + 读路径

运行: python omni_flow/data_flow/test_shared_weight_v2.py  或  pytest 该文件
"""

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pytest
import torch
import torch.nn as nn

from omni_flow.compute_flow.utils import shared_weight_v2 as swv2
from omni_flow.compute_flow.utils.shared_weight_v2 import (
    SkipWriteParameter,
    param_checksum,
    snapshot_checksums,
    diff_written_params,
    build_share_name,
    owner_publish_weights,
    follower_bind_weights,
    follower_param_meta_context,
    load_model_shared,
)


# ---------------------------------------------------------------------------
# stub MM：per-device 锁 + shared_weight 抢占（同一 tensor 对象模拟同源 IPC）
# ---------------------------------------------------------------------------


class _StubMM:
    def __init__(self):
        self.store = {}            # name__device -> tensor
        self.state = {}            # name__device -> loading/ready
        self.lock_holder = {}      # device -> owner_id
        # 测试用：注入回填 alloc 失败，模拟真实 MM 端 IPC 重建崩溃，
        # 验证回填 try/except 降级路径（崩了不拖死加载）。
        self.fail_alloc_names = set()

    def _k(self, name, device):
        return f"{name}__{device}"

    # --- 权重抢占 ---
    def alloc_shared_weight(self, name, shape, dtype, device):
        for bad in self.fail_alloc_names:
            if bad in name:
                raise RuntimeError(f"injected alloc failure for {name}")
        k = self._k(name, device)
        if k in self.store:
            return self.store[k], False   # 已存在 → follower/绑定
        self.store[k] = torch.empty(tuple(shape), dtype=dtype, device="cpu")
        self.state[k] = "loading"
        return self.store[k], True        # 首个 → owner

    def mark_shared_weight_loaded(self, name, device):
        self.state[self._k(name, device)] = "ready"

    def get_shared_weight(self, name, device):
        k = self._k(name, device)
        if k in self.store and self.state.get(k) == "ready":
            return self.store[k]
        return None

    # --- per-device 加载锁 ---
    def acquire_device_load_lock(self, device, owner_id, **kw):
        h = self.lock_holder.get(device)
        if h is None:
            self.lock_holder[device] = owner_id
        # stub：单线程测试里同一 owner 立即拿到；不同 owner 直接抛（模拟需等待）
        elif h != owner_id:
            raise RuntimeError(f"device {device} locked by {h}")

    def release_device_load_lock(self, device, owner_id):
        if self.lock_holder.get(device) == owner_id:
            del self.lock_holder[device]


class _StubMgr:
    def __init__(self, mm):
        self.params_manager = mm


# ---------------------------------------------------------------------------
# 测试模型
# ---------------------------------------------------------------------------


class TinyModel(nn.Module):
    """含真权重 shared_a/shared_b（跨类交集 Y 用）+ 服务特有 param。"""
    def __init__(self, dim=8, extra=False):
        super().__init__()
        self.shared_a = nn.Linear(dim, dim, bias=False)   # 交集权重 Y
        self.shared_b = nn.Embedding(16, dim)             # 交集权重 Y
        if extra:
            self.unique = nn.Linear(dim, dim, bias=False)  # 某类独有
        sp = nn.Parameter(torch.zeros(dim), requires_grad=False)
        with torch.no_grad():
            sp.copy_(torch.arange(dim).float())            # 构造期赋值（服务特有）
        self.service_specific = sp
        inv = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv, persistent=False)


def _fake_load(model):
    """只写真权重（shared_a/shared_b/unique），不碰 service_specific。"""
    with torch.no_grad():
        model.shared_a.weight.copy_(torch.randn_like(model.shared_a.weight))
        model.shared_b.weight.copy_(torch.randn_like(model.shared_b.weight))
        if hasattr(model, "unique"):
            model.unique.weight.copy_(torch.randn_like(model.unique.weight))


DEV = "cpu"
CKPT = "/models/tiny_ckpt"   # weight_root = ckpt 路径


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------


def test_V1_checksum_discriminates():
    m = TinyModel(8)
    before = snapshot_checksums(m)
    _fake_load(m)
    written, unwritten = diff_written_params(m, before)
    assert "shared_a.weight" in written
    assert "shared_b.weight" in written
    assert "service_specific" in unwritten


def test_float8_checksum_uses_bounded_conversion():
    dtype = getattr(torch, "float8_e4m3fn", None)
    if dtype is None:
        pytest.skip("torch build has no float8 dtype")
    value = torch.tensor([1.0, -2.0, 3.0], dtype=dtype)
    abs_sum, sq_sum = param_checksum(value)
    assert abs_sum == pytest.approx(6.0)
    assert sq_sum == pytest.approx(14.0, rel=1e-5)


def test_V2_owner_publishes_weights():
    mm = _StubMM(); mgr = _StubMgr(mm)
    m = TinyModel(8)
    before = snapshot_checksums(m)
    _fake_load(m)
    owned = owner_publish_weights(mgr, m, CKPT, DEV, before)
    names = {n for n, _ in owned}
    assert any("shared_a.weight" in n for n in names)
    assert any("shared_b.weight" in n for n in names)
    assert not any("service_specific" in n for n in names)


def test_owner_publish_replaces_registered_parameter_when_swap_is_rejected(
    monkeypatch,
):
    """Parametrized/tied weights may exceed PyTorch's swap use-count limit."""

    mm = _StubMM()
    model = TinyModel(8)
    before = snapshot_checksums(model)
    _fake_load(model)

    def reject_swap(*_args, **_kwargs):
        raise RuntimeError("Expected use_count of t1 to be 1 or 2 but got 3")

    monkeypatch.setattr(torch.utils, "swap_tensors", reject_swap)
    owner_publish_weights(_StubMgr(mm), model, CKPT, DEV, before)

    name = build_share_name(CKPT, "shared_a.weight", model.shared_a.weight)
    shared = mm.store[mm._k(name, DEV)]
    assert model.shared_a.weight.data_ptr() == shared.data_ptr()


def test_V3_follower_meta_construct_binds_remote():
    """follower：meta 构造（不 alloc 本地权重，防 OOM）+ 绑定 owner 远端。"""
    mm = _StubMM()
    # owner：真构造 + 发布
    m1 = TinyModel(8); b1 = snapshot_checksums(m1); _fake_load(m1)
    owner_publish_weights(_StubMgr(mm), m1, CKPT, DEV, b1)
    v1 = m1.shared_a.weight.detach().clone()
    # follower：meta 构造
    with follower_param_meta_context():
        m2 = TinyModel(8)
    # 构造期：所有 nn.Parameter 落 meta（含 service_specific），non-Parameter 真显存
    assert m2.shared_a.weight.device.type == "meta"
    assert m2.inv_freq.device.type != "meta"        # buffer 非 Parameter，真显存
    # 绑定远端：真权重命中→SkipWrite；service_specific 未发布→fallback 本地物化
    follower_bind_weights(_StubMgr(mm), m2, CKPT, DEV)
    assert isinstance(m2.shared_a.weight, SkipWriteParameter)
    assert isinstance(m2.shared_b.weight, SkipWriteParameter)
    assert m2.service_specific.device.type != "meta"   # fallback 物化回本地
    assert torch.allclose(m2.shared_a.weight.detach(), v1)   # IPC 同源


def test_V4_cross_class_share_Y_not_doubled():
    """核心缺口回归：B、C 不同模型类、同 ckpt，交集 Y 只发布一份。"""
    mm = _StubMM()
    # 模型 B = owner：发布交集 Y
    B = TinyModel(8, extra=True); bB = snapshot_checksums(B); _fake_load(B)
    ownedB = owner_publish_weights(_StubMgr(mm), B, CKPT, DEV, bB)
    yB = B.shared_a.weight.detach().clone()
    # 模型 C = follower（同 ckpt）：meta 构造 + 绑定 Y
    with follower_param_meta_context():
        C = TinyModel(8, extra=True)
    follower_bind_weights(_StubMgr(mm), C, CKPT, DEV)
    yname = build_share_name(CKPT, "shared_a.weight", B.shared_a.weight)
    ownedB_names = {n for n, _ in ownedB}
    assert yname in ownedB_names, "B(owner) 应发布 Y"
    assert isinstance(C.shared_a.weight, SkipWriteParameter), "C 应绑定 Y 而非重造"
    assert torch.allclose(C.shared_a.weight.detach(), yB)
    # MM 端交集 Y 只有一块物理 tensor
    ycount = sum(1 for k in mm.store if "shared_a.weight" in k)
    assert ycount == 1, f"交集 Y 物理份数应为 1，实得 {ycount}（翻倍缺口未修复）"


def test_V5_per_device_lock():
    mm = _StubMM(); mgr = _StubMgr(mm)
    h1 = swv2.acquire_role(mgr, CKPT, DEV)
    with pytest.raises(RuntimeError):
        mm.acquire_device_load_lock(DEV, owner_id="other")
    swv2.release_role(mgr, h1)
    mm.acquire_device_load_lock(DEV, owner_id="other")   # 释放后可再获取


def test_V6_load_model_shared_owner_then_follower():
    """端到端：首个实例 owner 真构造+发布；第二个 follower meta 构造+绑定（防 OOM）。"""
    mm = _StubMM()
    # owner
    m_owner = load_model_shared(
        _StubMgr(mm), CKPT, DEV,
        build_model=lambda: TinyModel(8), load_weights=_fake_load, postprocess=None,
    )
    assert DEV not in mm.lock_holder            # 锁已释放
    assert any("shared_a.weight" in k for k in mm.store)
    v = m_owner.shared_a.weight.detach().clone()
    # follower：验证它走 meta 构造路径（用 build 探针捕获构造期 device）
    captured = {}
    def build_probe():
        m = TinyModel(8)
        captured["weight_device"] = m.shared_a.weight.device.type
        return m
    m_follower = load_model_shared(
        _StubMgr(mm), CKPT, DEV,
        build_model=build_probe, load_weights=_fake_load, postprocess=None,
    )
    assert captured["weight_device"] == "meta", "follower 构造期权重应落 meta（防 OOM）"
    assert isinstance(m_follower.shared_a.weight, SkipWriteParameter)
    assert torch.allclose(m_follower.shared_a.weight.detach(), v)


# --- SkipWriteParameter 穷尽拦截 ---

def test_skipwrite_suppresses_all_inplace():
    p = SkipWriteParameter(torch.ones(4))
    p *= 3.0; p.mul_(5.0); p.data.mul_(7.0)
    p.data.copy_(torch.full((4,), 9.0)); p.add_(100.0); p.zero_()
    assert torch.allclose(p.detach(), torch.ones(4))


def test_skipwrite_read_path_intact():
    p = SkipWriteParameter(torch.ones(4))
    assert torch.allclose((p + 1).detach(), torch.full((4,), 2.0))
    w = SkipWriteParameter(torch.ones(4, 4))
    assert torch.allclose((torch.ones(4) @ w).detach(), torch.full((4,), 4.0))


def test_V7a_bind_returns_fallback_list_and_baseline():
    """follower_bind_weights 应返回 (fallback_fqns, before)：独有 param 进 fallback，
    且基线 checksum 是 zeros 物化后的值（全 0 → (0,0,0)）。"""
    mm = _StubMM()
    # owner 只发布交集（extra=False，无 unique）
    m1 = TinyModel(8, extra=False); b1 = snapshot_checksums(m1); _fake_load(m1)
    owner_publish_weights(_StubMgr(mm), m1, CKPT, DEV, b1)
    # follower 构造超集（extra=True，含独有 unique）
    with follower_param_meta_context():
        m2 = TinyModel(8, extra=True)
    fallback_fqns, before = follower_bind_weights(_StubMgr(mm), m2, CKPT, DEV)
    # unique.weight 是 owner 没有的独有权重 → 必进 fallback
    assert "unique.weight" in fallback_fqns
    # service_specific 也 owner 未发布 → fallback
    assert "service_specific" in fallback_fqns
    # 交集 shared_a/shared_b 命中共享 → 不在 fallback
    assert "shared_a.weight" not in fallback_fqns
    # fallback param 用 zeros 物化：基线为全 0 checksum（二元组，已去掉 nnz）
    assert before["unique.weight"] == (0.0, 0.0)


def test_V7b_backfill_publishes_unique_weight():
    """follower 回填：load 后独有真权重(unique.weight)发布进 IPC；
    非权重(service_specific，load 未写)不发布。"""
    mm = _StubMM()
    m1 = TinyModel(8, extra=False); b1 = snapshot_checksums(m1); _fake_load(m1)
    owner_publish_weights(_StubMgr(mm), m1, CKPT, DEV, b1)
    with follower_param_meta_context():
        m2 = TinyModel(8, extra=True)
    fallback_fqns, before = follower_bind_weights(_StubMgr(mm), m2, CKPT, DEV)
    _fake_load(m2)   # follower 自己 load：写 shared_a/shared_b/unique，不碰 service_specific
    swv2.follower_backfill_weights(_StubMgr(mm), m2, CKPT, DEV, fallback_fqns, before)
    uname = build_share_name(CKPT, "unique.weight", m2.unique.weight)
    sname = build_share_name(CKPT, "service_specific", m2.service_specific)
    # 独有真权重 unique.weight → 已发布进 IPC 且 ready
    assert mm._k(uname, DEV) in mm.store
    assert mm.state[mm._k(uname, DEV)] == "ready"
    # service_specific（load 未写，仍全 0 == 基线）→ 判为非权重，不发布
    assert mm._k(sname, DEV) not in mm.store
    # 回填后 m2.unique.weight 是指向 IPC 的普通 Parameter，数据与本地 load 一致
    assert not isinstance(m2.unique.weight, SkipWriteParameter)
    assert torch.allclose(m2.unique.weight.detach(), mm.store[mm._k(uname, DEV)])


def test_V7c_second_follower_shares_unique():
    """第二个 follower 命中首个 follower 回填的独有权重 → 绑定共享，fallback 归零。"""
    mm = _StubMM()
    m1 = TinyModel(8, extra=False); b1 = snapshot_checksums(m1); _fake_load(m1)
    owner_publish_weights(_StubMgr(mm), m1, CKPT, DEV, b1)
    # 首个 follower：bind + load + backfill
    with follower_param_meta_context():
        f1 = TinyModel(8, extra=True)
    fb1, bf1 = follower_bind_weights(_StubMgr(mm), f1, CKPT, DEV)
    _fake_load(f1)
    swv2.follower_backfill_weights(_StubMgr(mm), f1, CKPT, DEV, fb1, bf1)
    u_shared = f1.unique.weight.detach().clone()
    # 第二个 follower：unique.weight 现应命中共享
    with follower_param_meta_context():
        f2 = TinyModel(8, extra=True)
    fb2, _ = follower_bind_weights(_StubMgr(mm), f2, CKPT, DEV)
    assert "unique.weight" not in fb2, "第二 follower 的 unique 应命中共享，不再 fallback"
    assert isinstance(f2.unique.weight, SkipWriteParameter)
    assert torch.allclose(f2.unique.weight.detach(), u_shared)   # IPC 同源
    # MM 端 unique 只有一份物理 tensor
    ucount = sum(1 for k in mm.store if "unique.weight" in k)
    assert ucount == 1, f"独有权重 unique 物理份数应为 1，实得 {ucount}"


def test_V7d_load_model_shared_end_to_end_backfill():
    """端到端：owner 经 load_model_shared 发布子集；follower 经同函数 load 后自动回填；
    第二 follower 命中独有权重共享。"""
    mm = _StubMM(); mgr = _StubMgr(mm)

    def build_owner():   # owner 模型：无独有权重
        return TinyModel(8, extra=False)

    def build_follower():  # follower 模型：含独有 unique
        return TinyModel(8, extra=True)

    # owner
    load_model_shared(mgr, CKPT, DEV, build_owner, _fake_load)
    # 首个 follower（自动 bind + load + backfill）
    f1 = load_model_shared(mgr, CKPT, DEV, build_follower, _fake_load)
    uname = build_share_name(CKPT, "unique.weight", f1.unique.weight)
    assert mm._k(uname, DEV) in mm.store, "首个 follower 应把独有权重回填进 IPC"
    assert mm.state[mm._k(uname, DEV)] == "ready"
    # 第二个 follower：独有权重命中共享
    f2 = load_model_shared(mgr, CKPT, DEV, build_follower, _fake_load)
    assert isinstance(f2.unique.weight, SkipWriteParameter), "第二 follower 应共享独有权重"
    ucount = sum(1 for k in mm.store if "unique.weight" in k)
    assert ucount == 1


def test_V7e_backfill_failure_is_degraded_not_fatal():
    """安全网：回填某个 param 发布失败时，只降级跳过，不抛出、不阻断其余回填与模型加载。

    对应根因（MM server 未持有共享权重 tensor 引用 → 地址复用 → IPC 重建崩）的防御层：
    回填是纯优化，任何失败都不该拖死 load_model_shared → kv_pool_barrier。
    """
    mm = _StubMM(); mgr = _StubMgr(mm)
    # owner 发布子集
    load_model_shared(mgr, CKPT, DEV, lambda: TinyModel(8, extra=False), _fake_load)
    # 注入：回填 unique.weight 时 alloc 失败（模拟真实 IPC 重建崩溃）
    mm.fail_alloc_names.add("unique.weight")
    # 首个 follower：回填内部对 unique 失败应被吞掉，整体 load 成功返回
    f1 = load_model_shared(mgr, CKPT, DEV, lambda: TinyModel(8, extra=True), _fake_load)
    # 模型可用：unique.weight 是本地已 load 的真实 param（未共享，但数据完整正确）
    assert f1.unique.weight.device.type != "meta"
    assert not isinstance(f1.unique.weight, SkipWriteParameter)
    uname = build_share_name(CKPT, "unique.weight", f1.unique.weight)
    assert mm._k(uname, DEV) not in mm.store, "失败的 unique 未进 IPC（降级保留本地）"


@pytest.mark.parametrize(
    ("profile", "config_name"),
    (
        ("int8_weight_only", "Int8WeightOnlyConfig"),
        ("int8_dynamic", "Int8DynamicActivationInt8WeightConfig"),
        ("fp8_weight_only", "Float8WeightOnlyConfig"),
        ("fp8_dynamic", "Float8DynamicActivationFloat8WeightConfig"),
    ),
)
def test_V8_packed_quantized_parameters_share_mm_leaf_storage(
    profile, config_name
):
    """INT8/FP8 wrappers share packed leaf storage, not the zero-pointer shell."""

    torchao = pytest.importorskip("torchao.quantization")
    if profile == "fp8_dynamic" and not torch.cuda.is_available():
        pytest.skip("dynamic FP8 quantization requires CUDA capability 8.9+")

    class QuantModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)

        def forward(self, value):
            return self.proj(value)

    ao_config = getattr(torchao, config_name)()
    calls = {"load": 0, "postprocess": 0}

    def load_weights(model):
        calls["load"] += 1
        with torch.no_grad():
            model.proj.weight.copy_(torch.randn_like(model.proj.weight))

    def postprocess(model):
        calls["postprocess"] += 1
        torchao.quantize_(model, ao_config)
        model.eval()

    mm = _StubMM()
    manager = _StubMgr(mm)
    root = f"{CKPT}::{profile}"
    owner = load_model_shared(
        manager,
        root,
        DEV,
        QuantModel,
        load_weights,
        postprocess,
        finalize_before_follower_bind=True,
    )
    follower = load_model_shared(
        manager,
        root,
        DEV,
        QuantModel,
        load_weights,
        postprocess,
        finalize_before_follower_bind=True,
    )

    owner_leaves = dict(swv2._packed_leaf_items(owner.proj.weight))
    follower_leaves = dict(swv2._packed_leaf_items(follower.proj.weight))
    assert owner_leaves.keys() == follower_leaves.keys()
    assert all(
        owner_leaves[path].data_ptr() == follower_leaves[path].data_ptr()
        for path in owner_leaves
    )
    # The follower's postprocess is a meta-only schema construction; dense
    # checkpoint I/O and real quantization execute on the owner exactly once.
    assert calls == {"load": 1, "postprocess": 2}
    value = torch.randn(2, 64, dtype=torch.bfloat16)
    assert torch.equal(owner(value), follower(value))


def test_V8_dynamic_quantized_schema_is_cross_process_stable():
    torchao = pytest.importorskip("torchao.quantization")
    model = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    torchao.quantize_(model, torchao.Int8DynamicActivationInt8WeightConfig())
    local_schema = swv2._packed_schema(model.weight)
    script = "\n".join(
        (
            "import torch",
            "from torch import nn",
            "import torchao.quantization as q",
            "from omni_flow.compute_flow.utils.shared_weight_v2 import _packed_schema",
            "m = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)",
            "q.quantize_(m, q.Int8DynamicActivationInt8WeightConfig())",
            "print(_packed_schema(m.weight))",
        )
    )
    remote_schema = subprocess.check_output(
        [sys.executable, "-c", script],
        cwd=os.getcwd(),
        text=True,
    ).strip()
    assert remote_schema == local_schema


def test_V7f_mm_server_holds_tensor_strong_ref():
    """根因回归（直击修复）：真实 MemoryManager.alloc_shared_weight 分配后，
    必须持有 tensor 强引用（shared_weights_tensors），钉住 CUDA IPC storage 生命周期，
    杜绝地址被回收复用。此前只存 IpcMeta（元数据）→ tensor 被 GC → 地址复用 → 崩。
    """
    import gc
    import threading as _t
    from omni_flow.data_flow.memory_manager import MemoryManager

    # 只测生命周期持有逻辑，走 CPU 分支（不依赖 GPU / ray / 完整 __init__）。
    mm = MemoryManager.__new__(MemoryManager)
    mm.shared_weights_dict = {}
    mm.shared_weights_tensors = {}
    mm.shared_weights_state = {}
    mm.shared_weights_lock = _t.Lock()

    # __new__ 绕过 __init__ → 对象半初始化；GC 时 __del__→stop() 会访问一堆未设属性。
    # 本测试只验证 alloc 的持有逻辑，直接屏蔽清理，避免 GC 期 AttributeError 噪声。
    mm.stop = lambda: None

    res = mm.alloc_shared_weight(
        role_name="r", instance_id="i",
        name="w.small", shape=(32,), dtype=torch.bfloat16, device="cpu",
    )
    assert res["should_load"] is True
    key = "w.small__cpu"
    # 关键断言：server 端持有了 tensor 强引用
    assert key in mm.shared_weights_tensors
    ptr = mm.shared_weights_tensors[key].data_ptr()
    # GC 后仍存活、地址不变（未被回收/复用）
    gc.collect()
    assert key in mm.shared_weights_tensors
    assert mm.shared_weights_tensors[key].data_ptr() == ptr


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
