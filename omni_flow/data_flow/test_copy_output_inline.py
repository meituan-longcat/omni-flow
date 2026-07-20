"""copy_output_to_input inline 优化 + is_tensor 修正 单测（纯逻辑，无需真 MM）。

覆盖（详见 plan soft-enchanting-spark）：
  1. is_tensor 修正回归：list/标量 内联值经 alloc_info_list_to_tensor_meta 后 is_tensor=False。
  2. inline value 跳过 RPC：接收侧 copy_output_to_input 对 is_tensor=False 的内联值
     本地重建，不调用 _send_request。
  3. 对端重建全链路：wrap → alloc_info_list_to_tensor_meta → wire(to_dict/from_json)
     → copy_output_to_input → get_real_tensor，int list 数值往返一致。
  4. 小 tensor 转 list：共享池 CPU tensor 且字节 < 阈值 → 转内联（is_tensor=False）；
     超过阈值 → 仍走 RDMA TensorMeta（is_tensor=True, source_ptr 非空）。

真 MM 依赖共享内存（/dev/shm 固定路径）+ mooncake，环境受限。本测试改用轻量
stub：不实例化 MemoryManagerClient（其 __init__ 会连 MM），而是把真实的
未绑定方法（wrap_output_for_return / alloc_info_list_to_tensor_meta /
copy_output_to_input / get_real_tensor）绑定到一个持有必要属性的假对象上，
用普通 torch tensor 充当"共享池 buffer"。这样纯验证 Python 侧转换逻辑。
"""

import threading
import types
import unittest
import uuid
from unittest import mock as _mock

import torch

from omni_flow.data_flow import memory_manager_client as _mmc_mod
from omni_flow.data_flow.memory_manager_client import MemoryManagerClient
from omni_flow.data_flow.tensor_meta import TensorMeta
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import (
    AllocationInfo, get_tensor_from_buffer, get_device_key,
)


class _FakeIpcMeta:
    def __init__(self, server_data_ptr):
        self.server_data_ptr = server_data_ptr


class _FakeClient:
    """持有 MemoryManagerClient 转换方法所需的最小属性集，不连真 MM。

    - local_mem_pool_dict：{buffer_name: buffer_tensor}，buffer_tensor 是普通
      CPU uint8 tensor，充当共享池；挂 __ipc_meta__ 供 alloc_info_list_to_tensor_meta
      计算 source_ptr。
    - 真实方法通过 types.MethodType 绑定，逻辑与线上完全一致。
    """

    def __init__(self):
        self.ip = "127.0.0.1"
        self.lock = threading.Lock()
        self.transfer_session_id = "fake_session"
        self.local_mem_pool_dict = {}
        self._owned_device_keys = None  # 老模式：_to_mm_device 原样返回 device
        # 绑定真实方法
        for name in (
            "wrap_output_for_return",
            "alloc_info_list_to_tensor_meta",
            "copy_output_to_input",
            "get_real_tensor",
            "_to_mm_device",
            "_rebuild_inline_tensor",
        ):
            setattr(self, name,
                    types.MethodType(getattr(MemoryManagerClient, name), self))

    def _send_request(self, *a, **k):  # 默认不应被内联路径调用
        raise AssertionError("_send_request should not be called for inline values")

    def create_output(self, param_name, req_id, shape, dtype, device, session_id=None,
                      cache_key=None, query_only=False):
        """stub：在假共享池分配一块 tensor（供方向B重建用），返回可写视图。"""
        import torch as _torch
        t = _torch.zeros(shape if shape else (1,), dtype=dtype)
        return self.alloc_in_pool(t, name=f"{param_name}_{uuid.uuid4().hex[:6]}")

    # ── 在假共享池里分配一块 buffer 并写入 tensor 数据，返回可被
    #    wrap_output_for_return 识别（data_ptr 落在 pool 范围内）的视图 ──
    def alloc_in_pool(self, data: torch.Tensor, name: str = None) -> torch.Tensor:
        name = name or f"pool_{uuid.uuid4().hex[:8]}"
        nbytes = data.numel() * data.element_size()
        buf = torch.zeros(max(nbytes, 1), dtype=torch.uint8)  # CPU uint8 pool
        setattr(buf, "__ipc_meta__", _FakeIpcMeta(server_data_ptr=buf.data_ptr()))
        self.local_mem_pool_dict[name] = buf
        # 把 data 的字节写进 buffer 头部，返回同 dtype/shape 的视图（zero-copy）
        view = buf[:nbytes].view(data.dtype)[:data.numel()].reshape(data.shape)
        view[...] = data
        return view


# ===========================================================================
# 1. is_tensor 修正回归
# ===========================================================================

class TestIsTensorFix(unittest.TestCase):
    def setUp(self):
        self.c = _FakeClient()

    def test_inline_list_and_scalar_not_tensor(self):
        """list（output_tokens）/ 标量（step）内联值 → is_tensor=False。"""
        out = {"output_tokens": [12345], "step": 7, "output_text": ""}
        alloc_dict = self.c.wrap_output_for_return(out)
        tm_dict = self.c.alloc_info_list_to_tensor_meta(alloc_dict)

        for k in ("output_tokens", "step"):
            tm = tm_dict[k][0]
            self.assertFalse(
                tm.is_tensor,
                f"{k} inline value must be is_tensor=False (回归：list 曾被误标 True，"
                f"导致每 decode token 冤枉走一趟 MM server RPC)",
            )
            self.assertIsNotNone(tm.value)


# ===========================================================================
# 2. 接收侧内联值跳过 RPC
# ===========================================================================

class TestInlineSkipsRpc(unittest.TestCase):
    def setUp(self):
        self.c = _FakeClient()

    def test_inline_value_no_rpc(self):
        """copy_output_to_input 对 is_tensor=False 的内联值本地重建，不发 RPC。"""
        # copy_output_to_input 的入参是 List[TensorMeta] 对象（对齐 role.py 收到帧后
        # _deserialize_payload 的输出），非 dict。
        tm = TensorMeta(
            shape=(1,), dtype=str(torch.int64), device="cpu",
            value=[999], source_ip=self.c.ip, is_tensor=False,
        )
        params = {"output_tokens": [tm]}
        # _send_request 被调用即抛 AssertionError（_FakeClient 默认实现）
        ret = self.c.copy_output_to_input(
            req_id=f"rid_{uuid.uuid4().hex[:8]}", session_id="", parameters=params,
        )
        alloc = ret["output_tokens"][0]
        self.assertEqual(alloc.value, [999])


# ===========================================================================
# 3. 对端重建全链路
# ===========================================================================

class TestInlineRoundtrip(unittest.TestCase):
    def setUp(self):
        self.c = _FakeClient()

    def test_int_list_roundtrip(self):
        """int list wrap→转换→wire→copy→get_real_tensor 数值往返一致。"""
        out = {"output_tokens": [11, 22, 33], "step": 5}
        alloc_dict = self.c.wrap_output_for_return(out)
        tm_dict = self.c.alloc_info_list_to_tensor_meta(alloc_dict)
        # 模拟跨进程 wire 往返：to_dict（发送序列化）→ from_json（接收 _deserialize），
        # 得到接收侧 copy_output_to_input 期望的 List[TensorMeta] 对象。
        wire_params = {
            k: [TensorMeta.from_json(tm.to_dict()) for tm in v]
            for k, v in tm_dict.items()
        }

        rebuilt = self.c.copy_output_to_input(
            req_id=f"rid_{uuid.uuid4().hex[:8]}", session_id="", parameters=wire_params,
        )
        real = self.c.get_real_tensor(rebuilt)
        self.assertEqual(_as_list(real["output_tokens"]), [11, 22, 33])
        self.assertEqual(_as_scalar(real["step"]), 5)


# ===========================================================================
# 4. 小 tensor 阈值降级
# ===========================================================================

class TestSmallTensorThreshold(unittest.TestCase):
    def setUp(self):
        self.c = _FakeClient()

    def test_small_cpu_tensor_inlined(self):
        """共享池 CPU tensor 且字节 < 阈值 → 内联传输但 is_tensor=True（本质是 tensor，
        接收侧重建），带 value、不带 source_ptr。"""
        with _mock.patch.object(_mmc_mod, "INLINE_COPY_MAX_BYTES", 1024):
            view = self.c.alloc_in_pool(torch.tensor([1, 2, 3, 4], dtype=torch.int64))
            alloc_dict = self.c.wrap_output_for_return({"small_out": view})
            tm = self.c.alloc_info_list_to_tensor_meta(alloc_dict)["small_out"][0]
            self.assertTrue(tm.is_tensor, "小 tensor 内联传输仍标 is_tensor=True（本质是 tensor）")
            self.assertEqual(list(tm.value), [1, 2, 3, 4])
            self.assertIsNone(tm.source_ptr, "内联传输不带 source_ptr（数据在 value）")

    def test_large_cpu_tensor_stays_rdma(self):
        """共享池 CPU tensor 且字节 >= 阈值 → 仍走 RDMA（is_tensor=True, 带 source_ptr, 无 value）。"""
        with _mock.patch.object(_mmc_mod, "INLINE_COPY_MAX_BYTES", 8):
            view = self.c.alloc_in_pool(torch.arange(64, dtype=torch.int64))  # 512B > 8
            alloc_dict = self.c.wrap_output_for_return({"big_out": view})
            tm = self.c.alloc_info_list_to_tensor_meta(alloc_dict)["big_out"][0]
            self.assertTrue(tm.is_tensor, "超阈值 tensor 应保持 RDMA 路径")
            self.assertIsNotNone(tm.source_ptr)
            self.assertIsNone(tm.value)

    def test_threshold_disabled(self):
        """INLINE_COPY_MAX_BYTES=0 关闭降级：小 tensor 也走 RDMA（带 source_ptr）。"""
        with _mock.patch.object(_mmc_mod, "INLINE_COPY_MAX_BYTES", 0):
            view = self.c.alloc_in_pool(torch.tensor([7, 8], dtype=torch.int64))
            alloc_dict = self.c.wrap_output_for_return({"tiny_out": view})
            tm = self.c.alloc_info_list_to_tensor_meta(alloc_dict)["tiny_out"][0]
            self.assertTrue(tm.is_tensor, "阈值=0 时不降级")
            self.assertIsNotNone(tm.source_ptr, "不降级应走 RDMA（带 source_ptr）")

    def test_small_tensor_inline_rebuild_is_tensor(self):
        """方向B：小 tensor 内联传输 → 接收侧 copy_output_to_input 本地重建为
        torch.Tensor（不发 RPC），get_real_tensor 拿到 tensor（非 list），数值正确。"""
        with _mock.patch.object(_mmc_mod, "INLINE_COPY_MAX_BYTES", 1024):
            view = self.c.alloc_in_pool(torch.tensor([5, 6, 7], dtype=torch.int64))
            alloc_dict = self.c.wrap_output_for_return({"x": view})
            tm_dict = self.c.alloc_info_list_to_tensor_meta(alloc_dict)
            # 内联传输：is_tensor=True + value
            self.assertTrue(tm_dict["x"][0].is_tensor)
            # wire 往返 → 接收侧重建（_send_request 被调即抛，验证不发 RPC）
            wire = {"x": [TensorMeta.from_json(tm.to_dict()) for tm in tm_dict["x"]]}
            rebuilt = self.c.copy_output_to_input(
                req_id="rid_x", session_id="", parameters=wire,
            )
            # 重建后 alloc_info 是池内块（tensor_name 非空）
            self.assertNotEqual(rebuilt["x"][0].tensor_name, "",
                                "方向B应重建为池内 tensor（tensor_name 非空）")
            real = self.c.get_real_tensor(rebuilt)
            # 关键：get_real_tensor 返回 torch.Tensor（非 list），与大 tensor 类型对称
            self.assertIsInstance(real["x"], torch.Tensor,
                                  "方向B重建后下游应拿到 torch.Tensor，不是 list")
            self.assertEqual(real["x"].tolist(), [5, 6, 7])


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _as_list(v):
    if isinstance(v, torch.Tensor):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return list(v)
    return [v]


def _as_scalar(v):
    if isinstance(v, torch.Tensor):
        return v.item() if v.numel() == 1 else v.tolist()
    if isinstance(v, (list, tuple)):
        return v[0] if len(v) == 1 else v
    return v


if __name__ == "__main__":
    unittest.main()
