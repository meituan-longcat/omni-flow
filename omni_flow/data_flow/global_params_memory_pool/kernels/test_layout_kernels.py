"""
test_layout_kernels.py
======================
完整单元测试：layout_kernels.py 的所有公开 API

覆盖范围
--------
1. TensorDataType / BlockLayout / MemcpyBatchMode enum 值正确性
2. need_layout_conversion – 多种 slice_names_list 情况
3. infer_nhd_dims_from_tensor – shape 推断
4. convert_l1_tensor_to_universal  (NHD / HND)  – 纯 PyTorch fallback
5. convert_universal_to_l1_tensor  (NHD / HND)  – 逆变换 + 往返一致性
6. batch_convert_to_universal / batch_convert_from_universal
7. is_kernel_available / _KernelLib 懒加载行为
8. build_kernels – stub 模式编译（无需 nvcc）
9. build_kernels – 无 gcc 时 RuntimeError
10. _detect_cuda_home – 路径解析
11. _run_build_cmd – 失败时抛出 RuntimeError
12. memcpy_batch_async – 无 GPU 时 fallback 到 torch.copy_
13. memcpy_batch_by_ptr_async – 裸指针批量拷贝（同卡/多桶/fallback/跨卡 peer）
14. batch_copy_local – 同进程批量拷贝（对齐 batch_transfer_sync；cpu/cuda/多卡分组）
15. CLI __main__ 入口解析（--stub / --arch / --help）

运行
----
  cd omni-flow2
  python -m pytest omni_flow/data_flow/global_params_memory_pool/test_layout_kernels.py -v
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
import tempfile
import types
import unittest
from typing import List, Optional
from unittest import mock

import torch

# ---------------------------------------------------------------------------
# 动态 import（允许在没有完整 omni_flow 包的环境下跑子集测试）
# ---------------------------------------------------------------------------
try:
    from omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels import (
        BlockLayout,
        MemcpyBatchMode,
        TensorDataType,
        _KernelLib,
        _NullContext,
        _block_to_universal_torch,
        _detect_cuda_home,
        _run_build_cmd,
        _universal_to_block_torch,
        batch_convert_from_universal,
        batch_convert_to_universal,
        batch_copy_local,
        build_kernels,
        convert_l1_tensor_to_universal,
        convert_universal_to_l1_tensor,
        infer_nhd_dims_from_tensor,
        is_kernel_available,
        memcpy_batch_async,
        memcpy_batch_by_ptr_async,
        need_layout_conversion,
    )
    _IMPORT_OK = True
except ImportError as _e:
    _IMPORT_OK = False
    _IMPORT_ERR = str(_e)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _skip_if_no_import(test_cls):
    """跳过整个 TestCase 类（如果 import 失败）。"""
    if not _IMPORT_OK:
        return unittest.skip(f"layout_kernels import failed: {_IMPORT_ERR}")(test_cls)
    return test_cls


def _make_nhd_tensor(nt: int, no: int, nh: int, hd: int, dtype=torch.float32) -> torch.Tensor:
    """Create a fake NHD tensor shaped (nt, no, nh, hd)."""
    return torch.randn(nt, no, nh, hd, dtype=dtype)


def _make_hnd_tensor(no: int, nh: int, nt: int, hd: int, dtype=torch.float32) -> torch.Tensor:
    """Create a fake HND tensor shaped (no, nh, nt, hd)."""
    return torch.randn(no, nh, nt, hd, dtype=dtype)


# ===========================================================================
# Test Groups
# ===========================================================================


@_skip_if_no_import
class TestEnums(unittest.TestCase):
    """Enum integer values must match the C++ side."""

    def test_tensor_data_type_values(self):
        self.assertEqual(TensorDataType.F16,  0)
        self.assertEqual(TensorDataType.BF16, 1)
        self.assertEqual(TensorDataType.F32,  2)
        self.assertEqual(TensorDataType.F64,  3)

    def test_block_layout_values(self):
        self.assertEqual(BlockLayout.NHD, 0)
        self.assertEqual(BlockLayout.HND, 1)

    def test_memcpy_batch_mode_values(self):
        self.assertEqual(MemcpyBatchMode.BatchedWithFallback,  0)
        self.assertEqual(MemcpyBatchMode.FallbackOnly,         1)
        self.assertEqual(MemcpyBatchMode.BatchWithoutFallback, 2)


@_skip_if_no_import
class TestNeedLayoutConversion(unittest.TestCase):
    """need_layout_conversion 的所有边界情况。"""

    def test_none(self):
        self.assertFalse(need_layout_conversion(None))

    def test_empty_list(self):
        self.assertFalse(need_layout_conversion([]))

    def test_single_element_single_dim(self):
        # [['k']] – 只有 1 个 outer dim，不需转换
        self.assertFalse(need_layout_conversion([["k"]]))

    def test_single_element_multi_dim(self):
        # [['k', 'v']] – 2 个 outer dims，需要转换
        self.assertTrue(need_layout_conversion([["k", "v"]]))

    def test_multi_layer_multi_outer(self):
        # Typical KV: [['k','v'], ['k','v'], ...] for each layer
        self.assertTrue(need_layout_conversion([["k", "v"]] * 32))

    def test_mixed_dims(self):
        # 第一个只有 1 dim，第二个有 2 dims
        self.assertTrue(need_layout_conversion([["k"], ["k", "v"]]))


@_skip_if_no_import
class TestInferNHDDims(unittest.TestCase):
    """infer_nhd_dims_from_tensor 形状推断。"""

    def test_basic(self):
        page_size = 16
        nh = 8
        hd = 64
        # tensor shape: (page_size, nh, hd) without outer dim
        t = torch.zeros(page_size * nh, hd)
        nh_out, hd_out, nt_out, layout_out = infer_nhd_dims_from_tensor(
            t, [["k", "v"]], page_size
        )
        # total = page_size * nh * hd; hd_out = last dim
        self.assertEqual(hd_out, hd)
        self.assertEqual(nt_out, page_size)

    def test_too_few_dims_raises(self):
        t = torch.zeros(16)
        with self.assertRaises(ValueError):
            infer_nhd_dims_from_tensor(t, [["k", "v"]], 16)


@_skip_if_no_import
class TestNullContext(unittest.TestCase):

    def test_null_context_is_no_op(self):
        ctx = _NullContext()
        with ctx:
            pass  # should not raise


@_skip_if_no_import
class TestBlockToUniversalTorch(unittest.TestCase):
    """Pure-PyTorch block→universal conversion (NHD / HND)."""

    def setUp(self):
        self.nl  = 2
        self.no  = 2
        self.nh  = 4
        self.nt  = 8
        self.hd  = 16

    def _make_blocks(self, layout: BlockLayout) -> List[torch.Tensor]:
        """Create nl*no block tensors in given layout."""
        blocks = []
        for _ in range(self.nl * self.no):
            if layout == BlockLayout.NHD:
                blocks.append(torch.randn(self.nt, self.nh, self.hd))
            else:
                blocks.append(torch.randn(self.nh, self.nt, self.hd))
        return blocks

    def test_nhd_shape(self):
        blocks = self._make_blocks(BlockLayout.NHD)
        uni = _block_to_universal_torch(
            blocks, self.nh, self.nl, self.no, self.nt, self.hd, BlockLayout.NHD
        )
        self.assertEqual(uni.shape, (self.nh, self.nl, self.no, self.nt, self.hd))

    def test_hnd_shape(self):
        blocks = self._make_blocks(BlockLayout.HND)
        uni = _block_to_universal_torch(
            blocks, self.nh, self.nl, self.no, self.nt, self.hd, BlockLayout.HND
        )
        self.assertEqual(uni.shape, (self.nh, self.nl, self.no, self.nt, self.hd))

    def test_wrong_num_blocks_raises(self):
        blocks = self._make_blocks(BlockLayout.NHD)[:-1]  # one fewer
        with self.assertRaises(AssertionError):
            _block_to_universal_torch(
                blocks, self.nh, self.nl, self.no, self.nt, self.hd, BlockLayout.NHD
            )


@_skip_if_no_import
class TestUniversalToBlockTorch(unittest.TestCase):
    """Pure-PyTorch universal→block round-trip."""

    def setUp(self):
        self.nl  = 2
        self.no  = 2
        self.nh  = 4
        self.nt  = 8
        self.hd  = 16

    def _roundtrip(self, layout: BlockLayout):
        """blocks → universal → blocks must preserve data."""
        if layout == BlockLayout.NHD:
            original = [torch.randn(self.nt, self.nh, self.hd) for _ in range(self.nl * self.no)]
        else:
            original = [torch.randn(self.nh, self.nt, self.hd) for _ in range(self.nl * self.no)]

        uni = _block_to_universal_torch(
            original, self.nh, self.nl, self.no, self.nt, self.hd, layout
        )
        recovered = _universal_to_block_torch(
            uni, self.nh, self.nl, self.no, self.nt, self.hd, layout
        )

        self.assertEqual(len(recovered), len(original))
        for orig, rec in zip(original, recovered):
            self.assertTrue(
                torch.allclose(orig, rec, atol=1e-5),
                f"Round-trip mismatch for layout={layout}"
            )

    def test_nhd_roundtrip(self):
        self._roundtrip(BlockLayout.NHD)

    def test_hnd_roundtrip(self):
        self._roundtrip(BlockLayout.HND)

    def test_universal_shape_nhd(self):
        universal = torch.randn(self.nh, self.nl, self.no, self.nt, self.hd)
        blocks = _universal_to_block_torch(
            universal, self.nh, self.nl, self.no, self.nt, self.hd, BlockLayout.NHD
        )
        self.assertEqual(len(blocks), self.nl * self.no)
        self.assertEqual(blocks[0].shape, (self.nt, self.nh, self.hd))

    def test_universal_shape_hnd(self):
        universal = torch.randn(self.nh, self.nl, self.no, self.nt, self.hd)
        blocks = _universal_to_block_torch(
            universal, self.nh, self.nl, self.no, self.nt, self.hd, BlockLayout.HND
        )
        self.assertEqual(len(blocks), self.nl * self.no)
        self.assertEqual(blocks[0].shape, (self.nh, self.nt, self.hd))


@_skip_if_no_import
class TestConvertL1TensorToUniversal(unittest.TestCase):
    """convert_l1_tensor_to_universal 高层 API。"""

    def _slice_names(self):
        return [["k", "v"]]  # no=2

    def test_no_conversion_when_single_outer(self):
        t = torch.randn(8, 1, 4, 16)  # single outer dim
        out = convert_l1_tensor_to_universal(t, [["k"]], page_size=8)
        self.assertIs(out, t)

    def test_no_conversion_when_none(self):
        t = torch.randn(8, 4, 16)
        out = convert_l1_tensor_to_universal(t, None, page_size=8)
        self.assertIs(out, t)

    def test_nhd_output_shape(self):
        nt, no, nh, hd = 8, 2, 4, 16
        t = torch.randn(nt, no, nh, hd)
        out = convert_l1_tensor_to_universal(
            t,
            self._slice_names(),
            page_size=nt,
            num_heads=nh,
            head_dim=hd,
            block_layout=BlockLayout.NHD,
        )
        # Expected: (nh, 1, no, nt, hd)
        self.assertEqual(out.shape, (nh, 1, no, nt, hd))

    def test_hnd_output_shape(self):
        no, nh, nt, hd = 2, 4, 8, 16
        t = torch.randn(no, nh, nt, hd)
        out = convert_l1_tensor_to_universal(
            t,
            self._slice_names(),
            page_size=nt,
            num_heads=nh,
            head_dim=hd,
            block_layout=BlockLayout.HND,
        )
        self.assertEqual(out.shape, (nh, 1, no, nt, hd))

    def test_too_few_dims_returns_original(self):
        t = torch.randn(8, 2)
        out = convert_l1_tensor_to_universal(t, self._slice_names(), page_size=8)
        self.assertIs(out, t)


@_skip_if_no_import
class TestConvertUniversalToL1Tensor(unittest.TestCase):
    """convert_universal_to_l1_tensor 逆变换。"""

    def _slice_names(self):
        return [["k", "v"]]  # no=2

    def test_no_conversion_when_single_outer(self):
        t = torch.randn(4, 1, 1, 8, 16)
        out = convert_universal_to_l1_tensor(t, [["k"]], page_size=8)
        self.assertIs(out, t)

    def test_nhd_output_shape(self):
        nh, nl, no, nt, hd = 4, 1, 2, 8, 16
        u = torch.randn(nh, nl, no, nt, hd)
        out = convert_universal_to_l1_tensor(
            u,
            self._slice_names(),
            page_size=nt,
            block_layout=BlockLayout.NHD,
        )
        # Expected: (nt, no, nh, hd)
        self.assertEqual(out.shape, (nt, no, nh, hd))

    def test_hnd_output_shape(self):
        nh, nl, no, nt, hd = 4, 1, 2, 8, 16
        u = torch.randn(nh, nl, no, nt, hd)
        out = convert_universal_to_l1_tensor(
            u,
            self._slice_names(),
            page_size=nt,
            block_layout=BlockLayout.HND,
        )
        # Expected: (no, nh, nt, hd)
        self.assertEqual(out.shape, (no, nh, nt, hd))

    def test_nhd_roundtrip_with_high_level_api(self):
        nt, no, nh, hd = 8, 2, 4, 16
        snl = [["k", "v"]]
        orig = torch.randn(nt, no, nh, hd)

        u   = convert_l1_tensor_to_universal(orig, snl, nt, num_heads=nh, head_dim=hd,
                                              block_layout=BlockLayout.NHD)
        rec = convert_universal_to_l1_tensor(u,    snl, nt, block_layout=BlockLayout.NHD)
        self.assertTrue(torch.allclose(orig, rec, atol=1e-5))

    def test_hnd_roundtrip_with_high_level_api(self):
        no, nh, nt, hd = 2, 4, 8, 16
        snl = [["k", "v"]]
        orig = torch.randn(no, nh, nt, hd)

        u   = convert_l1_tensor_to_universal(orig, snl, nt, num_heads=nh, head_dim=hd,
                                              block_layout=BlockLayout.HND)
        rec = convert_universal_to_l1_tensor(u,    snl, nt, block_layout=BlockLayout.HND)
        self.assertTrue(torch.allclose(orig, rec, atol=1e-5))

    def test_4d_input_handled(self):
        """Universal tensor with only 4 dims (nh, no, nt, hd) should not crash."""
        nh, no, nt, hd = 4, 2, 8, 16
        u = torch.randn(nh, no, nt, hd)
        out = convert_universal_to_l1_tensor(
            u, [["k", "v"]], page_size=nt, block_layout=BlockLayout.NHD
        )
        # Should produce a valid tensor (not crash)
        self.assertIsInstance(out, torch.Tensor)

    def test_wrong_dims_returns_original(self):
        u = torch.randn(4, 8)  # only 2 dims – unrecognised
        out = convert_universal_to_l1_tensor(u, [["k", "v"]], page_size=8)
        self.assertIs(out, u)


@_skip_if_no_import
class TestBatchConvert(unittest.TestCase):
    """batch_convert_to_universal / batch_convert_from_universal。"""

    def setUp(self):
        self.snl = [["k", "v"]]
        self.nt, self.no, self.nh, self.hd = 8, 2, 4, 16

    def _make_batch(self, n=3) -> List[torch.Tensor]:
        return [torch.randn(self.nt, self.no, self.nh, self.hd) for _ in range(n)]

    def test_batch_to_universal_returns_list(self):
        batch = self._make_batch()
        result = batch_convert_to_universal(batch, self.snl, self.nt,
                                            num_heads=self.nh, head_dim=self.hd)
        self.assertEqual(len(result), len(batch))
        for t in result:
            self.assertEqual(t.shape, (self.nh, 1, self.no, self.nt, self.hd))

    def test_batch_from_universal_returns_list(self):
        universal = [torch.randn(self.nh, 1, self.no, self.nt, self.hd) for _ in range(3)]
        result = batch_convert_from_universal(universal, self.snl, self.nt)
        self.assertEqual(len(result), 3)

    def test_batch_roundtrip(self):
        batch = self._make_batch()
        universal = batch_convert_to_universal(batch, self.snl, self.nt,
                                               num_heads=self.nh, head_dim=self.hd)
        recovered = batch_convert_from_universal(universal, self.snl, self.nt)
        for orig, rec in zip(batch, recovered):
            self.assertTrue(torch.allclose(orig, rec, atol=1e-5))

    def test_no_conversion_passthrough(self):
        batch = self._make_batch()
        result = batch_convert_to_universal(batch, None, self.nt)
        self.assertIs(result, batch)

    def test_empty_batch(self):
        result = batch_convert_to_universal([], self.snl, self.nt)
        self.assertEqual(result, [])


@_skip_if_no_import
class TestKernelLib(unittest.TestCase):
    """_KernelLib 懒加载 / singleton 行为。"""

    def test_singleton(self):
        a = _KernelLib.get()
        b = _KernelLib.get()
        self.assertIs(a, b)

    def test_available_returns_bool(self):
        lib = _KernelLib.get()
        self.assertIsInstance(lib.available, bool)

    def test_is_kernel_available_returns_bool(self):
        self.assertIsInstance(is_kernel_available(), bool)

    def test_unavailable_lib_raises_on_attr(self):
        """When no .so is loaded, accessing a kernel symbol should raise AttributeError."""
        lib = _KernelLib()
        # Force "tried but failed" state without actual file
        lib._tried_load = True
        lib._lib = None
        with self.assertRaises(AttributeError):
            _ = lib.some_nonexistent_symbol


@_skip_if_no_import
class TestBuildKernels(unittest.TestCase):
    """build_kernels – stub and error paths（无需真实 GPU）。"""

    def test_stub_build_success(self):
        """Compile stubs.c into a real .so using gcc."""
        import shutil
        if shutil.which("gcc") is None and shutil.which("cc") is None:
            self.skipTest("No C compiler available")

        with tempfile.TemporaryDirectory() as tmpdir:
            so_path = build_kernels(output_dir=tmpdir, stub_only=True, verbose=False)
            self.assertTrue(os.path.isfile(so_path), f"Expected .so at {so_path}")
            self.assertTrue(so_path.endswith(".so"))

    def test_stub_build_resets_kernel_lib_singleton(self):
        """After building the stub, _KernelLib._instance is reset."""
        import shutil
        if shutil.which("gcc") is None and shutil.which("cc") is None:
            self.skipTest("No C compiler available")

        original = _KernelLib._instance
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                build_kernels(output_dir=tmpdir, stub_only=True)
                # Should have been reset to None
                self.assertIsNone(_KernelLib._instance)
        finally:
            _KernelLib._instance = original  # restore

    def test_cuda_build_no_nvcc_raises(self):
        """When nvcc is not in PATH, build_kernels should raise RuntimeError."""
        with mock.patch("shutil.which", return_value=None):
            with tempfile.TemporaryDirectory() as tmpdir:
                with self.assertRaises(RuntimeError) as ctx:
                    build_kernels(output_dir=tmpdir, stub_only=False)
                self.assertIn("nvcc", str(ctx.exception))

    def test_stub_build_no_gcc_raises(self):
        """When gcc is not in PATH, stub build should raise RuntimeError."""
        with mock.patch("shutil.which", return_value=None):
            with tempfile.TemporaryDirectory() as tmpdir:
                with self.assertRaises(RuntimeError) as ctx:
                    build_kernels(output_dir=tmpdir, stub_only=True)
                self.assertIn("gcc", str(ctx.exception))

    def test_missing_cu_src_raises(self):
        """If tensor_kernels.cu is missing, CUDA build should raise FileNotFoundError."""
        import shutil as _shutil
        fake_nvcc = _shutil.which("nvcc") or "/fake/nvcc"
        with mock.patch("shutil.which", return_value=fake_nvcc):
            with mock.patch("os.path.isfile", return_value=False):
                with tempfile.TemporaryDirectory() as tmpdir:
                    with self.assertRaises((FileNotFoundError, RuntimeError)):
                        build_kernels(output_dir=tmpdir, stub_only=False)

    def test_missing_stub_src_raises(self):
        """If stubs.c is missing, stub build should raise FileNotFoundError."""
        import shutil as _shutil
        fake_cc = _shutil.which("gcc") or "/fake/gcc"
        with mock.patch("shutil.which", return_value=fake_cc):
            with mock.patch("os.path.isfile", return_value=False):
                with tempfile.TemporaryDirectory() as tmpdir:
                    with self.assertRaises((FileNotFoundError, RuntimeError)):
                        build_kernels(output_dir=tmpdir, stub_only=True)


@_skip_if_no_import
class TestRunBuildCmd(unittest.TestCase):
    """_run_build_cmd 成功/失败行为。"""

    def test_success(self):
        _run_build_cmd(["true"], verbose=False, label="test")  # should not raise

    def test_failure_raises_runtime_error(self):
        with self.assertRaises(RuntimeError) as ctx:
            _run_build_cmd(["false"], verbose=False, label="bad_cmd")
        self.assertIn("bad_cmd", str(ctx.exception))

    def test_verbose_does_not_crash(self):
        _run_build_cmd(["echo", "hello"], verbose=True, label="echo test")


@_skip_if_no_import
class TestDetectCudaHome(unittest.TestCase):
    """_detect_cuda_home 路径解析。"""

    def test_finds_from_nvcc_path(self):
        with tempfile.TemporaryDirectory() as d:
            bin_dir = os.path.join(d, "bin")
            inc_dir = os.path.join(d, "include")
            os.makedirs(bin_dir)
            os.makedirs(inc_dir)
            fake_nvcc = os.path.join(bin_dir, "nvcc")
            open(fake_nvcc, "w").close()
            result = _detect_cuda_home(fake_nvcc)
            self.assertEqual(result, d)

    def test_returns_none_when_not_found(self):
        with tempfile.TemporaryDirectory() as d:
            # nvcc in a dir with no 'include' sibling
            fake_nvcc = os.path.join(d, "nvcc")
            open(fake_nvcc, "w").close()
            result = _detect_cuda_home(fake_nvcc)
            # May be None or a valid cuda path from /usr/local/cuda
            # Just ensure it doesn't crash
            self.assertTrue(result is None or isinstance(result, str))


@_skip_if_no_import
class TestMemcpyBatchAsync(unittest.TestCase):
    """memcpy_batch_async – CPU fallback path（无 GPU 时）。"""

    def _make_cpu_tensors(self, n=4, size=32) -> tuple:
        srcs = [torch.randn(size) for _ in range(n)]
        dsts = [torch.zeros(size) for _ in range(n)]
        return srcs, dsts

    def test_empty_list_no_error(self):
        """Calling with empty lists should be a no-op."""
        # Need a dummy stream-like object
        mock_stream = mock.MagicMock()
        mock_stream.cuda_stream = 0
        memcpy_batch_async([], [], mock_stream)

    def test_length_mismatch_raises(self):
        srcs = [torch.zeros(4)]
        dsts = [torch.zeros(4), torch.zeros(4)]
        mock_stream = mock.MagicMock()
        mock_stream.cuda_stream = 0
        with self.assertRaises(AssertionError):
            memcpy_batch_async(srcs, dsts, mock_stream)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_cuda_copy(self):
        """On a CUDA machine, perform an actual async copy."""
        stream = torch.cuda.Stream()
        n, size = 4, 1024
        srcs = [torch.randn(size, device="cuda") for _ in range(n)]
        dsts = [torch.zeros(size, device="cuda") for _ in range(n)]
        memcpy_batch_async(srcs, dsts, stream)
        torch.cuda.synchronize()
        for s, d in zip(srcs, dsts):
            self.assertTrue(torch.allclose(s, d, atol=1e-5))


@_skip_if_no_import
class TestMemcpyBatchByPtrAsync(unittest.TestCase):
    """memcpy_batch_by_ptr_async – raw-pointer batched copy used by batch_copy
    self-copy.  dst is only a data_ptr (no live tensor), so these tests pass
    raw pointers exactly as the same-process self-copy path does.
    """

    def test_empty_noop(self):
        """空输入应为 no-op（不触碰 stream / cudart）。"""
        mock_stream = mock.MagicMock()
        mock_stream.cuda_stream = 0
        memcpy_batch_by_ptr_async([], [], [], stream=mock_stream, sync=False)

    def test_length_mismatch_raises(self):
        mock_stream = mock.MagicMock()
        mock_stream.cuda_stream = 0
        with self.assertRaises(AssertionError):
            memcpy_batch_by_ptr_async([1], [2, 3], [4], stream=mock_stream)

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_same_device_batched(self):
        """同卡 D2D 批量拷贝，sync=True 返回后数据已落地。"""
        dev = "cuda:0"
        pairs = [(torch.randn(1024, device=dev), torch.zeros(1024, device=dev))
                 for _ in range(8)]
        stream = torch.cuda.Stream(device=0)
        memcpy_batch_by_ptr_async(
            src_ptrs=[s.data_ptr() for s, _ in pairs],
            dst_ptrs=[d.data_ptr() for _, d in pairs],
            sizes=[s.nbytes for s, _ in pairs],
            stream=stream, sync=True,
        )
        for s, d in pairs:
            self.assertTrue(torch.equal(s, d))

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_mixed_sizes_multiple_buckets(self):
        """不同 nbytes → 多个 size 桶，各桶独立 launch，全部正确。"""
        dev = "cuda:0"
        sizes_n = [128, 128, 512, 4096, 4096, 4096]
        pairs = [(torch.randn(n, device=dev), torch.zeros(n, device=dev))
                 for n in sizes_n]
        stream = torch.cuda.Stream(device=0)
        memcpy_batch_by_ptr_async(
            src_ptrs=[s.data_ptr() for s, _ in pairs],
            dst_ptrs=[d.data_ptr() for _, d in pairs],
            sizes=[s.nbytes for s, _ in pairs],
            stream=stream, sync=True,
        )
        for s, d in pairs:
            self.assertTrue(torch.equal(s, d))

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_fallback_only(self):
        """FallbackOnly 强制走 cudaMemcpyAsync 路径（绕过 kvbm kernel）。"""
        dev = "cuda:0"
        pairs = [(torch.randn(2048, device=dev), torch.zeros(2048, device=dev))
                 for _ in range(4)]
        stream = torch.cuda.Stream(device=0)
        memcpy_batch_by_ptr_async(
            src_ptrs=[s.data_ptr() for s, _ in pairs],
            dst_ptrs=[d.data_ptr() for _, d in pairs],
            sizes=[s.nbytes for s, _ in pairs],
            stream=stream, mode=MemcpyBatchMode.FallbackOnly, sync=True,
        )
        for s, d in pairs:
            self.assertTrue(torch.equal(s, d))

    @unittest.skipIf(torch.cuda.device_count() < 2, "need >=2 GPUs")
    def test_cross_device_peer(self):
        """跨卡 peer copy：cudaMemcpyDefault 由 driver 自动判源/目标卡。"""
        src = torch.randn(4096, device="cuda:0")
        dst = torch.zeros(4096, device="cuda:1")
        stream = torch.cuda.Stream(device=1)
        with torch.cuda.device(1):
            memcpy_batch_by_ptr_async(
                src_ptrs=[src.data_ptr()], dst_ptrs=[dst.data_ptr()],
                sizes=[src.nbytes], stream=stream, sync=True,
            )
        self.assertTrue(torch.equal(src.cpu(), dst.cpu()))


@_skip_if_no_import
class TestBatchCopyLocal(unittest.TestCase):
    """batch_copy_local – same-process batched memcpy, the local counterpart
    of TransferEngine.batch_transfer_sync.  Signature aligns on
    (buffers, peer_buffer_addresses, lengths) + a per-copy source `devices`
    list.  Exercised exactly as batch_copy's self-copy path calls it.
    """

    def test_empty_noop(self):
        self.assertEqual(batch_copy_local([], [], [], []), 0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(AssertionError):
            batch_copy_local([1], [2], [4], [])  # devices too short

    def test_cuda_bucket_waits_only_for_its_source_device(self):
        layout_kernels = importlib.import_module(
            "omni_flow.data_flow.global_params_memory_pool.kernels.layout_kernels"
        )
        stream = mock.Mock(device=torch.device("cuda:2"))
        device_context = mock.MagicMock()
        with mock.patch.object(
                layout_kernels.torch.cuda, "device",
                return_value=device_context), mock.patch.object(
                    layout_kernels.torch.cuda, "Stream",
                    return_value=stream), mock.patch.object(
                        layout_kernels, "memcpy_batch_by_ptr_async") as copy:
            batch_copy_local(
                buffers=[1], peer_buffer_addresses=[2], lengths=[4],
                devices=[torch.device("cuda:2")],
            )

        self.assertEqual(copy.call_args.kwargs["source_device_indices"], [2])

    def test_cpu_backend(self):
        """CPU 源走 ctypes.memmove（无需 GPU）。"""
        srcs = [torch.arange(64, dtype=torch.float32) for _ in range(3)]
        dsts = [torch.zeros(64, dtype=torch.float32) for _ in range(3)]
        ret = batch_copy_local(
            buffers=[s.data_ptr() for s in srcs],
            peer_buffer_addresses=[d.data_ptr() for d in dsts],
            lengths=[s.nbytes for s in srcs],
            devices=[s.device for s in srcs],  # cpu
        )
        self.assertEqual(ret, 0)
        for s, d in zip(srcs, dsts):
            self.assertTrue(torch.equal(s, d))

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_cuda_single_device(self):
        dev = "cuda:0"
        srcs = [torch.randn(1024, device=dev) for _ in range(6)]
        dsts = [torch.zeros(1024, device=dev) for _ in range(6)]
        ret = batch_copy_local(
            buffers=[s.data_ptr() for s in srcs],
            peer_buffer_addresses=[d.data_ptr() for d in dsts],
            lengths=[s.nbytes for s in srcs],
            devices=[s.device for s in srcs],
        )
        self.assertEqual(ret, 0)
        for s, d in zip(srcs, dsts):
            self.assertTrue(torch.equal(s, d))

    @unittest.skipIf(torch.cuda.device_count() < 2, "need >=2 GPUs")
    def test_cuda_multi_device_grouping(self):
        """混合多卡：按 (backend, device) 分组，各卡独立 stream，全部落地。"""
        srcs, dsts, devs = [], [], []
        for di in range(2):
            for _ in range(3):
                s = torch.randn(1024, device=f"cuda:{di}")
                d = torch.zeros(1024, device=f"cuda:{di}")
                srcs.append(s); dsts.append(d); devs.append(s.device)
        ret = batch_copy_local(
            buffers=[s.data_ptr() for s in srcs],
            peer_buffer_addresses=[d.data_ptr() for d in dsts],
            lengths=[s.nbytes for s in srcs],
            devices=devs,
        )
        self.assertEqual(ret, 0)
        for s, d in zip(srcs, dsts):
            self.assertTrue(torch.equal(s, d))


@_skip_if_no_import
class TestCLIMain(unittest.TestCase):
    """CLI __main__ 块的解析与调用。"""

    def _run_cli(self, args: List[str]) -> subprocess.CompletedProcess:
        mod_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "layout_kernels.py"
        )
        return subprocess.run(
            [sys.executable, mod_path] + args,
            capture_output=True,
            text=True,
        )

    def test_help(self):
        result = self._run_cli(["--help"])
        self.assertEqual(result.returncode, 0)
        self.assertIn("tensor_kernels", result.stdout)

    def test_stub_build_via_cli(self):
        """CLI stub build should succeed when gcc is present."""
        import shutil
        if shutil.which("gcc") is None and shutil.which("cc") is None:
            self.skipTest("No C compiler available")
        with tempfile.TemporaryDirectory() as tmpdir:
            result = self._run_cli(["--stub", "--output-dir", tmpdir])
            # Build succeeded → exit 0 and "Built:" in stdout
            if result.returncode != 0:
                print(result.stdout, result.stderr)
            self.assertEqual(result.returncode, 0)
            self.assertIn("tensor_kernels.so", result.stdout)

    def test_cuda_build_no_nvcc_exits_1(self):
        """CLI CUDA build without nvcc should exit 1 and print ERROR."""
        env = {**os.environ, "PATH": ""}  # empty PATH → no nvcc
        result = subprocess.run(
            [sys.executable,
             os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "layout_kernels.py"),
             "--arch", "80"],
            capture_output=True,
            text=True,
            env=env,
        )
        # No nvcc → RuntimeError → CLI exits 1
        self.assertEqual(result.returncode, 1)
        self.assertIn("ERROR", result.stderr)


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
