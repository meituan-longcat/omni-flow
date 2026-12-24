"""Unit tests for multi-SM CUDA and Ascend NPU kernel build selection."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from omni_flow.data_flow.kernels import build_kernels


def test_parse_arch_tokens_accepts_multiple_separators_and_prefixes():
    assert build_kernels._parse_arch_tokens(["90;80", "sm_86,compute_89a", "10.0"]) == [
        "80",
        "86",
        "89",
        "90",
        "100",
    ]
    assert build_kernels._parse_arch_tokens(None) == list(build_kernels.DEFAULT_CUDA_ARCHS)
    with pytest.raises(ValueError, match="invalid CUDA SM"):
        build_kernels._parse_arch_tokens(["not-an-arch"])


def test_resolve_cuda_archs_filters_default_set_by_nvcc_support():
    resolved = build_kernels._resolve_cuda_archs(
        None, ["70", "75", "80", "86", "89", "90"], explicit=False
    )
    assert resolved == ["80", "86", "89", "90"]
    with pytest.raises(RuntimeError, match="None of the requested CUDA architectures"):
        build_kernels._resolve_cuda_archs(["120"], ["80", "90"], explicit=True)


def test_build_cuda_emits_multi_sm_gencodes_and_highest_ptx(tmp_path):
    recorded = []

    def fake_run(cmd, *, verbose, label):
        recorded.append((cmd, label))

    with (
        patch.object(build_kernels.shutil, "which", return_value="/usr/local/cuda/bin/nvcc"),
        patch.object(build_kernels, "_detect_nvcc_supported_archs", return_value=["80", "86", "89", "90", "100"]),
        patch.object(build_kernels, "_detect_cuda_home", return_value=None),
        patch.object(build_kernels, "_run", side_effect=fake_run),
    ):
        out = build_kernels.build_cuda(str(tmp_path))
    assert out == str(tmp_path / "tensor_kernels.so")
    cmd, _ = recorded[0]
    assert "-arch=compute_80" in cmd
    for arch in ("80", "86", "89", "90", "100"):
        assert f"-gencode=arch=compute_{arch},code=sm_{arch}" in cmd
    assert "-gencode=arch=compute_100,code=compute_100" in cmd


def test_main_auto_detects_npu_and_explicit_npu_backend_uses_stub(tmp_path):
    with (
        patch.object(build_kernels, "_detect_gpu_archs", return_value=[]),
        patch.object(build_kernels, "_detect_npu_environment", return_value=True),
        patch.object(build_kernels, "build_stub", return_value=str(tmp_path / "tensor_kernels.so")) as stub,
    ):
        assert build_kernels.main(["--auto", "--output-dir", str(tmp_path)]) == 0
        stub.assert_called_once_with(output_dir=str(tmp_path), verbose=False, reason="NPU stub")

    with patch.object(
        build_kernels, "build_stub", return_value=str(tmp_path / "tensor_kernels.so")
    ) as stub:
        assert build_kernels.main(["--backend", "npu", "--output-dir", str(tmp_path)]) == 0
        stub.assert_called_once_with(output_dir=str(tmp_path), verbose=False, reason="NPU stub")


def test_main_auto_on_cuda_merges_detected_sm_with_default_multi_sm(tmp_path):
    with (
        patch.object(build_kernels, "_detect_gpu_archs", return_value=["120"]),
        patch.object(build_kernels.shutil, "which", return_value="/usr/local/cuda/bin/nvcc"),
        patch.object(build_kernels, "build_cuda", return_value=str(tmp_path / "tensor_kernels.so")) as cuda,
    ):
        assert build_kernels.main(["--auto", "--output-dir", str(tmp_path)]) == 0
        _, kwargs = cuda.call_args
        assert kwargs["cuda_archs"] == ["80", "86", "89", "90", "100", "120"]
        assert kwargs["explicit_archs"] is False


def test_build_npu_stub_exports_versioned_abi_and_npu_backend_kind(tmp_path):
    import ctypes

    so_path = build_kernels.build_stub(output_dir=str(tmp_path), verbose=False, reason="NPU stub")
    lib = ctypes.CDLL(so_path)
    lib.omni_flow_kernels_abi_version_v1.restype = ctypes.c_uint32
    lib.omni_flow_kernels_backend_kind_v1.restype = ctypes.c_char_p
    lib.kvbm_kernels_is_stub_build.restype = ctypes.c_bool
    assert lib.omni_flow_kernels_abi_version_v1() == 1
    assert lib.omni_flow_kernels_backend_kind_v1() == b"npu_stub"
    assert lib.kvbm_kernels_is_stub_build() is True
