"""Backend queries preserve the explicit startup selection during tracing."""
import pytest

from sglang.srt.layers.quantization import unquant


@pytest.mark.parametrize("configured", [None, *unquant.Bf16GemmBackend])
def test_backend_query_is_read_only(monkeypatch, configured):
    monkeypatch.setattr(unquant, "_BF16_GEMM_BACKEND", configured)
    expected = unquant.Bf16GemmBackend.AUTO if configured is None else configured
    assert unquant.get_bf16_gemm_backend() is expected
    assert unquant.get_bf16_gemm_backend() is expected
    assert unquant._BF16_GEMM_BACKEND is configured
