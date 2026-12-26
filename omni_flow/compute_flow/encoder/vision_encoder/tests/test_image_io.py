"""Unit tests for shared CPU/nvJPEG vision image decoding."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image
import pytest
import torch

from omni_flow.compute_flow.encoder.vision_encoder.image_io import (
    _has_adobe_rgb_marker,
    decode_image_to_device,
    load_image_rgb_array,
)


def _make_sample_rgb(height: int = 128, width: int = 160) -> np.ndarray:
    grid_y = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    grid_x = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    red = np.broadcast_to(grid_x, (height, width))
    green = np.broadcast_to(grid_y, (height, width))
    blue = ((red.astype(np.int32) + green.astype(np.int32)) // 2).astype(np.uint8)
    return np.stack((red, green, blue), axis=-1).copy()


def _encode_bytes(arr: np.ndarray, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def test_decode_image_to_device_cpu_jpeg_png_pil_and_dict():
    sample = _make_sample_rgb(96, 128)
    jpg_bytes = _encode_bytes(sample, "JPEG", quality=92)
    png_bytes = _encode_bytes(sample, "PNG")
    pil_img = Image.fromarray(sample)
    expected_jpg = np.asarray(Image.open(io.BytesIO(jpg_bytes)).convert("RGB"))

    out_jpg = decode_image_to_device(jpg_bytes, "cpu")
    assert out_jpg.device.type == "cpu"
    assert out_jpg.dtype == torch.uint8
    assert tuple(out_jpg.shape) == (96, 128, 3)
    np.testing.assert_array_equal(out_jpg.numpy(), expected_jpg)

    out_png = decode_image_to_device(png_bytes, "cpu")
    np.testing.assert_array_equal(out_png.numpy(), sample)

    out_pil = decode_image_to_device(pil_img, "cpu")
    np.testing.assert_array_equal(out_pil.numpy(), sample)

    out_dict = decode_image_to_device({"image_url": {"url": png_bytes}}, "cpu")
    np.testing.assert_array_equal(out_dict.numpy(), sample)

    loaded = load_image_rgb_array({"image": png_bytes})
    np.testing.assert_array_equal(loaded, sample)


def test_has_adobe_rgb_marker_detection():
    fake_adobe_rgb = b"\xff\xd8\xff\xee\x00\x0eAdobe\x00d\x00\x00\x00\x00\x00"
    fake_adobe_ycc = b"\xff\xd8\xff\xee\x00\x0eAdobe\x00d\x00\x00\x00\x00\x01"
    assert _has_adobe_rgb_marker(fake_adobe_rgb) is True
    assert _has_adobe_rgb_marker(fake_adobe_ycc) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for nvJPEG test")
def test_decode_image_to_device_cuda_nvjpeg_accuracy_and_env_toggle(monkeypatch):
    sample = _make_sample_rgb(131, 163)
    jpg_bytes = _encode_bytes(sample, "JPEG", quality=90)
    expected = np.asarray(Image.open(io.BytesIO(jpg_bytes)).convert("RGB"))

    monkeypatch.setenv("OMNI_FLOW_NVJPEG_DECODE", "1")
    gpu_nvjpeg = decode_image_to_device(jpg_bytes, "cuda:0")
    torch.cuda.synchronize()
    assert gpu_nvjpeg.device.type == "cuda"
    assert tuple(gpu_nvjpeg.shape) == (131, 163, 3)
    diff = np.abs(gpu_nvjpeg.cpu().numpy().astype(np.int16) - expected.astype(np.int16))
    assert int(diff.max()) <= 6
    assert float(diff.mean()) < 0.5

    gray_buf = io.BytesIO()
    Image.fromarray(sample).convert("L").save(gray_buf, format="JPEG", quality=90)
    gray_bytes = gray_buf.getvalue()
    expected_gray = np.asarray(Image.open(io.BytesIO(gray_bytes)).convert("RGB"))
    gpu_gray = decode_image_to_device(gray_bytes, "cuda:0")
    torch.cuda.synchronize()
    assert tuple(gpu_gray.shape) == (131, 163, 3)
    gray_diff = np.abs(gpu_gray.cpu().numpy().astype(np.int16) - expected_gray.astype(np.int16))
    assert int(gray_diff.max()) <= 2

    monkeypatch.setenv("OMNI_FLOW_NVJPEG_DECODE", "0")
    gpu_cpu_fallback = decode_image_to_device(jpg_bytes, "cuda:0")
    torch.cuda.synchronize()
    np.testing.assert_array_equal(gpu_cpu_fallback.cpu().numpy(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for nvJPEG pool test")
def test_nvjpeg_state_pool_reuses_states_across_threads(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from omni_flow.compute_flow.encoder.vision_encoder.image_io import _NVJPEG

    monkeypatch.setenv("OMNI_FLOW_NVJPEG_DECODE", "1")
    sample = _make_sample_rgb(128, 128)
    jpg_bytes = _encode_bytes(sample, "JPEG", quality=90)
    expected = np.asarray(Image.open(io.BytesIO(jpg_bytes)).convert("RGB"))

    # Warm on main thread, then decode sequentially on distinct worker threads.
    _ = decode_image_to_device(jpg_bytes, "cuda:0")
    torch.cuda.synchronize()
    initial_pool_size = len(_NVJPEG._state_pools.get(0, []))
    assert initial_pool_size >= 1

    def _decode_one() -> np.ndarray:
        out = decode_image_to_device(jpg_bytes, "cuda:0")
        torch.cuda.synchronize()
        return out.cpu().numpy()

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in range(4):
            arr = pool.submit(_decode_one).result()
            diff = np.abs(arr.astype(np.int16) - expected.astype(np.int16))
            assert int(diff.max()) <= 6

    assert len(_NVJPEG._state_pools.get(0, [])) == initial_pool_size
