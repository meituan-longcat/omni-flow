"""Image payload decoding shared by legacy and batched vision roles."""

from __future__ import annotations

import ctypes
import io
import os
import threading
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from omni_flow.compute_flow.encoder.media_io import load_media_bytes
from omni_flow.data_flow.client.media import is_media_uri

try:
    import cv2 as _cv2
except Exception:  # pragma: no cover
    _cv2 = None

try:
    from torchvision.io import ImageReadMode as _TVImageReadMode
    from torchvision.io import decode_image as _tv_decode_image
except Exception:  # pragma: no cover
    _TVImageReadMode = None
    _tv_decode_image = None

try:
    import triton as _triton
    import triton.language as _tl
except Exception:  # pragma: no cover
    _triton = None
    _tl = None

_NVJPEG_OUTPUT_YUV = 1
_NVJPEG_OUTPUT_Y = 2
_NVJPEG_MAX_COMPONENT = 4

if _triton is not None and _tl is not None:
    @_triton.jit
    def _yuv_fancy_to_rgb_kernel(
        luma_ptr,
        cb_ptr,
        cr_ptr,
        out_ptr,
        height,
        width,
        chroma_h,
        chroma_w,
        step_h,
        step_w,
        stride_y_h,
        stride_cb_h,
        stride_cr_h,
        BLOCK_W: _tl.constexpr,
    ):
        row = _tl.program_id(0)
        col_block = _tl.program_id(1)
        cols = col_block * BLOCK_W + _tl.arange(0, BLOCK_W)
        mask = cols < width

        luma = _tl.load(luma_ptr + row * stride_y_h + cols, mask=mask, other=0).to(_tl.float32)

        coord_y = (row.to(_tl.float32) + 0.5) * step_h - 0.5
        coord_x = (cols.to(_tl.float32) + 0.5) * step_w - 0.5

        floor_y = _tl.floor(coord_y)
        floor_x = _tl.floor(coord_x)
        row0 = _tl.maximum(_tl.minimum(floor_y.to(_tl.int32), chroma_h - 1), 0)
        row1 = _tl.minimum(row0 + 1, chroma_h - 1)
        weight_y = _tl.where(
            coord_y < 0.0,
            0.0,
            _tl.where(coord_y >= (chroma_h - 1).to(_tl.float32), 0.0, coord_y - floor_y),
        )

        col0 = _tl.maximum(_tl.minimum(floor_x.to(_tl.int32), chroma_w - 1), 0)
        col1 = _tl.minimum(col0 + 1, chroma_w - 1)
        weight_x = _tl.where(
            coord_x < 0.0,
            0.0,
            _tl.where(coord_x >= (chroma_w - 1).to(_tl.float32), 0.0, coord_x - floor_x),
        )

        w00 = (1.0 - weight_y) * (1.0 - weight_x)
        w01 = (1.0 - weight_y) * weight_x
        w10 = weight_y * (1.0 - weight_x)
        w11 = weight_y * weight_x

        cb00 = _tl.load(cb_ptr + row0 * stride_cb_h + col0, mask=mask, other=128).to(_tl.float32)
        cb01 = _tl.load(cb_ptr + row0 * stride_cb_h + col1, mask=mask, other=128).to(_tl.float32)
        cb10 = _tl.load(cb_ptr + row1 * stride_cb_h + col0, mask=mask, other=128).to(_tl.float32)
        cb11 = _tl.load(cb_ptr + row1 * stride_cb_h + col1, mask=mask, other=128).to(_tl.float32)
        chroma_b = w00 * cb00 + w01 * cb01 + w10 * cb10 + w11 * cb11 - 128.0

        cr00 = _tl.load(cr_ptr + row0 * stride_cr_h + col0, mask=mask, other=128).to(_tl.float32)
        cr01 = _tl.load(cr_ptr + row0 * stride_cr_h + col1, mask=mask, other=128).to(_tl.float32)
        cr10 = _tl.load(cr_ptr + row1 * stride_cr_h + col0, mask=mask, other=128).to(_tl.float32)
        cr11 = _tl.load(cr_ptr + row1 * stride_cr_h + col1, mask=mask, other=128).to(_tl.float32)
        chroma_r = w00 * cr00 + w01 * cr01 + w10 * cr10 + w11 * cr11 - 128.0

        red = _tl.maximum(_tl.minimum(_tl.floor(luma + 1.402 * chroma_r + 0.5), 255.0), 0.0).to(_tl.uint8)
        green = _tl.maximum(
            _tl.minimum(_tl.floor(luma - 0.344136286 * chroma_b - 0.714136286 * chroma_r + 0.5), 255.0),
            0.0,
        ).to(_tl.uint8)
        blue = _tl.maximum(_tl.minimum(_tl.floor(luma + 1.772 * chroma_b + 0.5), 255.0), 0.0).to(_tl.uint8)

        base = (row * width + cols) * 3
        _tl.store(out_ptr + base + 0, red, mask=mask)
        _tl.store(out_ptr + base + 1, green, mask=mask)
        _tl.store(out_ptr + base + 2, blue, mask=mask)
else:
    _yuv_fancy_to_rgb_kernel = None


def _chroma_step(luma_len: int, chroma_len: int) -> float:
    if chroma_len == luma_len:
        return 1.0
    if chroma_len == (luma_len + 1) // 2:
        return 0.5
    if chroma_len == (luma_len + 3) // 4:
        return 0.25
    return float(chroma_len) / float(luma_len)


def _yuv_planes_to_rgb(
    luma: torch.Tensor,
    chroma_b: torch.Tensor,
    chroma_r: torch.Tensor,
) -> torch.Tensor:
    height, width = int(luma.shape[0]), int(luma.shape[1])
    chroma_h, chroma_w = int(chroma_b.shape[0]), int(chroma_b.shape[1])
    if _yuv_fancy_to_rgb_kernel is not None and luma.is_cuda:
        out = torch.empty((height, width, 3), dtype=torch.uint8, device=luma.device)
        grid = (height, _triton.cdiv(width, 256))
        _yuv_fancy_to_rgb_kernel[grid](
            luma,
            chroma_b,
            chroma_r,
            out,
            height,
            width,
            chroma_h,
            chroma_w,
            _chroma_step(height, chroma_h),
            _chroma_step(width, chroma_w),
            luma.stride(0),
            chroma_b.stride(0),
            chroma_r.stride(0),
            BLOCK_W=256,
        )
        return out
    luma_f = luma.float()
    if (chroma_h, chroma_w) != (height, width):
        cb_f = F.interpolate(
            chroma_b[None, None].float(),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        cr_f = F.interpolate(
            chroma_r[None, None].float(),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    else:
        cb_f = chroma_b.float()
        cr_f = chroma_r.float()
    cb_centered = cb_f - 128.0
    cr_centered = cr_f - 128.0
    red = (luma_f + 1.402 * cr_centered).round().clamp(0.0, 255.0).to(torch.uint8)
    green = (
        luma_f - 0.344136286 * cb_centered - 0.714136286 * cr_centered
    ).round().clamp(0.0, 255.0).to(torch.uint8)
    blue = (luma_f + 1.772 * cb_centered).round().clamp(0.0, 255.0).to(torch.uint8)
    return torch.stack((red, green, blue), dim=-1).contiguous()


def _has_adobe_rgb_marker(raw: bytes) -> bool:
    header = raw[:4096]
    pos = header.find(b"\xff\xee")
    while pos != -1 and pos + 15 < len(header):
        if header[pos + 4 : pos + 9] == b"Adobe":
            transform = header[pos + 15]
            return transform == 0
        pos = header.find(b"\xff\xee", pos + 2)
    return False


class _NvJpegImage(ctypes.Structure):
    _fields_ = [
        ("channel", ctypes.c_void_p * _NVJPEG_MAX_COMPONENT),
        ("pitch", ctypes.c_size_t * _NVJPEG_MAX_COMPONENT),
    ]


class _NvJpegRuntime:
    """Lazy, thread-safe CUDA nvJPEG decoder with graceful CPU fallback."""

    _MAX_POOLED_STATES_PER_DEVICE = 8

    def __init__(self) -> None:
        self._init_lock = threading.Lock()
        self._pool_lock = threading.Lock()
        self._lib: Any = None
        self._attempted = False
        self._handles: dict[int, ctypes.c_void_p] = {}
        self._state_pools: dict[int, list[ctypes.c_void_p]] = {}

    def _ensure_lib(self) -> Any:
        if self._attempted:
            return self._lib
        with self._init_lock:
            if self._attempted:
                return self._lib
            self._attempted = True
            for candidate in (
                "libnvjpeg.so.12",
                "libnvjpeg.so.11",
                "libnvjpeg.so",
                "/usr/local/cuda/lib64/libnvjpeg.so.12",
            ):
                try:
                    self._lib = ctypes.CDLL(candidate)
                    break
                except OSError:
                    continue
            return self._lib

    def _ensure_handle(self, device_index: int) -> tuple[Any, ctypes.c_void_p] | None:
        lib = self._ensure_lib()
        if lib is None:
            return None
        handle = self._handles.get(device_index)
        if handle is None:
            with self._init_lock:
                handle = self._handles.get(device_index)
                if handle is None:
                    new_handle = ctypes.c_void_p()
                    initial_state = ctypes.c_void_p()
                    with torch.cuda.device(device_index):
                        if lib.nvjpegCreateSimple(ctypes.byref(new_handle)) != 0:
                            return None
                        if lib.nvjpegJpegStateCreate(new_handle, ctypes.byref(initial_state)) == 0:
                            with self._pool_lock:
                                self._state_pools.setdefault(device_index, []).append(initial_state)
                    self._handles[device_index] = new_handle
                    handle = new_handle
        return lib, handle

    def _borrow_state(self, lib: Any, handle: ctypes.c_void_p, device_index: int) -> ctypes.c_void_p | None:
        with self._pool_lock:
            pool = self._state_pools.get(device_index)
            if pool:
                return pool.pop()
        new_state = ctypes.c_void_p()
        with torch.cuda.device(device_index):
            if lib.nvjpegJpegStateCreate(handle, ctypes.byref(new_state)) != 0:
                return None
        return new_state

    def _return_state(self, lib: Any, device_index: int, state: ctypes.c_void_p) -> None:
        keep = False
        with self._pool_lock:
            pool = self._state_pools.setdefault(device_index, [])
            if len(pool) < self._MAX_POOLED_STATES_PER_DEVICE:
                pool.append(state)
                keep = True
        if not keep:
            with torch.cuda.device(device_index):
                lib.nvjpegJpegStateDestroy(state)

    def _handle_and_state(self, device_index: int) -> tuple[Any, ctypes.c_void_p, ctypes.c_void_p] | None:
        resolved = self._ensure_handle(device_index)
        if resolved is None:
            return None
        lib, handle = resolved
        state = self._borrow_state(lib, handle, device_index)
        if state is None:
            return None
        return lib, handle, state

    def decode_jpeg_rgb(self, raw: bytes, device: torch.device) -> torch.Tensor | None:
        if device.type != "cuda" or len(raw) < 4 or raw[:3] != b"\xff\xd8\xff":
            return None
        if _has_adobe_rgb_marker(raw):
            return None
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        resolved = self._handle_and_state(device_index)
        if resolved is None:
            return None
        lib, handle, state = resolved
        buf = ctypes.c_char_p(raw)
        ncomp = ctypes.c_int()
        subsampling = ctypes.c_int()
        widths = (ctypes.c_int * _NVJPEG_MAX_COMPONENT)()
        heights = (ctypes.c_int * _NVJPEG_MAX_COMPONENT)()
        try:
            with torch.cuda.device(device_index):
                if (
                    lib.nvjpegGetImageInfo(
                        handle,
                        buf,
                        ctypes.c_size_t(len(raw)),
                        ctypes.byref(ncomp),
                        ctypes.byref(subsampling),
                        widths,
                        heights,
                    )
                    != 0
                ):
                    return None
                width = int(widths[0])
                height = int(heights[0])
                components = int(ncomp.value)
                if width <= 0 or height <= 0 or components not in (1, 3):
                    return None
                stream_ptr = torch.cuda.current_stream(device_index).cuda_stream
                if components == 1:
                    luma = torch.empty((height, width), dtype=torch.uint8, device=device)
                    dst = _NvJpegImage()
                    dst.channel[0] = luma.data_ptr()
                    dst.pitch[0] = width
                    rc = lib.nvjpegDecode(
                        handle,
                        state,
                        buf,
                        ctypes.c_size_t(len(raw)),
                        _NVJPEG_OUTPUT_Y,
                        ctypes.byref(dst),
                        ctypes.c_void_p(stream_ptr),
                    )
                    if rc != 0:
                        return None
                    return luma.unsqueeze(-1).expand(height, width, 3).contiguous()
                chroma_w = int(widths[1])
                chroma_h = int(heights[1])
                if chroma_w <= 0 or chroma_h <= 0 or chroma_w != int(widths[2]) or chroma_h != int(heights[2]):
                    return None
                luma = torch.empty((height, width), dtype=torch.uint8, device=device)
                chroma_b = torch.empty((chroma_h, chroma_w), dtype=torch.uint8, device=device)
                chroma_r = torch.empty((chroma_h, chroma_w), dtype=torch.uint8, device=device)
                dst = _NvJpegImage()
                dst.channel[0], dst.pitch[0] = luma.data_ptr(), width
                dst.channel[1], dst.pitch[1] = chroma_b.data_ptr(), chroma_w
                dst.channel[2], dst.pitch[2] = chroma_r.data_ptr(), chroma_w
                rc = lib.nvjpegDecode(
                    handle,
                    state,
                    buf,
                    ctypes.c_size_t(len(raw)),
                    _NVJPEG_OUTPUT_YUV,
                    ctypes.byref(dst),
                    ctypes.c_void_p(stream_ptr),
                )
                if rc != 0:
                    return None
                return _yuv_planes_to_rgb(luma, chroma_b, chroma_r)
        finally:
            self._return_state(lib, device_index, state)


_NVJPEG = _NvJpegRuntime()


def _unwrap_image_payload(payload: Any) -> Any:
    if isinstance(payload, dict):
        for key in ("image", "image_url", "url", "path", "data", "bytes"):
            value = payload.get(key)
            if isinstance(value, dict) and "url" in value:
                value = value["url"]
            if value is not None:
                return _unwrap_image_payload(value)
        raise ValueError("image payload dict contains no supported source field")
    return payload


def _decode_rgb_array_fast(raw: bytes) -> np.ndarray | None:
    """Fast C++ JPEG/PNG decode to HWC uint8 RGB via OpenCV/torchvision; returns None on fallback."""
    if len(raw) < 4:
        return None
    is_jpeg = raw[:3] == b"\xff\xd8\xff"
    is_png = raw[:8] == b"\x89PNG\r\n\x1a\n"
    if not (is_jpeg or is_png):
        return None
    if is_png and len(raw) >= 26 and raw[25] not in (2, 0):
        return None
    if _cv2 is not None:
        try:
            flags = _cv2.IMREAD_COLOR | _cv2.IMREAD_IGNORE_ORIENTATION
            bgr = _cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), flags)
            if bgr is not None and bgr.ndim == 3 and bgr.shape[2] == 3:
                return _cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB)
        except Exception:
            pass
    if _tv_decode_image is None or _TVImageReadMode is None:
        return None
    try:
        buf = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        chw = _tv_decode_image(buf, mode=_TVImageReadMode.RGB)
        if chw.ndim == 3 and chw.shape[0] == 3:
            return chw.permute(1, 2, 0).contiguous().numpy()
    except Exception:
        return None
    return None


def load_image_rgb_array(payload: Any) -> np.ndarray:
    """Load an image payload directly as contiguous HWC uint8 RGB NumPy array."""
    payload = _unwrap_image_payload(payload)
    if isinstance(payload, Image.Image):
        rgb = payload if payload.mode == "RGB" else payload.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)
    raw = load_media_bytes(payload, kind="image")
    fast = _decode_rgb_array_fast(raw)
    if fast is not None:
        return fast
    with Image.open(io.BytesIO(raw)) as img:
        rgb = img if img.mode == "RGB" else img.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)


def decode_image_to_device(
    payload: Any,
    device: torch.device | str,
) -> torch.Tensor:
    """Decode an image directly to a contiguous HWC uint8 RGB tensor on ``device``.

    Uses CUDA nvJPEG when available for standard JPEG inputs, falling back cleanly
    to fast CPU decoding plus asynchronous host-to-device transfer.
    """
    target = torch.device(device)
    unwrapped = _unwrap_image_payload(payload)
    if isinstance(unwrapped, Image.Image):
        rgb = unwrapped if unwrapped.mode == "RGB" else unwrapped.convert("RGB")
        cpu_tensor = torch.from_numpy(np.array(rgb, dtype=np.uint8, copy=True))
        if target.type == "cuda":
            return cpu_tensor.pin_memory().to(device=target, non_blocking=True)
        return cpu_tensor.to(device=target)
    raw = load_media_bytes(unwrapped, kind="image")
    nvjpeg_enabled = os.environ.get("OMNI_FLOW_NVJPEG_DECODE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    if target.type == "cuda" and nvjpeg_enabled:
        gpu_rgb = _NVJPEG.decode_jpeg_rgb(raw, target)
        if gpu_rgb is not None:
            return gpu_rgb
    rgb_arr = _decode_rgb_array_fast(raw)
    if rgb_arr is None:
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img if img.mode == "RGB" else img.convert("RGB")
            rgb_arr = np.array(rgb, dtype=np.uint8, copy=True)
    cpu_tensor = torch.from_numpy(np.ascontiguousarray(rgb_arr))
    if target.type == "cuda":
        return cpu_tensor.pin_memory().to(device=target, non_blocking=True)
    return cpu_tensor.to(device=target)


def image_size(payload: Any) -> tuple[int, int]:
    """Return encoded image size as ``(width, height)`` without pixel tensors."""

    if isinstance(payload, str) and is_media_uri(payload):
        raise ValueError("media URI requires native request materialization before image decoding")
    image = load_image(payload)
    return tuple(int(item) for item in image.size)


def load_image(payload: Any) -> Image.Image:
    """Load PIL/bytes/path/URL/data-URI/base64 input as an RGB image."""

    if isinstance(payload, Image.Image):
        return payload if payload.mode == "RGB" else payload.convert("RGB")
    if isinstance(payload, dict):
        for key in ("image", "image_url", "url", "path", "data", "bytes"):
            value = payload.get(key)
            if isinstance(value, dict):
                value = value.get("url")
            if value is not None:
                return load_image(value)
        raise ValueError("image payload dict contains no supported source field")
    raw = load_media_bytes(payload, kind="image")

    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.mode == "RGB":
                image.load()
                return image.copy()
            return image.convert("RGB")
    except Exception as exc:
        raise ValueError("unable to decode image payload") from exc
