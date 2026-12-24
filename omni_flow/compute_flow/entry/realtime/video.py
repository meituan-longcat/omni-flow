"""Startup video-policy validation and a thin native JPEG transport adapter.

Runtime sampling belongs to the Rust deployed media frontend. The OpenCV
reference is available only in deploy/realtime_media/tools/reference_video.py.
"""


def decode_base64_jpeg(value: object, *, max_bytes: int = 4 * 1024 * 1024) -> bytes:
    from omni_flow.control_flow import native
    return native().decode_base64_jpeg(value, max_bytes=int(max_bytes))


def require_native_sampler(name: str) -> None:
    if name.strip().lower() != "sampled_frames":
        raise TypeError("custom video sampler requires an explicit native policy binding")


__all__ = ["decode_base64_jpeg", "require_native_sampler"]
