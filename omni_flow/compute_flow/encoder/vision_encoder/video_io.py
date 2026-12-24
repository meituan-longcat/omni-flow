"""Video-frame decoding shared by vision encoder hooks."""

from __future__ import annotations

import asyncio
import binascii
from contextlib import contextmanager
import tempfile
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
import urllib.request
from urllib.parse import unquote, urlsplit

from omni_flow.compute_flow.encoder.media_io import b64decode_bytes
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.data_flow.client.media import is_media_uri


@contextmanager
def _decoder_file(source):
    """Numerical decoder scratch only; this helper has no MM capability."""
    if is_media_uri(source):
        raise ValueError("media URI requires native request materialization before video decoding")
    if isinstance(source, (bytes, bytearray, memoryview)):
        with tempfile.NamedTemporaryFile() as temporary:
            temporary.write(source)
            temporary.flush()
            yield temporary.name
    else:
        yield source


_VIDEO_SOURCE_FIELDS = ("video", "video_url", "url", "path", "data", "bytes")
_MEDIA_SAMPLING_OPTION_ALIASES = {
    "min_pixels": "min_pixels",
    "max_pixels": "max_pixels",
    "resized_height": "resized_height",
    "resized_width": "resized_width",
    "fps": "fps",
    "nframes": "nframes",
    "num_frames": "nframes",
    "min_frames": "min_frames",
    "max_frames": "max_frames",
    "total_pixels": "total_pixels",
}
_QWEN_MEDIA_OPTION_ALIASES = _MEDIA_SAMPLING_OPTION_ALIASES


def _mapping_source(payload: Mapping[str, Any]) -> Any:
    for name in _VIDEO_SOURCE_FIELDS:
        value = payload.get(name)
        if value is not None:
            return value
    raise ValueError("video payload dict contains no supported source field")


def normalize_media_sampling_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize standard image/video spatial and temporal sampling options."""

    normalized: dict[str, Any] = {}
    for key, normalized_key in _MEDIA_SAMPLING_OPTION_ALIASES.items():
        value = options.get(key)
        if isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
        if value is None:
            continue
        previous = normalized.get(normalized_key)
        if previous is not None and previous != value:
            raise ValueError(
                f"conflicting values for {normalized_key}: "
                f"{previous!r} and {value!r}"
            )
        normalized[normalized_key] = value
    return normalized


qwen_media_options = normalize_media_sampling_options


def extract_video_source_and_options(
    payload: Any, options: Mapping[str, Any]
) -> tuple[Any, dict[str, Any]]:
    """Resolve nested source options before callers apply sampling defaults."""
    normalized = normalize_media_sampling_options(options)
    while isinstance(payload, Mapping):
        normalized.update(normalize_media_sampling_options(payload))
        payload = _mapping_source(payload)
    return payload, normalized


qwen_video_source_and_options = extract_video_source_and_options


@dataclass(frozen=True)
class VideoSamplingPreprocessor:
    """Bounded video decoder and spatial/temporal frame sampler for vision encoders."""

    decoder_type: Any
    preprocess: Any
    backend: str

    @classmethod
    def create(cls) -> "VideoSamplingPreprocessor":
        from sglang.srt.multimodal.processors.qwen_vl import preprocess_video
        from sglang.srt.utils.video_decoder import _BACKEND, VideoDecoderWrapper

        return cls(VideoDecoderWrapper, preprocess_video, _BACKEND)

    def decode(self, source: Any, options: Mapping[str, Any]):
        if isinstance(source, str) and source[:5].lower() == "data:":
            source = _data_uri_bytes(source)
        if isinstance(source, str) and is_media_uri(source):
            raise ValueError("media URI requires native request materialization before video decoding")
        # File-backed decoders need a seekable source. Passing an inline URI
        # through FFmpeg's data protocol can fail while indexing large clips.
        with (
            _decoder_file(source) as filename,
            self.decoder_type(filename, device="cpu") as decoder,
        ):
            # SGLang declares this helper async to fit its server pipeline, but
            # its decode/sample/resize implementation is synchronous CPU work.
            return asyncio.run(
                self.preprocess(decoder, video_config=dict(options))
            )

    def process(
        self,
        processor: Any,
        payload: Any,
        options: Mapping[str, Any],
        *,
        device: Any = None,
    ) -> Mapping[str, Any]:
        """Decode once, then preserve source timing in the multimodal processor."""

        source, video_options = extract_video_source_and_options(payload, options)
        video, metadata = self.decode(source, video_options)
        duration = float(metadata["duration"])
        if not math.isfinite(duration) or duration <= 0 or len(video) == 0:
            raise ValueError("decoded video must have positive duration and frame count")
        processor_args = dict(
            text=[getattr(processor, "video_token", "<|video_pad|>")],
            videos=[video],
            video_metadata=[metadata],
            do_sample_frames=False,
            # Some processors derive temporal positions from fps rather than
            # video_metadata. Use the decoded cadence after sampling/capping;
            # source timestamps remain available without sampling a second time.
            fps=len(video) / duration,
            return_tensors="pt",
        )
        if device is not None:
            processor_args["device"] = device
        return processor(**processor_args)


SGLangQwenVideoPreprocessor = VideoSamplingPreprocessor


def _data_uri_bytes(source: str) -> bytes:
    header, separator, encoded = source.partition(",")
    if not separator:
        raise ValueError("inline video data URI is missing its payload")
    fields = header[5:].split(";")
    mime_type = fields[0].lower()
    parameters = {field.lower() for field in fields[1:]}
    if not mime_type.startswith("video/") or len(mime_type) == len("video/"):
        raise ValueError("inline video data URI must use a video MIME type")
    if "base64" not in parameters:
        raise ValueError("inline video data URI must use base64 encoding")
    try:
        raw = b64decode_bytes(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("inline video data URI contains invalid base64") from exc
    if not raw:
        raise ValueError("video payload is empty")
    return raw


def _file_uri_path(source: str) -> Path:
    parsed = urlsplit(source)
    if parsed.scheme.lower() != "file":
        raise ValueError("video URI must use the file scheme")
    if parsed.netloc not in {"", "localhost"}:
        raise ValueError("video file URI must refer to the local host")
    if parsed.query or parsed.fragment:
        raise ValueError("video file URI must not contain a query or fragment")
    return Path(unquote(parsed.path)).expanduser()


def _checked_local_path(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"video file not found: {path}")
    return str(path.resolve())


def _uniform_sample_indices(
    total_frames: int,
    *,
    source_fps: float | None,
    target_fps: float | None,
    max_frames: int | None,
    min_frames: int,
    frame_factor: int,
) -> list[int]:
    """Mirror Qwen's uniform fps sampling while bounding decoded output."""

    if total_frames <= 0:
        return []
    if target_fps is not None and target_fps <= 0:
        raise ValueError(f"fps must be positive, got {target_fps}")
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be positive, got {max_frames}")
    if min_frames <= 0:
        raise ValueError(f"min_frames must be positive, got {min_frames}")
    desired = float(total_frames)
    if target_fps is not None and source_fps is not None and source_fps > 0:
        desired = total_frames / source_fps * target_fps
    bounded_max = total_frames if max_frames is None else min(total_frames, max_frames)
    count = min(max(desired, min_frames), bounded_max, total_frames)
    factor = max(int(frame_factor), 1)
    count = int(count) // factor * factor
    if count <= 0:
        # A hard cap smaller than the model's frame factor cannot satisfy both
        # constraints. Preserve the caller's cap; downstream padding can
        # handle the short clip, while decoding extra frames cannot.
        count = bounded_max
    if count == 1:
        return [0]
    # Qwen's reference processor uses ``linspace(0, total_frames - 1)`` so
    # both temporal endpoints are represented.  The former ``i*N/count``
    # formulation systematically omitted the final frames of every clip.
    return [
        int(index * (total_frames - 1) / (count - 1))
        for index in range(count)
    ]


def _decode_with_pyav(
    source: Any,
    *,
    fps: float | None = None,
    max_frames: int | None = None,
    min_frames: int = 4,
    frame_factor: int = 2,
) -> list[Any]:
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("video decoding requires PyAV (`pip install av`)") from exc

    try:
        with av.open(source) as container:
            stream = container.streams.video[0]
            source_fps = None
            if stream.average_rate is not None:
                source_fps = float(stream.average_rate)
            total_frames = int(stream.frames or 0)
            selected = None
            if total_frames > 0 and (fps is not None or max_frames is not None):
                selected = set(
                    _uniform_sample_indices(
                        total_frames,
                        source_fps=source_fps,
                        target_fps=fps,
                        max_frames=max_frames,
                        min_frames=min_frames,
                        frame_factor=frame_factor,
                    )
                )
            frames = [
                frame.to_image()
                for index, frame in enumerate(container.decode(video=0))
                if selected is None or index in selected
            ]
    except Exception as exc:
        raise ValueError("unable to decode video payload with PyAV") from exc
    if not frames:
        raise ValueError("video contains no decodable frames")
    if selected is None and (fps is not None or max_frames is not None):
        indexes = _uniform_sample_indices(
            len(frames),
            source_fps=source_fps,
            target_fps=fps,
            max_frames=max_frames,
            min_frames=min_frames,
            frame_factor=frame_factor,
        )
        frames = [frames[index] for index in indexes]
    return frames


def load_video_frames(
    payload: Any,
    *,
    fps: float | None = None,
    max_frames: int | None = None,
    min_frames: int = 4,
    frame_factor: int = 2,
) -> list[Any]:
    """Return processor-compatible frames for a supported video payload.

    Encoded input may be supplied as bytes, a strict base64 ``data:video``
    URI, a local path/``file://`` URI, an HTTP(S) URL, an OmniFlow media URI,
    or a mapping containing one of the conventional video source fields.
    Existing frame lists are normalized through the shared image loader so
    callers can use one function for both encoded and already-decoded inputs.
    """

    if fps is not None and fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be positive, got {max_frames}")
    if min_frames <= 0:
        raise ValueError(f"min_frames must be positive, got {min_frames}")

    if isinstance(payload, Mapping):
        return load_video_frames(
            _mapping_source(payload),
            fps=fps,
            max_frames=max_frames,
            min_frames=min_frames,
            frame_factor=frame_factor,
        )
    if isinstance(payload, (list, tuple)):
        if not payload:
            raise ValueError("video frame list is empty")
        frames = [load_image(frame) for frame in payload]
        if max_frames is not None and len(frames) > max_frames:
            indexes = _uniform_sample_indices(
                len(frames),
                source_fps=None,
                target_fps=None,
                max_frames=max_frames,
                min_frames=min_frames,
                frame_factor=frame_factor,
            )
            frames = [frames[index] for index in indexes]
        return frames
    if isinstance(payload, (bytes, bytearray, memoryview)):
        raw = bytes(payload)
        if not raw:
            raise ValueError("video payload is empty")
        return _decode_with_pyav(
            io.BytesIO(raw),
            fps=fps,
            max_frames=max_frames,
            min_frames=min_frames,
            frame_factor=frame_factor,
        )
    if not isinstance(payload, str):
        raise TypeError(f"unsupported video payload type: {type(payload)!r}")

    source = payload if is_media_uri(payload) else payload.strip()
    if not source:
        raise ValueError("video payload is empty")
    if is_media_uri(source):
        raise ValueError("media URI requires native request materialization before video decoding")
    if source.lower().startswith("data:"):
        return _decode_with_pyav(
            io.BytesIO(_data_uri_bytes(source)),
            fps=fps,
            max_frames=max_frames,
            min_frames=min_frames,
            frame_factor=frame_factor,
        )
    if source.lower().startswith(("http://", "https://")):
        try:
            with urllib.request.urlopen(source, timeout=30) as response:
                raw = response.read()
        except Exception as exc:
            raise ValueError("unable to download video payload") from exc
        if not raw:
            raise ValueError("video payload is empty")
        return _decode_with_pyav(
            io.BytesIO(raw),
            fps=fps,
            max_frames=max_frames,
            min_frames=min_frames,
            frame_factor=frame_factor,
        )
    if source.lower().startswith("file:"):
        return _decode_with_pyav(
            _checked_local_path(_file_uri_path(source)),
            fps=fps,
            max_frames=max_frames,
            min_frames=min_frames,
            frame_factor=frame_factor,
        )
    return _decode_with_pyav(
        _checked_local_path(Path(source).expanduser()),
        fps=fps,
        max_frames=max_frames,
        min_frames=min_frames,
        frame_factor=frame_factor,
    )


__all__ = [
    "SGLangQwenVideoPreprocessor",
    "load_video_frames",
    "qwen_media_options",
]
