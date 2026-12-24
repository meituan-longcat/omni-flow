"""Canonical image/audio discovery, validation, and metadata."""

from __future__ import annotations
import base64
import math
import os
import shutil
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image
from .artifacts import ArtifactStore


class MediaValidationError(RuntimeError):
    pass


MEDIA_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".wav",
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
}


@dataclass(frozen=True)
class MediaFileSnapshot:
    """Cheap identity used to associate an output file with one command attempt."""

    size_bytes: int
    mtime_ns: int
    device: int
    inode: int


@dataclass(frozen=True)
class VideoFrameSample:
    """Exact video frame count plus a bounded, deterministic storyboard."""

    frame_count: int
    # Pairs of zero-based source frame index and an owned NumPy array.  The
    # arrays are copied because some decoder plugins reuse their frame buffer.
    frames: tuple[tuple[int, np.ndarray], ...]


def sample_video_frames(path: Path, *, sample_size: int) -> VideoFrameSample:
    """Fully validate a video while retaining only evenly spaced frames.

    Exact evenly spaced positions depend on the final frame count.  We
    therefore decode twice: the first pass validates every frame and counts
    it; the second pass captures only the selected positions.  Memory remains
    O(sample_size * frame_size), rather than O(total_frames * frame_size).
    """

    if isinstance(sample_size, bool) or not isinstance(sample_size, int):
        raise MediaValidationError("video sample_size must be an integer")
    if sample_size < 1:
        raise MediaValidationError("video sample_size must be at least 1")
    try:
        import imageio.v3 as iio
    except ImportError as error:
        raise MediaValidationError("video validation requires imageio") from error

    source = Path(path)
    frame_count = _scan_video_frames(iio, source)
    if frame_count == 0:
        raise MediaValidationError(f"video has no frames: {source}")
    indexes = _evenly_spaced_frame_indexes(frame_count, sample_size)
    wanted = set(indexes)
    captured: dict[int, np.ndarray] = {}

    try:
        second_count = 0
        for frame_index, frame in enumerate(iio.imiter(source)):
            array = _validated_video_frame(frame, source, frame_index)
            if frame_index in wanted:
                captured[frame_index] = array.copy()
            second_count += 1
    except Exception as error:
        if isinstance(error, MediaValidationError):
            raise
        raise MediaValidationError(
            f"video is not decodable: {source}: {error}"
        ) from error

    if second_count != frame_count:
        raise MediaValidationError(
            "video frame count changed between sampling passes: "
            f"{source}: {frame_count} then {second_count}"
        )
    missing = [index for index in indexes if index not in captured]
    if missing:
        raise MediaValidationError(
            f"video sampling missed frame indexes {missing}: {source}"
        )
    return VideoFrameSample(
        frame_count=frame_count,
        frames=tuple((index, captured[index]) for index in indexes),
    )


def _scan_video_frames(iio: Any, path: Path) -> int:
    count = 0
    try:
        for frame_index, frame in enumerate(iio.imiter(path)):
            _validated_video_frame(frame, path, frame_index)
            count += 1
    except Exception as error:
        if isinstance(error, MediaValidationError):
            raise
        raise MediaValidationError(
            f"video is not decodable: {path}: {error}"
        ) from error
    return count


def _validated_video_frame(frame: Any, path: Path, frame_index: int) -> np.ndarray:
    try:
        array = np.asarray(frame)
    except Exception as error:
        raise MediaValidationError(
            f"video frame {frame_index} is malformed: {path}: {error}"
        ) from error
    if (
        array.ndim not in {2, 3}
        or array.shape[0] < 1
        or array.shape[1] < 1
        or (array.ndim == 3 and array.shape[2] not in {1, 3, 4})
    ):
        raise MediaValidationError(
            f"video frame {frame_index} has invalid shape {array.shape}: {path}"
        )
    return array


def _evenly_spaced_frame_indexes(
    frame_count: int,
    sample_size: int,
) -> tuple[int, ...]:
    count = min(frame_count, sample_size)
    # Keep the former np.linspace/round positions byte-for-byte compatible;
    # this allocates only O(sample_size) scalar values.
    return tuple(
        sorted({round(value) for value in np.linspace(0, frame_count - 1, count)})
    )


def snapshot_media(roots: list[Path]) -> dict[Path, MediaFileSnapshot]:
    """Snapshot regular media files below explicitly allowed roots.

    File contents are deliberately not hashed here: hashing a large stale video
    before every benchmark request would contaminate the performance result.
    An atomic rewrite changes the inode and an in-place rewrite changes mtime or
    size, which is sufficient to identify files produced by the current command.
    """
    snapshot: dict[Path, MediaFileSnapshot] = {}
    for root in roots:
        if not root.exists():
            continue
        resolved_root = root.resolve()
        for source in _files([root], MEDIA_SUFFIXES, exclude_input_fixtures=False):
            # Do not let a generated symlink turn an arbitrary external file
            # into a CI output.  Service and case output roots themselves are
            # already constrained below the run artifact root by the caller.
            if source.is_symlink():
                continue
            try:
                resolved = source.resolve(strict=True)
                resolved.relative_to(resolved_root)
                stat = resolved.stat()
            except (FileNotFoundError, OSError, ValueError):
                # A service may still be atomically replacing a result while
                # the directory is inspected.  The post-command validation
                # will either see the complete replacement or reject it.
                continue
            snapshot[resolved] = MediaFileSnapshot(
                size_bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
                device=stat.st_dev,
                inode=stat.st_ino,
            )
    return snapshot


def changed_media(
    before: dict[Path, MediaFileSnapshot],
    after: dict[Path, MediaFileSnapshot],
) -> dict[Path, str]:
    """Return only media added or modified after a command started."""
    return {
        path: "added" if path not in before else "modified"
        for path, state in after.items()
        if before.get(path) != state
    }


def canonicalize_images(
    store: ArtifactStore, case_dir: Path, sources: list[Path], *, reject_blank=True
):
    records = []
    for index, source in enumerate(_files(sources, {".png", ".jpg", ".jpeg", ".webp"})):
        target = case_dir / "outputs/images" / f"image-{index:03d}.png"
        with Image.open(source) as image:
            image = image.convert("RGB")
            array = np.asarray(image)
            std = float(array.std())
            if reject_blank and std < 1.0:
                raise MediaValidationError(f"blank image: {source}")
            image.save(target, format="PNG")
            record = store.describe(target)
            records.append(
                {
                    **record.__dict__,
                    "width": image.width,
                    "height": image.height,
                    "channels": 3,
                    "pixel_mean": float(array.mean()),
                    "pixel_std": std,
                    **_source_metadata(store, source),
                }
            )
    if not records:
        raise MediaValidationError("no generated image found")
    store.atomic_write_json(
        case_dir / "outputs/images/images.json", {"images": records}
    )
    return records


def canonicalize_audio(
    store: ArtifactStore, case_dir: Path, sources: list[Path], *, min_duration_s=0.1
):
    records = []
    for index, source in enumerate(_files(sources, {".wav"})):
        target = case_dir / "outputs/audio" / f"audio-{index:03d}.wav"
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        with wave.open(str(target), "rb") as wav:
            rate, frames, channels, width = (
                wav.getframerate(),
                wav.getnframes(),
                wav.getnchannels(),
                wav.getsampwidth(),
            )
            duration = frames / rate if rate else 0
            if duration < min_duration_s:
                raise MediaValidationError(f"audio too short: {duration:.3f}s")
            raw = wav.readframes(frames)
        dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
        if dtype is None:
            raise MediaValidationError(f"unsupported sample width: {width}")
        samples = np.frombuffer(raw, dtype=dtype).astype(np.float64)
        rms = float(math.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        if rms == 0:
            raise MediaValidationError("audio is silent")
        record = store.describe(target)
        records.append(
            {
                **record.__dict__,
                "sample_rate": rate,
                "channels": channels,
                "sample_width": width,
                "frames": frames,
                "duration_s": duration,
                "rms": rms,
            }
        )
        records[-1].update(_source_metadata(store, source))
    if not records:
        raise MediaValidationError("no generated audio found")
    store.atomic_write_json(case_dir / "outputs/audio/audio.json", {"audio": records})
    return records


def canonicalize_videos(
    store: ArtifactStore,
    case_dir: Path,
    sources: list[Path],
    *,
    sample_frames: int = 8,
    min_frames: int = 1,
    min_duration_s: float = 0.0,
):
    """Validate videos, copy them canonically, and retain judge-ready frames."""
    try:
        import imageio.v3 as iio
    except ImportError as error:
        raise MediaValidationError("video validation requires imageio") from error
    records = []
    for index, source in enumerate(_files(sources, {".mp4", ".mov", ".mkv", ".webm"})):
        target = (
            case_dir / "outputs/video" / f"video-{index:03d}{source.suffix.lower()}"
        )
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        try:
            metadata = iio.immeta(target)
        except Exception as error:
            raise MediaValidationError(
                f"video is not decodable: {source}: {error}"
            ) from error
        sampled = sample_video_frames(target, sample_size=sample_frames)
        if sampled.frame_count < min_frames:
            raise MediaValidationError(
                f"video has {sampled.frame_count} frames, requires at least {min_frames}: "
                f"{source}"
            )
        frame_records = []
        for frame_index, frame in sampled.frames:
            frame_path = (
                case_dir
                / "outputs/video"
                / f"video-{index:03d}-frame-{frame_index:06d}.png"
            )
            try:
                iio.imwrite(frame_path, frame)
            except Exception as error:
                raise MediaValidationError(
                    f"video frame {frame_index} cannot be saved: {source}: {error}"
                ) from error
            frame_records.append(store.describe(frame_path).__dict__)
        record = store.describe(target)
        raw_fps = metadata.get("fps") or metadata.get("framerate")
        try:
            fps = float(raw_fps) if raw_fps is not None else None
        except (TypeError, ValueError):
            fps = None
        if fps is not None and (not math.isfinite(fps) or fps <= 0):
            fps = None
        duration_s = float(sampled.frame_count / fps) if fps else None
        if min_duration_s > 0 and (duration_s is None or duration_s < min_duration_s):
            raise MediaValidationError(
                f"video duration {duration_s!r}s is below {min_duration_s}s: "
                f"{source}"
            )
        records.append(
            {
                **record.__dict__,
                "frames": sampled.frame_count,
                "width": int(sampled.frames[0][1].shape[1]),
                "height": int(sampled.frames[0][1].shape[0]),
                "fps": fps,
                "duration_s": duration_s,
                "sampled_frames": frame_records,
                **_source_metadata(store, source),
            }
        )
    if not records:
        raise MediaValidationError("no generated video found")
    store.atomic_write_json(case_dir / "outputs/video/videos.json", {"videos": records})
    return records


def discover_media(case_dir: Path, extra_roots: list[Path] | None = None):
    roots = [case_dir / "outputs", *(extra_roots or [])]
    return [root for root in roots if root.exists()]


def materialize_response_media(
    case_dir: Path,
    value: Any,
    *,
    allowed_roots: list[Path],
) -> list[Path]:
    """Materialize media referenced by finish data without escaping run ownership.

    A model response is untrusted input.  Local paths are accepted only when the
    resolved regular file is below one of the caller-provided run-owned roots;
    this prevents a response from turning the media validator or an external
    judge into an arbitrary local-file reader.
    """
    materialized: list[Path] = []
    counters = {"image": 0, "audio": 0}
    # A root may not exist when the response carries no media; resolving it
    # non-strictly still follows any existing parent symlink, while the runner
    # separately constrains every root to its run artifact directory.
    resolved_roots = [root.resolve() for root in allowed_roots]

    def local_media_path(raw: str) -> Path | None:
        if raw.startswith("file://"):
            candidate = Path(raw.removeprefix("file://"))
        elif "://" in raw:
            return None
        else:
            candidate = Path(raw)
        candidates = (
            [candidate]
            if candidate.is_absolute()
            else [root / candidate for root in resolved_roots]
        )
        for unresolved in candidates:
            if unresolved.is_symlink():
                raise MediaValidationError(
                    f"response media path must not be a symlink: {unresolved}"
                )
            try:
                resolved = unresolved.resolve(strict=True)
            except (FileNotFoundError, OSError):
                continue
            if not resolved.is_file() or resolved.suffix.lower() not in MEDIA_SUFFIXES:
                continue
            if not any(_is_relative_to(resolved, root) for root in resolved_roots):
                raise MediaValidationError(
                    f"response media path escapes run-owned roots: {resolved}"
                )
            return resolved
        return None

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            for child in item.values():
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)
        elif isinstance(item, str):
            path = local_media_path(item)
            if path is not None:
                materialized.append(path)
                return
            if item.startswith("data:image/") and "," in item:
                suffix, encoded = item.split(",", 1)
                extension = ".png" if "png" in suffix else ".jpg"
                target = (
                    case_dir
                    / "response"
                    / f"embedded-image-{counters['image']:03d}{extension}"
                )
                counters["image"] += 1
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    target.write_bytes(base64.b64decode(encoded, validate=True))
                except (ValueError, base64.binascii.Error) as error:
                    raise MediaValidationError(
                        "invalid embedded image base64"
                    ) from error
                materialized.append(target)
            elif item.startswith("data:audio/") and "," in item:
                _, encoded = item.split(",", 1)
                target = (
                    case_dir
                    / "response"
                    / f"embedded-audio-{counters['audio']:03d}.wav"
                )
                counters["audio"] += 1
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    target.write_bytes(base64.b64decode(encoded, validate=True))
                except (ValueError, base64.binascii.Error) as error:
                    raise MediaValidationError(
                        "invalid embedded audio base64"
                    ) from error
                materialized.append(target)

    visit(value)
    return materialized


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


_EXCLUDED_FIXTURE_DIRS = frozenset({
    "input",
    "inputs",
    "fixture",
    "fixtures",
    "asset",
    "assets",
})


def _files(
    roots: list[Path],
    suffixes: set[str],
    *,
    exclude_input_fixtures: bool = True,
):
    found: list[Path] = []
    for root in roots:
        if root.is_file():
            if root.suffix.lower() in suffixes and (
                not exclude_input_fixtures or not _is_input_fixture(root)
            ):
                found.append(root)
            continue
        if not root.is_dir():
            continue
        if exclude_input_fixtures and _is_input_fixture(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            if exclude_input_fixtures:
                dirnames[:] = [
                    name
                    for name in dirnames
                    if name.casefold() not in _EXCLUDED_FIXTURE_DIRS
                    and not name.casefold().startswith("warmup-")
                ]
            for filename in filenames:
                _, ext = os.path.splitext(filename)
                if ext.lower() not in suffixes:
                    continue
                candidate = Path(dirpath) / filename
                if candidate.is_file() and (
                    not exclude_input_fixtures or not _is_input_fixture(candidate)
                ):
                    found.append(candidate)
    return sorted(set(found))


def _is_input_fixture(path: Path) -> bool:
    """Keep generated input fixtures out of canonical output and judge sets."""

    excluded_components = {
        "input",
        "inputs",
        "fixture",
        "fixtures",
        "asset",
        "assets",
    }
    return any(
        part.casefold() in excluded_components or part.casefold().startswith("warmup-")
        for part in path.parts
    )


def _source_metadata(store: ArtifactStore, source: Path) -> dict[str, str]:
    """Attach safe measured/warmup provenance without leaking external paths."""

    try:
        relative = source.resolve().relative_to(store.run_root.resolve()).as_posix()
    except ValueError:
        return {"phase": "external"}
    phase = (
        "measured"
        if any(part.casefold().startswith(("request-", "measured-")) for part in Path(relative).parts)
        else "direct"
    )
    return {"source_path": relative, "phase": phase}
