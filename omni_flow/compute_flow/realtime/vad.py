"""Pluggable streaming VAD providers used by realtime entries."""

from __future__ import annotations

import ctypes
import platform
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol

import numpy as np


@dataclass(frozen=True)
class VadEvent:
    kind: str
    probability: float
    audio: bytes | None = None


class StreamingVad(Protocol):
    sample_rate_hz: int
    frame_samples: int

    def push(self, pcm_s16le: bytes) -> list[VadEvent]: ...
    def current_audio(self) -> bytes: ...
    def flush(self) -> list[VadEvent]: ...
    def reset(self) -> None: ...


VadFactory = Callable[[Mapping[str, Any]], StreamingVad]
_VAD_PROVIDERS: dict[str, VadFactory] = {}

# These user-facing presets are shared by every server-VAD realtime model.
# Entries may still override a preset under ``vad.profiles`` when a model has
# a measured need for different segmentation, but the phone default stays
# consistent across models.
SERVER_VAD_PROFILE_OPTIONS: dict[str, dict[str, Any]] = {
    "standard": {},
    "noise_resistant": {
        "threshold": 0.62,
        "negative_threshold": 0.42,
        "min_speech_ms": 192,
        "min_silence_ms": 1120,
    },
}
SERVER_VAD_PROFILE_NAMES = frozenset({"auto", *SERVER_VAD_PROFILE_OPTIONS})


def resolve_server_vad_options(
    config: Mapping[str, Any],
    *,
    client_profile: str = "desktop",
    requested_profile: str = "auto",
) -> tuple[dict[str, Any], str]:
    """Resolve one safe VAD preset without accepting raw client thresholds."""

    client = str(client_profile or "desktop").strip().lower()
    if client not in {"desktop", "mobile"}:
        raise ValueError(f"unsupported realtime client profile {client!r}")
    requested = str(requested_profile or "auto").strip().lower().replace("-", "_")
    if requested not in SERVER_VAD_PROFILE_NAMES:
        raise ValueError(f"unsupported server VAD profile {requested!r}")
    resolved = (
        "noise_resistant" if client == "mobile" else "standard"
    ) if requested == "auto" else requested

    options = dict(config.get("options") or {})
    for key in (
        "threshold",
        "negative_threshold",
        "min_speech_ms",
        "min_silence_ms",
        "pre_roll_ms",
        "max_segment_ms",
        "onnx",
    ):
        if key in config:
            options[key] = config[key]
    options.update(SERVER_VAD_PROFILE_OPTIONS[resolved])
    profiles = config.get("profiles") or {}
    if not isinstance(profiles, Mapping):
        raise TypeError("entry.realtime.vad.profiles must be a mapping")
    override = profiles.get(resolved) or {}
    if not isinstance(override, Mapping):
        raise TypeError(f"entry.realtime.vad.profiles.{resolved} must be a mapping")
    nested = override.get("options", override)
    if not isinstance(nested, Mapping):
        raise TypeError(
            f"entry.realtime.vad.profiles.{resolved}.options must be a mapping"
        )
    options.update(nested)
    return options, resolved


def register_vad_provider(name: str, factory: VadFactory, *, overwrite: bool = False) -> None:
    key = str(name).strip().lower()
    if not key:
        raise ValueError("VAD provider name cannot be empty")
    if key in _VAD_PROVIDERS and not overwrite:
        raise ValueError(f"VAD provider {key!r} is already registered")
    _VAD_PROVIDERS[key] = factory


def create_vad_provider(name: str, options: Mapping[str, Any] | None = None) -> StreamingVad:
    key = str(name).strip().lower()
    factory = _VAD_PROVIDERS.get(key)
    if factory is None:
        raise ValueError(f"unknown server VAD provider {key!r}; available={sorted(_VAD_PROVIDERS)}")
    return factory(dict(options or {}))


class SileroVad:
    """Stateful Silero segmentation accepting arbitrary PCM16 boundaries."""

    provider_name = "silero"
    sample_rate_hz = 16000
    frame_samples = 512

    def __init__(self, options: Mapping[str, Any], *, model: Any = None) -> None:
        self.threshold = float(options.get("threshold", 0.5))
        self.negative_threshold = float(options.get("negative_threshold", max(0.0, self.threshold - 0.15)))
        self.min_speech_ms = int(options.get("min_speech_ms", 96))
        self.min_silence_ms = int(options.get("min_silence_ms", 640))
        self.pre_roll_ms = int(options.get("pre_roll_ms", 320))
        self.max_segment_ms = int(options.get("max_segment_ms", 20000))
        if not 0.0 <= self.negative_threshold <= self.threshold <= 1.0:
            raise ValueError("Silero VAD thresholds must satisfy 0 <= negative <= threshold <= 1")
        if min(self.min_speech_ms, self.min_silence_ms, self.max_segment_ms) <= 0:
            raise ValueError("Silero VAD durations must be positive")
        self._model = model or self._load_model(options)
        self._frame_bytes = self.frame_samples * 2
        self._frame_ms = self.frame_samples * 1000.0 / self.sample_rate_hz
        self._pre_roll: deque[bytes] = deque(
            maxlen=max(1, int(np.ceil(self.pre_roll_ms / self._frame_ms)))
        )
        self.reset()

    @staticmethod
    def _load_model(options: Mapping[str, Any]) -> Any:
        try:
            from silero_vad import load_silero_vad
        except ImportError as exc:
            raise RuntimeError("server VAD provider 'silero' requires the silero-vad package") from exc
        return load_silero_vad(onnx=bool(options.get("onnx", True)))

    def reset(self) -> None:
        reset = getattr(self._model, "reset_states", None)
        if callable(reset):
            reset()
        self._pending = bytearray()
        self._pre_roll.clear()
        self._utterance = bytearray()
        self._speaking = False
        self._candidate_ms = 0.0
        self._silence_ms = 0.0

    def _probability(self, frame: bytes) -> float:
        import torch

        samples = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
        value = self._model(torch.from_numpy(samples), self.sample_rate_hz)
        if isinstance(value, torch.Tensor):
            value = value.detach().float().reshape(-1)[0].item()
        return min(1.0, max(0.0, float(value)))

    def _finish(self, probability: float) -> VadEvent:
        audio = bytes(self._utterance)
        self._utterance.clear()
        self._pre_roll.clear()
        self._speaking = False
        self._candidate_ms = 0.0
        self._silence_ms = 0.0
        return VadEvent("speech_stopped", probability, audio)

    def _push_frame(self, frame: bytes) -> list[VadEvent]:
        probability = self._probability(frame)
        events: list[VadEvent] = []
        if not self._speaking:
            self._pre_roll.append(frame)
            if probability >= self.threshold:
                self._candidate_ms += self._frame_ms
                if self._candidate_ms >= self.min_speech_ms:
                    self._speaking = True
                    self._utterance.extend(b"".join(self._pre_roll))
                    self._pre_roll.clear()
                    events.append(VadEvent("speech_started", probability))
            else:
                self._candidate_ms = 0.0
            return events
        self._utterance.extend(frame)
        self._silence_ms = self._silence_ms + self._frame_ms if probability < self.negative_threshold else 0.0
        duration_ms = len(self._utterance) / 2 * 1000.0 / self.sample_rate_hz
        if self._silence_ms >= self.min_silence_ms or duration_ms >= self.max_segment_ms:
            events.append(self._finish(probability))
        return events

    def push(self, pcm_s16le: bytes) -> list[VadEvent]:
        if len(pcm_s16le) % 2:
            raise ValueError("pcm_s16le payload must contain complete int16 samples")
        self._pending.extend(pcm_s16le)
        events: list[VadEvent] = []
        while len(self._pending) >= self._frame_bytes:
            frame = bytes(self._pending[: self._frame_bytes])
            del self._pending[: self._frame_bytes]
            events.extend(self._push_frame(frame))
        return events

    def current_audio(self) -> bytes:
        """Return a non-destructive snapshot of the active speech segment."""

        if not self._speaking:
            return b""
        return bytes(self._utterance) + bytes(self._pending)

    def flush(self) -> list[VadEvent]:
        events: list[VadEvent] = []
        if self._pending:
            padded = bytes(self._pending) + bytes(self._frame_bytes - len(self._pending))
            self._pending.clear()
            events.extend(self._push_frame(padded))
        if self._speaking and self._utterance:
            events.append(self._finish(0.0))
        return events


class TenVad(SileroVad):
    """TEN VAD probabilities with the shared segmentation state machine.

    TEN owns only frame inference here. Hysteresis, pre-roll, maximum turn
    length, flush, and reset remain identical across providers so changing the
    detector cannot silently change the realtime protocol contract.
    """

    provider_name = "ten_vad"
    frame_samples = 256

    @staticmethod
    def _load_model(options: Mapping[str, Any]) -> Any:
        if platform.system() == "Linux" and platform.machine() == "x86_64":
            try:
                ctypes.CDLL("libc++.so.1")
            except OSError as exc:
                # Check before constructing the upstream wrapper: older TEN
                # wheels leave a partially initialized object whose __del__
                # logs a second exception when libc++ is absent.
                raise OSError(
                    "TEN VAD on Linux x64 requires the libc++.so.1 runtime"
                ) from exc
        try:
            from ten_vad import TenVad as TenVadModel
        except ImportError as exc:
            raise RuntimeError(
                "server VAD provider 'ten_vad' requires TEN-framework/ten-vad"
            ) from exc
        threshold = float(options.get("threshold", 0.5))
        try:
            return TenVadModel(TenVad.frame_samples, threshold)
        except TypeError:
            return TenVadModel(
                hop_size=TenVad.frame_samples, threshold=threshold
            )

    def _probability(self, frame: bytes) -> float:
        samples = np.frombuffer(frame, dtype="<i2")
        result = self._model.process(samples)
        if isinstance(result, (tuple, list)) and result:
            # TEN's Python API returns (probability, speech_flag).
            result = result[0]
        elif hasattr(result, "getProbability"):
            result = result.getProbability()
        elif hasattr(result, "probability"):
            result = result.probability
        return min(1.0, max(0.0, float(result)))


def _create_auto_vad(options: Mapping[str, Any]) -> StreamingVad:
    """Prefer TEN VAD when its platform binding is present, else Silero v6."""

    try:
        return TenVad(options)
    except (ImportError, OSError, RuntimeError):
        return SileroVad(options)


register_vad_provider("silero", lambda options: SileroVad(options))
register_vad_provider("ten_vad", lambda options: TenVad(options))
register_vad_provider("ten-vad", lambda options: TenVad(options))
register_vad_provider("auto", _create_auto_vad)

__all__ = [
    "SERVER_VAD_PROFILE_NAMES",
    "SERVER_VAD_PROFILE_OPTIONS",
    "SileroVad",
    "StreamingVad",
    "TenVad",
    "VadEvent",
    "create_vad_provider",
    "register_vad_provider",
    "resolve_server_vad_options",
]
