"""Offline-only Python VAD numerical reference for migration parity.

No transport, segmentation, history, graph call, MM access or request lifetime
is implemented here. The production realtime service never imports or invokes this oracle.
"""
from __future__ import annotations
import json


class VadCompute:
    def __init__(self, model_type, options):
        # Reuse the actual probability implementation without constructing a
        # second segmentation owner. Model state is private to its worker.
        self.detector = model_type.__new__(model_type)
        self.detector._model = model_type._load_model(options)

    def describe(self):
        return json.dumps({"provider": self.detector.provider_name,
                           "sample_rate": self.detector.sample_rate_hz,
                           "frame_samples": self.detector.frame_samples})

    def compute(self, operation, raw):
        if operation == "probability":
            return json.dumps(self.detector._probability(raw), allow_nan=False)
        if operation == "reset":
            reset = getattr(self.detector._model, "reset_states", None)
            if callable(reset):
                reset()
            return "null"
        raise ValueError(f"unsupported native realtime compute operation {operation!r}")



# Offline numerical/segmentation probes used only by migration tests.
import ctypes
import platform
from dataclasses import dataclass
from typing import Any, Mapping
import numpy as np

@dataclass(frozen=True)
class VadEvent:
    kind: str
    probability: float
    audio: bytes | None = None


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
        from omni_flow.control_flow import native
        self._segmenter = native().VadSegmenter(
            self.sample_rate_hz, self.frame_samples, self.threshold, self.negative_threshold,
            self.min_speech_ms, self.min_silence_ms, self.pre_roll_ms, self.max_segment_ms)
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
        self._segmenter.reset()

    def _probability(self, frame: bytes) -> float:
        import torch

        samples = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
        value = self._model(torch.from_numpy(samples), self.sample_rate_hz)
        if isinstance(value, torch.Tensor):
            value = value.detach().float().reshape(-1)[0].item()
        return min(1.0, max(0.0, float(value)))

    def reset(self):
        reset = getattr(self._model, "reset_states", None)
        if callable(reset):
            reset()
        self._segmenter.reset()

    def _push_frame(self, frame: bytes) -> list[VadEvent]:
        probability = self._probability(frame)
        return [VadEvent(*event) for event in self._segmenter.feed(frame, probability)]

    def push(self, pcm_s16le: bytes) -> list[VadEvent]:
        events = []
        self._segmenter.append(pcm_s16le)
        while (frame := self._segmenter.next_frame()) is not None:
            events.extend(self._push_frame(frame))
        return events

    def current_audio(self) -> bytes:
        return self._segmenter.current_audio()

    def flush(self) -> list[VadEvent]:
        events = []
        frame = self._segmenter.flush_frame()
        if frame is not None:
            events.extend(self._push_frame(frame))
        events.extend(VadEvent(*event) for event in self._segmenter.flush())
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
