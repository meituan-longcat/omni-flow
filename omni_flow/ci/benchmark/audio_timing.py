"""Client-observed PCM timing, independent of streaming protocol."""

from __future__ import annotations

import math

from omni_flow.ci.benchmark.command_stress import percentile


class AudioChunkTiming:
    """Record valid, nonempty PCM; simulate immediate playback without prebuffer.

    Callers validate the wire format and supply sample *frames*, not bytes or
    interleaved channel samples. Times are milliseconds relative to one request
    origin. This measures transport delivery, not model-token generation time.
    """

    def __init__(self) -> None:
        self.chunks: list[dict] = []
        self._playback_end: float | None = None

    def record(self, received_at_ms: float, sample_frames: int, sample_rate: int) -> None:
        if not math.isfinite(received_at_ms) or received_at_ms < 0:
            raise ValueError("audio arrival time must be finite and non-negative")
        if sample_frames <= 0 or sample_rate <= 0:
            raise ValueError("audio timing requires nonempty PCM and a positive sample rate")
        gap = received_at_ms - self.chunks[-1]["received_at_ms"] if self.chunks else None
        if gap is not None and gap < 0:
            raise ValueError("audio arrival times must be monotonic")
        duration = sample_frames * 1000 / sample_rate
        stall = max(0.0, received_at_ms - self._playback_end) if self._playback_end is not None else 0.0
        self._playback_end = max(received_at_ms, self._playback_end or received_at_ms) + duration
        self.chunks.append({
            "index": len(self.chunks), "received_at_ms": received_at_ms,
            "interval_ms": gap, "sample_frames": sample_frames,
            "sample_rate": sample_rate, "duration_ms": duration,
            "playback_stall_ms": stall,
        })

    def summary(self) -> dict:
        intervals = [row["interval_ms"] for row in self.chunks[1:]]
        stalls = [row["playback_stall_ms"] for row in self.chunks if row["playback_stall_ms"] > 0]
        mean = sum(intervals) / len(intervals) if intervals else None
        p95 = percentile(intervals, 0.95) if intervals else None
        p99 = percentile(intervals, 0.99) if intervals else None
        maximum = max(intervals) if intervals else None
        return {
            "audio_ttft_ms": self.chunks[0]["received_at_ms"] if self.chunks else None,
            # Keep the existing OpenAI collector keys compatible. Explicit
            # request_* aliases prevent confusing these with pooled block data.
            "audio_tpot_ms": mean,
            "audio_gap_p95_ms": p95, "audio_gap_p99_ms": p99,
            "audio_gap_max_ms": maximum,
            "audio_request_mean_gap_ms": mean,
            "audio_request_gap_p95_ms": p95,
            "audio_request_gap_p99_ms": p99,
            "audio_request_gap_max_ms": maximum,
            "audio_first_gap_ms": intervals[0] if intervals else None,
            "audio_interval_count": len(intervals),
            "audio_interval_total_ms": sum(intervals),
            "tpot_unit": "received_audio_chunk",
            "quantile_scope": "within_request_nonempty_pcm_intervals",
            "playback_policy": "immediate_first_chunk_no_extra_prebuffer",
            "chunk_count": len(self.chunks),
            "audio_duration_ms": sum(row["duration_ms"] for row in self.chunks),
            "playback_stall_count": len(stalls),
            "playback_stall_total_ms": sum(stalls),
            "playback_stall_max_ms": max(stalls, default=0.0),
            "chunks": list(self.chunks),
        }
