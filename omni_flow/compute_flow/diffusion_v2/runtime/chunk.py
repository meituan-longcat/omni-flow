# SPDX-License-Identifier: Apache-2.0
"""Generic semantic-chunk diffusion session state machine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from threading import RLock
from collections.abc import Callable
from typing import Any, Mapping

from ..identity import FrozenParams, RequestGeneration, stable_digest


class SemanticChunkError(RuntimeError):
    """Raised when chunk ordering, visibility or commit becomes ambiguous."""


class ChunkPhase(str, Enum):
    READY = "ready"
    DENOISING = "denoising"
    FINALIZING = "finalizing"
    COMMITTING = "committing"
    COMMITTED = "committed"
    ABORTED = "aborted"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class SemanticChunkProfile:
    profile_id: str
    chunk_tokens: int
    max_chunks: int
    window_chunks: int | None = None
    sink_chunks: int = 0
    internal_bidirectional: bool = True
    causal_history: bool = True
    publish_prefix_kv: bool = True
    cache_dit_cross_chunk: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.profile_id, str) or not self.profile_id:
            raise SemanticChunkError("chunk profile_id must be non-empty")
        for name in ("chunk_tokens", "max_chunks"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise SemanticChunkError(f"{name} must be positive")
        if self.window_chunks is not None and (
            isinstance(self.window_chunks, bool)
            or not isinstance(self.window_chunks, int)
            or self.window_chunks <= 0
        ):
            raise SemanticChunkError("window_chunks must be positive")
        if self.sink_chunks < 0:
            raise SemanticChunkError("sink_chunks cannot be negative")
        if self.window_chunks is not None and self.sink_chunks > self.window_chunks:
            raise SemanticChunkError("sink_chunks cannot exceed window_chunks")
        if not self.internal_bidirectional or not self.causal_history:
            raise SemanticChunkError(
                "semantic diffusion chunks require bidirectional current tokens "
                "and causal inter-chunk history"
            )


@dataclass(frozen=True, slots=True)
class ChunkAttentionLayout:
    """Attention/admission contract for one chunk's extend forward."""

    chunk_index: int
    retained_chunks: tuple[int, ...]
    retained_token_counts: tuple[int, ...]
    current_tokens: int
    current_bidirectional: bool = True
    prefix_causal: bool = True

    @property
    def prefix_tokens(self) -> int:
        return sum(self.retained_token_counts)

    @property
    def visible_tokens(self) -> int:
        return self.prefix_tokens + self.current_tokens

    @property
    def admission_tokens(self) -> int:
        """Only current/extend tokens count toward max_total_tokens."""

        return self.current_tokens

    @property
    def attention_work(self) -> int:
        return self.current_tokens * self.visible_tokens


@dataclass(frozen=True, slots=True)
class ChunkExecution:
    session_generation: RequestGeneration
    generation: int
    layout: ChunkAttentionLayout
    prefix_refs: tuple[Any, ...]
    carry: FrozenParams
    cache_dit_state: Any | None = None

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/semantic-chunk-execution",
            self.session_generation,
            self.generation,
            self.layout,
            tuple(getattr(value, "digest", repr(value)) for value in self.prefix_refs),
            self.carry,
        )


@dataclass(frozen=True, slots=True)
class CommittedChunk:
    chunk_index: int
    generation: int
    token_count: int
    prefix_ref: Any | None
    output: Any
    carry: FrozenParams = field(default_factory=FrozenParams)
    cache_dit_state: Any | None = None


@dataclass(frozen=True, slots=True)
class SemanticChunkCommit:
    """Adapter result used by the generic semantic-chunk executor."""

    output: Any
    prefix_ref: Any | None = None
    carry: Mapping[str, object] | FrozenParams = field(default_factory=FrozenParams)
    cache_dit_state: Any | None = None


class SemanticChunkSession:
    """Rank-independent ordering and two-phase chunk publication.

    The model adapter performs denoise and canonical KV publication. The
    session owns ordering, rolling visibility, carry state, abort behavior and
    exactly-once resolution. A failed commit never advances ``next_chunk``.
    """

    def __init__(
        self,
        request_generation: RequestGeneration,
        profile: SemanticChunkProfile,
    ) -> None:
        if not isinstance(request_generation, RequestGeneration):
            raise SemanticChunkError("chunk session requires RequestGeneration")
        if not isinstance(profile, SemanticChunkProfile):
            raise SemanticChunkError("chunk session requires SemanticChunkProfile")
        self.request_generation = request_generation
        self.profile = profile
        self.phase = ChunkPhase.READY
        self.next_chunk = 0
        self.generation = 0
        self._committed: list[CommittedChunk] = []
        self._active: ChunkExecution | None = None
        self._pending: (
            tuple[ChunkExecution, Any, Any | None, FrozenParams, Any | None] | None
        ) = None
        self._lock = RLock()

    @property
    def committed(self) -> tuple[CommittedChunk, ...]:
        with self._lock:
            return tuple(self._committed)

    @property
    def active(self) -> ChunkExecution | None:
        with self._lock:
            return self._active

    def _retained(self) -> tuple[CommittedChunk, ...]:
        values = tuple(self._committed)
        window = self.profile.window_chunks
        if window is None or len(values) <= window:
            return values
        sinks = values[: self.profile.sink_chunks]
        tail_count = window - len(sinks)
        tail = values[-tail_count:] if tail_count else ()
        return sinks + tuple(item for item in tail if item not in sinks)

    def begin_chunk(self, *, current_tokens: int | None = None) -> ChunkExecution:
        with self._lock:
            if self.phase not in {ChunkPhase.READY, ChunkPhase.COMMITTED}:
                raise SemanticChunkError(f"cannot begin chunk from {self.phase.value}")
            if self.next_chunk >= self.profile.max_chunks:
                raise SemanticChunkError("semantic chunk session reached max_chunks")
            tokens = (
                self.profile.chunk_tokens if current_tokens is None else current_tokens
            )
            if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
                raise SemanticChunkError("current_tokens must be positive")
            retained = self._retained()
            previous = self._committed[-1] if self._committed else None
            execution = ChunkExecution(
                self.request_generation,
                self.generation,
                ChunkAttentionLayout(
                    self.next_chunk,
                    tuple(item.chunk_index for item in retained),
                    tuple(item.token_count for item in retained),
                    tokens,
                ),
                tuple(
                    item.prefix_ref for item in retained if item.prefix_ref is not None
                ),
                FrozenParams() if previous is None else previous.carry,
                (
                    previous.cache_dit_state
                    if previous is not None and self.profile.cache_dit_cross_chunk
                    else None
                ),
            )
            self._active = execution
            self.phase = ChunkPhase.DENOISING
            return execution

    def finish_denoise(self, execution: ChunkExecution) -> None:
        with self._lock:
            if self.phase is not ChunkPhase.DENOISING or execution is not self._active:
                raise SemanticChunkError(
                    "denoise completion does not match active chunk"
                )
            self.phase = ChunkPhase.FINALIZING

    def begin_commit(
        self,
        execution: ChunkExecution,
        *,
        output: Any,
        prefix_ref: Any | None = None,
        carry: Mapping[str, object] | FrozenParams | None = None,
        cache_dit_state: Any | None = None,
    ) -> str:
        with self._lock:
            if self.phase is not ChunkPhase.FINALIZING or execution is not self._active:
                raise SemanticChunkError("commit does not match finalized chunk")
            if self.profile.publish_prefix_kv and prefix_ref is None:
                raise SemanticChunkError(
                    "chunk profile requires a published prefix_ref"
                )
            frozen = (
                carry if isinstance(carry, FrozenParams) else FrozenParams(carry or {})
            )
            self._pending = (execution, output, prefix_ref, frozen, cache_dit_state)
            self.phase = ChunkPhase.COMMITTING
            return stable_digest(
                "diffusion-v2/semantic-chunk-commit",
                execution.digest,
                getattr(prefix_ref, "digest", repr(prefix_ref)),
                frozen,
            )

    def resolve_commit(
        self, *, succeeded: bool, completion_unknown: bool = False
    ) -> CommittedChunk | None:
        with self._lock:
            if self.phase is not ChunkPhase.COMMITTING or self._pending is None:
                raise SemanticChunkError("no semantic chunk commit is pending")
            execution, output, prefix_ref, carry, cache_state = self._pending
            self._pending = None
            self._active = None
            if completion_unknown:
                self.phase = ChunkPhase.ABORTED
                raise SemanticChunkError("chunk commit completion is unknown")
            if not succeeded:
                self.phase = ChunkPhase.ABORTED
                return None
            committed = CommittedChunk(
                execution.layout.chunk_index,
                execution.generation,
                execution.layout.current_tokens,
                prefix_ref,
                output,
                carry,
                cache_state,
            )
            self._committed.append(committed)
            self.next_chunk += 1
            self.generation += 1
            self.phase = ChunkPhase.COMMITTED
            return committed

    def abort(self) -> None:
        with self._lock:
            if self.phase is ChunkPhase.CLOSED:
                return
            if self.phase is ChunkPhase.COMMITTING:
                raise SemanticChunkError("cannot locally abort an in-flight commit")
            self._active = None
            self._pending = None
            self.phase = ChunkPhase.ABORTED

    def close(self) -> None:
        with self._lock:
            if self.phase in {
                ChunkPhase.DENOISING,
                ChunkPhase.FINALIZING,
                ChunkPhase.COMMITTING,
            }:
                raise SemanticChunkError(
                    "cannot close a chunk session with in-flight work"
                )
            self.phase = ChunkPhase.CLOSED


def execute_semantic_chunks(
    session: SemanticChunkSession,
    *,
    current_tokens: Callable[[int], int],
    denoise: Callable[[ChunkExecution], Any],
    finalize: Callable[[ChunkExecution, Any], SemanticChunkCommit],
    on_commit: Callable[[CommittedChunk], None] | None = None,
) -> tuple[CommittedChunk, ...]:
    """Execute a complete chunk session while adapters supply model leaves.

    Ordering, two-phase publication, abort-on-unknown and current/extend token
    accounting stay common.  Model adapters provide only token planning,
    bidirectional denoise and their causal carry/prefix materialization.
    """

    if not isinstance(session, SemanticChunkSession):
        raise SemanticChunkError("semantic chunk executor requires a session")
    for callback, name in (
        (current_tokens, "current_tokens"),
        (denoise, "denoise"),
        (finalize, "finalize"),
    ):
        if not callable(callback):
            raise SemanticChunkError(f"semantic chunk {name} callback is required")
    try:
        while session.next_chunk < session.profile.max_chunks:
            execution = session.begin_chunk(
                current_tokens=current_tokens(session.next_chunk)
            )
            output = denoise(execution)
            session.finish_denoise(execution)
            commit = finalize(execution, output)
            if not isinstance(commit, SemanticChunkCommit):
                raise SemanticChunkError(
                    "semantic chunk finalize callback must return SemanticChunkCommit"
                )
            session.begin_commit(
                execution,
                output=commit.output,
                prefix_ref=commit.prefix_ref,
                carry=commit.carry,
                cache_dit_state=commit.cache_dit_state,
            )
            committed = session.resolve_commit(succeeded=True)
            assert committed is not None
            if on_commit is not None:
                on_commit(committed)
    except BaseException:
        if session.phase is not ChunkPhase.CLOSED:
            session.abort()
        raise
    session.close()
    return session.committed


__all__ = (
    "ChunkAttentionLayout",
    "ChunkExecution",
    "ChunkPhase",
    "CommittedChunk",
    "SemanticChunkCommit",
    "SemanticChunkError",
    "SemanticChunkProfile",
    "SemanticChunkSession",
    "execute_semantic_chunks",
)
