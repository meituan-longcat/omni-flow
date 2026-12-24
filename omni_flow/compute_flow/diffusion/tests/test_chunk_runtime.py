from __future__ import annotations

import pytest

from ..identity import RequestGeneration, RequestKey
from ..runtime.chunk import (
    ChunkPhase,
    SemanticChunkCommit,
    SemanticChunkError,
    SemanticChunkProfile,
    SemanticChunkSession,
    execute_semantic_chunks,
)


def _generation() -> RequestGeneration:
    return RequestGeneration(RequestKey("session", "request"), 0)


def _commit(session: SemanticChunkSession, tokens: int):
    execution = session.begin_chunk(current_tokens=tokens)
    session.finish_denoise(execution)
    session.begin_commit(
        execution,
        output=f"output-{execution.layout.chunk_index}",
        prefix_ref=f"prefix-{execution.layout.chunk_index}",
        carry={"last": execution.layout.chunk_index},
        cache_dit_state=f"cache-{execution.layout.chunk_index}",
    )
    return execution, session.resolve_commit(succeeded=True)


def test_semantic_chunks_count_only_extend_and_keep_causal_window() -> None:
    session = SemanticChunkSession(
        _generation(),
        SemanticChunkProfile(
            "stream",
            chunk_tokens=8,
            max_chunks=5,
            window_chunks=3,
            sink_chunks=1,
            cache_dit_cross_chunk=True,
        ),
    )
    for tokens in (8, 7, 6, 5):
        _commit(session, tokens)
    execution = session.begin_chunk(current_tokens=4)
    assert execution.layout.retained_chunks == (0, 2, 3)
    assert execution.layout.prefix_tokens == 19
    assert execution.layout.admission_tokens == 4
    assert execution.layout.visible_tokens == 23
    assert execution.layout.attention_work == 92
    assert execution.layout.current_bidirectional
    assert execution.layout.prefix_causal
    assert execution.carry["last"] == 3
    assert execution.cache_dit_state == "cache-3"


def test_semantic_chunk_failed_commit_never_advances_generation() -> None:
    session = SemanticChunkSession(
        _generation(), SemanticChunkProfile("stream", 8, 2, publish_prefix_kv=False)
    )
    execution = session.begin_chunk()
    session.finish_denoise(execution)
    session.begin_commit(execution, output="candidate")
    assert session.resolve_commit(succeeded=False) is None
    assert session.next_chunk == 0
    assert session.generation == 0
    assert session.phase is ChunkPhase.ABORTED
    with pytest.raises(SemanticChunkError, match="cannot begin"):
        session.begin_chunk()


def test_semantic_chunk_cannot_abort_unknown_commit() -> None:
    session = SemanticChunkSession(
        _generation(), SemanticChunkProfile("stream", 8, 1, publish_prefix_kv=False)
    )
    execution = session.begin_chunk()
    session.finish_denoise(execution)
    session.begin_commit(execution, output="candidate")
    with pytest.raises(SemanticChunkError, match="in-flight commit"):
        session.abort()


def test_generic_chunk_executor_owns_lifecycle_and_emission() -> None:
    session = SemanticChunkSession(
        _generation(), SemanticChunkProfile("stream", 8, 3, publish_prefix_kv=False)
    )
    emitted = []
    committed = execute_semantic_chunks(
        session,
        current_tokens=lambda index: 8 - index,
        denoise=lambda execution: f"latent-{execution.layout.chunk_index}",
        finalize=lambda execution, output: SemanticChunkCommit(
            output,
            carry={"last": execution.layout.chunk_index},
        ),
        on_commit=emitted.append,
    )
    assert tuple(item.output for item in committed) == (
        "latent-0",
        "latent-1",
        "latent-2",
    )
    assert tuple(item.token_count for item in committed) == (8, 7, 6)
    assert emitted == list(committed)
    assert session.phase is ChunkPhase.CLOSED
