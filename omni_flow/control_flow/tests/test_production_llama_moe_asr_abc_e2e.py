"""Critical model-free e2e coverage for the production LlamaMoE-ASR ABC graphs.

The fixtures intentionally load the graph files themselves.  They exercise the
compiled token-path plan and the real ``ControlFlowEngine`` with deterministic
forwards; a hand-written graph would not protect the production cutover.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import pytest

from omni_flow.control_flow.execution import (
    ControlFlowEngine,
    current_forward_invocation,
)
from omni_flow.control_flow.graph.compiler import compile_graph
from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.protocol import RequestKey, ResultKind
from omni_flow.control_flow.transport import InMemoryTransport


REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLES_ROOT = REPO_ROOT / "omni_flow" / "examples"
GRAPH_PATHS = (
    EXAMPLES_ROOT / "llama_moe_asr/graph.py",
    EXAMPLES_ROOT / "llama_moe_asr/graph_history.py",
)


def _compile_production_graph(path: Path):
    with contextlib.redirect_stdout(io.StringIO()):
        parsed = GraphParser(str(path)).structured_graph
    return compile_graph(parsed)


def _assert_wait_then_unique_final_system_finish(results, gc_id: str) -> None:
    assert [item.kind for item in results] == [
        ResultKind.WAIT,
        ResultKind.SYSTEM_FINISH,
    ]
    assert results[0].data == {
        "output_text": f"text:{gc_id}",
        "output_tokens": [1, 2],
        "step": 0,
    }
    assert results[-1].kind is ResultKind.SYSTEM_FINISH
    assert results[-1].success is True
    assert sum(item.kind is ResultKind.SYSTEM_FINISH for item in results) == 1


async def _assert_request_resources_released(
    engine: ControlFlowEngine,
    transport: InMemoryTransport,
    request: RequestKey,
    context,
) -> None:
    assert context._finish_task is not None
    await asyncio.wait_for(asyncio.shield(context._finish_task), 1.0)
    assert request not in engine._contexts
    assert not any(key[0] == request for key in transport.handlers._handlers)
    assert request not in transport.handlers._graphs
    assert not any(key[0] == request for key in transport.handlers._bootstraps)
    assert transport.inflight_count(request) == 0
    for coordinator in context.coordinators.values():
        runtime = coordinator.runtime
        assert runtime._task is None or not runtime._task.done()
        assert runtime.running_activations == ()
        assert len(runtime.inbox) == 0
        assert runtime.leases._records == {}
        assert runtime.prefix_buckets.buckets == {}
        assert runtime.abc_buckets._buckets == {}
        assert runtime._prefix_events == {}
        assert runtime._abc_events == {}


async def _wait_until_generate_or_raise(handle, entered: asyncio.Event) -> None:
    while not entered.is_set():
        if handle.results:
            errors = [
                item.error for item in handle.results if item.kind is ResultKind.ERROR
            ]
            if errors or handle.results[-1].kind is ResultKind.SYSTEM_FINISH:
                raise AssertionError(
                    f"graph terminated before generate; errors={errors!r}, "
                    f"results={handle.results!r}"
                )
        await asyncio.sleep(0)


@pytest.mark.parametrize(
    "graph_path",
    GRAPH_PATHS,
    ids=("without-history", "with-history"),
)
def test_real_graph_dynamic_abc_fifo_isolation_and_resource_release(graph_path: Path):
    async def scenario() -> None:
        plan = _compile_production_graph(graph_path)
        session_id = f"llama-asr:{graph_path.stem}"
        first = RequestKey(session_id, "gc-1")
        second = RequestKey(session_id, "gc-2")
        transport = InMemoryTransport()
        first_generate_entered = asyncio.Event()
        release_first_generate = asyncio.Event()
        join_payloads: dict[str, list[dict[str, Any]]] = defaultdict(list)
        generate_order: list[str] = []

        async def parse_request(_payload: Mapping[str, Any]):
            gc_id = current_forward_invocation().request.gc_id
            # Two audio occurrences plus one text occurrence.  The dynamic
            # threshold carried by the text occurrence is N=2.
            for index in range(2):
                yield {
                    "audio": f"audio:{gc_id}:{index}",
                    "modality_offset": index * 10,
                    "modality_source_length": index + 1,
                    "pad_token_id": 0,
                    "hash_id": f"hash:{gc_id}:{index}",
                }
                await asyncio.sleep(0)
            yield {
                "full_text_ids": [f"token:{gc_id}"],
                "modality_count": 2,
                "request_step": 0,
                "max_new_tokens": 1,
                "sampling_params": {"temperature": 0},
                "input_extra_infos": {"gc_id": gc_id},
            }

        def encode(payload: Mapping[str, Any]):
            gc_id = current_forward_invocation().request.gc_id
            index = payload["audio"].rsplit(":", 1)[1]
            return {"audio_emb": f"emb:{gc_id}:{index}"}

        def join_input(payload: Mapping[str, Any]):
            gc_id = current_forward_invocation().request.gc_id
            join_payloads[gc_id].append(dict(payload))
            return {
                "joined_input_ids": [f"joined:{gc_id}"],
                "joined_hash_ids": list(payload["hash_id"]),
                "joined_emb": list(payload["modality_emb"]),
                "prefill_len": 1,
                "max_new_tokens": 1,
            }

        async def generate(_payload: Mapping[str, Any]):
            gc_id = current_forward_invocation().request.gc_id
            generate_order.append(gc_id)
            if gc_id == first.gc_id:
                first_generate_entered.set()
                await release_first_generate.wait()
            return {
                "output_text": f"text:{gc_id}",
                "output_tokens": [1, 2],
                "step": 0,
            }

        engine = ControlFlowEngine(
            plan,
            {
                "llm.interface.parse_request": parse_request,
                "audio_encoder.interface.encode": encode,
                "llm.interface.join_input": join_input,
                "llm.interface.generate": generate,
            },
            transport=transport,
            graph_id=f"llama-asr:{graph_path.stem}",
        )

        first_handle = await engine.start_graph_call(
            first,
            "entry.graph_call.send_request",
            {"input_request": {"fixture": first.gc_id}},
            cancel_pre_call=False,
        )
        first_context = engine._contexts[first]
        await asyncio.wait_for(
            _wait_until_generate_or_raise(first_handle, first_generate_entered),
            1.0,
        )

        second_start = asyncio.create_task(
            engine.start_graph_call(
                second,
                "entry.graph_call.send_request",
                {"input_request": {"fixture": second.gc_id}},
                cancel_pre_call=False,
            )
        )
        while engine.gc_scheduler.queue_depth(session_id) < 2:
            await asyncio.sleep(0)
        assert engine.gc_scheduler.gc_ids_for_session(session_id) == [
            first.gc_id,
            second.gc_id,
        ]
        assert not second_start.done(), "the second same-session GC bypassed FIFO"

        release_first_generate.set()
        first_results = await asyncio.wait_for(first_handle.wait(), 2.0)
        second_handle = await asyncio.wait_for(second_start, 2.0)
        second_context = engine._contexts[second]
        second_results = await asyncio.wait_for(second_handle.wait(), 2.0)

        _assert_wait_then_unique_final_system_finish(first_results, first.gc_id)
        _assert_wait_then_unique_final_system_finish(second_results, second.gc_id)
        assert generate_order == [first.gc_id, second.gc_id]

        for request in (first, second):
            gc_id = request.gc_id
            assert len(join_payloads[gc_id]) == 1, "ABC must fire exactly once per GC"
            abc_payload = join_payloads[gc_id][0]
            assert abc_payload["modality_emb"] == [
                f"emb:{gc_id}:0",
                f"emb:{gc_id}:1",
            ]
            assert abc_payload["hash_id"] == [
                f"hash:{gc_id}:0",
                f"hash:{gc_id}:1",
            ]
            assert abc_payload["modality_offset"] == [0, 10]
            assert abc_payload["modality_source_length"] == [1, 2]
            assert abc_payload["full_text_ids"] == [f"token:{gc_id}"]
            assert abc_payload["modality_count"] == 2
            assert abc_payload["input_extra_infos"] == {"gc_id": gc_id}
            other_gc = second.gc_id if request == first else first.gc_id
            assert other_gc not in repr(abc_payload), "ABC bucket leaked across GCs"

        await _assert_request_resources_released(
            engine, transport, first, first_context
        )
        await _assert_request_resources_released(
            engine, transport, second, second_context
        )
        assert engine._contexts == {}
        assert transport.inflight_count() == 0
        assert transport.pending_ids() == ()
        assert transport.handlers._handlers == {}
        assert transport.handlers._graphs == {}
        assert transport.handlers._bootstraps == {}
        assert engine.gc_scheduler.queue_depth(session_id) == 0

    asyncio.run(asyncio.wait_for(scenario(), 8.0))
