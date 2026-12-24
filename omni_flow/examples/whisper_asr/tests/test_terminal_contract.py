"""Offline contracts for Whisper's public stream termination.

The control-flow ``finish_flags_or`` contract is presence based: a field
arriving at that sink is a business-finish frame regardless of whether its
Python value is ``False``.  SGLang's streamed ``finish`` value is present on
every decoder callback, so it must not be wired to that sink.  The framework's
single SYSTEM_FINISH is the public terminal for this graph.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
from pathlib import Path

from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.protocol import RequestKey, ResultKind


GRAPH_PATH = Path(__file__).parents[1] / "graph.py"
GRAPH_CALL = "entry.graph_call.send_request"


def _compiled_whisper_graph():
    with contextlib.redirect_stdout(io.StringIO()):
        graph = GraphParser(str(GRAPH_PATH), cur_role=None).structured_graph
    return compile_graph(graph)


def test_streamed_decoder_finish_is_not_a_business_finish_sink() -> None:
    plan = _compiled_whisper_graph()
    call = plan.graph_call_nodes[GRAPH_CALL]

    assert call.finish_flags_or == []


def test_two_decoder_callbacks_produce_one_terminal_frame() -> None:
    async def scenario() -> None:
        async def parse_request(_inputs):
            yield {
                "audio": "offline-audio",
                "input_ids": [1],
                "sampling_params": "{}",
                "hash_id": "offline-content",
            }

        async def encode(_inputs):
            yield {"encoder_hidden_states": "offline-states"}

        async def generate(_inputs):
            # This mirrors SGLang: the field is present on every callback and
            # only its value changes on the final decoder callback.
            yield {
                "output_text": "first",
                "output_tokens": [101],
                "step": 1,
                "finish": False,
            }
            yield {
                "output_text": " second",
                "output_tokens": [102],
                "step": 2,
                "finish": True,
            }

        engine = ControlFlowEngine(
            _compiled_whisper_graph(),
            {
                "entry.interface.parse_request": parse_request,
                "audio_encoder.interface.encode": encode,
                "decoder.interface.generate": generate,
            },
        )
        handle = await engine.start_graph_call(
            RequestKey("offline-session", "offline-request"),
            GRAPH_CALL,
            {"input_request": "{}"},
        )
        results = await handle.wait()

        assert [result.kind for result in results] == [
            ResultKind.WAIT,
            ResultKind.WAIT,
            ResultKind.SYSTEM_FINISH,
        ]
        assert sum(
            result.kind in {ResultKind.BUSINESS_FINISH, ResultKind.SYSTEM_FINISH}
            for result in results
        ) == 1
        assert results[0].data == {
            "output_text": "first",
            "output_tokens": [101],
            "step": 1,
        }
        assert results[1].data == {
            "output_text": " second",
            "output_tokens": [102],
            "step": 2,
        }

    asyncio.run(scenario())
