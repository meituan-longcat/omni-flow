"""Model-free ABC e2e coverage for the production LongCat-Lion graphs."""

from __future__ import annotations

import asyncio
import contextlib
import io
from pathlib import Path
from typing import Any, Mapping

from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.graph.compiler import compile_graph
from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.protocol import RequestKey, ResultKind
from omni_flow.control_flow.transport import InMemoryTransport


REPO_ROOT = Path(__file__).resolve().parents[3]
LONGCAT_ROOT = REPO_ROOT / "omni_flow" / "examples" / "longcat_lion"


def _compile_production_graph(filename: str):
    with contextlib.redirect_stdout(io.StringIO()):
        parsed = GraphParser(str(LONGCAT_ROOT / filename)).structured_graph
    return compile_graph(parsed)


async def _assert_request_resources_released(
    engine: ControlFlowEngine,
    transport: InMemoryTransport,
    request: RequestKey,
    context,
) -> None:
    await asyncio.wait_for(context._finish_task, 1.0)
    assert request not in engine._contexts
    assert not any(key[0] == request for key in transport.handlers._handlers)
    assert request not in transport.handlers._graphs
    assert not any(key[0] == request for key in transport.handlers._bootstraps)
    assert transport.inflight_count(request) == 0
    assert transport.pending_ids() == ()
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


def _assert_unique_last_system_finish(results) -> None:
    assert results[-1].kind is ResultKind.SYSTEM_FINISH
    assert results[-1].success is True
    assert sum(item.kind is ResultKind.SYSTEM_FINISH for item in results) == 1


async def _ext_frames(_payload: Mapping[str, Any]):
    for index in range(2):
        yield {
            "ext_emb": f"ext-{index}",
            "modality_offset": index * 10,
            "modality_source_length": index + 1,
            "pad_token_id": 100 + index,
            "hash_id": f"hash-{index}",
        }
    yield {
        "request_step": 7,
        "full_text_ids": [11, 12, 13],
        "modality_count": 2,
        "max_new_tokens": 4,
        "sampling_params": {"temperature": 0},
        "input_extra_infos": {"fixture": "longcat"},
    }


def _join_output() -> dict[str, Any]:
    return {
        "joined_input_ids": [11, 12, 13],
        "joined_hash_ids": ["hash-0", "hash-1"],
        "joined_emb": ["ext-0", "ext-1"],
        "joined_modality_mask": [True, True, False],
        "prefill_len": 3,
        "max_new_tokens": 4,
    }


def test_longcat_base_real_graph_abc_fires_once_and_keeps_first_n_ordered():
    async def scenario() -> None:
        plan = _compile_production_graph("stream/graph.py")
        request = RequestKey("longcat-base", "abc")
        transport = InMemoryTransport()
        join_inputs: list[Any] = []

        def join_input(payload: Mapping[str, Any]):
            join_inputs.append(payload)
            return _join_output()

        def generate(_payload: Mapping[str, Any]):
            return {"output_text": "base", "output_tokens": [201], "step": 0}

        engine = ControlFlowEngine(
            plan,
            {
                "triton.interface.parse_request": _ext_frames,
                "llm.interface.join_input": join_input,
                "llm.interface.generate": generate,
            },
            transport=transport,
        )
        handle = await engine.start_graph_call(
            request,
            "triton.graph_call.send_request",
            {"input_request": {"fixture": "deterministic"}},
            cancel_pre_call=False,
        )
        context = engine._contexts[request]
        results = await handle.wait()

        assert len(join_inputs) == 1
        # ABC delivers GroupedInputs: one dict per active inputs_or facet.
        # Facet 0 carries the per-run emb + metadata frames, facet 1 the
        # single global full-token frame.
        modality_group, global_group = join_inputs[0]
        assert modality_group["ext_emb"] == ["ext-0", "ext-1"]
        assert modality_group["hash_id"] == ["hash-0", "hash-1"]
        assert modality_group["modality_offset"] == [0, 10]
        assert modality_group["modality_source_length"] == [1, 2]
        assert global_group["full_text_ids"] == [[11, 12, 13]]
        assert [item.data for item in results if item.kind is ResultKind.WAIT] == [
            {"output_text": "base", "output_tokens": [201], "step": 0}
        ]
        _assert_unique_last_system_finish(results)
        await _assert_request_resources_released(engine, transport, request, context)

    asyncio.run(asyncio.wait_for(scenario(), 5.0))


def test_longcat_pd_real_graph_abc_once_and_wait_outputs_or_are_mapped():
    async def scenario() -> None:
        plan = _compile_production_graph("stream/graph_pd.py")
        request = RequestKey("longcat-pd", "abc")
        transport = InMemoryTransport()
        join_inputs: list[Any] = []
        prefill_inputs: list[dict[str, Any]] = []
        decode_inputs: list[dict[str, Any]] = []

        def join_input(payload: Mapping[str, Any]):
            join_inputs.append(payload)
            return _join_output()

        def prefill_generate(payload: Mapping[str, Any]):
            prefill_inputs.append(dict(payload))
            return {
                "output_text": "prefill",
                "output_tokens": [301],
                "step": 0,
            }

        def decode_generate(payload: Mapping[str, Any]):
            decode_inputs.append(dict(payload))
            return {"output_text": "decode", "output_tokens": [302], "step": 1}

        engine = ControlFlowEngine(
            plan,
            {
                "triton.interface.parse_request": _ext_frames,
                "llm_prefill.interface.join_input": join_input,
                "llm_prefill.interface.generate": prefill_generate,
                "llm.interface.generate": decode_generate,
            },
            transport=transport,
        )
        handle = await engine.start_graph_call(
            request,
            "triton.graph_call.send_request",
            {"input_request": {"fixture": "deterministic"}},
            cancel_pre_call=False,
        )
        context = engine._contexts[request]
        results = await handle.wait()

        assert len(join_inputs) == 1
        assert join_inputs[0][0]["ext_emb"] == ["ext-0", "ext-1"]
        assert join_inputs[0][0]["hash_id"] == ["hash-0", "hash-1"]
        assert len(prefill_inputs) == 1
        assert decode_inputs == []
        waits = [item.data for item in results if item.kind is ResultKind.WAIT]
        assert waits == [
            {"output_text": "prefill", "output_tokens": [301], "step": 0},
        ]
        assert all(not any(key.startswith("prefill_") for key in item) for item in waits)
        _assert_unique_last_system_finish(results)
        await _assert_request_resources_released(engine, transport, request, context)

    asyncio.run(asyncio.wait_for(scenario(), 5.0))


def test_longcat_nonstream_real_graph_image_audio_abc_is_ordered_and_one_shot():
    async def scenario() -> None:
        plan = _compile_production_graph("chunk/graph_nonstream.py")
        request = RequestKey("longcat-nonstream", "abc")
        transport = InMemoryTransport()
        encoded: list[str] = []
        join_inputs: list[Any] = []

        async def parse_request(_payload: Mapping[str, Any]):
            yield {
                "image": "image-0",
                "modality_offset": 0,
                "modality_source_length": 4,
                "pad_token_id": 401,
                "hash_id": "image-hash",
            }
            yield {
                "audio": "audio-0",
                "modality_offset": 20,
                "modality_source_length": 8,
                "pad_token_id": 402,
                "hash_id": "audio-hash",
            }
            yield {
                "request_step": 9,
                "full_text_ids": [21, 22, 23],
                "modality_count": 2,
                "image_count": 1,
                "vision_count": 1,
                "audio_count": 1,
                "max_new_tokens": 3,
                "sampling_params": {"temperature": 0},
                "input_extra_infos": {"fixture": "nonstream"},
            }

        async def encode(payload: Mapping[str, Any]):
            if "image" in payload:
                await asyncio.sleep(0.01)
                modality = "image"
            else:
                modality = "audio"
            encoded.append(modality)
            return {
                "ext_emb": f"{modality}-emb",
                "ext_input_ids": f"{modality}-ids",
                "ext_hash_ids": f"{modality}-aligned-hashes",
            }

        def join_input(payload: Mapping[str, Any]):
            join_inputs.append(payload)
            output = _join_output()
            output["max_new_tokens"] = 3
            return output

        def generate(_payload: Mapping[str, Any]):
            return {
                "output_text": "nonstream",
                "output_tokens": [501],
                "step": 0,
            }

        engine = ControlFlowEngine(
            plan,
            {
                "llm.interface.parse_request": parse_request,
                "vision_encoder.interface.encode": encode,
                "audio_encoder.interface.encode": encode,
                "llm.interface.join_input": join_input,
                "llm.interface.generate": generate,
            },
            transport=transport,
        )
        handle = await engine.start_graph_call(
            request,
            "entry.graph_call.generate",
            {"input_request": {"fixture": "deterministic"}},
            cancel_pre_call=False,
        )
        context = engine._contexts[request]
        results = await handle.wait()

        # Each generator yield now waits for its synchronous remote
        # activation/send tree to ACK before the next yield is pulled.  The
        # slower image frame therefore cannot be overtaken by the later audio
        # frame; same-yield route fan-out remains concurrent.
        assert encoded == ["image", "audio"]
        assert len(join_inputs) == 1
        # ABC delivers GroupedInputs: facet 0 is the vision group, facet 1
        # the audio group, facet 2 the single global full-token frame. The
        # per-run metadata fields ride each encoder's own facet as
        # path-correlated companions of the encoder yield.
        image_group, audio_group, global_group = join_inputs[0]
        assert image_group["image_emb"] == ["image-emb"]
        assert image_group["pad_token_id"] == ["image-ids"]
        assert image_group["hash_id"] == ["image-aligned-hashes"]
        assert image_group["modality_offset"] == [0]
        assert image_group["modality_source_length"] == [4]
        assert audio_group["audio_emb"] == ["audio-emb"]
        assert audio_group["pad_token_id"] == ["audio-ids"]
        assert audio_group["hash_id"] == ["audio-aligned-hashes"]
        assert audio_group["modality_offset"] == [20]
        assert audio_group["modality_source_length"] == [8]
        assert global_group["full_text_ids"] == [[21, 22, 23]]
        assert global_group["modality_count"] == [2]
        assert [item.data for item in results if item.kind is ResultKind.WAIT] == [
            {"output_text": "nonstream", "output_tokens": [501], "step": 0}
        ]
        _assert_unique_last_system_finish(results)
        await _assert_request_resources_released(engine, transport, request, context)

    asyncio.run(asyncio.wait_for(scenario(), 5.0))
