"""Model-free control-flow e2e tests for the production Hunyuan ABC graphs."""

from __future__ import annotations

import asyncio
import contextlib
import io
from pathlib import Path
from typing import Any, Mapping

import pytest

from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.graph.compiler import compile_graph
from omni_flow.control_flow.tests.legacy_graph_parser import GraphParser
from omni_flow.control_flow.protocol import RequestKey, ResultKind
from omni_flow.control_flow.transport import InMemoryTransport


REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLES_ROOT = REPO_ROOT / "omni_flow" / "examples"
AUTO_DIT_GRAPH = EXAMPLES_ROOT / "hunyuan_image3_pipeline/e2e/graph_auto_dit.py"
GENERATE_GRAPH = EXAMPLES_ROOT / "hunyuan_image3_pipeline/e2e/graph_generate.py"
UNDERSTAND_GRAPH = EXAMPLES_ROOT / "hunyuan_image3_pipeline/e2e/graph_understand.py"


def _compile_production_graph(path: Path):
    with contextlib.redirect_stdout(io.StringIO()):
        parsed = GraphParser(str(path)).structured_graph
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
    # Context teardown clears its bindings; inspect the warm runtime pool so
    # these assertions still run after the physical cleanup barrier.
    assert engine._runtime_pool
    for entry in engine._runtime_pool.values():
        runtime = entry.runtime
        assert runtime._task is None or not runtime._task.done()
        assert runtime.running_activations == ()
        assert runtime.leases._records == {}
        assert runtime.prefix_buckets.buckets == {}
        assert runtime.abc_buckets._buckets == {}
        assert runtime._requests == {}
        assert runtime.prefix_buckets._requests == {}
        assert runtime.prefix_buckets._collecting == {}
        assert not runtime.retains_request_data(request)


def _assert_wait_then_unique_system_finish(results, expected_wait):
    assert [item.kind for item in results] == [
        ResultKind.WAIT,
        ResultKind.SYSTEM_FINISH,
    ]
    assert results[0].data == expected_wait
    assert results[-1].kind is ResultKind.SYSTEM_FINISH
    assert results[-1].success is True
    assert sum(item.kind is ResultKind.SYSTEM_FINISH for item in results) == 1


def _assert_nonempty_waits_then_unique_system_finish(results):
    assert results
    assert results[-1].kind is ResultKind.SYSTEM_FINISH
    assert results[-1].success is True
    assert sum(item.kind is ResultKind.SYSTEM_FINISH for item in results) == 1
    waits = [item for item in results[:-1] if item.kind is ResultKind.WAIT]
    assert waits
    assert len(waits) == len(results) - 1
    assert all(item.data for item in waits)
    return waits


def test_understand_real_graph_t2t_executes_join_and_generate():
    """Pure text must not wait for the unused joint-image PREFIX group."""

    async def scenario():
        plan = _compile_production_graph(UNDERSTAND_GRAPH)
        request = RequestKey("hunyuan-understand", "t2t")
        transport = InMemoryTransport()
        join_inputs: list[dict[str, Any]] = []
        generate_inputs: list[dict[str, Any]] = []

        async def parse_request(_payload: Mapping[str, Any]):
            # Shape emitted by the production PreprocessMixin for a one-run,
            # final pure-text frame.  In particular, it emits no image-group
            # fields, so that group's lease must settle without payload.
            yield {
                "full_text_ids": [11, 12],
                "modality_count": 0,
                "request_step": -1,
                "max_new_tokens": 8,
                "sampling_params": {"temperature": 0},
                "input_extra_infos": {"mode": "gen_text"},
            }

        def join_input(payload: Mapping[str, Any]):
            join_inputs.append(dict(payload))
            return {
                "input_start_len": 0,
                "joined_input_ids": payload["full_text_ids"],
                "joined_hash_ids": payload["full_text_ids"],
                "joined_emb": [],
                "prefill_len": len(payload["full_text_ids"]),
                "max_new_tokens": payload["max_new_tokens"],
            }

        def generate(payload: Mapping[str, Any]):
            payload = join_input(payload)
            generate_inputs.append(dict(payload))
            return {
                "output_text": "t2t-output",
                "output_tokens": [101],
                "step": 1,
            }

        engine = ControlFlowEngine(
            plan,
            {
                "entry.interface.parse_request": parse_request,
                "llm.interface.generate": generate,
                # The production graph owns these nodes even though a pure
                # text frame must never activate either handler.
                "vision.interface.encode": lambda _payload: pytest.fail(
                    "pure-text request unexpectedly activated vision.encode"
                ),
                "vae_encoder.interface.encode": lambda _payload: pytest.fail(
                    "pure-text request unexpectedly activated vae_encoder.encode"
                ),
            },
            transport=transport,
        )
        handle = await engine.start_graph_call(
            request,
            "entry.graph_call.understand",
            {"input_request": {"mode": "t2t"}},
            cancel_pre_call=False,
        )
        context = engine._contexts[request]
        assert engine._runtime_pool  # Capture native owner views before context retirement.
        results = await asyncio.wait_for(asyncio.shield(handle.wait()), 1.0)

        waits = _assert_nonempty_waits_then_unique_system_finish(results)
        assert [item.data for item in waits] == [
            {"output_text": "t2t-output", "output_tokens": [101], "step": 1}
        ]
        assert len(join_inputs) == 1
        assert join_inputs[0]["full_text_ids"] == [11, 12]
        assert len(generate_inputs) == 1
        assert generate_inputs[0]["input_start_len"] == 0
        assert generate_inputs[0]["joined_input_ids"] == [11, 12]
        assert generate_inputs[0]["joined_hash_ids"] == [11, 12]
        assert generate_inputs[0]["joined_emb"] == []
        assert generate_inputs[0]["prefill_len"] == 2
        assert generate_inputs[0]["max_new_tokens"] == 8
        await _assert_request_resources_released(
            engine, transport, request, context
        )

    asyncio.run(asyncio.wait_for(scenario(), 5.0))


def test_understand_real_graph_ti2t_joint_image_joins_once():
    """Delayed VAE/ViT branches and text must produce one joined prefill."""

    async def scenario():
        plan = _compile_production_graph(UNDERSTAND_GRAPH)
        request = RequestKey("hunyuan-understand", "ti2t-joint")
        transport = InMemoryTransport()
        join_payloads: list[dict[str, Any]] = []

        async def parse_request(_payload: Mapping[str, Any]):
            yield {
                "hash_id": 777,
                "pad_token_id": 128006,
                "modality_offset": 1,
                "modality_source_length": 3,
                "joint_layout": {"vae": [1, 1], "vit": [1, 1]},
                "vit_image": "joint-image",
                "vae_image": "joint-image",
            }
            yield {
                "full_text_ids": [21, 128006, 128018, 128006, 22, 23],
                "modality_count": 1,
                "request_step": -1,
                "max_new_tokens": 8,
                "sampling_params": {"temperature": 0},
                "input_extra_infos": {"mode": "gen_text"},
            }

        async def vision_encode(payload: Mapping[str, Any]):
            assert payload == {"image": "joint-image"}
            await asyncio.sleep(0.01)
            return {
                "image_embeds": "vision-emb",
                "vit_spatial_shapes": "vision-shape",
            }

        async def vae_encode(payload: Mapping[str, Any]):
            assert payload == {"image": "joint-image"}
            await asyncio.sleep(0.02)
            return {
                "vae_latents": "vae-emb",
                "vae_spatial_shapes": "vae-shape",
            }

        def join_input(payload: Mapping[str, Any]):
            join_payloads.append(dict(payload))
            assert payload["image_emb"] == "vision-emb"
            assert payload["vae_emb"] == "vae-emb"
            assert payload["vit_spatial_shapes"] == "vision-shape"
            assert payload["vae_spatial_shapes"] == "vae-shape"
            return {
                "input_start_len": 0,
                "joined_input_ids": payload["full_text_ids"],
                "joined_hash_ids": payload["full_text_ids"],
                "joined_emb": ["joint-prefill-emb"],
                "prefill_len": 6,
                "max_new_tokens": payload["max_new_tokens"],
            }

        def generate(payload: Mapping[str, Any]):
            payload = join_input(payload)
            assert payload["input_start_len"] == 0
            assert payload["joined_input_ids"] == join_payloads[0]["full_text_ids"]
            assert payload["joined_hash_ids"] == join_payloads[0]["full_text_ids"]
            assert payload["joined_emb"] == ["joint-prefill-emb"]
            return {
                "output_text": "ti2t-joint",
                "output_tokens": [201],
                "step": 1,
            }

        engine = ControlFlowEngine(
            plan,
            {
                "entry.interface.parse_request": parse_request,
                "vision.interface.encode": vision_encode,
                "vae_encoder.interface.encode": vae_encode,
                "llm.interface.generate": generate,
            },
            transport=transport,
        )
        handle = await engine.start_graph_call(
            request,
            "entry.graph_call.understand",
            {"input_request": {"mode": "ti2t"}},
            cancel_pre_call=False,
        )
        context = engine._contexts[request]
        assert engine._runtime_pool  # Capture native owner views before context retirement.
        results = await asyncio.wait_for(asyncio.shield(handle.wait()), 1.0)

        waits = _assert_nonempty_waits_then_unique_system_finish(results)
        assert len(waits) == 1
        assert len(join_payloads) == 1
        assert waits[0].data["output_text"] == "ti2t-joint"
        await _assert_request_resources_released(
            engine, transport, request, context
        )

    asyncio.run(asyncio.wait_for(scenario(), 5.0))


@pytest.mark.parametrize("image_count", [0, 2], ids=["dynamic-zero", "dynamic-two"])
def test_auto_dit_real_graph_dynamic_abc_fires_once_and_selects_first_n(image_count):
    async def scenario():
        plan = _compile_production_graph(AUTO_DIT_GRAPH)
        request = RequestKey("hunyuan-auto", f"images-{image_count}")
        transport = InMemoryTransport()
        diffusion_inputs: list[dict[str, Any]] = []
        vision_inputs: list[str] = []
        vae_inputs: list[str] = []

        async def parse_request(_payload: Mapping[str, Any]):
            yield {
                "request_step": 0,
                "full_text_ids": [11, 12],
                "modality_count": image_count,
                "max_new_tokens": 1,
                "sampling_params": {"temperature": 0},
                "diffusion_params": {"steps": 1},
                "input_extra_infos": {},
                "dynamic_input_ids": [101, 102],
                "prompt_uncond_input_ids": [0],
                "vit_count": image_count,
                "vae_count": image_count,
                "uncond_count": 1,
            }
            for index in range(image_count + (1 if image_count else 0)):
                yield {
                    "hash_id": 700 + index,
                    "pad_token_id": 128006,
                    "modality_offset": index,
                    "modality_source_length": 1,
                    "joint_layout": {"vae": [1, 1], "vit": [1, 1]},
                    "vit_image": f"vit-{index}",
                    "vae_image": f"vae-{index}",
                }

        def vision_encode(payload: Mapping[str, Any]):
            image = payload["image"]
            vision_inputs.append(image)
            index = image.rsplit("-", 1)[1]
            return {
                "image_embeds": f"vision-emb-{index}",
                "vit_spatial_shapes": f"vision-shape-{index}",
            }

        def vae_encode(payload: Mapping[str, Any]):
            image = payload["image"]
            vae_inputs.append(image)
            index = image.rsplit("-", 1)[1]
            return {
                "vae_latents": f"vae-latent-{index}",
                "vae_spatial_shapes": f"vae-shape-{index}",
            }

        def join_input(payload: Mapping[str, Any]):
            return {
                "prefill_len": 2,
                "max_new_tokens": payload["max_new_tokens"],
            }

        def llm_generate(_payload: Mapping[str, Any]):
            return {
                "output_text": "prefilled",
                "output_tokens": [7],
                "step": 0,
                "kv_prefix_len": 2,
                "max_new_tokens": 1,
            }

        def generate_image(payload: Mapping[str, Any]):
            diffusion_inputs.append(dict(payload))
            return {
                "latent_handle": "latent-handle",
                "latents_summary": f"summary-{image_count}",
                "latents": "latent-value",
            }

        def decode(payload: Mapping[str, Any]):
            assert payload == {
                "latent_handle": "latent-handle",
                "latents": "latent-value",
            }
            return {"image_b64": f"image-{image_count}"}

        engine = ControlFlowEngine(
            plan,
            {
                "entry.interface.parse_request": parse_request,
                "vision.interface.encode": vision_encode,
                "vae_encoder.interface.encode": vae_encode,
                "llm.interface.generate": llm_generate,
                "diffusion.interface.generate_image": generate_image,
                "vae.interface.decode": decode,
            },
            transport=transport,
        )
        handle = await engine.start_graph_call(
            request,
            "entry.graph_call.auto_dit",
            {"input_request": {"fixture": "deterministic"}},
            cancel_pre_call=False,
        )
        context = engine._contexts[request]
        assert engine._runtime_pool  # Capture native owner views before context retirement.
        try:
            results = await asyncio.wait_for(asyncio.shield(handle.wait()), 0.5)
        except TimeoutError:
            runtime = context.coordinators["llm.interface.generate"].runtime
            event_rows = []
            state = runtime._requests.get(request)
            prefix_events = state.prefix_events if state is not None else None
            for bucket_key, events in (prefix_events.items() if prefix_events else ()):
                for event in events:
                    event_rows.append({
                        "group": bucket_key.group_id,
                        "path": event.path,
                        "route": event.route_id,
                        "lane": event.order_lane_id,
                        "order": event.order_event_id,
                        "predecessor": event.predecessor_delivery_id,
                        "payload": event.payload,
                    })
            raise AssertionError({"events": event_rows, "results": handle.results})

        _assert_wait_then_unique_system_finish(
            results,
            {
                "image_b64": f"image-{image_count}",
                "latents_summary": f"summary-{image_count}",
            },
        )
        assert len(diffusion_inputs) == 1
        abc_payload = diffusion_inputs[0]
        # Official HunyuanImage-3 constructs its image-generation KV during
        # the first DiT forward.  The auto_dit graph therefore sends the full
        # condition row and must not reuse an ordinary LLM-prefill prefix.
        assert "prefix_len" not in abc_payload
        assert abc_payload["cond_input_ids"] == [11, 12]
        if image_count == 0:
            assert vision_inputs == []
            assert vae_inputs == []
            assert "image_embeds" not in abc_payload
            assert "vae_latents" not in abc_payload
        else:
            assert vision_inputs == ["vit-0", "vit-1", "vit-2"]
            assert vae_inputs == ["vae-0", "vae-1", "vae-2"]
            assert abc_payload["image_embeds"] == ["vision-emb-0", "vision-emb-1"]
            assert abc_payload["vit_spatial_shapes"] == [
                "vision-shape-0",
                "vision-shape-1",
            ]
            assert abc_payload["vae_latents"] == ["vae-latent-0", "vae-latent-1"]
            assert abc_payload["vae_spatial_shapes"] == [
                "vae-shape-0",
                "vae-shape-1",
            ]
        await _assert_request_resources_released(
            engine, transport, request, context
        )

    asyncio.run(asyncio.wait_for(scenario(), 5.0))


def test_generate_real_graph_fixed_zero_ignores_late_images_without_refiring():
    async def scenario():
        plan = _compile_production_graph(GENERATE_GRAPH)
        request = RequestKey("hunyuan-generate", "fixed-zero-late")
        transport = InMemoryTransport()
        diffusion_inputs: list[dict[str, Any]] = []
        encoded_images: list[tuple[str, str]] = []

        async def parse_request(_payload: Mapping[str, Any]):
            yield {
                "full_text_ids": [21, 22],
                "prompt_uncond_input_ids": [0],
                "diffusion_params": {"steps": 1},
            }
            await asyncio.sleep(0)
            yield {"vit_image": "late-vit", "vae_image": "late-vae"}

        def vision_encode(payload: Mapping[str, Any]):
            encoded_images.append(("vision", payload["image"]))
            return {
                "image_embeds": "late-vision-emb",
                "vit_spatial_shapes": "late-vision-shape",
            }

        def vae_encode(payload: Mapping[str, Any]):
            encoded_images.append(("vae", payload["image"]))
            return {
                "vae_latents": "late-vae-latent",
                "vae_spatial_shapes": "late-vae-shape",
            }

        def generate_image(payload: Mapping[str, Any]):
            diffusion_inputs.append(dict(payload))
            return {
                "latent_handle": "fixed-handle",
                "latents_summary": "fixed-summary",
                "latents": "fixed-latents",
            }

        def decode(_payload: Mapping[str, Any]):
            return {"image_b64": "fixed-image"}

        engine = ControlFlowEngine(
            plan,
            {
                "entry.interface.parse_request": parse_request,
                "vision.interface.encode": vision_encode,
                "vae_encoder.interface.encode": vae_encode,
                "diffusion.interface.generate_image": generate_image,
                "vae.interface.decode": decode,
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
        assert engine._runtime_pool  # Capture native owner views before context retirement.
        results = await handle.wait()

        _assert_wait_then_unique_system_finish(
            results,
            {"image_b64": "fixed-image", "latents_summary": "fixed-summary"},
        )
        assert sorted(encoded_images) == [
            ("vae", "late-vae"),
            ("vision", "late-vit"),
        ]
        assert len(diffusion_inputs) == 1
        abc_payload = diffusion_inputs[0]
        assert abc_payload["cond_input_ids"] == [21, 22]
        assert abc_payload["prompt_uncond_input_ids"] == [0]
        assert "cond_input_embs" not in abc_payload
        assert "prompt_uncond_embs" not in abc_payload
        assert "image_embeds" not in abc_payload
        assert "vae_latents" not in abc_payload
        await _assert_request_resources_released(
            engine, transport, request, context
        )

    asyncio.run(asyncio.wait_for(scenario(), 5.0))
