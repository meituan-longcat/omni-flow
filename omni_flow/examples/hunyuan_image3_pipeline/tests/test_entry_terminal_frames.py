from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from omni_flow.control_flow.protocol import SYSTEM_FINISH
from omni_flow.control_flow.roles.models import GraphCallResult
from omni_flow.examples.hunyuan_image3_pipeline.e2e.entry import (
    Entry,
    _canonical_hunyuan_answer,
    _is_hunyuan_ratio_token_id,
)


class _IdentityMemoryManager:
    @staticmethod
    def get_real_tensor(value):
        return value


class _Stream:
    def __init__(self) -> None:
        self.frames: list[bytes] = []

    async def write(self, data: bytes) -> None:
        self.frames.append(data)


class _FakeEntry:
    memory_manager = _IdentityMemoryManager()

    def __init__(self, events: dict[str, list[GraphCallResult]]) -> None:
        self.events = events
        self.calls: list[tuple[str, tuple]] = []

    @staticmethod
    def _resolve_gen_image_size(height, width):
        return int(height), int(width), int(height) // 16, int(width) // 16

    @staticmethod
    def _build_generate_input_request(**kwargs):
        return kwargs

    @staticmethod
    def _build_understand_input_request(*_args, **_kwargs):
        return {"messages": []}

    @staticmethod
    def _wire_serialize(value):
        return value

    @staticmethod
    def _extract_cond_image_urls(_messages):
        return []

    @staticmethod
    def _resolve_ratio_token_size(token):
        return (64, 64) if token == 128044 else None

    @staticmethod
    def _extract_cot_text(_tokens, _bot_task):
        return "rewritten caption"

    @staticmethod
    def all_to_list(value):
        return value

    @staticmethod
    def is_graph_http_cancel_result(result):
        return Entry.is_graph_http_cancel_result(result)

    async def graph_call_with_cancel(
        self, name, *_args, on_result, on_cancel=None, **_kwargs
    ):
        self.calls.append((name, _args))
        cancel_notified = False
        for event in self.events[name]:
            if not await on_result(event):
                if on_cancel is not None and not cancel_notified:
                    cancel_notified = True
                    await on_cancel()


def _wait(name: str, data: dict) -> GraphCallResult:
    return GraphCallResult(
        success=True,
        session_id="session",
        gc_id=name,
        wait_outputs_or=data,
    )


def _system_finish(name: str) -> GraphCallResult:
    return GraphCallResult(
        success=True,
        session_id="session",
        gc_id=name,
        finish_flags_or={SYSTEM_FINISH: []},
    )


def _failure(name: str, message: str, *, system_finish: bool = False) -> GraphCallResult:
    return GraphCallResult(
        success=False,
        session_id="session",
        gc_id=name,
        finish_flags_or={SYSTEM_FINISH: []} if system_finish else {},
        error=message,
    )


def _frames(stream: _Stream) -> list[dict]:
    return [json.loads(frame) for frame in stream.frames]


def test_ratio_token_gate_uses_only_released_protocol_slices():
    assert not _is_hunyuan_ratio_token_id(128037)
    assert _is_hunyuan_ratio_token_id(128045)
    assert _is_hunyuan_ratio_token_id(130106)
    assert not _is_hunyuan_ratio_token_id(130107)


def test_auto_split_reattaches_wait_image_to_one_terminal_finish():
    async def scenario() -> None:
        image_path = "/tmp/generated.png"
        fake = _FakeEntry({
            "auto_llm": [
                _wait("llm", {"output_text": "caption", "output_tokens": [128044]}),
                _system_finish("llm"),
            ],
            "auto_dit": [
                _wait("dit", {
                    "latents_summary": '{"shape":[1,32,4,4]}',
                    "image_b64": image_path,
                }),
                _system_finish("dit"),
                _wait("dit", {"latents_summary": '{"late":true}'}),
            ],
        })
        stream = _Stream()

        output_text, output_image = await Entry._dispatch_auto_split(
            fake,
            session_id="session",
            full_messages=[{"role": "user", "content": "draw"}],
            sampling_params={},
            diffusion_params={"height": 64, "width": 64},
            meta={},
            user_meta={},
            client_timeout=None,
            web_req=SimpleNamespace(transport=None),
            stream_resp=stream,
            bot_task="think_recaption",
            need_ratio=True,
        )

        assert output_text == "caption"
        assert output_image == image_path
        frames = _frames(stream)
        assert [frame["kind"] for frame in frames] == ["wait", "wait", "finish"]
        assert frames[-1]["phase"] == "dit"
        assert frames[-1]["data"] == {
            "latents_summary": {"shape": [1, 32, 4, 4]},
            "image_path": image_path,
        }

    asyncio.run(scenario())


def test_auto_split_finds_ratio_before_trailing_batched_tokens():
    async def scenario() -> None:
        fake = _FakeEntry({
            "auto_llm": [
                _wait("llm", {
                    "output_text": "caption",
                    "output_tokens": [101, 128044, 334, 1811],
                }),
                _system_finish("llm"),
            ],
            "auto_dit": [
                _wait("dit", {"image_b64": "/tmp/generated.png"}),
                _system_finish("dit"),
            ],
        })
        stream = _Stream()

        _text, output_image = await Entry._dispatch_auto_split(
            fake,
            session_id="session",
            full_messages=[{"role": "user", "content": "draw"}],
            sampling_params={},
            diffusion_params={"height": 1024, "width": 1024},
            meta={},
            user_meta={},
            client_timeout=None,
            web_req=SimpleNamespace(transport=None),
            stream_resp=stream,
            bot_task="think_recaption",
            need_ratio=True,
        )

        assert output_image == "/tmp/generated.png"
        dit_call = next(call for call in fake.calls if call[0] == "auto_dit")
        dit_request = dit_call[1][1]["input_request"]
        assert dit_request["_hunyuan_flow"]["cot_tokens"] == [
            101, 128044, 334, 1811,
        ]
        assert dit_request["diffusion_params"] == {
            "height": 1024,
            "width": 1024,
        }

    asyncio.run(scenario())


def test_auto_split_text_only_finishes_after_llm_phase():
    async def scenario() -> None:
        fake = _FakeEntry({
            "auto_llm": [
                _wait("llm", {"output_text": "understood"}),
                _system_finish("llm"),
            ],
        })
        stream = _Stream()

        output_text, output_image = await Entry._dispatch_auto_split(
            fake,
            session_id="session",
            full_messages=[{"role": "user", "content": "describe"}],
            sampling_params={},
            diffusion_params={"height": 64, "width": 64},
            meta={},
            user_meta={},
            client_timeout=None,
            web_req=SimpleNamespace(transport=None),
            stream_resp=stream,
            bot_task="think_recaption",
            need_ratio=True,
        )

        assert (output_text, output_image) == ("understood", None)
        frames = _frames(stream)
        assert [frame["kind"] for frame in frames] == ["wait", "finish"]
        assert frames[-1]["phase"] == "llm"
        assert frames[-1]["data"] == {
            "full_output_text": "understood",
            "full_output_tokens": [],
        }

    asyncio.run(scenario())


def test_understand_system_finish_carries_canonical_full_text_and_tokens():
    async def scenario() -> None:
        fake = _FakeEntry({
            "understand": [
                _wait("understand", {"output_text": "hello", "output_tokens": [1, 2]}),
                _system_finish("understand"),
            ],
        })
        stream = _Stream()

        tokens, text = await Entry._dispatch_understand(
            fake,
            name="understand",
            session_id="session",
            full_messages=[{"role": "user", "content": "hello"}],
            sampling_params={},
            meta={},
            user_meta={},
            client_timeout=None,
            web_req=SimpleNamespace(transport=None),
            stream_resp=stream,
        )

        assert (tokens, text) == ([1, 2], "hello")
        frames = _frames(stream)
        assert [frame["kind"] for frame in frames] == ["wait", "finish"]
        assert frames[-1]["data"] == {
            "full_output_text": "hello",
            "full_output_tokens": [1, 2],
        }

    asyncio.run(scenario())


def test_hunyuan_answer_excludes_reasoning_by_token_boundaries():
    class _Tokenizer:
        @staticmethod
        def decode(tokens, *, skip_special_tokens):
            assert skip_special_tokens is True
            assert tokens == [31, 32]
            return " rural courtyard "

    tokens, text = _canonical_hunyuan_answer(
        [128023, 11, 12, 128024, 31, 32, 128026, 127957],
        "reasoning rural courtyard",
        _Tokenizer(),
    )

    assert tokens == [31, 32]
    assert text == "rural courtyard"


def test_hunyuan_answer_preserves_untagged_legacy_output():
    tokens, text = _canonical_hunyuan_answer(
        [1, 2], "legacy answer", tokenizer=None,
    )

    assert tokens == [1, 2]
    assert text == "legacy answer"


def test_generate_reattaches_wait_image_to_one_terminal_finish():
    async def scenario() -> None:
        image_path = "/tmp/generated.png"
        fake = _FakeEntry({
            "generate": [
                _wait("generate", {"image_b64": image_path}),
                _system_finish("generate"),
                # Defensive coverage: a broken producer cannot append output
                # after the public terminal frame.
                _wait("generate", {"latents_summary": '{"late":true}'}),
            ],
        })
        stream = _Stream()

        output_image = await Entry._dispatch_generate(
            fake,
            ipr={"diffusion_params": {"height": 64, "width": 64}},
            session_id="session",
            meta={},
            user_meta={},
            client_timeout=None,
            web_req=SimpleNamespace(transport=None),
            stream_resp=stream,
            full_messages=[{"role": "user", "content": "draw"}],
        )

        assert output_image == image_path
        frames = _frames(stream)
        assert [frame["kind"] for frame in frames] == ["wait", "finish"]
        assert frames[-1]["data"] == {"image_path": image_path}

    asyncio.run(scenario())


def test_generate_system_finish_without_image_fails_closed():
    async def scenario() -> None:
        fake = _FakeEntry({"generate": [_system_finish("generate")]})
        stream = _Stream()

        with pytest.raises(RuntimeError, match="without an image output"):
            await Entry._dispatch_generate(
                fake,
                ipr={"diffusion_params": {"height": 64, "width": 64}},
                session_id="session",
                meta={},
                user_meta={},
                client_timeout=None,
                web_req=SimpleNamespace(transport=None),
                stream_resp=stream,
                full_messages=[{"role": "user", "content": "draw"}],
            )

        assert _frames(stream) == []

    asyncio.run(scenario())


def test_auto_llm_failure_is_one_error_terminal_even_with_system_finish_marker():
    async def scenario() -> None:
        fake = _FakeEntry({
            "auto_llm": [_failure("llm", "llm exploded", system_finish=True)],
        })
        stream = _Stream()

        with pytest.raises(RuntimeError, match="llm exploded"):
            await Entry._dispatch_auto_split(
                fake,
                session_id="session",
                full_messages=[{"role": "user", "content": "draw"}],
                sampling_params={},
                diffusion_params={"height": 64, "width": 64},
                meta={},
                user_meta={},
                client_timeout=None,
                web_req=SimpleNamespace(transport=None),
                stream_resp=stream,
                bot_task="think_recaption",
                need_ratio=True,
            )

        assert _frames(stream) == [{
            "kind": "error",
            "task": "auto_split",
            "phase": "llm",
            "data": "llm exploded",
        }]

    asyncio.run(scenario())


def test_auto_dit_failure_does_not_turn_prior_image_wait_into_finish():
    async def scenario() -> None:
        fake = _FakeEntry({
            "auto_llm": [
                _wait("llm", {"output_text": "caption", "output_tokens": [128044]}),
                _system_finish("llm"),
            ],
            "auto_dit": [
                _wait("dit", {"image_b64": "/tmp/generated.png"}),
                _failure("dit", "dit exploded", system_finish=True),
            ],
        })
        stream = _Stream()

        with pytest.raises(RuntimeError, match="dit exploded"):
            await Entry._dispatch_auto_split(
                fake,
                session_id="session",
                full_messages=[{"role": "user", "content": "draw"}],
                sampling_params={},
                diffusion_params={"height": 64, "width": 64},
                meta={},
                user_meta={},
                client_timeout=None,
                web_req=SimpleNamespace(transport=None),
                stream_resp=stream,
                bot_task="think_recaption",
                need_ratio=True,
            )

        frames = _frames(stream)
        assert [frame["kind"] for frame in frames] == ["wait", "wait", "error"]
        assert frames[-1] == {
            "kind": "error",
            "task": "auto_split",
            "phase": "dit",
            "data": "dit exploded",
        }

    asyncio.run(scenario())


def test_generate_failure_does_not_turn_prior_image_wait_into_finish():
    async def scenario() -> None:
        fake = _FakeEntry({
            "generate": [
                _wait("generate", {"image_b64": "/tmp/generated.png"}),
                _failure("generate", "decoder exploded", system_finish=True),
            ],
        })
        stream = _Stream()

        with pytest.raises(RuntimeError, match="decoder exploded"):
            await Entry._dispatch_generate(
                fake,
                ipr={"diffusion_params": {"height": 64, "width": 64}},
                session_id="session",
                meta={},
                user_meta={},
                client_timeout=None,
                web_req=SimpleNamespace(transport=None),
                stream_resp=stream,
                full_messages=[{"role": "user", "content": "draw"}],
            )

        frames = _frames(stream)
        assert [frame["kind"] for frame in frames] == ["wait", "error"]
        assert frames[-1] == {
            "kind": "error",
            "task": "generate",
            "data": "decoder exploded",
        }

    asyncio.run(scenario())
