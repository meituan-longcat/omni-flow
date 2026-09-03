from __future__ import annotations

import asyncio
import json
from collections import Counter
from types import SimpleNamespace

import aiohttp
import pytest

from omni_flow.examples.benchmark.realtime_cancel_stress import (
    cancel_cycle,
    recovery_cycle,
)


class _FakeWebSocket:
    def __init__(self, events):
        self.events = list(events)
        self.sent = []

    async def send_json(self, value):
        self.sent.append(value)

    async def receive(self):
        event = self.events.pop(0)
        return SimpleNamespace(
            type=aiohttp.WSMsgType.TEXT,
            data=json.dumps(event),
        )


class _EndlessWebSocket(_FakeWebSocket):
    def __init__(self, generation_id: str):
        super().__init__([])
        self.generation_id = generation_id
        self.receive_count = 0

    async def receive(self):
        await asyncio.sleep(0)
        self.receive_count += 1
        event_type = (
            "response.created"
            if self.receive_count == 1
            else "response.audio.delta"
        )
        return SimpleNamespace(
            type=aiohttp.WSMsgType.TEXT,
            data=json.dumps(
                {"type": event_type, "generation_id": self.generation_id}
            ),
        )


def test_cancel_cycle_waits_for_matching_audio_cancel_and_both_acks() -> None:
    async def scenario():
        ws = _FakeWebSocket(
            [
                {"type": "response.created", "generation_id": "generation-1"},
                {"type": "response.audio.delta", "generation_id": "old"},
                {"type": "response.audio.delta", "generation_id": "generation-1"},
                {"type": "input_audio_buffer.drained"},
                {"type": "response.cancelled", "generation_id": "generation-1"},
            ]
        )
        row = await cancel_cycle(
            ws,
            {"type": "input_audio_buffer.append"},
            cycle=1,
            phase_timeout=1.0,
            counts=Counter(),
        )
        return ws, row

    ws, row = asyncio.run(scenario())
    assert row["generation_id"] == "generation-1"
    assert ws.sent == [
        {"type": "input_audio_buffer.append"},
        {"type": "input_audio_buffer.commit"},
        {
            "type": "response.cancel",
            "generation_id": "generation-1",
            "reason": "realtime_cancel_stress",
        },
    ]
    assert not ws.events


def test_recovery_cycle_accepts_text_and_audio_after_done_and_drained() -> None:
    async def scenario():
        ws = _FakeWebSocket(
            [
                {"type": "response.created", "generation_id": "recovery"},
                {
                    "type": "response.text.delta",
                    "generation_id": "recovery",
                    "text": "healthy",
                },
                {
                    "type": "response.audio.delta",
                    "generation_id": "recovery",
                    "audio": "AQI=",
                },
                {"type": "response.done", "generation_id": "recovery"},
                {"type": "input_audio_buffer.drained"},
            ]
        )
        result = await recovery_cycle(
            ws,
            {"type": "input_audio_buffer.append"},
            phase_timeout=1.0,
            counts=Counter(),
        )
        return ws, result

    ws, result = asyncio.run(scenario())
    assert result["generation_id"] == "recovery"
    assert result["text"] == "healthy"
    assert result["audio_deltas"] == 1
    assert not ws.events


def test_recovery_cycle_accepts_audio_only_after_done_and_drained() -> None:
    async def scenario():
        ws = _FakeWebSocket(
            [
                {"type": "response.created", "generation_id": "recovery"},
                {
                    "type": "response.audio.delta",
                    "generation_id": "recovery",
                    "audio": "AQI=",
                },
                {"type": "response.done", "generation_id": "recovery"},
                {"type": "input_audio_buffer.drained"},
            ]
        )
        result = await recovery_cycle(
            ws,
            {"type": "input_audio_buffer.append"},
            phase_timeout=1.0,
            counts=Counter(),
        )
        return ws, result

    ws, result = asyncio.run(scenario())
    assert result["generation_id"] == "recovery"
    assert result["text"] == ""
    assert result["audio_deltas"] == 1
    assert not ws.events


def test_recovery_cycle_rejects_text_only_after_done_and_drained() -> None:
    async def scenario():
        ws = _FakeWebSocket(
            [
                {"type": "response.created", "generation_id": "recovery"},
                {
                    "type": "response.text.delta",
                    "generation_id": "recovery",
                    "text": "healthy",
                },
                {"type": "response.done", "generation_id": "recovery"},
                {"type": "input_audio_buffer.drained"},
            ]
        )
        with pytest.raises(RuntimeError, match="audio_deltas=0"):
            await recovery_cycle(
                ws,
                {"type": "input_audio_buffer.append"},
                phase_timeout=1.0,
                counts=Counter(),
            )

    asyncio.run(scenario())


def test_recovery_cycle_rejects_empty_modalities_after_done_and_drained() -> None:
    async def scenario():
        ws = _FakeWebSocket(
            [
                {"type": "response.created", "generation_id": "recovery"},
                {
                    "type": "response.text.delta",
                    "generation_id": "recovery",
                    "text": "  ",
                },
                {
                    "type": "response.audio.delta",
                    "generation_id": "recovery",
                    "audio": "",
                },
                {"type": "response.done", "generation_id": "recovery"},
                {"type": "input_audio_buffer.drained"},
            ]
        )
        try:
            await recovery_cycle(
                ws,
                {"type": "input_audio_buffer.append"},
                phase_timeout=1.0,
                counts=Counter(),
            )
        except RuntimeError as exc:
            assert str(exc) == (
                "recovery response incomplete: generation_id='recovery' "
                "text=False audio_deltas=0"
            )
        else:
            raise AssertionError("empty recovery modalities were accepted")

    asyncio.run(scenario())


def test_phase_deadline_is_not_reset_by_endless_delta_events() -> None:
    async def scenario():
        cancel_ws = _EndlessWebSocket("cancel-generation")
        try:
            await asyncio.wait_for(
                cancel_cycle(
                    cancel_ws,
                    {"type": "input_audio_buffer.append"},
                    cycle=7,
                    phase_timeout=0.05,
                    counts=Counter(),
                ),
                timeout=0.5,
            )
        except RuntimeError as exc:
            assert str(exc) == "cancel cycle 7 exceeded phase timeout"
        else:
            raise AssertionError("cancel cycle ignored its phase deadline")

        recovery_ws = _EndlessWebSocket("recovery-generation")
        try:
            await asyncio.wait_for(
                recovery_cycle(
                    recovery_ws,
                    {"type": "input_audio_buffer.append"},
                    phase_timeout=0.05,
                    counts=Counter(),
                ),
                timeout=0.5,
            )
        except RuntimeError as exc:
            assert str(exc) == "recovery cycle exceeded phase timeout"
        else:
            raise AssertionError("recovery cycle ignored its phase deadline")

    asyncio.run(scenario())
