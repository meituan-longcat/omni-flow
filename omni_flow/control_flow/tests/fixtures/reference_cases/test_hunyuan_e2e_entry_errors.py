from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from omni_flow.control_flow.roles.models import GraphCallResult
from omni_flow.examples.hunyuan_image3_pipeline.e2e.entry import Entry


class _IdentityMemoryManager:
    @staticmethod
    def get_real_tensor(value):
        return value


class _Stream:
    def __init__(self) -> None:
        self.frames: list[bytes] = []

    async def write(self, data: bytes) -> None:
        self.frames.append(data)


def test_understand_stream_does_not_hide_graph_error_before_system_finish():
    async def scenario() -> None:
        stream = _Stream()

        class FakeEntry:
            memory_manager = _IdentityMemoryManager()

            @staticmethod
            def all_to_list(value):
                return value

            @staticmethod
            def is_graph_http_cancel_result(_result):
                return False

            async def graph_call_with_cancel(
                self, *_args, on_result, on_cancel, **_kwargs
            ):
                keep = await on_result(GraphCallResult(
                    success=False,
                    session_id="session",
                    gc_id="gc",
                    error="prefix lease conflict",
                ))
                assert keep is False
                await on_cancel()
                # A producer can race with cancellation and still deliver its
                # synthetic system finish.  ERROR must remain the sole public
                # terminal frame.
                keep = await on_result(GraphCallResult(
                    success=False,
                    session_id="session",
                    gc_id="gc",
                    finish_flags_or={"__system_finish__": []},
                    kind="system_finish",
                    error="prefix lease conflict",
                ))
                assert keep is False

        with pytest.raises(RuntimeError, match="prefix lease conflict"):
            await Entry._dispatch_understand(
                FakeEntry(),
                name="understand",
                session_id="session",
                full_messages=[{"role": "user", "content": "hello"}],
                sampling_params={"max_new_tokens": 1},
                meta={},
                user_meta={},
                client_timeout=None,
                web_req=SimpleNamespace(transport=None),
                stream_resp=stream,
            )

        frames = [json.loads(item) for item in stream.frames]
        assert frames == [
            {
                "kind": "error",
                "task": "understand",
                "data": "prefix lease conflict",
            }
        ]

    asyncio.run(scenario())
