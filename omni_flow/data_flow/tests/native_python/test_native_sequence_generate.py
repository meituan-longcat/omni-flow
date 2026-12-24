"""Shared async fixture helpers retained for native Python KV/model tests.

History-backed sequence tests were removed along with ``history_info``.
"""
import asyncio
from contextlib import contextmanager
import unittest

import test_native_client as base


def query(lease, method, **kwargs):
    from omni_flow.utils.native_runtime.asyncio import call_native

    async def invoke():
        return await call_native(
            getattr(lease, method + "_async"),
            base.native.NativeCompletionPort,
            **kwargs,
        )

    return asyncio.run(invoke())


@contextmanager
def _fixture_sequence_resources(client, *, expected_close_error=None):
    """Keep a real resource facade on this exact fixture client's lifetime."""
    from test_native_resources import Resources

    memory = Resources(
        client,
        {"cpu": dict(weight="cpu", tmp="cpu")},
        model="fixture",
        revision="v1",
        request_resolver=client.resolve_request,
    )
    try:
        yield memory._resources
    finally:
        if expected_close_error is None:
            asyncio.run(memory.close_resources_async())
        else:
            with unittest.TestCase().assertRaisesRegex(
                RuntimeError, expected_close_error
            ):
                asyncio.run(memory.close_resources_async())
