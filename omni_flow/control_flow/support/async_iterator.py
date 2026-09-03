"""Async-iterator lifecycle helpers shared by execution and role adapters."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any


async def close_async_iterator(iterator: Any) -> None:
    """Close *iterator* fully, deferring cancellation of the close waiter.

    A consumer can be cancelled after ``__anext__`` returns while the producer
    is suspended at ``yield``.  ``async for`` does not close that producer in
    this case.  Run ``aclose`` in its own task so repeated cancellation of the
    consumer cannot let resource ownership escape before the producer's
    ``finally`` block has completed.

    Cancellation is restored only after the close task settles.
    """

    close = getattr(iterator, "aclose", None)
    if not callable(close):
        return

    async def close_body() -> None:
        result = close()
        if inspect.isawaitable(result):
            await result

    close_task = asyncio.create_task(
        close_body(), name="control-flow-async-iterator-close"
    )
    cancellation: asyncio.CancelledError | None = None
    while not close_task.done():
        try:
            await asyncio.shield(close_task)
        except asyncio.CancelledError as exc:
            if cancellation is None:
                cancellation = exc
    close_task.result()
    if cancellation is not None:
        raise cancellation
