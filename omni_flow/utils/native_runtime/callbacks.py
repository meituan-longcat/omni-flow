"""Shared Python producer closure and explicit user-hook identity boundaries."""
from __future__ import annotations

import inspect


def is_async_callable(callback):
    """Classify the actual bound body, without unwrapping user decorators.

    Special-method lookup uses the type, never an instance __call__ shadow.
    Callable instances may declare async __call__, including inherited methods
    and functools.partial bindings. A synchronous wrapper returning an awaitable
    remains synchronous business work: its body may block before returning.
    """
    from functools import partial
    while isinstance(callback, partial):
        callback = callback.func
    return (inspect.iscoroutinefunction(callback)
            or inspect.isasyncgenfunction(callback)
            or inspect.iscoroutinefunction(getattr(type(callback), '__call__', None))
            or inspect.isasyncgenfunction(getattr(type(callback), '__call__', None)))


def is_async_coroutine_callable(callback):
    """Single-completion async business callback, excluding async streams."""
    from functools import partial
    while isinstance(callback, partial):
        callback = callback.func
    return (inspect.iscoroutinefunction(callback)
            or inspect.iscoroutinefunction(getattr(type(callback), '__call__', None)))


async def close_async_iterator(iterator, *, native=None):
    if inspect.isasyncgen(iterator) and iterator.ag_frame is None:
        return
    if not callable(getattr(iterator, 'aclose', None)):
        return
    if native is None:
        raise TypeError('iterator close requires its existing native runtime provider')
    from .asyncio import call_native
    return await call_native(native.close_async_iterator_async,
                             native.NativeCompletionPort, iterator)
