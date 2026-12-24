"""Thin task/thread identity adapter for native keyed ownership."""
import asyncio
import contextvars
from contextlib import contextmanager, asynccontextmanager
from threading import local, get_ident
from weakref import WeakKeyDictionary

from .asyncio import await_native, completion_scope


_held = contextvars.ContextVar('native_gate_ownership', default=())
_delegated = local()


def _task():
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None


def capture_business_ownership():
    """Explicit serial handoff; child asyncio tasks never inherit ownership."""
    task, thread = _task(), get_ident()
    owners = dict(getattr(_delegated, 'owners', {})) if task is None else {}
    owners.update((gate, owner) for gate, owner, holder, origin in _held.get()
                  if holder is task and origin == thread)
    return owners



@contextmanager
def owned_task_scope(owners):
    """Internal joined driver takes the suspended parent's serial ownership."""
    token = _held.set((*_held.get(), *((gate, owner, _task(), get_ident())
                                      for gate, owner in owners.items())))
    try:
        yield
    finally:
        _held.reset(token)

def invoke_with_ownership(owners, callback, args):
    previous = getattr(_delegated, 'owners', {})
    _delegated.owners = owners
    try:
        return callback(*args)
    finally:
        _delegated.owners = previous


class KeyedGate:
    def __init__(self, native):
        self._gate = native.NativeKeyedGate()
        self._port = native.NativeCompletionPort
        self._tasks = WeakKeyDictionary()
        self._threads = local()

    def _owner(self):
        task = _task()
        for gate, owner, holder, origin in reversed(_held.get()):
            if gate is self and holder is task and origin == get_ident():
                return owner
        if task is None:
            delegated = getattr(_delegated, 'owners', {}).get(self)
            if delegated is not None:
                return delegated
        if task is not None:
            # Monotonic native IDs avoid object-address reuse after cancellation.
            owner = self._tasks.get(task)
            if owner is None:
                owner = self._gate.new_owner()
                self._tasks[task] = owner
            return owner
        owner = getattr(self._threads, 'owner', None)
        if owner is None:
            owner = self._threads.owner = self._gate.new_owner()
        return owner

    @staticmethod
    def blocking_allowed():
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return True
        return False

    @contextmanager
    def scope(self, key):
        owner = self._owner()
        guard = self._gate.acquire(key, owner, blocking=self.blocking_allowed())
        token = _held.set((*_held.get(), (self, owner, _task(), get_ident())))
        try:
            yield
        finally:
            _held.reset(token)
            guard.close()

    @asynccontextmanager
    async def exclusive_async(self, key):
        """Non-reentrant ownership using the same native gate and observer."""
        owner = self._gate.new_owner()
        task = _task()
        cancelling = getattr(task, 'cancelling', None)
        guard = self._gate.try_acquire(key, owner) if task is not None and cancelling is not None and not cancelling() else None
        if guard is None:
            with completion_scope(self._port) as port:
                guard = await await_native(self._gate.acquire_async(
                    key, owner, asyncio.get_running_loop(), port))
        try:
            yield
        finally:
            guard.close()

    @asynccontextmanager
    async def scope_async(self, key):
        owner = self._owner()
        task = _task()
        cancelling = getattr(task, 'cancelling', None)
        # A pending Task cancellation still takes the observable await path.
        # Uncontended metadata ownership needs neither IO nor a loop wake.
        guard = self._gate.try_acquire(key, owner) if task is not None and cancelling is not None and not cancelling() else None
        if guard is None:
            with completion_scope(self._port) as port:
                guard = await await_native(self._gate.acquire_async(
                    key, owner, asyncio.get_running_loop(), port))
        token = _held.set((*_held.get(), (self, owner, _task(), get_ident())))
        try:
            yield
        finally:
            _held.reset(token)
            guard.close()
