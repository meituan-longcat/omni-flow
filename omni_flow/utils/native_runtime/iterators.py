"""Lazy iterator adaptation with explicit close, including before first pull."""
from contextlib import nullcontext


class MappedIterator:
    """Map opaque business frames without changing their execution thread.

    The caller owns scheduling and calls every method on the same business
    lane. Context is entered for each step/close; iterator-local ContextVars
    remain owned by that lane across yields.
    """
    def __init__(self, source, convert, context=nullcontext):
        self._source = source
        self._iterator = None
        self._convert = convert
        self._context = context
        self._closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if self._closed:
            raise StopIteration
        with self._context():
            if self._iterator is None:
                self._iterator = iter(self._source)
            return self._convert(next(self._iterator))

    def close(self):
        if self._closed:
            return
        self._closed = True
        # Distinct child iterators may borrow resources owned by the factory.
        owner = self._source
        source = self._source if self._iterator is None else self._iterator
        self._source = self._iterator = None
        try:
            with self._context():
                close = getattr(source, 'close', None)
                if callable(close):
                    close()
        finally:
            source = close = owner = None


class BusinessIterator:
    """Drive a synchronous iterator and its close on one native business session.

    Creation can pass its existing session so thread-local state and Context
    survive from the callback through the final close. MM waits are not part of
    this adapter; it only invokes Python iterator methods.
    """
    def __init__(self, native, source, session=None, *, observer=None):
        self._observer = observer
        self._native = native
        self._session = session if session is not None else native.NativeBusinessSession()
        self._source = source
        self._iterator = None
        self._closed = False
        self._stepping = False

    def __aiter__(self):
        return self

    def _step(self):
        if self._closed:
            return True, None
        observer = self._observer
        if observer is not None:
            self._observer = None
            try:
                observer('_python_iterator_ready')
                observer('_python_first_next_enter')
            except Exception:
                # Diagnostics never own or abandon accepted computation.
                pass
        try:
            if self._iterator is None:
                self._iterator = iter(self._source)
            try:
                return False, next(self._iterator)
            except StopIteration:
                return True, None
        finally:
            if observer is not None:
                try:
                    observer('_python_first_next_exit')
                except Exception:
                    pass

    async def __anext__(self):
        from .asyncio import call_business
        if self._closed:
            raise StopAsyncIteration
        if self._stepping:
            raise RuntimeError('business iterator step already pending')
        self._stepping = True
        try:
            done, value = await call_business(
                self._session, self._native.NativeCompletionPort, self._step)
            if done:
                raise StopAsyncIteration
            return value
        finally:
            self._stepping = False
            value = None

    def _close(self):
        if self._closed:
            return
        self._closed = True
        self._observer = None
        # Distinct child iterators may borrow resources owned by the factory.
        owner = self._source
        source = self._source if self._iterator is None else self._iterator
        self._source = self._iterator = None
        try:
            close = getattr(source, 'close', None)
            if callable(close):
                close()
        finally:
            source = close = owner = None

    async def aclose(self):
        from .asyncio import call_business
        if self._closed:
            return
        try:
            await call_business(self._session, self._native.NativeCompletionPort, self._close)
        finally:
            if self._closed:
                self._session = None


class FinalizingAsyncIterator:
    """Close a business source before releasing its native membership token.

    Unlike a generator's finally block, explicit close also runs before the
    first pull and when __aiter__ fails. This adapter owns no MM lifecycle;
    finalization only returns the caller's existing native membership.
    """
    def __init__(self, source, finalize, *, native):
        self._native = native
        self._source = source
        self._iterator = None
        self._finalize = finalize
        self._closing = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._finalize is None:
            raise StopAsyncIteration
        if self._closing:
            raise RuntimeError('business iterator close already pending')
        try:
            if self._iterator is None:
                self._iterator = self._source.__aiter__()
            return await self._iterator.__anext__()
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self):
        if self._finalize is None:
            return
        if self._closing:
            raise RuntimeError('business iterator close already pending')
        self._closing = True
        # A factory may own resources borrowed by a distinct child iterator.
        owner = self._source
        source = self._source if self._iterator is None else self._iterator
        self._source = self._iterator = None
        try:
            from .callbacks import close_async_iterator
            await close_async_iterator(source, native=self._native)
        finally:
            source = owner = None
            finalize, self._finalize = self._finalize, None
            self._closing = False
            finalize()


class FinalizingIterator(MappedIterator):
    """Synchronous counterpart, driven and closed on its business worker."""
    def __init__(self, source, finalize):
        super().__init__(source, lambda value: value)
        self._finalize = finalize

    def __next__(self):
        try:
            return super().__next__()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self._closed:
            return
        try:
            super().close()
        finally:
            finalize, self._finalize = self._finalize, None
            finalize()
