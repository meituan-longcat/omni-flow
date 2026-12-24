"""Explicit hook selection for existing SDK adapters; no execution machinery.

These pairing policies support not-yet-migrated interfaces. New business
interfaces must use explicit async overrides, without sync fallback.
"""
import sys
import weakref
from types import CodeType, FunctionType

_RAY_TRACING_MODULE = 'ray.util.tracing.tracing_helper'
_ray_injector_code = None
_ray_wrapper_codes = ()


def _wrapper_codes(module):
    global _ray_injector_code, _ray_wrapper_codes
    injector = getattr(module, '_inject_tracing_into_class', None)
    code = getattr(injector, '__code__', None)
    if code is not _ray_injector_code:
        # Cache code templates, never the actor's hooks or bound role objects.
        # Unknown Ray versions conservatively retain the SDK override path.
        wrappers = []
        if isinstance(code, CodeType):
            for factory in code.co_consts:
                if (isinstance(factory, CodeType)
                        and factory.co_name in ('span_wrapper', 'async_span_wrapper')):
                    wrappers.extend(item for item in factory.co_consts
                                    if isinstance(item, CodeType) and item.co_name == '_resume_span')
        _ray_injector_code, _ray_wrapper_codes = code, tuple(wrappers)
    return _ray_wrapper_codes


def is_default_hook(callback, default):
    """Ignore verified Ray wrappers while preserving user-supplied decorators.

    Ray copies the original function's module/name and wraps metadata. Its
    actual code and globals distinguish instrumentation from a user override,
    including one decorated with functools.wraps(default). Cloudpickle may
    recreate both code and globals, so code equality is also accepted.
    """
    function = getattr(callback, '__func__', callback)
    while function is not default:
        if (not isinstance(function, FunctionType)
                or function.__dict__.get('__ray_tracing_wrapped__') is not True
                or function.__globals__.get('__name__') != _RAY_TRACING_MODULE):
            return False
        module = sys.modules.get(_RAY_TRACING_MODULE)
        if (module is None
                or function.__globals__.get('_is_tracing_enabled')
                is not getattr(module, '_is_tracing_enabled', None)
                or function.__code__ not in _wrapper_codes(module)):
            return False
        wrapped = function.__dict__.get('__wrapped__')
        try:
            target = function.__closure__[function.__code__.co_freevars.index('method')].cell_contents
        except (AttributeError, IndexError, TypeError, ValueError):
            return False
        if target is not wrapped or wrapped is function:
            return False
        function = wrapped
    return True


__all__ = ['is_default_hook', 'async_implementation', 'paired_async_hook', 'paired_async_callback', 'explicit_async_adapter', 'require_async_override']


class _HookIdentity:
    """Non-owning identity that preserves a paired hook through cloudpickle.

    A local sync hook may own its async implementation. The reverse identity
    edge must not keep their borrowed closure alive until cyclic collection.
    Serialize the referent (with pickle's ordinary memo), never the weakref.
    """

    def __init__(self, callback):
        self.reference = weakref.ref(callback)

    def __reduce__(self):
        return type(self), (self.reference(),)


def _declared_sync(asynchronous):
    declared = getattr(asynchronous, '__native_sync_implementation__', None)
    return declared.reference() if isinstance(declared, _HookIdentity) else declared


def async_implementation(sync):
    """Declare an async implementation of this exact synchronous hook.

    Matching uses function identity, so a subclass override or user decorator
    cannot accidentally inherit permission to bypass its synchronous body.
    """
    def declare(async_callback):
        async_callback.__native_sync_implementation__ = _HookIdentity(sync)
        return async_callback
    return declare


def paired_async_hook(target, name):
    callback = getattr(target, name)
    asynchronous = getattr(target, name + '_async', None)
    declared = _declared_sync(asynchronous)
    if declared is not None and is_default_hook(callback, declared):
        return asynchronous
    return None


def require_async_override(target, name, *, optional=False):
    """Bind an async business override without executing a sync fallback.

    This only checks Python bridge metadata. The caller still awaits the
    original callback on its existing native operation owner.
    """
    from .callbacks import is_async_coroutine_callable
    asynchronous = getattr(target, name + '_async', None)
    synchronous = getattr(target, name, None)
    if optional and asynchronous is None and synchronous is None:
        return None
    if not is_async_coroutine_callable(asynchronous):
        raise TypeError(f'{name} requires an explicit {name}_async coroutine override')
    declared = _declared_sync(asynchronous)
    if declared is not None and not is_default_hook(synchronous, declared):
        raise TypeError(f'{name} requires an explicit {name}_async override for the actual compute body')
    if declared is None and synchronous is not None:
        # An inherited ordinary async default must not hide a newer sync-only
        # override either. An explicitly supplied instance async hook wins.
        instance = getattr(target, '__dict__', {})
        if name + '_async' not in instance:
            owners = type(target).__mro__
            sync_owner = next((i for i, cls in enumerate(owners) if name in vars(cls)), len(owners))
            async_owner = next((i for i, cls in enumerate(owners) if name + '_async' in vars(cls)), len(owners))
            if name in instance or sync_owner < async_owner:
                raise TypeError(f'{name} requires an explicit {name}_async override for the actual compute body')
    return asynchronous


def paired_async_callback(callback):
    """Resolve the actual bound method or an explicitly paired free function."""
    target = getattr(callback, '__self__', None)
    if target is not None:
        return paired_async_hook(target, callback.__name__)
    asynchronous = getattr(callback, 'asynchronous', None)
    declared = _declared_sync(asynchronous)
    if declared is not None and is_default_hook(callback, declared):
        return asynchronous
    return None


def explicit_async_adapter(target, defaults, name):
    """Resolve a declared async adapter without hiding a sync-only override."""
    asynchronous = getattr(target, name + '_async', None)
    default_async = getattr(defaults, name + '_async', None)
    if asynchronous is not None and not is_default_hook(asynchronous, default_async):
        return asynchronous
    default = getattr(defaults, name, None)
    if default is None and getattr(target, name, None) is None:
        return asynchronous
    if default is not None and is_default_hook(getattr(target, name, None), default):
        return asynchronous
    return None
