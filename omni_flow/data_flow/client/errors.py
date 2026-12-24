"""Backend errors and stateless publication failure classification."""
from omni_flow.utils.native_runtime.errors import detached_error


class RequestCleanupError(RuntimeError):
    def __init__(self, errors):
        self.errors = tuple(errors)
        super().__init__("Data Flow request cleanup failed: " + "; ".join(map(str, errors)))


def __getattr__(name):
    if name not in {"NativeNotFound", "NativeCapacity", "NativeMetadata", "NativeCancelled",
                    "NativeBusy", "NativeStale", "NativeQuarantined", "NativeOperationFailed"}:
        raise AttributeError(name)
    import omni_flow_data_flow_v2_native
    return getattr(omni_flow_data_flow_v2_native, name)




def publication_failure(error):
    """Exclude request cancellation from persistent session failures.

    Cancellation is still reported to the current caller. It is neither a
    publication corruption nor evidence that native IO has drained. Unknown
    exception types remain failures; classification never uses message text.
    """
    try:
        cancelled = __getattr__("NativeCancelled")
    except ImportError:
        return error
    if isinstance(error, BaseExceptionGroup):
        _cancelled, failure = error.split(cancelled)
        return failure
    return None if isinstance(error, cancelled) else error


def confirmed_operation_failure(error):
    """An observed failed operation has completed IO; it is still a failure.

    This does not prove that sibling operations have drained. Callers must
    still join their normal request cleanup before releasing any resources.
    """
    if isinstance(error, BaseExceptionGroup):
        return all(confirmed_operation_failure(item) for item in error.exceptions)
    return isinstance(error, __getattr__("NativeOperationFailed"))
