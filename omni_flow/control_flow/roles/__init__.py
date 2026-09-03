"""Public control-flow role surface.

Entry implementations live in :mod:`omni_flow.compute_flow.entry`.
"""

from .cancellation import (
    CancelHook,
    CancelHookInvoker,
    CancelReceipt,
    CancelReceiptState,
    HookOutcome,
    HookResult,
    HookSignatureError,
    HookStyle,
    InterfaceCancelContext,
    bind_cancel_hook,
)
from .models import GraphCallHandle, GraphCallResult, RequestMeta
from .role import NullMemoryManager, RequestCountLimitLock, RoleImpl

__all__ = [
    "CancelHook",
    "CancelHookInvoker",
    "CancelReceipt",
    "CancelReceiptState",
    "GraphCallHandle",
    "GraphCallResult",
    "HookOutcome",
    "HookResult",
    "HookSignatureError",
    "HookStyle",
    "InterfaceCancelContext",
    "NullMemoryManager",
    "RequestMeta",
    "RequestCountLimitLock",
    "RoleImpl",
    "bind_cancel_hook",
]
