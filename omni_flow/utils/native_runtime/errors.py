"""Exception snapshots for native receipts that outlive Python caller frames."""
from dataclasses import dataclass
from asyncio import CancelledError


class OwnedFutureCancelled(CancelledError):
    """Issued only by a native owned Future after successful physical return.

    Business callbacks must raise ordinary CancelledError; they cannot certify
    the completion of an enclosing native owner.
    """


def clear_completed_frames(error):
    """Clear completed frames through the shared native runtime."""
    from omni_flow_data_flow_v2_native import clear_completed_error_frames
    clear_completed_error_frames(error)


def detached_error(error):
    """Native exception snapshot; no borrowed caller frames are retained."""
    from omni_flow_data_flow_v2_native import snapshot_error
    return snapshot_error(error)


class EngineTerminalUnconfirmed(RuntimeError):
    """The engine has not proved it stopped accessing request memory."""


@dataclass(frozen=True)
class EnginePreDispatchDrained:
    """Completed preparation cleanup for a request never sent to the engine.

    Carried on the original failure so cancellation and failure types survive.
    This receipt is issued only after all accepted preparation IO has drained.
    """
    rid: str
