"""Transport-only value objects.

The data-plane event model lives in :mod:`control_flow.protocol`.  Objects
in this module describe delivery and endpoint negotiation; they never create
token-path events.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Tuple

from omni_flow.control_flow.protocol.ids import PROTOCOL_VERSION, RequestKey


TRANSPORT_VERSION = "token-path-transport/v1"
DEFAULT_CAPABILITIES = (PROTOCOL_VERSION,)


class MessageFamily(str, Enum):
    DATA = "data"
    SETTLEMENT = "settlement"
    LEASE = "lease"
    RESULT = "result"


class AckStatus(str, Enum):
    DELIVERED = "delivered"
    DUPLICATE_DELIVERED = "duplicate_delivered"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class DeliveryAck:
    request: RequestKey
    message_id: str
    receiver_boot_id: str
    status: AckStatus = AckStatus.DELIVERED
    detail: str = ""


@dataclass(frozen=True)
class Endpoint:
    """A process incarnation, plus enough information to address it."""

    role: str
    instance_id: str
    boot_id: str
    ip: str = ""
    port: int = 0
    ipc_path: str = ""
    dp_idx: int | None = None

    @property
    def process_key(self) -> str:
        return f"{self.instance_id}/{self.boot_id}"


@dataclass(frozen=True)
class RouteKey:
    node_key: str
    ordinal: int = 0

    def __post_init__(self) -> None:
        if not self.node_key:
            raise ValueError("node_key must not be empty")
        if self.ordinal < 0:
            raise ValueError("route ordinal must be non-negative")

    @property
    def storage_key(self) -> str:
        return f"{self.node_key}#{self.ordinal}"


@dataclass(frozen=True, slots=True)
class TransportCapabilities:
    boot_id: str
    versions: Tuple[str, ...] = DEFAULT_CAPABILITIES

    def __post_init__(self) -> None:
        if not self.boot_id:
            raise ValueError("boot_id must not be empty")
        if not self.versions or not all(self.versions):
            raise ValueError("at least one non-empty capability is required")


class TransportError(RuntimeError):
    pass


class CapabilityMismatch(TransportError):
    pass


class BootIdMismatch(TransportError):
    pass


class HandlerNotFound(TransportError):
    pass


class LateBusinessMessage(TransportError):
    pass


class DeliveryFailed(TransportError):
    pass


class RouteResolutionError(TransportError):
    pass


__all__ = [
    "TRANSPORT_VERSION",
    "DEFAULT_CAPABILITIES",
    "AckStatus",
    "BootIdMismatch",
    "CapabilityMismatch",
    "DeliveryAck",
    "DeliveryFailed",
    "Endpoint",
    "HandlerNotFound",
    "LateBusinessMessage",
    "MessageFamily",
    "RouteKey",
    "RouteResolutionError",
    "TransportCapabilities",
    "TransportError",
]
