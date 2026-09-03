"""Versioned transport envelope and explicit payload-adapter registry."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Any, Mapping, Protocol, Sequence

from omni_flow.control_flow.protocol.codec import event_from_wire, event_to_wire
from omni_flow.control_flow.protocol.events import (
    ActivationSettlement,
    ActivationTerminalSettlement,
    DataEvent,
    DeliverySettlement,
    LeaseSeal,
    LeaseSealBatch,
    ProtocolEvent,
    ResultEnvelope,
)
from omni_flow.control_flow.protocol.ids import PROTOCOL_VERSION

from .models import (
    DEFAULT_CAPABILITIES,
    TRANSPORT_VERSION,
    BootIdMismatch,
    CapabilityMismatch,
    Endpoint,
    MessageFamily,
)


_ADAPTER_MARKER = "__omni_transport_adapter_v1__"


class WireValueAdapter(Protocol):
    """Adapter for one explicitly registered non-JSON business value type."""

    @property
    def tag(self) -> str: ...

    def can_encode(self, value: Any) -> bool: ...

    def encode(self, value: Any) -> Any: ...

    def decode(self, value: Any) -> Any: ...


class AdapterRegistry:
    """Recursive registry; it never guesses a value from dict field names."""

    def __init__(self, adapters: Sequence[WireValueAdapter] = ()) -> None:
        self._adapters = tuple(adapters)
        self._by_tag = {adapter.tag: adapter for adapter in adapters}
        if len(self._by_tag) != len(self._adapters):
            raise ValueError("wire adapter tags must be unique")
        if any(not tag for tag in self._by_tag):
            raise ValueError("wire adapter tags must not be empty")

    def __bool__(self) -> bool:
        return bool(self._adapters)

    def encode(self, value: Any) -> Any:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        for adapter in self._adapters:
            if adapter.can_encode(value):
                return {
                    _ADAPTER_MARKER: adapter.tag,
                    "value": self.encode(adapter.encode(value)),
                }
        if isinstance(value, Mapping):
            if _ADAPTER_MARKER in value:
                raise ValueError(f"business mapping uses reserved key {_ADAPTER_MARKER!r}")
            if not all(isinstance(key, str) for key in value):
                raise TypeError("wire mappings require string keys")
            return {key: self.encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.encode(item) for item in value]
        raise TypeError(
            f"no explicit wire adapter registered for {type(value).__name__}"
        )

    def encode_for_fingerprint(self, value: Any) -> Any:
        """Build a canonical semantic value without changing local payloads.

        Raw tensors are valid on the baseline same-process path (notably a
        nested ``input_request`` consumed by a local parser), but they are not
        valid wire values.  Fingerprinting that local delivery must therefore
        understand tensors without making ``encode()`` silently permit them
        on a remote hop.
        """

        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        for adapter in self._adapters:
            if adapter.can_encode(value):
                return {
                    _ADAPTER_MARKER: adapter.tag,
                    "value": self.encode_for_fingerprint(adapter.encode(value)),
                }
        try:
            import torch
        except ImportError:  # pragma: no cover - tensors cannot exist then
            torch = None
        if torch is not None and isinstance(value, torch.Tensor):
            detached = value.detach().contiguous().cpu()
            raw = detached.view(torch.uint8).numpy().tobytes()
            return {
                "__omni_fingerprint_tensor_v1__": {
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
            }
        if isinstance(value, Mapping):
            if _ADAPTER_MARKER in value:
                raise ValueError(
                    f"business mapping uses reserved key {_ADAPTER_MARKER!r}"
                )
            if not all(isinstance(key, str) for key in value):
                raise TypeError("wire mappings require string keys")
            return {
                key: self.encode_for_fingerprint(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self.encode_for_fingerprint(item) for item in value]
        raise TypeError(
            f"no semantic fingerprint adapter registered for {type(value).__name__}"
        )

    def decode(self, value: Any) -> Any:
        if isinstance(value, list):
            return [self.decode(item) for item in value]
        if not isinstance(value, Mapping):
            return value
        if _ADAPTER_MARKER in value:
            if set(value) != {_ADAPTER_MARKER, "value"}:
                raise ValueError("malformed transport adapter wrapper")
            tag = value[_ADAPTER_MARKER]
            adapter = self._by_tag.get(tag)
            if adapter is None:
                raise ValueError(f"unknown transport adapter tag {tag!r}")
            return adapter.decode(self.decode(value["value"]))
        return {key: self.decode(item) for key, item in value.items()}


def _endpoint_to_wire(endpoint: Endpoint | None) -> dict[str, Any] | None:
    if endpoint is None:
        return None
    return {
        "role": endpoint.role,
        "instance_id": endpoint.instance_id,
        "boot_id": endpoint.boot_id,
        "ip": endpoint.ip,
        "port": endpoint.port,
        "ipc_path": endpoint.ipc_path,
        "dp_idx": endpoint.dp_idx,
    }


def _endpoint_from_wire(value: Any) -> Endpoint | None:
    if value is None:
        return None
    expected = {"role", "instance_id", "boot_id", "ip", "port", "ipc_path", "dp_idx"}
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError("origin endpoint has invalid fields")
    return Endpoint(**value)


@dataclass(frozen=True, slots=True)
class DecodedEnvelope:
    family: MessageFamily
    graph_id: str
    target_node: str
    sender_boot_id: str
    origin: Endpoint | None
    message: ProtocolEvent


class TransportWireCodec:
    def __init__(
        self,
        *,
        adapters: Sequence[WireValueAdapter] = (),
        capabilities: Sequence[str] = DEFAULT_CAPABILITIES,
    ) -> None:
        self.adapters = AdapterRegistry(adapters)
        self.capabilities = tuple(capabilities)

    def encode(
        self,
        message: ProtocolEvent,
        *,
        family: MessageFamily,
        graph_id: str,
        target_node: str,
        sender_boot_id: str,
        target_boot_id: str,
        origin: Endpoint | None = None,
    ) -> dict[str, Any]:
        if not graph_id:
            raise ValueError("graph_id must not be empty")
        if not target_node or not sender_boot_id or not target_boot_id:
            raise ValueError("target_node and boot ids must not be empty")
        actual_family = _protocol_family(message)
        if family is not actual_family:
            raise ValueError(
                f"{type(message).__name__} must use {actual_family.value} family"
            )
        adapted = message
        if isinstance(message, DataEvent):
            adapted = replace(message, payload=self.adapters.encode(message.payload))
        elif isinstance(message, ResultEnvelope):
            adapted = replace(message, data=self.adapters.encode(message.data))
        body = event_to_wire(adapted)
        return {
            "transport_version": TRANSPORT_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "capabilities": list(self.capabilities),
            "family": family.value,
            "graph_id": graph_id,
            "target_node": target_node,
            "sender_boot_id": sender_boot_id,
            "target_boot_id": target_boot_id,
            "origin": _endpoint_to_wire(origin),
            "body": body,
        }

    def decode(
        self,
        wire: Mapping[str, Any],
        *,
        local_boot_id: str,
        expected_family: MessageFamily | None = None,
    ) -> DecodedEnvelope:
        expected = {
            "transport_version", "protocol_version", "capabilities", "family",
            "graph_id", "target_node", "sender_boot_id", "target_boot_id",
            "origin", "body",
        }
        if not isinstance(wire, Mapping) or set(wire) != expected:
            raise ValueError("transport envelope fields conflict (graph_id is required)")
        if not isinstance(wire["graph_id"], str) or not wire["graph_id"]:
            raise ValueError("graph_id must be a non-empty string")
        if wire["transport_version"] != TRANSPORT_VERSION:
            raise CapabilityMismatch(
                f"unsupported transport version {wire['transport_version']!r}"
            )
        if wire["protocol_version"] != PROTOCOL_VERSION:
            raise CapabilityMismatch(
                f"unsupported protocol version {wire['protocol_version']!r}"
            )
        capabilities = wire["capabilities"]
        if not isinstance(capabilities, list) or PROTOCOL_VERSION not in capabilities:
            raise CapabilityMismatch("peer does not advertise token-path/v1")
        if wire["target_boot_id"] != local_boot_id:
            raise BootIdMismatch(
                f"message targets boot {wire['target_boot_id']!r}, local is {local_boot_id!r}"
            )
        family = MessageFamily(wire["family"])
        if expected_family is not None and family is not expected_family:
            raise ValueError(
                f"message family {family.value!r} reached {expected_family.value!r} route"
            )
        body = wire["body"]
        if not isinstance(body, Mapping):
            raise ValueError("event body must be a mapping")
        decoded_body = dict(body)
        if decoded_body.get("message_type") == "data_event":
            decoded_body["payload"] = self.adapters.decode(decoded_body["payload"])
        elif decoded_body.get("message_type") == "result_envelope":
            decoded_body["data"] = self.adapters.decode(decoded_body["data"])
        message = event_from_wire(decoded_body)
        actual_family = _protocol_family(message)
        if family is not actual_family:
            raise ValueError(
                f"decoded {type(message).__name__} conflicts with {family.value} family"
            )
        return DecodedEnvelope(
            family=family,
            graph_id=wire["graph_id"],
            target_node=wire["target_node"],
            sender_boot_id=wire["sender_boot_id"],
            origin=_endpoint_from_wire(wire["origin"]),
            message=message,
        )


def _protocol_family(message: ProtocolEvent) -> MessageFamily:
    if isinstance(message, DataEvent):
        return MessageFamily.DATA
    if isinstance(
        message,
        (DeliverySettlement, ActivationTerminalSettlement, ActivationSettlement),
    ):
        return MessageFamily.SETTLEMENT
    if isinstance(message, (LeaseSeal, LeaseSealBatch)):
        return MessageFamily.LEASE
    if isinstance(message, ResultEnvelope):
        return MessageFamily.RESULT
    raise TypeError(f"unsupported protocol event {type(message).__name__}")


__all__ = [
    "AdapterRegistry",
    "DecodedEnvelope",
    "TransportWireCodec",
    "WireValueAdapter",
]
