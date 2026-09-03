"""Pure in-memory protocol de-duplication model."""

from __future__ import annotations

from typing import Callable, Dict

from .codec import event_to_wire
from .events import ProtocolEvent, ProtocolInvariantError
from .ids import RequestKey, canonical_serialize


class DedupInbox:
    """Accept the first canonical content for each semantic message identity.

    ``accept`` returns ``True`` for a new message and ``False`` for an exact
    retry.  Reuse of an identity for different content is always an invariant
    violation.  DataEvent, yield-facet DeliverySettlement, and activation
    terminal settlement intentionally share the ``delivery:`` namespace, so a
    delivery identity can have only one canonical terminal representation.
    """

    def __init__(
        self,
        fingerprint: Callable[[ProtocolEvent], bytes] | None = None,
    ) -> None:
        self._fingerprints: Dict[str, bytes] = {}
        self._requests: Dict[str, RequestKey] = {}
        self._fingerprint = fingerprint or self._default_fingerprint

    @staticmethod
    def _default_fingerprint(event: ProtocolEvent) -> bytes:
        return canonical_serialize(event_to_wire(event))

    def accept(self, event: ProtocolEvent) -> bool:
        key = event.dedup_key
        fingerprint = self._fingerprint(event)
        if not isinstance(fingerprint, bytes):
            raise TypeError("protocol fingerprint must be bytes")
        existing = self._fingerprints.get(key)
        if existing is None:
            self._fingerprints[key] = fingerprint
            self._requests[key] = event.request
            return True
        if existing == fingerprint:
            return False
        raise ProtocolInvariantError(
            f"protocol identity {key!r} was reused with conflicting content"
        )

    def contains(self, event: ProtocolEvent) -> bool:
        return event.dedup_key in self._fingerprints

    def discard_request(self, request: RequestKey) -> int:
        keys = [key for key, item_request in self._requests.items() if item_request == request]
        for key in keys:
            del self._requests[key]
            del self._fingerprints[key]
        return len(keys)

    def clear(self) -> None:
        self._fingerprints.clear()
        self._requests.clear()

    def __len__(self) -> int:
        return len(self._fingerprints)


__all__ = ["DedupInbox"]
