"""Backend-independent page capacity and slot geometry values."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PageCapacityDemand:
    shared_keys: tuple = ()
    private_pages: int = 0

    @property
    def total_pages(self):
        return len(self.shared_keys) + self.private_pages


@dataclass(frozen=True)
class PageSlotAssignment:
    """Immutable read slots, an optional writable COW slot, and private slots."""

    read_slots: tuple[int, ...]
    cow_slot: int | None
    private_slots: tuple[int, ...]

    @property
    def matched(self):
        return self.read_slots + (() if self.cow_slot is None else (self.cow_slot,))

    @property
    def new(self):
        return self.private_slots

    @property
    def writable_slots(self):
        return (() if self.cow_slot is None else (self.cow_slot,)) + self.private_slots

    @property
    def position_slots(self):
        return self.read_slots + self.writable_slots
