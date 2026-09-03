"""Lossless per-frame contribution storage and compatibility merging."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from ..protocol import DataEvent
from .models import ContributionRecord


class ContributionStore:
    def __init__(self) -> None:
        self._records: Dict[str, List[ContributionRecord]] = defaultdict(list)
        self._delivery_ids: set[str] = set()
        self._arrival = 0

    def append(
        self,
        slot_id: str,
        event: DataEvent,
        fields: Mapping[str, Any],
    ) -> ContributionRecord | None:
        if event.delivery_id in self._delivery_ids:
            return None
        record = ContributionRecord(event, dict(fields), self._arrival)
        self._arrival += 1
        self._delivery_ids.add(event.delivery_id)
        self._records[slot_id].append(record)
        return record

    def records(self, slot_id: str | None = None) -> tuple[ContributionRecord, ...]:
        if slot_id is not None:
            return tuple(self._records.get(slot_id, ()))
        values = [record for records in self._records.values() for record in records]
        values.sort(key=lambda record: record.arrival_index)
        return tuple(values)

    def fields(self) -> set[str]:
        return {
            field
            for record in self.records()
            for field in record.fields
        }

    def merged(self, records: Iterable[ContributionRecord] | None = None) -> Dict[str, Any]:
        chosen = list(self.records() if records is None else records)
        chosen.sort(key=lambda item: item.arrival_index)
        values: dict[str, list[Any]] = defaultdict(list)
        for record in chosen:
            for field, value in record.fields.items():
                values[field].append(value)
        return {
            field: items[0] if len(items) == 1 else list(items)
            for field, items in values.items()
        }

    def clear(self) -> None:
        self._records.clear()
        self._delivery_ids.clear()

    def __len__(self) -> int:
        return sum(len(records) for records in self._records.values())


__all__ = ["ContributionStore"]
