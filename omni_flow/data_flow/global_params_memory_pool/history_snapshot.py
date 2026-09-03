"""Typed, compute-agnostic normalization for mutable history-pool reads.

History and KV cache intentionally have different identities:

* history is a mutable, session-addressed sequence whose metadata resolves to
  opaque *storage* page IDs;
* KV pages are immutable content identities derived by a compute backend from
  the history hash rows.

The types below preserve that boundary.  They validate the MemoryManager wire
plan and normalize one or many requested history fields, but never derive or
return KV content page IDs and never decide model-specific history policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence, Tuple


__all__ = [
    "HistoryAvailabilityError",
    "HistoryPlanError",
    "HistoryPrefixMatch",
    "HistorySessionMissingError",
    "HistorySessionPlan",
    "HistorySnapshot",
    "HistorySnapshotChangedError",
    "HistorySnapshotError",
]


class HistoryPlanError(RuntimeError):
    """A history session plan is absent or violates the wire contract."""


class HistorySessionMissingError(HistoryPlanError):
    """The requested mutable history session does not exist."""


class HistorySnapshotError(RuntimeError):
    """History field values do not match their typed session plan."""


class HistorySnapshotChangedError(HistorySnapshotError):
    """The mutable session changed while a snapshot was being read."""


class HistoryAvailabilityError(HistoryPlanError):
    """A logical history range lacks a complete physical provider prefix."""


def _wire_int(raw_plan: Mapping[str, Any], name: str, default: Any = None) -> int:
    value = raw_plan[name] if name in raw_plan else default
    if isinstance(value, bool) or not isinstance(value, int):
        raise HistoryPlanError(
            f"history page plan field {name!r} must be an integer"
        )
    return value


@dataclass(frozen=True)
class HistoryPrefixMatch:
    """Typed result of the strict session-prefix availability check."""

    exists: bool
    page_size: int
    total_len: int
    matched_page_ids: Tuple[int, ...]
    session_page_count: int
    truncated: bool
    candidate_invalid_at: int

    @classmethod
    def from_wire(cls, raw: Mapping[str, Any]) -> "HistoryPrefixMatch":
        if not isinstance(raw, Mapping):
            raise HistoryPlanError("history prefix match must be a mapping")
        exists = raw.get("exists")
        truncated = raw.get("truncated")
        if not isinstance(exists, bool):
            raise HistoryPlanError("history match field 'exists' must be a bool")
        if not isinstance(truncated, bool):
            raise HistoryPlanError(
                "history match field 'truncated' must be a bool"
            )
        page_size = _wire_int(raw, "page_size")
        total_len = _wire_int(raw, "total_len")
        matched_count = _wire_int(raw, "matched_count")
        session_page_count = _wire_int(raw, "session_page_count")
        candidate_invalid_at = _wire_int(raw, "candidate_invalid_at")
        raw_page_ids = raw.get("matched_page_ids")
        if not isinstance(raw_page_ids, (list, tuple)):
            raise HistoryPlanError(
                "history match field 'matched_page_ids' must be an array"
            )
        if any(
            isinstance(page_id, bool) or not isinstance(page_id, int)
            for page_id in raw_page_ids
        ):
            raise HistoryPlanError("history match page IDs must be integers")
        page_ids = tuple(raw_page_ids)
        if min(
            page_size, total_len, matched_count, session_page_count
        ) < 0 or candidate_invalid_at < -1:
            raise HistoryPlanError("history match contains a negative count")
        if len(page_ids) != matched_count:
            raise HistoryPlanError(
                "history match count does not match matched_page_ids"
            )
        if matched_count > session_page_count:
            raise HistoryPlanError(
                "history matched_count exceeds session_page_count"
            )
        if candidate_invalid_at >= 0 and candidate_invalid_at >= session_page_count:
            raise HistoryPlanError(
                "history candidate_invalid_at exceeds the session page range"
            )
        if candidate_invalid_at >= 0 and candidate_invalid_at != matched_count:
            raise HistoryPlanError(
                "history candidate_invalid_at must identify the first "
                "unmatched provider page"
            )
        if exists:
            if page_size <= 0:
                raise HistoryPlanError(
                    "existing history match must have a positive page_size"
                )
            if total_len > session_page_count * page_size:
                raise HistoryPlanError(
                    "history total_len exceeds its storage page coverage"
                )
        elif (
            page_size != 0
            or total_len != 0
            or matched_count != 0
            or session_page_count != 0
            or page_ids
            or candidate_invalid_at != -1
            or truncated
        ):
            raise HistoryPlanError(
                "missing history match returned non-empty session state"
            )
        return cls(
            exists=exists,
            page_size=page_size,
            total_len=total_len,
            matched_page_ids=page_ids,
            session_page_count=session_page_count,
            truncated=truncated,
            candidate_invalid_at=candidate_invalid_at,
        )

    @property
    def matched_count(self) -> int:
        return len(self.matched_page_ids)

    def require_covers(self, plan: "HistorySessionPlan") -> None:
        if not isinstance(plan, HistorySessionPlan):
            raise TypeError("history availability requires HistorySessionPlan")
        if not self.exists:
            raise HistorySessionMissingError(
                f"history session does not exist: {plan.session_id!r}"
            )
        if self.page_size != plan.page_size or self.total_len != plan.total_len:
            raise HistoryAvailabilityError(
                "history match and typed plan disagree on sequence shape"
            )
        start_page = plan.resolved_start_len // plan.page_size
        required_pages = len(plan.storage_page_ids)
        end_page = start_page + required_pages
        if self.session_page_count < end_page:
            raise HistoryAvailabilityError(
                "history session page count does not cover the typed plan"
            )
        if self.matched_count < end_page:
            raise HistoryAvailabilityError(
                "history provider prefix does not cover the typed plan: "
                f"matched={self.matched_count} required_end_page={end_page}"
            )
        if self.matched_page_ids[start_page:end_page] != plan.storage_page_ids:
            raise HistoryAvailabilityError(
                "history match and typed plan resolved different storage pages"
            )


def _normalize_fields(fields: Sequence[str]) -> Tuple[str, ...]:
    normalized = tuple(fields)
    if not normalized:
        raise ValueError("history read requires at least one field")
    if any(not isinstance(field, str) or not field for field in normalized):
        raise TypeError("history fields must be non-empty strings")
    if len(set(normalized)) != len(normalized):
        raise ValueError("history fields must be unique")
    return normalized


def _row_count(value: Any, *, field: str) -> int:
    """Count logical rows without importing or copying a tensor framework."""

    shape = getattr(value, "shape", None)
    if shape is not None:
        if len(shape) == 0:
            raise HistorySnapshotError(
                f"history field {field!r} is scalar; expected a row axis"
            )
        return int(shape[0])
    if isinstance(value, (list, tuple)):
        # get_global_params may return a list of page tensor views.  Count the
        # views' leading axes; ordinary tolist=True values use their list len.
        if value and all(getattr(part, "shape", None) is not None for part in value):
            return sum(_row_count(part, field=field) for part in value)
        return len(value)
    raise HistorySnapshotError(
        f"history field {field!r} has no row axis: {type(value).__name__}"
    )


@dataclass(frozen=True)
class HistorySnapshot:
    """One exact logical range read from a mutable history session."""

    session_id: str
    start_len: int
    end_len: int
    values: Mapping[str, Any]
    extra_metadata: Mapping[str, Any]

    @property
    def row_count(self) -> int:
        return self.end_len - self.start_len

    def field(self, name: str) -> Any:
        try:
            return self.values[name]
        except KeyError as exc:
            raise KeyError(f"history snapshot does not contain {name!r}") from exc


@dataclass(frozen=True)
class HistorySessionPlan:
    """Validated physical read plan for one logical history-session range.

    ``param_name`` binds the plan to the pool that produced it.
    ``storage_page_ids`` are opaque locations owned by the mutable history
    session.  A compute backend may read the hash field through this plan and
    derive a separate KV content chain; it must never pass these storage IDs
    to a KV content-prefix matcher.
    """

    session_id: str
    param_name: str
    page_size: int
    total_len: int
    storage_page_ids: Tuple[int, ...]
    resolved_start_len: int
    resolved_end_len: int
    start_in_page: int
    end_in_page: int
    extra_metadata: Mapping[str, Any]

    @classmethod
    def from_wire(
        cls,
        session_id: str,
        raw_plan: Mapping[str, Any],
        *,
        param_name: str = "history_info",
    ) -> "HistorySessionPlan":
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("history session_id must be a non-empty string")
        if not isinstance(param_name, str) or not param_name:
            raise ValueError("history param_name must be a non-empty string")
        if not isinstance(raw_plan, Mapping):
            raise HistoryPlanError("history page plan must be a mapping")
        if raw_plan.get("exists") is not True:
            raise HistorySessionMissingError(
                f"history session does not exist: {session_id!r}"
            )
        try:
            page_size = _wire_int(raw_plan, "page_size")
            total_len = _wire_int(raw_plan, "total_len")
            start_len = _wire_int(raw_plan, "resolved_start_len", 0)
            end_len = _wire_int(raw_plan, "resolved_end_len", total_len)
            start_in_page = _wire_int(raw_plan, "start_in_page", 0)
            end_in_page = _wire_int(raw_plan, "end_in_page", 0)
        except KeyError as exc:
            raise HistoryPlanError(
                f"invalid history page plan for session={session_id!r}"
            ) from exc
        if page_size <= 0:
            raise HistoryPlanError("history page_size must be positive")
        if not 0 <= start_len <= end_len <= total_len:
            raise HistoryPlanError(
                "invalid history logical range: "
                f"start={start_len} end={end_len} total={total_len}"
            )
        if not 0 <= start_in_page < page_size:
            raise HistoryPlanError(f"invalid history start_in_page={start_in_page}")
        if not 0 <= end_in_page < page_size:
            raise HistoryPlanError(f"invalid history end_in_page={end_in_page}")
        expected_start_in_page = start_len % page_size
        expected_end_in_page = end_len % page_size
        if start_in_page != expected_start_in_page:
            raise HistoryPlanError(
                "history start_in_page does not match the logical range: "
                f"actual={start_in_page} expected={expected_start_in_page} "
                f"start={start_len}"
            )
        if end_in_page != expected_end_in_page:
            raise HistoryPlanError(
                "history end_in_page does not match the logical range: "
                f"actual={end_in_page} expected={expected_end_in_page} "
                f"end={end_len}"
            )

        raw_storage_ids = raw_plan.get("storage_page_ids", ())
        if not isinstance(raw_storage_ids, (list, tuple)):
            raise HistoryPlanError("history storage_page_ids must be an array")
        storage_page_ids = []
        for page_id in raw_storage_ids:
            if not isinstance(page_id, int) or isinstance(page_id, bool):
                raise HistoryPlanError(
                    "history storage_page_ids must contain integer IDs"
                )
            storage_page_ids.append(page_id)
        expected_pages = (
            (end_len + page_size - 1) // page_size - start_len // page_size
            if end_len > start_len
            else 0
        )
        if len(storage_page_ids) != expected_pages:
            raise HistoryPlanError(
                "history storage page count does not cover the logical range: "
                f"pages={len(storage_page_ids)} expected={expected_pages} "
                f"start={start_len} end={end_len}"
            )
        metadata = raw_plan.get("extra_metadata")
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, Mapping):
            raise HistoryPlanError("history extra_metadata must be a mapping")
        return cls(
            session_id=session_id,
            param_name=param_name,
            page_size=page_size,
            total_len=total_len,
            storage_page_ids=tuple(storage_page_ids),
            resolved_start_len=start_len,
            resolved_end_len=end_len,
            start_in_page=start_in_page,
            end_in_page=end_in_page,
            extra_metadata=dict(metadata),
        )

    @property
    def row_count(self) -> int:
        return self.resolved_end_len - self.resolved_start_len

    @property
    def snapshot_identity(self) -> Tuple[Any, ...]:
        """Immutable identity used for optimistic plan/read validation.

        Redis does not currently expose a session revision in the wire plan.
        Comparing the complete logical and physical plan after the data read
        detects append/truncate/page replacement without conflating opaque
        storage IDs with KV content identity.
        """

        return (
            self.session_id,
            self.param_name,
            self.page_size,
            self.total_len,
            self.storage_page_ids,
            self.resolved_start_len,
            self.resolved_end_len,
            self.start_in_page,
            self.end_in_page,
            tuple(sorted(self.extra_metadata.items())),
        )

    def require_unchanged(self, current: "HistorySessionPlan") -> None:
        if not isinstance(current, HistorySessionPlan):
            raise TypeError("current history plan must be HistorySessionPlan")
        if self.snapshot_identity != current.snapshot_identity:
            raise HistorySnapshotChangedError(
                "history session changed during snapshot read: "
                f"session={self.session_id!r} param={self.param_name!r}"
            )

    @property
    def storage_end_len(self) -> int:
        """Exclusive end offset for a direct ``storage_page_ids`` read.

        ``resolved_end_len`` is session-global, while MemoryManager expects an
        end offset relative to the selected storage-page slice when page IDs
        are passed directly.  Keeping the conversion here prevents a backend
        from accidentally using a large session offset with a short page list.
        """

        return self.start_in_page + self.row_count

    def require_end(self, expected_end_len: int) -> "HistorySessionPlan":
        """Fail closed when a requested prefix was truncated by storage."""

        expected_end_len = int(expected_end_len)
        if self.resolved_end_len != expected_end_len:
            raise HistoryPlanError(
                "history session does not cover the required prefix: "
                f"resolved_end={self.resolved_end_len} "
                f"required_end={expected_end_len} total={self.total_len}"
            )
        return self

    def snapshot(
        self,
        fields: Sequence[str],
        raw_values: Any,
    ) -> HistorySnapshot:
        """Normalize one/many get_global_params values and check all rows."""

        names = _normalize_fields(fields)
        if isinstance(raw_values, Mapping):
            values: Dict[str, Any] = {}
            for name in names:
                if name not in raw_values:
                    raise HistorySnapshotError(f"history read omitted field {name!r}")
                values[name] = raw_values[name]
        elif len(names) == 1:
            values = {names[0]: raw_values}
        else:
            raise HistorySnapshotError(
                "a multi-field history read must return a mapping"
            )

        for name, value in values.items():
            actual_rows = _row_count(value, field=name)
            if actual_rows != self.row_count:
                raise HistorySnapshotError(
                    f"history field {name!r} row count mismatch: "
                    f"actual={actual_rows} expected={self.row_count}"
                )
        return HistorySnapshot(
            session_id=self.session_id,
            start_len=self.resolved_start_len,
            end_len=self.resolved_end_len,
            values=values,
            extra_metadata=dict(self.extra_metadata),
        )
