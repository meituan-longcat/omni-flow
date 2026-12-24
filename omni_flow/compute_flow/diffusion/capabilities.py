"""Capability contracts used by the diffusion V2 readiness gate.

This module intentionally has no dependency on a tensor or execution runtime.  A
capability is always explicit: absence is not treated as support and an
intersection never silently falls back to another implementation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
import re
from typing import ClassVar

from .identity import FrozenParams, stable_digest


_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:/-]{0,159}$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+~-]{0,63}$")


class CapabilityError(ValueError):
    """Raised when a capability contract cannot satisfy a hard requirement."""


class CapabilityStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    NOT_APPLICABLE = "NOT_APPLICABLE"


def _check_name(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not _NAME_RE.fullmatch(value):
        raise ValueError(
            f"{field_name} must match {_NAME_RE.pattern!r}; got {value!r}"
        )
    return value


def _check_version(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not _VERSION_RE.fullmatch(value):
        raise ValueError(f"{field_name} is not a pinned version: {value!r}")
    if value.lower() in {"latest", "main", "master", "head"}:
        raise ValueError(f"{field_name} must be pinned; got {value!r}")
    return value


def _check_capability_name(value: object) -> str:
    return _check_name(value, field_name="capability name").lower()


def _reject_unknown(mapping: Mapping[str, object], allowed: set[str], *, kind: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"unknown {kind} fields: {', '.join(unknown)}")


@dataclass(frozen=True, slots=True)
class CapabilityResult:
    """The explicit result for one named capability.

    ``details`` is deliberately schema-agnostic.  It is frozen recursively and
    intersections reject incompatible non-empty detail payloads, because guessing
    how two arbitrary constraint schemas combine would be an unsafe fallback.
    """

    status: CapabilityStatus
    reason: str = ""
    details: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        try:
            status = (
                self.status
                if isinstance(self.status, CapabilityStatus)
                else CapabilityStatus(self.status)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid capability status: {self.status!r}") from exc
        object.__setattr__(self, "status", status)

        if not isinstance(self.reason, str):
            raise TypeError("capability reason must be a string")
        reason = self.reason.strip()
        if status is not CapabilityStatus.SUPPORTED and not reason:
            raise ValueError(f"{status.value} capability must include a reason")
        object.__setattr__(self, "reason", reason)

        if isinstance(self.details, FrozenParams):
            frozen = self.details
        elif isinstance(self.details, Mapping):
            frozen = FrozenParams(self.details)
        else:
            try:
                raw_items = tuple(self.details)
            except TypeError as exc:
                raise TypeError("capability details must be a mapping or key/value pairs") from exc
            as_mapping: dict[str, object] = {}
            for item in raw_items:
                if not isinstance(item, tuple) or len(item) != 2:
                    raise ValueError("capability details entries must be (key, value) pairs")
                key, value = item
                if not isinstance(key, str) or not key:
                    raise ValueError("capability detail keys must be non-empty strings")
                if key in as_mapping:
                    raise ValueError(f"duplicate capability detail: {key!r}")
                as_mapping[key] = value
            frozen = FrozenParams(as_mapping)
        object.__setattr__(self, "details", frozen)

    @classmethod
    def supported(
        cls, *, reason: str = "", details: Mapping[str, object] | None = None
    ) -> "CapabilityResult":
        return cls(CapabilityStatus.SUPPORTED, reason, details or FrozenParams())

    @classmethod
    def unsupported(
        cls, reason: str, *, details: Mapping[str, object] | None = None
    ) -> "CapabilityResult":
        return cls(CapabilityStatus.UNSUPPORTED, reason, details or FrozenParams())

    @classmethod
    def not_applicable(
        cls, reason: str, *, details: Mapping[str, object] | None = None
    ) -> "CapabilityResult":
        return cls(CapabilityStatus.NOT_APPLICABLE, reason, details or FrozenParams())

    @classmethod
    def from_value(cls, value: object) -> "CapabilityResult":
        if isinstance(value, cls):
            return value
        if isinstance(value, (CapabilityStatus, str)):
            try:
                status = value if isinstance(value, CapabilityStatus) else CapabilityStatus(value)
            except ValueError as exc:
                raise ValueError(f"invalid capability result: {value!r}") from exc
            if status is CapabilityStatus.SUPPORTED:
                return cls.supported()
            raise ValueError(f"{status.value} capability must include a reason")
        if not isinstance(value, Mapping):
            raise TypeError("capability result must be a status string or mapping")
        _reject_unknown(value, {"status", "reason", "details"}, kind="capability result")
        if "status" not in value:
            raise ValueError("capability result is missing status")
        details = value.get("details", {})
        if not isinstance(details, Mapping):
            raise TypeError("capability result details must be a mapping")
        return cls(
            status=value["status"],  # type: ignore[arg-type]
            reason=value.get("reason", ""),  # type: ignore[arg-type]
            details=details,  # type: ignore[arg-type]
        )

    @property
    def is_supported(self) -> bool:
        return self.status is CapabilityStatus.SUPPORTED

    @property
    def digest(self) -> str:
        return stable_digest("diffusion-v2/capability-result", self.to_canonical())

    def to_canonical(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "reason": self.reason,
            "details": self.details.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class CapabilityManifest:
    """Immutable, named set of explicit capability results."""

    name: str
    capabilities: tuple[tuple[str, CapabilityResult], ...]
    schema_version: str = "1"

    _ENVELOPE_FIELDS: ClassVar[set[str]] = {
        "name",
        "schema_version",
        "capabilities",
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _check_name(self.name, field_name="manifest name"))
        object.__setattr__(
            self,
            "schema_version",
            _check_version(self.schema_version, field_name="manifest schema_version"),
        )

        if isinstance(self.capabilities, Mapping):
            raw_items = tuple(self.capabilities.items())
        else:
            try:
                raw_items = tuple(self.capabilities)
            except TypeError as exc:
                raise TypeError("manifest capabilities must be a mapping or key/value pairs") from exc

        normalized: list[tuple[str, CapabilityResult]] = []
        seen: set[str] = set()
        for item in raw_items:
            if not isinstance(item, tuple) or len(item) != 2:
                raise ValueError("manifest entries must be (name, result) pairs")
            key = _check_capability_name(item[0])
            if key in seen:
                raise ValueError(f"duplicate capability: {key!r}")
            seen.add(key)
            normalized.append((key, CapabilityResult.from_value(item[1])))
        object.__setattr__(self, "capabilities", tuple(sorted(normalized)))

    @classmethod
    def from_mapping(
        cls,
        value: "CapabilityManifest | Mapping[str, object]",
        *,
        name: str | None = None,
        schema_version: str = "1",
    ) -> "CapabilityManifest":
        if isinstance(value, cls):
            if name is not None and value.name != name:
                raise ValueError(
                    f"manifest name mismatch: expected {name!r}, got {value.name!r}"
                )
            return value
        if not isinstance(value, Mapping):
            raise TypeError("capability manifest must be a mapping")

        is_envelope = "capabilities" in value or "schema_version" in value
        if is_envelope:
            _reject_unknown(value, cls._ENVELOPE_FIELDS, kind="capability manifest")
            manifest_name = value.get("name", name)
            if manifest_name is None:
                raise ValueError("capability manifest is missing name")
            if name is not None and manifest_name != name:
                raise ValueError(
                    f"manifest name mismatch: expected {name!r}, got {manifest_name!r}"
                )
            entries = value.get("capabilities")
            if not isinstance(entries, Mapping):
                raise TypeError("manifest capabilities must be a mapping")
            return cls(
                name=manifest_name,  # type: ignore[arg-type]
                schema_version=value.get("schema_version", schema_version),  # type: ignore[arg-type]
                capabilities=tuple(entries.items()),
            )

        if name is None:
            raise ValueError("name is required for a bare capability mapping")
        return cls(name=name, schema_version=schema_version, capabilities=tuple(value.items()))

    def __contains__(self, capability: object) -> bool:
        if not isinstance(capability, str):
            return False
        try:
            normalized = _check_capability_name(capability)
        except ValueError:
            return False
        return any(key == normalized for key, _ in self.capabilities)

    def get(self, capability: str) -> CapabilityResult | None:
        capability = _check_capability_name(capability)
        return next(
            (result for key, result in self.capabilities if key == capability), None
        )

    def require(self, *capabilities: str | Iterable[str]) -> "CapabilityManifest":
        names: list[str] = []
        for value in capabilities:
            if isinstance(value, str):
                names.append(value)
            else:
                names.extend(value)
        if not names:
            raise ValueError("at least one required capability must be provided")

        failures: list[str] = []
        for name in names:
            result = self.get(name)
            if result is None:
                failures.append(f"{name}: not declared")
            elif not result.is_supported:
                failures.append(f"{name}: {result.status.value} ({result.reason})")
        if failures:
            raise CapabilityError(
                f"capability requirements failed for {self.name}: " + "; ".join(failures)
            )
        return self

    def intersection(
        self,
        *others: "CapabilityManifest",
        name: str | None = None,
    ) -> "CapabilityManifest":
        manifests = (self,) + others
        if any(not isinstance(item, CapabilityManifest) for item in manifests):
            raise TypeError("capability intersection only accepts CapabilityManifest values")
        schema_versions = {item.schema_version for item in manifests}
        if len(schema_versions) != 1:
            raise CapabilityError(
                "capability manifests require an explicit schema migrator before "
                f"intersection: {', '.join(sorted(schema_versions))}"
            )
        keys = sorted({key for manifest in manifests for key, _ in manifest.capabilities})
        results: list[tuple[str, CapabilityResult]] = []

        for key in keys:
            declared: list[tuple[str, CapabilityResult]] = []
            missing: list[str] = []
            for manifest in manifests:
                result = manifest.get(key)
                if result is None:
                    missing.append(manifest.name)
                else:
                    declared.append((manifest.name, result))
            if missing:
                results.append(
                    (
                        key,
                        CapabilityResult.unsupported(
                            "not declared by " + ", ".join(sorted(missing))
                        ),
                    )
                )
                continue

            unsupported = [
                f"{source}: {result.reason}"
                for source, result in declared
                if result.status is CapabilityStatus.UNSUPPORTED
            ]
            if unsupported:
                results.append(
                    (key, CapabilityResult.unsupported("; ".join(unsupported)))
                )
                continue

            not_applicable = [
                f"{source}: {result.reason}"
                for source, result in declared
                if result.status is CapabilityStatus.NOT_APPLICABLE
            ]
            if not_applicable:
                results.append(
                    (
                        key,
                        CapabilityResult.not_applicable(
                            "; ".join(not_applicable)
                        ),
                    )
                )
                continue

            supported = [
                (source, result)
                for source, result in declared
                if result.status is CapabilityStatus.SUPPORTED
            ]
            # Every manifest declared the capability, and UNSUPPORTED/N/A have
            # already taken precedence, so all remaining results are SUPPORTED.
            if not supported:  # pragma: no cover - defensive enum exhaustiveness
                raise AssertionError("capability intersection has no terminal status")

            non_empty_details = {result.details for _, result in supported if result.details}
            if len(non_empty_details) > 1:
                results.append(
                    (
                        key,
                        CapabilityResult.unsupported(
                            "incompatible capability details from "
                            + ", ".join(source for source, _ in supported)
                        ),
                    )
                )
                continue
            details = next(iter(non_empty_details), FrozenParams())
            results.append(
                (
                    key,
                    CapabilityResult(
                        CapabilityStatus.SUPPORTED,
                        details=details,
                    ),
                )
            )

        intersection_name = name or "intersection/" + "/".join(
            manifest.name for manifest in manifests
        )
        return CapabilityManifest(
            intersection_name,
            tuple(results),
            schema_version=self.schema_version,
        )

    @property
    def digest(self) -> str:
        return stable_digest("diffusion-v2/capability-manifest", self.to_canonical())

    def to_canonical(self) -> dict[str, object]:
        return {
            "name": self.name,
            "schema_version": self.schema_version,
            "capabilities": {
                key: result.to_canonical() for key, result in self.capabilities
            },
        }


def intersect_manifests(
    *manifests: CapabilityManifest, name: str | None = None
) -> CapabilityManifest:
    """Functional form useful for readiness compilers assembling a dynamic list."""

    if not manifests:
        raise ValueError("at least one capability manifest is required")
    return manifests[0].intersection(*manifests[1:], name=name)


SUPPORTED = CapabilityStatus.SUPPORTED
UNSUPPORTED = CapabilityStatus.UNSUPPORTED
NOT_APPLICABLE = CapabilityStatus.NOT_APPLICABLE


__all__ = [
    "CapabilityError",
    "CapabilityManifest",
    "CapabilityResult",
    "CapabilityStatus",
    "NOT_APPLICABLE",
    "SUPPORTED",
    "UNSUPPORTED",
    "intersect_manifests",
]
