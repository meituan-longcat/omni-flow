# SPDX-License-Identifier: Apache-2.0
"""Exact shared-weight identity; deliberately contains no tensor runtime."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ..artifacts import normalize_dtype
from ..identity import stable_digest


class SharedWeightManifestError(ValueError):
    """Raised when a load profile cannot prove exact storage compatibility."""


_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


def _token(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or any(char.isspace() for char in value):
        raise SharedWeightManifestError(f"{name} must be a non-empty token")
    return value


def _digest(value: object, name: str) -> str:
    if not isinstance(value, str) or not _DIGEST_RE.fullmatch(value):
        raise SharedWeightManifestError(f"{name} must be a BLAKE2b-256 digest")
    return value


def _shape(value: Sequence[int]) -> tuple[int, ...]:
    if isinstance(value, (str, bytes, bytearray)):
        raise SharedWeightManifestError("parameter shape must be an integer sequence")
    result = tuple(value)
    if not result or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0
        for item in result
    ):
        raise SharedWeightManifestError(
            "parameter shape must contain non-negative integers"
        )
    return result


@dataclass(frozen=True, slots=True)
class SharedParameterSpec:
    """One checkpoint-covered parameter in its final packed/sharded form."""

    source_fqn: str
    target_fqn: str
    shape: tuple[int, ...]
    dtype: str
    layout_digest: str

    def __post_init__(self) -> None:
        _token(self.source_fqn, "source_fqn")
        _token(self.target_fqn, "target_fqn")
        object.__setattr__(self, "shape", _shape(self.shape))
        object.__setattr__(self, "dtype", normalize_dtype(self.dtype))
        _digest(self.layout_digest, "layout_digest")

    def to_dict(self) -> dict[str, object]:
        return {
            "source_fqn": self.source_fqn,
            "target_fqn": self.target_fqn,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "layout_digest": self.layout_digest,
        }


@dataclass(frozen=True, slots=True)
class ResolvedSharedLoadProfile:
    """Complete proof required before using the existing MM sharing path.

    This first protocol version intentionally has no alias/remap field.  Two
    components share only when every field below, including resolved path and
    source/target FQNs, is identical.  Cross-path or renamed sharing requires
    the future MemoryManager manifest protocol rather than a local guess.
    """

    profile_id: str
    checkpoint_realpath: str
    revision: str
    source_partition: str
    parameters: tuple[SharedParameterSpec, ...]
    constructor_digest: str
    loader_digest: str
    postprocess_digest: str
    shard_layout_digest: str
    quantization_identity: str
    packing_version: str
    write_set: tuple[str, ...]
    checkpoint_coverage_complete: bool
    write_set_audited: bool
    follower_constructor_safe: bool
    postprocess_writes_shared: bool = False
    finalize_before_follower_bind: bool = False
    schema_version: str = "1"

    def __post_init__(self) -> None:
        _token(self.profile_id, "profile_id")
        path = Path(self.checkpoint_realpath)
        resolved = path.resolve(strict=False)
        if not path.is_absolute() or str(path) != str(resolved):
            raise SharedWeightManifestError(
                "checkpoint_realpath must be an absolute canonical path"
            )
        _token(self.revision, "revision")
        _token(self.source_partition, "source_partition")
        partition = PurePosixPath(self.source_partition)
        if (
            partition.is_absolute()
            or ".." in partition.parts
            or str(partition) != self.source_partition
        ):
            raise SharedWeightManifestError(
                "source_partition must be a canonical relative component path"
            )
        _token(self.quantization_identity, "quantization_identity")
        _token(self.packing_version, "packing_version")
        _token(self.schema_version, "schema_version")
        for name in (
            "constructor_digest",
            "loader_digest",
            "postprocess_digest",
            "shard_layout_digest",
        ):
            _digest(getattr(self, name), name)
        parameters = tuple(self.parameters)
        if not parameters or not all(
            isinstance(item, SharedParameterSpec) for item in parameters
        ):
            raise SharedWeightManifestError(
                "parameters must contain SharedParameterSpec"
            )
        targets = tuple(item.target_fqn for item in parameters)
        if len(set(targets)) != len(targets):
            raise SharedWeightManifestError(
                "parameter target_fqn values must be unique"
            )
        ordered = tuple(sorted(parameters, key=lambda item: item.target_fqn))
        object.__setattr__(self, "parameters", ordered)
        write_set = tuple(self.write_set)
        if (
            not write_set
            or not all(isinstance(item, str) and item for item in write_set)
            or len(set(write_set)) != len(write_set)
        ):
            raise SharedWeightManifestError("write_set must be non-empty and unique")
        object.__setattr__(self, "write_set", tuple(sorted(write_set)))
        if set(write_set) != set(targets):
            raise SharedWeightManifestError(
                "write_set must exactly cover all checkpoint parameters"
            )
        for name in (
            "checkpoint_coverage_complete",
            "write_set_audited",
            "follower_constructor_safe",
            "postprocess_writes_shared",
            "finalize_before_follower_bind",
        ):
            if not isinstance(getattr(self, name), bool):
                raise SharedWeightManifestError(f"{name} must be a bool")
        if not self.checkpoint_coverage_complete:
            raise SharedWeightManifestError(
                "shared loading requires complete checkpoint parameter coverage"
            )
        if not self.write_set_audited:
            raise SharedWeightManifestError(
                "shared loading requires an audited exact write set"
            )
        if not self.follower_constructor_safe:
            raise SharedWeightManifestError(
                "shared loading requires a follower-safe constructor"
            )
        if self.postprocess_writes_shared:
            raise SharedWeightManifestError(
                "shared base forbids in-place postprocess/adapter writes"
            )

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/resolved-shared-load-profile", self.to_dict()
        )

    @property
    def storage_identity_digest(self) -> str:
        values = self.to_dict()
        del values["profile_id"]
        return stable_digest("diffusion-v2/shared-storage-identity", values)

    @property
    def existing_mm_weight_root(self) -> str:
        """Return the only safe current-protocol key root.

        The current LLM/MM protocol keys by path plus target FQN.  Keeping the
        canonical path preserves exact-profile sharing with LLM.  Richer alias
        or revision identities are deliberately not projected into a fake key.
        """

        if self.source_partition == ".":
            return self.checkpoint_realpath
        return str(
            (Path(self.checkpoint_realpath) / self.source_partition).resolve(
                strict=False
            )
        )

    def require_exact_match(
        self, other: ResolvedSharedLoadProfile
    ) -> ResolvedSharedLoadProfile:
        if not isinstance(other, ResolvedSharedLoadProfile):
            raise SharedWeightManifestError(
                "shared load peer must provide ResolvedSharedLoadProfile"
            )
        if self.storage_identity_digest != other.storage_identity_digest:
            raise SharedWeightManifestError(
                "shared load profiles differ; current MM protocol permits exact matches only"
            )
        return self

    def to_dict(self) -> dict[str, object]:
        return {
            "profile_id": self.profile_id,
            "checkpoint_realpath": self.checkpoint_realpath,
            "revision": self.revision,
            "source_partition": self.source_partition,
            "parameters": [item.to_dict() for item in self.parameters],
            "constructor_digest": self.constructor_digest,
            "loader_digest": self.loader_digest,
            "postprocess_digest": self.postprocess_digest,
            "shard_layout_digest": self.shard_layout_digest,
            "quantization_identity": self.quantization_identity,
            "packing_version": self.packing_version,
            "write_set": list(self.write_set),
            "checkpoint_coverage_complete": self.checkpoint_coverage_complete,
            "write_set_audited": self.write_set_audited,
            "follower_constructor_safe": self.follower_constructor_safe,
            "postprocess_writes_shared": self.postprocess_writes_shared,
            "finalize_before_follower_bind": self.finalize_before_follower_bind,
            "schema_version": self.schema_version,
        }


class SharedLoadProfileRegistry:
    """Process-local deployment guard; it does not own shared storage."""

    def __init__(self) -> None:
        self._profiles: dict[str, ResolvedSharedLoadProfile] = {}

    def register(self, profile: ResolvedSharedLoadProfile) -> None:
        if not isinstance(profile, ResolvedSharedLoadProfile):
            raise SharedWeightManifestError(
                "profile registry requires ResolvedSharedLoadProfile"
            )
        key = profile.existing_mm_weight_root
        current = self._profiles.get(key)
        if current is not None:
            current.require_exact_match(profile)
            return
        self._profiles[key] = profile

    def profile(self, existing_mm_weight_root: str) -> ResolvedSharedLoadProfile:
        path = str(Path(existing_mm_weight_root).resolve(strict=False))
        try:
            return self._profiles[path]
        except KeyError as exc:
            raise SharedWeightManifestError(
                "shared load profile is not registered"
            ) from exc


__all__ = (
    "ResolvedSharedLoadProfile",
    "SharedLoadProfileRegistry",
    "SharedParameterSpec",
    "SharedWeightManifestError",
)
