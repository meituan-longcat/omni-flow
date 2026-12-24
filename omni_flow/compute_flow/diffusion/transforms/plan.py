# SPDX-License-Identifier: Apache-2.0
"""Validated transform ownership and ordering for component construction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum, IntEnum

from ..identity import FrozenParams, stable_digest


class TransformPlanError(ValueError):
    """Raised when lifecycle transforms could be duplicated or reordered."""


class TransformPhase(IntEnum):
    LOAD_SHARE = 0
    SHARD = 10
    QUANTIZE = 20
    LORA_CATALOG = 30
    ATTENTION = 40
    CACHE_INSTRUMENT = 50
    COMPILE = 60
    OFFLOAD = 70
    WARMUP = 80


class TransformOwner(str, Enum):
    FRONTEND = "frontend"
    COMMON = "common"


class TransformEffect(str, Enum):
    BASE_WEIGHT_WRITE = "base_weight_write"
    PARAMETER_REPLACE = "parameter_replace"
    FORWARD_OVERRIDE = "forward_override"
    PRE_HOOK = "pre_hook"
    POST_HOOK = "post_hook"
    RESIDENCY = "residency"
    READ_ONLY = "read_only"


_TOKEN_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-:/+"
)


def _token(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or any(char not in _TOKEN_CHARS for char in value)
    ):
        raise TransformPlanError(f"{name} must be a non-empty canonical token")
    return value


def _tokens(values, name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise TransformPlanError(f"{name} must be a sequence")
    try:
        result = tuple(_token(value, name) for value in values)
    except TypeError as error:
        raise TransformPlanError(f"{name} must be a sequence") from error
    if not result or len(set(result)) != len(result):
        raise TransformPlanError(f"{name} must be non-empty and unique")
    return result


@dataclass(frozen=True, slots=True)
class TransformSpec:
    transform_id: str
    phase: TransformPhase
    owner: TransformOwner
    implementation: str
    version: str
    component_ids: tuple[str, ...]
    effects: tuple[TransformEffect, ...] = (TransformEffect.READ_ONLY,)
    required_capabilities: tuple[str, ...] = ()
    parameters: FrozenParams = field(default_factory=FrozenParams)

    def __post_init__(self) -> None:
        _token(self.transform_id, "transform_id")
        if not isinstance(self.phase, TransformPhase):
            object.__setattr__(self, "phase", TransformPhase(self.phase))
        if not isinstance(self.owner, TransformOwner):
            object.__setattr__(self, "owner", TransformOwner(self.owner))
        _token(self.implementation, "implementation")
        _token(self.version, "version")
        object.__setattr__(
            self, "component_ids", _tokens(self.component_ids, "component_ids")
        )
        effects = tuple(
            item if isinstance(item, TransformEffect) else TransformEffect(item)
            for item in self.effects
        )
        if not effects or len(set(effects)) != len(effects):
            raise TransformPlanError("effects must be non-empty and unique")
        if TransformEffect.READ_ONLY in effects and len(effects) != 1:
            raise TransformPlanError("read_only cannot be combined with write effects")
        object.__setattr__(self, "effects", effects)
        capabilities = (
            tuple(sorted(_tokens(self.required_capabilities, "required_capabilities")))
            if self.required_capabilities
            else ()
        )
        object.__setattr__(self, "required_capabilities", capabilities)
        if not isinstance(self.parameters, FrozenParams):
            object.__setattr__(self, "parameters", FrozenParams(self.parameters))
        self._require_phase_effect_compatibility()

    def _require_phase_effect_compatibility(self) -> None:
        if (
            self.phase is TransformPhase.LOAD_SHARE
            and self.owner is not TransformOwner.FRONTEND
        ):
            raise TransformPlanError("load/share must be owned by the loader frontend")
        if self.phase is TransformPhase.WARMUP and any(
            effect is not TransformEffect.READ_ONLY for effect in self.effects
        ):
            raise TransformPlanError("warmup must be read-only")
        if (
            self.phase is TransformPhase.OFFLOAD
            and TransformEffect.RESIDENCY not in self.effects
        ):
            raise TransformPlanError("offload transform must declare residency effect")
        if (
            self.phase is TransformPhase.COMPILE
            and TransformEffect.FORWARD_OVERRIDE not in self.effects
        ):
            raise TransformPlanError("compile transform must own its forward override")
        if self.phase is TransformPhase.CACHE_INSTRUMENT and not set(
            self.effects
        ).intersection(
            {
                TransformEffect.PRE_HOOK,
                TransformEffect.POST_HOOK,
                TransformEffect.FORWARD_OVERRIDE,
            }
        ):
            raise TransformPlanError(
                "cache instrumentation must declare hook/override effects"
            )

    @property
    def digest(self) -> str:
        return stable_digest(
            "diffusion-v2/module-transform",
            self.transform_id,
            int(self.phase),
            self.owner,
            self.implementation,
            self.version,
            self.component_ids,
            self.effects,
            self.required_capabilities,
            self.parameters,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "transform_id": self.transform_id,
            "phase": self.phase.name.lower(),
            "owner": self.owner.value,
            "implementation": self.implementation,
            "version": self.version,
            "component_ids": list(self.component_ids),
            "effects": [effect.value for effect in self.effects],
            "required_capabilities": list(self.required_capabilities),
            "parameters": self.parameters.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TransformSpec:
        if not isinstance(value, Mapping):
            raise TransformPlanError("transform spec must be a mapping")
        required = {
            "transform_id",
            "phase",
            "owner",
            "implementation",
            "version",
            "component_ids",
        }
        optional = {"effects", "required_capabilities", "parameters"}
        if missing := required - set(value):
            raise TransformPlanError(f"missing transform fields: {sorted(missing)}")
        if unknown := set(value) - required - optional:
            raise TransformPlanError(f"unknown transform fields: {sorted(unknown)}")
        phase = value["phase"]
        if isinstance(phase, str):
            try:
                phase = TransformPhase[phase.upper()]
            except KeyError as error:
                raise TransformPlanError(f"unknown transform phase: {phase}") from error
        return cls(
            transform_id=value["transform_id"],  # type: ignore[arg-type]
            phase=phase,  # type: ignore[arg-type]
            owner=value["owner"],  # type: ignore[arg-type]
            implementation=value["implementation"],  # type: ignore[arg-type]
            version=value["version"],  # type: ignore[arg-type]
            component_ids=value["component_ids"],  # type: ignore[arg-type]
            effects=value.get("effects", (TransformEffect.READ_ONLY,)),  # type: ignore[arg-type]
            required_capabilities=value.get("required_capabilities", ()),  # type: ignore[arg-type]
            parameters=FrozenParams(value.get("parameters", {})),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class ModuleTransformPlan:
    plan_id: str
    component_ids: tuple[str, ...]
    transforms: tuple[TransformSpec, ...]
    shared_base_read_only: bool = False
    verified_combinations: tuple[str, ...] = ()
    schema_version: str = "1"

    def __post_init__(self) -> None:
        _token(self.plan_id, "plan_id")
        _token(self.schema_version, "schema_version")
        component_ids = _tokens(self.component_ids, "component_ids")
        object.__setattr__(self, "component_ids", component_ids)
        if not isinstance(self.shared_base_read_only, bool):
            raise TransformPlanError("shared_base_read_only must be a bool")
        transforms = tuple(self.transforms)
        if not transforms or not all(
            isinstance(item, TransformSpec) for item in transforms
        ):
            raise TransformPlanError("transform plan must be non-empty")
        if len({item.transform_id for item in transforms}) != len(transforms):
            raise TransformPlanError("transform ids must be unique")
        if tuple(item.phase for item in transforms) != tuple(
            sorted(item.phase for item in transforms)
        ):
            raise TransformPlanError(
                "transforms must follow the fixed lifecycle phase order"
            )
        unknown = {
            component
            for transform in transforms
            for component in transform.component_ids
            if component not in component_ids
        }
        if unknown:
            raise TransformPlanError(
                f"transform targets unknown components: {sorted(unknown)}"
            )
        object.__setattr__(self, "transforms", transforms)
        combinations = (
            tuple(sorted(_tokens(self.verified_combinations, "verified_combinations")))
            if self.verified_combinations
            else ()
        )
        object.__setattr__(self, "verified_combinations", combinations)
        self._require_load_coverage()
        self._require_unique_owners()
        self._require_shared_base_safety()
        self._require_combination_gates()

    def _require_load_coverage(self) -> None:
        loaded = [
            component
            for transform in self.transforms
            if transform.phase is TransformPhase.LOAD_SHARE
            for component in transform.component_ids
        ]
        if sorted(loaded) != sorted(self.component_ids):
            raise TransformPlanError(
                "each component requires exactly one load/share owner"
            )

    def _require_unique_owners(self) -> None:
        exclusive_phases = {
            TransformPhase.LOAD_SHARE,
            TransformPhase.SHARD,
            TransformPhase.QUANTIZE,
            TransformPhase.ATTENTION,
            TransformPhase.CACHE_INSTRUMENT,
            TransformPhase.COMPILE,
            TransformPhase.OFFLOAD,
        }
        owners: set[tuple[str, TransformPhase]] = set()
        overrides: set[str] = set()
        for transform in self.transforms:
            for component in transform.component_ids:
                identity = (component, transform.phase)
                if transform.phase in exclusive_phases and identity in owners:
                    raise TransformPlanError(
                        f"component {component!r} has duplicate {transform.phase.name} owner"
                    )
                owners.add(identity)
                if TransformEffect.FORWARD_OVERRIDE in transform.effects:
                    if component in overrides:
                        raise TransformPlanError(
                            f"component {component!r} has multiple forward overrides"
                        )
                    overrides.add(component)

    def _require_shared_base_safety(self) -> None:
        if not self.shared_base_read_only:
            return
        for transform in self.transforms:
            if TransformEffect.BASE_WEIGHT_WRITE not in transform.effects:
                continue
            if (
                transform.owner is not TransformOwner.FRONTEND
                or transform.phase
                not in {
                    TransformPhase.LOAD_SHARE,
                    TransformPhase.SHARD,
                    TransformPhase.QUANTIZE,
                }
            ):
                raise TransformPlanError(
                    "shared base permits writes only inside the owning loader frontend before publish"
                )

    def _require_combination_gates(self) -> None:
        active = {transform.phase for transform in self.transforms}
        requirements = {
            frozenset(
                {TransformPhase.QUANTIZE, TransformPhase.LORA_CATALOG}
            ): "quantize+lora",
            frozenset(
                {TransformPhase.LORA_CATALOG, TransformPhase.COMPILE}
            ): "lora+compile",
            frozenset(
                {TransformPhase.LORA_CATALOG, TransformPhase.CACHE_INSTRUMENT}
            ): "lora+cache",
            frozenset(
                {TransformPhase.CACHE_INSTRUMENT, TransformPhase.COMPILE}
            ): "cache+compile",
            frozenset(
                {TransformPhase.COMPILE, TransformPhase.OFFLOAD}
            ): "compile+offload",
        }
        verified = set(self.verified_combinations)
        for phases, name in requirements.items():
            if phases.issubset(active) and name not in verified:
                raise TransformPlanError(
                    f"transform combination {name!r} lacks an explicit verification gate"
                )
        if (
            self.shared_base_read_only
            and TransformPhase.OFFLOAD in active
            and "shared+offload" not in verified
        ):
            raise TransformPlanError(
                "transform combination 'shared+offload' lacks an explicit verification gate"
            )

    @property
    def pre_hook_order(self) -> tuple[str, ...]:
        return tuple(
            transform.transform_id
            for transform in self.transforms
            if TransformEffect.PRE_HOOK in transform.effects
        )

    @property
    def post_hook_order(self) -> tuple[str, ...]:
        return tuple(
            reversed(
                tuple(
                    transform.transform_id
                    for transform in self.transforms
                    if TransformEffect.POST_HOOK in transform.effects
                )
            )
        )

    @property
    def digest(self) -> str:
        return stable_digest("diffusion-v2/module-transform-plan", self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "plan_id": self.plan_id,
            "component_ids": list(self.component_ids),
            "transforms": [transform.to_dict() for transform in self.transforms],
            "shared_base_read_only": self.shared_base_read_only,
            "verified_combinations": list(self.verified_combinations),
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ModuleTransformPlan:
        if not isinstance(value, Mapping):
            raise TransformPlanError("module transform plan must be a mapping")
        required = {"plan_id", "component_ids", "transforms"}
        optional = {
            "shared_base_read_only",
            "verified_combinations",
            "schema_version",
        }
        if missing := required - set(value):
            raise TransformPlanError(f"missing plan fields: {sorted(missing)}")
        if unknown := set(value) - required - optional:
            raise TransformPlanError(f"unknown plan fields: {sorted(unknown)}")
        raw_transforms = value["transforms"]
        if isinstance(raw_transforms, (str, bytes, bytearray)):
            raise TransformPlanError("transforms must be a sequence")
        try:
            transforms = tuple(
                item
                if isinstance(item, TransformSpec)
                else TransformSpec.from_dict(item)  # type: ignore[arg-type]
                for item in raw_transforms  # type: ignore[union-attr]
            )
        except TypeError as error:
            raise TransformPlanError("transforms must be a sequence") from error
        return cls(
            plan_id=value["plan_id"],  # type: ignore[arg-type]
            component_ids=value["component_ids"],  # type: ignore[arg-type]
            transforms=transforms,
            shared_base_read_only=value.get("shared_base_read_only", False),  # type: ignore[arg-type]
            verified_combinations=value.get("verified_combinations", ()),  # type: ignore[arg-type]
            schema_version=value.get("schema_version", "1"),  # type: ignore[arg-type]
        )


__all__ = (
    "ModuleTransformPlan",
    "TransformEffect",
    "TransformOwner",
    "TransformPhase",
    "TransformPlanError",
    "TransformSpec",
)
