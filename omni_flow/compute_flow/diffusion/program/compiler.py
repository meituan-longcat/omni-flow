# SPDX-License-Identifier: Apache-2.0
"""Compiler and readiness binder for diffusion V2 programs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ..capabilities import CapabilityError, CapabilityManifest
from ..domains import ExecutionDomainSpec
from ..identity import FrozenParams, stable_digest
from .ir import (
    ConditionalCase,
    ConditionalRegion,
    DiffusionProgram,
    JoinRegion,
    LoopRegion,
    MapRegion,
    OperationNode,
    ParallelRegion,
    Region,
    SequenceRegion,
    TransactionRegion,
)
from .ops import (
    AbortContract,
    EffectKind,
    OperationCatalog,
    OperationContractError,
    OperationScope,
    OperationSpec,
    OutputContract,
    OutputDisposition,
)
from .validator import ProgramValidationError, ProgramValidator

COMPILER_VERSION = "1"
_SYSTEM_PREFIX = "__system__."


class ProgramCompileError(ValueError):
    """Raised when a valid model program cannot bind to this runtime."""


@dataclass(frozen=True, slots=True)
class BoundProgram:
    """A validated program and its immutable rank-local execution domains."""

    program: DiffusionProgram
    execution_domains: tuple[ExecutionDomainSpec, ...]
    source_program_digest: str
    catalog_digest: str
    runtime_capability_digest: str
    compiler_version: str = COMPILER_VERSION
    _digest: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.program, DiffusionProgram):
            raise ProgramCompileError("program must be a DiffusionProgram")
        domains = tuple(self.execution_domains)
        if not all(isinstance(item, ExecutionDomainSpec) for item in domains):
            raise ProgramCompileError(
                "execution_domains must contain ExecutionDomainSpec"
            )
        if len({item.domain_id for item in domains}) != len(domains):
            raise ProgramCompileError("bound execution domain IDs must be unique")
        for domain in domains:
            domain.require_valid()
        object.__setattr__(
            self,
            "execution_domains",
            tuple(sorted(domains, key=lambda item: item.domain_id)),
        )
        for name in (
            "source_program_digest",
            "catalog_digest",
            "runtime_capability_digest",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64:
                raise ProgramCompileError(f"{name} must be a BLAKE2b-256 digest")
        if self.compiler_version != COMPILER_VERSION:
            raise ProgramCompileError("unsupported compiler version")
        # BoundProgram and every object reachable from it are immutable. Its
        # digest is a hot runtime identity (cursor validation runs for every
        # local and model operation), so canonicalizing the full program tree
        # on each access only adds CPU overhead without improving safety.
        object.__setattr__(
            self,
            "_digest",
            stable_digest("diffusion-v2/bound-program", self.to_dict()),
        )

    @property
    def digest(self) -> str:
        return self._digest

    def to_dict(self) -> dict[str, object]:
        return {
            "program": self.program.to_dict(),
            "execution_domains": [item.to_dict() for item in self.execution_domains],
            "source_program_digest": self.source_program_digest,
            "catalog_digest": self.catalog_digest,
            "runtime_capability_digest": self.runtime_capability_digest,
            "compiler_version": self.compiler_version,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> BoundProgram:
        if not isinstance(value, Mapping) or not all(
            isinstance(key, str) for key in value
        ):
            raise ProgramCompileError("bound program must be a string-keyed mapping")
        required = {
            "program",
            "execution_domains",
            "source_program_digest",
            "catalog_digest",
            "runtime_capability_digest",
            "compiler_version",
        }
        missing = sorted(required - set(value))
        unknown = sorted(set(value) - required)
        if missing:
            raise ProgramCompileError(
                "missing bound program fields: " + ", ".join(missing)
            )
        if unknown:
            raise ProgramCompileError(
                "unknown bound program fields: " + ", ".join(unknown)
            )
        raw_domains = value["execution_domains"]
        if isinstance(raw_domains, (str, bytes, bytearray)) or not isinstance(
            raw_domains, Sequence
        ):
            raise ProgramCompileError("execution_domains must be a sequence")
        raw_program = value["program"]
        if not isinstance(raw_program, Mapping):
            raise ProgramCompileError("program must be a mapping")
        return cls(
            program=DiffusionProgram.from_dict(raw_program),
            execution_domains=tuple(
                ExecutionDomainSpec.from_mapping(item) for item in raw_domains
            ),
            source_program_digest=value["source_program_digest"],  # type: ignore[arg-type]
            catalog_digest=value["catalog_digest"],  # type: ignore[arg-type]
            runtime_capability_digest=value["runtime_capability_digest"],  # type: ignore[arg-type]
            compiler_version=value["compiler_version"],  # type: ignore[arg-type]
        )


class ProgramCompiler:
    """Inject system guards, validate effects, and bind leaf execution domains."""

    def __init__(
        self,
        *,
        catalog: OperationCatalog,
        runtime_capabilities: CapabilityManifest,
        execution_domains: tuple[ExecutionDomainSpec, ...],
    ) -> None:
        if not isinstance(catalog, OperationCatalog):
            raise TypeError("catalog must be an OperationCatalog")
        if not isinstance(runtime_capabilities, CapabilityManifest):
            raise TypeError("runtime_capabilities must be a CapabilityManifest")
        domains = tuple(execution_domains)
        if not domains or not all(
            isinstance(item, ExecutionDomainSpec) for item in domains
        ):
            raise ProgramCompileError("compiler requires ready execution domains")
        if len({item.domain_id for item in domains}) != len(domains):
            raise ProgramCompileError("execution domain IDs must be unique")
        for domain in domains:
            domain.require_valid()
        self._catalog = catalog
        self._runtime_capabilities = runtime_capabilities
        self._domains = {item.domain_id: item for item in domains}
        self._validator = ProgramValidator()

    def compile(self, program: DiffusionProgram) -> BoundProgram:
        try:
            self._validator.validate(
                program,
                require_terminal=False,
                allow_system_ops=False,
            )
            self._validate_reserved_ids(program.root)
            self._validate_bindings(program)
            compiled_root = self._inject_root_guards(program.root, program.digest[:12])
            compiled = DiffusionProgram(
                program_id=program.program_id,
                version=program.version,
                root=compiled_root,
                inputs=program.inputs,
                outputs=program.outputs,
                required_capabilities=program.required_capabilities,
                metadata=FrozenParams(
                    {
                        **program.metadata.to_dict(),
                        "compiler_version": COMPILER_VERSION,
                        "source_program_digest": program.digest,
                    }
                ),
            )
            self._validator.validate(
                compiled,
                require_terminal=True,
                allow_system_ops=True,
            )
        except (ProgramValidationError, OperationContractError, CapabilityError) as exc:
            raise ProgramCompileError(str(exc)) from exc
        return BoundProgram(
            program=compiled,
            execution_domains=tuple(self._domains.values()),
            source_program_digest=program.digest,
            catalog_digest=self._catalog.digest,
            runtime_capability_digest=self._runtime_capabilities.digest,
        )

    def _validate_bindings(self, program: DiffusionProgram) -> None:
        if program.required_capabilities:
            self._runtime_capabilities.require(program.required_capabilities)
        for operation in self._operations(program.root):
            definition = self._catalog.validate(operation)
            leaf_required = tuple(
                sorted(
                    set(definition.required_capabilities)
                    | set(operation.required_capabilities)
                )
            )
            runtime_required = tuple(
                sorted(set(program.required_capabilities) | set(leaf_required))
            )
            if runtime_required:
                self._runtime_capabilities.require(runtime_required)
            if operation.execution_domain_id is None:
                continue
            domain = self._domains.get(operation.execution_domain_id)
            if domain is None:
                raise ProgramCompileError(
                    f"operation {operation.op_id} references unknown execution domain "
                    f"{operation.execution_domain_id!r}"
                )
            # Program capabilities such as scheduling.semantic_chunk or
            # output.streaming belong to the orchestrator.  A leaf domain is
            # required to prove only the operation/backend capabilities it
            # actually executes.
            if leaf_required:
                domain.capabilities.require(leaf_required)
            domain_components = {item.component_id for item in domain.component_refs}
            missing_components = set(operation.component_ids) - domain_components
            if missing_components:
                raise ProgramCompileError(
                    f"operation {operation.op_id} references unbound components: "
                    + ", ".join(sorted(missing_components))
                )
            for role in operation.parallel.group_roles:
                if domain.group(role) is None:
                    raise ProgramCompileError(
                        f"operation {operation.op_id} requires missing {role!r} group"
                    )
            if domain.compile_profile not in operation.compile.modes:
                raise ProgramCompileError(
                    f"operation {operation.op_id} does not allow compile profile "
                    f"{domain.compile_profile!r}"
                )

    def _validate_reserved_ids(self, root: Region) -> None:
        for identifier in self._identifiers(root):
            if identifier.startswith(_SYSTEM_PREFIX):
                raise ProgramCompileError(
                    f"model program uses compiler-reserved identifier: {identifier}"
                )

    def _inject_root_guards(self, root: Region, suffix: str) -> SequenceRegion:
        transformed = self._transform_region(root, f"root.{suffix}")
        return SequenceRegion(
            region_id=f"{_SYSTEM_PREFIX}root.{suffix}",
            children=(
                self._system_node("validate", suffix, EffectKind.PURE),
                self._system_node("admission", suffix, EffectKind.RESOURCE_ACQUIRE),
                self._system_node("abort.before", suffix, EffectKind.ABORT_SAFE_POINT),
                transformed,
                self._system_node("abort.after", suffix, EffectKind.ABORT_SAFE_POINT),
                self._system_node(
                    "cleanup",
                    suffix,
                    EffectKind.CLEANUP,
                    extra_effects=(EffectKind.RESOURCE_RELEASE,),
                ),
                self._system_node(
                    "terminal",
                    suffix,
                    EffectKind.TERMINAL_EMIT,
                    output=OutputContract(OutputDisposition.TERMINAL),
                ),
            ),
        )

    def _transform_region(self, region: Region, path: str) -> Region:
        if isinstance(region, OperationNode):
            return region
        if isinstance(region, SequenceRegion):
            return SequenceRegion(
                region.region_id,
                tuple(
                    self._transform_region(child, f"{path}.{index}")
                    for index, child in enumerate(region.children)
                ),
            )
        if isinstance(region, ParallelRegion):
            return ParallelRegion(
                region.region_id,
                tuple(
                    self._transform_region(branch, f"{path}.parallel.{index}")
                    for index, branch in enumerate(region.branches)
                ),
                region.lockstep_collectives,
            )
        if isinstance(region, JoinRegion):
            return JoinRegion(
                region.region_id,
                tuple(
                    self._transform_region(branch, f"{path}.join.{index}")
                    for index, branch in enumerate(region.branches)
                ),
                region.join,
                region.missing_policy,
                region.lockstep_collectives,
            )
        if isinstance(region, ConditionalRegion):
            return ConditionalRegion(
                region.region_id,
                tuple(
                    ConditionalCase(
                        case.case_id,
                        case.predicate,
                        self._transform_region(case.body, f"{path}.case.{index}"),
                    )
                    for index, case in enumerate(region.cases)
                ),
                self._transform_region(region.default, f"{path}.default"),
            )
        if isinstance(region, MapRegion):
            body = SequenceRegion(
                f"{_SYSTEM_PREFIX}map.body.{self._safe(path)}",
                (
                    self._system_node(
                        "abort.map", self._safe(path), EffectKind.ABORT_SAFE_POINT
                    ),
                    self._transform_region(region.body, f"{path}.map"),
                ),
            )
            return MapRegion(
                region.region_id,
                region.axis,
                region.source_artifact,
                region.item_artifact,
                body,
                region.outputs,
                region.max_items,
                region.rank_convergent,
            )
        if isinstance(region, LoopRegion):
            body = SequenceRegion(
                f"{_SYSTEM_PREFIX}loop.body.{self._safe(path)}",
                (
                    self._system_node(
                        "abort.loop", self._safe(path), EffectKind.ABORT_SAFE_POINT
                    ),
                    self._transform_region(region.body, f"{path}.loop"),
                ),
            )
            return LoopRegion(
                region.region_id,
                region.loop_kind,
                region.iteration_source,
                region.max_iterations,
                body,
                region.carried,
                region.safe_yield,
                region.rank_convergent,
            )
        transformed_body = self._transform_region(region.body, f"{path}.transaction")
        transaction_suffix = self._safe(path)
        body = SequenceRegion(
            f"{_SYSTEM_PREFIX}transaction.body.{transaction_suffix}",
            (
                self._system_node(
                    "transaction.begin", transaction_suffix, EffectKind.RESOURCE_ACQUIRE
                ),
                self._system_node(
                    "abort.transaction", transaction_suffix, EffectKind.ABORT_SAFE_POINT
                ),
                transformed_body,
                self._system_node(
                    "transaction.commit", transaction_suffix, EffectKind.COMMIT_ACK
                ),
                self._system_node(
                    "transaction.cleanup", transaction_suffix, EffectKind.CLEANUP
                ),
            ),
        )
        return TransactionRegion(region.region_id, region.transaction_name, body)

    @staticmethod
    def _safe(path: str) -> str:
        return path.replace("/", ".").replace(":", ".")

    def _system_node(
        self,
        name: str,
        suffix: str,
        effect: EffectKind,
        *,
        extra_effects: tuple[EffectKind, ...] = (),
        output: OutputContract | None = None,
    ) -> OperationNode:
        operation = OperationSpec(
            op_id=f"{_SYSTEM_PREFIX}{name}.{suffix}",
            kind=f"system.{name}",
            version=COMPILER_VERSION,
            scope=OperationScope.REQUEST,
            effects=(effect,) + extra_effects,
            abort=AbortContract(safe_point=effect is EffectKind.ABORT_SAFE_POINT),
            output=output or OutputContract(),
        )
        return OperationNode(
            node_id=f"{_SYSTEM_PREFIX}node.{name}.{suffix}",
            operation=operation,
        )

    def _operations(self, root: Region) -> tuple[OperationSpec, ...]:
        return tuple(
            region.operation
            for region in self._walk(root)
            if isinstance(region, OperationNode)
        )

    def _identifiers(self, root: Region) -> tuple[str, ...]:
        values: list[str] = []
        for region in self._walk(root):
            if isinstance(region, OperationNode):
                values.extend((region.node_id, region.operation.op_id))
            else:
                values.append(region.region_id)
        return tuple(values)

    def _walk(self, root: Region):
        yield root
        if isinstance(root, SequenceRegion):
            for child in root.children:
                yield from self._walk(child)
        elif isinstance(root, (ParallelRegion, JoinRegion)):
            for branch in root.branches:
                yield from self._walk(branch)
            if isinstance(root, JoinRegion):
                yield from self._walk(root.join)
        elif isinstance(root, ConditionalRegion):
            for case in root.cases:
                yield from self._walk(case.body)
            yield from self._walk(root.default)
        elif isinstance(root, (MapRegion, LoopRegion, TransactionRegion)):
            yield from self._walk(root.body)


__all__ = (
    "COMPILER_VERSION",
    "BoundProgram",
    "ProgramCompileError",
    "ProgramCompiler",
)
