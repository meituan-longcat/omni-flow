# SPDX-License-Identifier: Apache-2.0
"""Execution-domain checked dispatch into registered loader frontends."""

from __future__ import annotations

from collections.abc import Sequence

from ..components import ComponentLoadSpec
from ..domains import ExecutionDomainSpec
from ..transforms import ModuleTransformPlan
from .checkpoint import CheckpointContractError, CheckpointManifest, ResolvedLoadPlan
from .frontends import FrontendLoadResult, LoaderFrontendRegistry


def load_component(
    *,
    domain: ExecutionDomainSpec,
    load_spec: ComponentLoadSpec,
    checkpoint: CheckpointManifest,
    tensor_prefixes: Sequence[str],
    transform_plan: ModuleTransformPlan,
    registry: LoaderFrontendRegistry,
) -> FrontendLoadResult:
    if not isinstance(domain, ExecutionDomainSpec):
        raise CheckpointContractError("load requires ExecutionDomainSpec")
    domain.require_valid()
    if load_spec.component_ref not in domain.component_refs:
        raise CheckpointContractError("component is not bound to the execution domain")
    if load_spec.dtype != domain.dtype:
        raise CheckpointContractError("component dtype differs from execution domain")
    plan = ResolvedLoadPlan.resolve(
        load_spec=load_spec,
        checkpoint=checkpoint,
        tensor_prefixes=tensor_prefixes,
        frontend_id=domain.loader.loader_id,
        execution_domain_digest=domain.digest,
        transform_plan=transform_plan,
    )
    return registry.load(plan)


__all__ = ("load_component",)
