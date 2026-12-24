from __future__ import annotations

from dataclasses import replace

import pytest

from ..artifacts import FenceRef
from ..backends.sglang.loader import (
    SglangLoaderFrontend,
    SglangLoadRecipe,
    SglangResolvedLoaderFrontend,
)
from ..components import ComponentHandle, ComponentLoadSpec, ComponentState
from ..identity import stable_digest
from ..loading.checkpoint import (
    CheckpointContractError,
    CheckpointFormat,
    CheckpointManifest,
    CheckpointShard,
    CheckpointTensor,
    ResolvedLoadPlan,
    TiedParameterAlias,
)
from ..loading.frontends import (
    FrontendLoadResult,
    LoaderDispatchError,
    LoaderFrontendDescriptor,
    LoaderFrontendRegistry,
)
from ..loading.loader import load_component
from .test_component_executor import _domain
from ..transforms import (
    ModuleTransformPlan,
    TransformEffect,
    TransformOwner,
    TransformPhase,
    TransformSpec,
)


def _checkpoint(tmp_path) -> CheckpointManifest:
    return CheckpointManifest(
        "hf://org/model",
        str(tmp_path.resolve()),
        "0123456789abcdef",
        stable_digest("test", "checkpoint-content"),
        CheckpointFormat.SAFETENSORS,
        (
            CheckpointShard(
                "model-00002.safetensors",
                64,
                stable_digest("test", "shard-2"),
            ),
            CheckpointShard(
                "model-00001.safetensors",
                64,
                stable_digest("test", "shard-1"),
            ),
        ),
        (
            CheckpointTensor(
                "vae.weight", (2,), "float32", "model-00002.safetensors", 0, 8
            ),
            CheckpointTensor(
                "dit.bias", (2,), "float32", "model-00001.safetensors", 8, 8
            ),
            CheckpointTensor(
                "dit.weight", (2,), "float32", "model-00001.safetensors", 0, 8
            ),
        ),
        (TiedParameterAlias("dit.output_weight", "dit.weight"),),
    )


def _load_spec(domain=None) -> ComponentLoadSpec:
    domain = _domain() if domain is None else domain
    return ComponentLoadSpec(
        domain.component("dit"),
        "hf://org/model",
        "0123456789abcdef",
        "float32",
    )


def _transform_plan(component_id: str = "dit") -> ModuleTransformPlan:
    return ModuleTransformPlan(
        "dit-load",
        (component_id,),
        (
            TransformSpec(
                "load",
                TransformPhase.LOAD_SHARE,
                TransformOwner.FRONTEND,
                "loader.native",
                "1",
                (component_id,),
                (TransformEffect.BASE_WEIGHT_WRITE,),
            ),
        ),
    )


def _plan(tmp_path) -> ResolvedLoadPlan:
    domain = _domain()
    return ResolvedLoadPlan.resolve(
        load_spec=_load_spec(domain),
        checkpoint=_checkpoint(tmp_path),
        tensor_prefixes=("dit",),
        frontend_id="native",
        execution_domain_digest=domain.digest,
        transform_plan=_transform_plan(),
    )


def test_checkpoint_manifest_is_pinned_canonical_and_selective(tmp_path) -> None:
    checkpoint = _checkpoint(tmp_path)
    assert tuple(item.path for item in checkpoint.shards) == (
        "model-00001.safetensors",
        "model-00002.safetensors",
    )
    assert tuple(item.name for item in checkpoint.select(("dit",))) == (
        "dit.bias",
        "dit.weight",
    )
    with pytest.raises(CheckpointContractError, match="pinned"):
        replace(checkpoint, revision="latest")
    with pytest.raises(CheckpointContractError, match="matched no"):
        checkpoint.select(("missing",))
    assert checkpoint.select_aliases(("dit",)) == checkpoint.tied_aliases
    with pytest.raises(CheckpointContractError, match="remote_code_digest"):
        replace(checkpoint, remote_code_digest="unpinned")


def test_checkpoint_rejects_unknown_shard_range_and_alias_target(tmp_path) -> None:
    checkpoint = _checkpoint(tmp_path)
    with pytest.raises(CheckpointContractError, match="unknown shard"):
        replace(
            checkpoint,
            tensors=(replace(checkpoint.tensors[0], shard_path="unknown.safetensors"),),
        )
    with pytest.raises(CheckpointContractError, match="exceeds"):
        replace(
            checkpoint,
            tensors=(replace(checkpoint.tensors[0], byte_offset=60),),
        )
    with pytest.raises(CheckpointContractError, match="not a tensor"):
        replace(
            checkpoint,
            tied_aliases=(TiedParameterAlias("alias", "missing.weight"),),
        )
    with pytest.raises(CheckpointContractError, match="shape and dtype"):
        replace(checkpoint.tensors[0], nbytes=4)
    with pytest.raises(CheckpointContractError, match="overlap"):
        replace(
            checkpoint,
            tensors=(
                checkpoint.tensors[0],
                replace(checkpoint.tensors[1], byte_offset=4),
            ),
            tied_aliases=(),
        )


def test_resolved_plan_requires_exact_canonical_selection_and_component_coverage(
    tmp_path,
) -> None:
    plan = _plan(tmp_path)
    assert plan.selected_parameter_names == ("dit.bias", "dit.weight")
    with pytest.raises(CheckpointContractError, match="exactly match"):
        replace(plan, tensors=(plan.tensors[0],))
    wrong_transform = _transform_plan("vae")
    with pytest.raises(CheckpointContractError, match="does not cover"):
        replace(plan, transform_plan=wrong_transform)


class _Frontend:
    descriptor = LoaderFrontendDescriptor(
        "native",
        "1",
        "reference",
        (CheckpointFormat.SAFETENSORS,),
    )

    def __init__(self, mutate=None):
        self.mutate = mutate
        self.calls = 0

    def load(self, plan):
        self.calls += 1
        names = plan.selected_parameter_names
        result = FrontendLoadResult(
            ComponentHandle(
                "component/dit",
                plan.load_spec.component_ref,
                "reference",
                "cpu",
                plan.load_spec.digest,
                ready_fence=FenceRef("ready/dit", producer="native-loader"),
            ),
            plan.digest,
            plan.checkpoint.digest,
            plan.transform_plan.digest,
            plan.tensors,
            names,
            plan.tied_aliases,
        )
        return result if self.mutate is None else self.mutate(result)


def test_frontend_registry_validates_complete_result_and_ready_handle(tmp_path) -> None:
    plan = _plan(tmp_path)
    registry = LoaderFrontendRegistry()
    frontend = _Frontend()
    registry.register(frontend)
    result = registry.load(plan)
    assert result.loaded_parameters == plan.selected_parameter_names
    assert frontend.calls == 1
    with pytest.raises(LoaderDispatchError, match="already registered"):
        registry.register(_Frontend())


@pytest.mark.parametrize(
    ("mutate", "message"),
    (
        (
            lambda result: replace(result, write_set=("dit.weight",)),
            "coverage is incomplete",
        ),
        (
            lambda result: replace(
                result,
                loaded_tensors=(
                    replace(result.loaded_tensors[0], byte_offset=16),
                    result.loaded_tensors[1],
                ),
            ),
            "coverage is incomplete",
        ),
        (
            lambda result: replace(result, load_plan_digest=stable_digest("x", 1)),
            "another load plan",
        ),
        (
            lambda result: replace(result, tied_aliases=()),
            "tied-alias coverage is incomplete",
        ),
        (
            lambda result: replace(
                result,
                handle=replace(result.handle, state=ComponentState.LOADING),
            ),
            "not readiness fenced",
        ),
    ),
)
def test_frontend_registry_rejects_incomplete_or_unfenced_result(
    tmp_path, mutate, message
) -> None:
    registry = LoaderFrontendRegistry()
    registry.register(_Frontend(mutate))
    with pytest.raises(LoaderDispatchError, match=message):
        registry.load(_plan(tmp_path))


def test_loader_dispatches_from_execution_domain_without_backend_private_types(
    tmp_path,
) -> None:
    domain = _domain()
    registry = LoaderFrontendRegistry()
    registry.register(_Frontend())
    result = load_component(
        domain=domain,
        load_spec=_load_spec(domain),
        checkpoint=_checkpoint(tmp_path),
        tensor_prefixes=("dit",),
        transform_plan=_transform_plan(),
        registry=registry,
    )
    assert result.handle.component_id == "dit"
    with pytest.raises(CheckpointContractError, match="dtype differs"):
        load_component(
            domain=domain,
            load_spec=replace(_load_spec(domain), dtype="float16"),
            checkpoint=_checkpoint(tmp_path),
            tensor_prefixes=("dit",),
            transform_plan=_transform_plan(),
            registry=registry,
        )


def test_frontend_format_and_shared_weight_capabilities_fail_closed(tmp_path) -> None:
    plan = _plan(tmp_path)
    registry = LoaderFrontendRegistry()
    registry.register(
        type(
            "PtFrontend",
            (),
            {
                "descriptor": LoaderFrontendDescriptor(
                    "native", "1", "reference", (CheckpointFormat.PYTORCH_PT,)
                ),
                "load": lambda self, value: None,
            },
        )()
    )
    with pytest.raises(LoaderDispatchError, match="checkpoint format"):
        registry.load(plan)

    shared_registry = LoaderFrontendRegistry()
    shared_registry.register(_Frontend())
    shared_plan = replace(
        plan,
        load_spec=replace(plan.load_spec, shared_weight=True),
    )
    with pytest.raises(LoaderDispatchError, match="shared weights"):
        shared_registry.load(shared_plan)


def test_sglang_generic_loader_adapts_to_common_resolved_result(tmp_path) -> None:
    plan = replace(_plan(tmp_path), frontend_id="sglang")
    module = {}

    def fake_load_model(**kwargs):
        value = kwargs["build_model"]()
        kwargs["load_weights"](value)
        return value

    leaf_frontend = SglangLoaderFrontend(load_model_fn=fake_load_model)
    frontend = SglangResolvedLoaderFrontend(
        leaf_frontend,
        lambda value: SglangLoadRecipe(
            value.load_spec,
            value.checkpoint.resolved_root,
            lambda: module,
            lambda target: target.update({"loaded": True}),
        ),
        target_device="cpu",
    )
    registry = LoaderFrontendRegistry()
    registry.register(frontend)
    result = registry.load(plan)
    assert result.handle.backend_id == "sglang"
    assert result.loaded_tensors == plan.tensors
    assert result.tied_aliases == plan.tied_aliases
    assert leaf_frontend.module_for_leaf(result.handle) is module
