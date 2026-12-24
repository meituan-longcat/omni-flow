from __future__ import annotations

from dataclasses import replace

import pytest

from ..transforms import (
    ModuleTransformPlan,
    TransformEffect,
    TransformOwner,
    TransformPhase,
    TransformPlanError,
    TransformSpec,
)


def _transform(
    transform_id: str,
    phase: TransformPhase,
    *,
    owner: TransformOwner = TransformOwner.COMMON,
    effects=(TransformEffect.READ_ONLY,),
    components=("dit",),
) -> TransformSpec:
    if phase is TransformPhase.LOAD_SHARE:
        owner = TransformOwner.FRONTEND
    return TransformSpec(
        transform_id,
        phase,
        owner,
        f"impl.{transform_id}",
        "1",
        components,
        effects,
    )


def _load() -> TransformSpec:
    return _transform(
        "load",
        TransformPhase.LOAD_SHARE,
        effects=(TransformEffect.BASE_WEIGHT_WRITE,),
    )


def test_transform_plan_has_fixed_order_and_exact_load_coverage() -> None:
    warmup = _transform("warmup", TransformPhase.WARMUP)
    plan = ModuleTransformPlan("plan", ("dit",), (_load(), warmup))
    assert plan.transforms == (_load(), warmup)
    assert plan.digest == replace(plan).digest
    assert ModuleTransformPlan.from_dict(plan.to_dict()) == plan
    with pytest.raises(TransformPlanError, match="phase order"):
        replace(plan, transforms=(warmup, _load()))
    with pytest.raises(TransformPlanError, match="exactly one load"):
        ModuleTransformPlan("missing", ("dit", "vae"), (_load(),))
    with pytest.raises(TransformPlanError, match="unknown plan fields"):
        ModuleTransformPlan.from_dict({**plan.to_dict(), "typo": True})


def test_transform_spec_round_trip_rejects_unknown_phase_and_fields() -> None:
    transform = _load()
    assert TransformSpec.from_dict(transform.to_dict()) == transform
    with pytest.raises(TransformPlanError, match="unknown transform phase"):
        TransformSpec.from_dict({**transform.to_dict(), "phase": "wrong"})
    with pytest.raises(TransformPlanError, match="unknown transform fields"):
        TransformSpec.from_dict({**transform.to_dict(), "typo": True})


def test_phase_owner_and_effect_contracts_fail_closed() -> None:
    with pytest.raises(TransformPlanError, match="loader frontend"):
        replace(_load(), owner=TransformOwner.COMMON)
    with pytest.raises(TransformPlanError, match="read-only"):
        _transform(
            "warmup",
            TransformPhase.WARMUP,
            effects=(TransformEffect.PRE_HOOK,),
        )
    with pytest.raises(TransformPlanError, match="residency"):
        _transform("offload", TransformPhase.OFFLOAD)
    with pytest.raises(TransformPlanError, match="forward override"):
        _transform("compile", TransformPhase.COMPILE)


def test_duplicate_phase_owner_and_forward_override_are_rejected() -> None:
    attention = _transform(
        "attention",
        TransformPhase.ATTENTION,
        effects=(TransformEffect.PARAMETER_REPLACE,),
    )
    duplicate = replace(attention, transform_id="attention-2")
    with pytest.raises(TransformPlanError, match="duplicate ATTENTION"):
        ModuleTransformPlan("duplicate", ("dit",), (_load(), attention, duplicate))

    cache = _transform(
        "cache",
        TransformPhase.CACHE_INSTRUMENT,
        effects=(TransformEffect.FORWARD_OVERRIDE,),
    )
    compile_transform = _transform(
        "compile",
        TransformPhase.COMPILE,
        effects=(TransformEffect.FORWARD_OVERRIDE,),
    )
    with pytest.raises(TransformPlanError, match="multiple forward overrides"):
        ModuleTransformPlan(
            "override",
            ("dit",),
            (_load(), cache, compile_transform),
            verified_combinations=("cache+compile",),
        )


def test_pre_hooks_follow_plan_order_and_post_hooks_unwind_in_reverse() -> None:
    attention = _transform(
        "attention",
        TransformPhase.ATTENTION,
        effects=(TransformEffect.PRE_HOOK, TransformEffect.POST_HOOK),
    )
    cache = _transform(
        "cache",
        TransformPhase.CACHE_INSTRUMENT,
        effects=(TransformEffect.PRE_HOOK, TransformEffect.POST_HOOK),
    )
    plan = ModuleTransformPlan("hooks", ("dit",), (_load(), attention, cache))
    assert plan.pre_hook_order == ("attention", "cache")
    assert plan.post_hook_order == ("cache", "attention")


def test_shared_base_rejects_common_or_lora_in_place_writes() -> None:
    lora = _transform(
        "lora",
        TransformPhase.LORA_CATALOG,
        effects=(TransformEffect.BASE_WEIGHT_WRITE,),
    )
    with pytest.raises(TransformPlanError, match="shared base permits writes"):
        ModuleTransformPlan(
            "shared", ("dit",), (_load(), lora), shared_base_read_only=True
        )


@pytest.mark.parametrize(
    ("transforms", "combination"),
    (
        (
            (
                _transform(
                    "quant",
                    TransformPhase.QUANTIZE,
                    effects=(TransformEffect.PARAMETER_REPLACE,),
                ),
                _transform("lora", TransformPhase.LORA_CATALOG),
            ),
            "quantize+lora",
        ),
        (
            (
                _transform(
                    "cache",
                    TransformPhase.CACHE_INSTRUMENT,
                    effects=(TransformEffect.PRE_HOOK,),
                ),
                _transform(
                    "compile",
                    TransformPhase.COMPILE,
                    effects=(TransformEffect.FORWARD_OVERRIDE,),
                ),
            ),
            "cache+compile",
        ),
        (
            (
                _transform(
                    "compile",
                    TransformPhase.COMPILE,
                    effects=(TransformEffect.FORWARD_OVERRIDE,),
                ),
                _transform(
                    "offload",
                    TransformPhase.OFFLOAD,
                    effects=(TransformEffect.RESIDENCY,),
                ),
            ),
            "compile+offload",
        ),
    ),
)
def test_unverified_high_risk_combinations_are_rejected(
    transforms, combination
) -> None:
    with pytest.raises(TransformPlanError, match=combination.replace("+", r"\+")):
        ModuleTransformPlan("combo", ("dit",), (_load(), *transforms))
    ModuleTransformPlan(
        "combo-verified",
        ("dit",),
        (_load(), *transforms),
        verified_combinations=(combination,),
    )


def test_shared_offload_requires_independent_verification() -> None:
    offload = _transform(
        "offload",
        TransformPhase.OFFLOAD,
        effects=(TransformEffect.RESIDENCY,),
    )
    with pytest.raises(TransformPlanError, match=r"shared\+offload"):
        ModuleTransformPlan(
            "shared-offload",
            ("dit",),
            (_load(), offload),
            shared_base_read_only=True,
        )
