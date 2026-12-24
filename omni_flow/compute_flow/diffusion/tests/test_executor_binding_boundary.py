"""Both executor placements enforce the same native binding contract."""
from dataclasses import replace

import pytest

from ..backbone.executor import ReferenceBackboneExecutor
from ..backbone.protocol import BackboneContractError
from ..backends.sglang.executor import SglangExecutionBackend
from ..capabilities import CapabilityError, CapabilityManifest, CapabilityResult
from ..components import ComponentContractError, ComponentState
from .test_component_executor import _component, _domain, _plan, _row
from .test_sglang_external_executor import _Endpoint


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("case", ["valid", "domain", "not_ready", "identity", "stale_handle", "missing_capability", "unsupported"])
def test_executor_binding_contract_preserves_failures(external, case):
    domain = _domain()
    if case == "unsupported":
        capabilities = CapabilityManifest("explicit-capabilities", (
            ("forward", CapabilityResult.supported()),
            ("dtype.float32", CapabilityResult.supported()),
            ("dtype.float16", CapabilityResult.unsupported("dtype unavailable")),
        ))
        domain = replace(domain, capabilities=capabilities,
                         backend_ref=replace(domain.backend_ref, capability_digest=capabilities.digest))
    component = _component(domain)
    plan = _plan(domain, component, (_row("binding", [1., 2.]),))
    handler = lambda *_: pytest.fail("binding validation must not execute numerical code")
    executor = (SglangExecutionBackend(domain, (component,), _Endpoint()) if external else
                ReferenceBackboneExecutor(domain, (component,), {("model.test.forward", "1"): handler}))
    if case == "valid":
        result = executor._validate_plan(plan)
        assert result is (None if external else handler)
        return
    if case == "domain":
        plan = replace(plan, execution_domain_digest="0" * 64)
        failure, message = BackboneContractError, "domain digest mismatch"
    elif case == "not_ready":
        plan = replace(plan, component_handles=(replace(component, state=ComponentState.FAILED),))
        failure, message = ComponentContractError, "is not ready"
    elif case == "stale_handle":
        plan = replace(plan, component_handles=(replace(component, generation=component.generation + 1),))
        failure, message = BackboneContractError, "handle mismatch"
    elif case == "identity":
        wrong = replace(component, component_ref=replace(component.component_ref, weight_identity="test:other@1"))
        plan = replace(plan, component_handles=(wrong,))
        failure, message = ComponentContractError, "identity does not match binding"
    else:
        plan = replace(plan, operation=replace(plan.operation, required_capabilities=("dtype.float16",)))
        failure = CapabilityError
        message = "UNSUPPORTED.*dtype unavailable" if case == "unsupported" else "dtype.float16: not declared"
    with pytest.raises(failure, match=message):
        executor._validate_plan(plan)
