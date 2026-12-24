"""Cold numerical prefix completion precedes iterative leaf admission."""
import asyncio
from types import SimpleNamespace
import pytest
import torch

from omni_flow.compute_flow.diffusion.artifacts import ArtifactSpec
from omni_flow.compute_flow.diffusion.tests.test_sglang_paged_kv import _Facade, _generation
from omni_flow.compute_flow.diffusion.backends.sglang.paged_kv import SglangPagedKVPlanner
from omni_flow.examples.cosmos3.role_impl.diffusion import _Cosmos3Numerics


@pytest.mark.parametrize("fails", [False, True])
def test_latent_preparation_awaits_private_prefix_and_keeps_writer(monkeypatch, fails):
    import json
    from dataclasses import replace
    from omni_flow.compute_flow.diffusion.tests.test_sequence_provider import ProducerDouble, NativeClientDouble
    from omni_flow.compute_flow.diffusion.tests.test_sequence_provider import install_adapter_doubles, AsyncEndpointDouble
    install_adapter_doubles(monkeypatch)
    monkeypatch.setattr(ProducerDouble, "capabilities_json", json.dumps([
        {"participant": {"rank": 0}, "request": 1}]))
    events = []
    planner = SglangPagedKVPlanner(_Facade(), param_name="kv_cache", page_size=4,
                                  page_capacity=100, device="cpu")
    original_allocate = planner.allocate_async
    async def allocate(*args, **kwargs):
        plan = await original_allocate(*args, **kwargs)
        for owner, prepared in tuple(planner._prepared.items()):
            planner._prepared[owner] = replace(prepared, slots_by_rank={
                "0": list(prepared.assignment.position_slots)})
        return plan
    monkeypatch.setattr(planner, "allocate_async", allocate)
    class Runtime(AsyncEndpointDouble):
        device = "cpu"
        model_config = {"hidden_size": 16}
        supports_native_kv_capabilities = supports_retained_native_kv = True
        def prepare_workspace(self, *args, **kwargs):
            events.append("prepared")
            return SimpleNamespace(slot_bindings=kwargs["native_kv_slot_bindings"])
        async def prepare_workspace_async(self, *args, **kwargs):
            return self.prepare_workspace(*args, **kwargs)
        async def forward_async(self, **kwargs):
            return self.forward(**kwargs)
        def forward(self, **kwargs):
            assert events == ["prepared"]
            assert kwargs["input_ids"].tolist() == [4, 5, 6]
            assert kwargs["native_kv_retained"]
            assert kwargs["prepared_workspace"] is not None
            events.append("prefix-physical-completion")
            if fails:
                raise RuntimeError("prefix failed")
        def release_native_kv(self, capabilities):
            events.append("retire")
        def release_workspace(self, workspace):
            events.append("close")
    model = object.__new__(_Cosmos3Numerics)
    model.runtime, model.kv_planner, model._slot_plans = Runtime(), planner, {}
    model._prepare_latent = lambda *args: dict(video=torch.zeros((1,48,1,2,2)), action=None)
    generation = _generation()
    request = SimpleNamespace(request_generation=generation,
                              request_key=generation.request_key, branches=("cond", "uncond"))
    values = dict(prefix_hash_ids=(), prefix_len=0, negative_input_ids=[4,5,6])
    context = SimpleNamespace(operation=SimpleNamespace(kind="prepare_latent", outputs=(ArtifactSpec("latent", "tensor", (), "float32"),), effects=("resource_acquire",)))
    def execute():
        return asyncio.run(model.execute_local_async(request, values, SimpleNamespace(), context))
    try:
        if fails:
            with pytest.raises(RuntimeError, match="prefix failed"):
                execute()
        else:
            execute()
            plan = model._slot_plans[generation.digest]
            assert planner._materialization_states[plan.prefix_misses[1].owner_id] == "ready"
        assert events == ["prepared", "prefix-physical-completion"]
    finally:
        asyncio.run(model.release_request_async(generation))


@pytest.mark.parametrize("negative_tokens", [0, 5])
@pytest.mark.parametrize("step", [0, 1])
def test_leaf_after_prefix_preparation_counts_only_suffix_work(negative_tokens, step):
    model = object.__new__(_Cosmos3Numerics)
    model.runtime = SimpleNamespace(device="cpu")
    model.kv_planner = SimpleNamespace(page_size=4)
    model._layout = lambda *args: (5, 2, None)
    generation = _generation()
    branches = tuple(SimpleNamespace(branch_id=name) for name in
                     (("cond", "uncond") if negative_tokens else ("cond",)))
    request = SimpleNamespace(request_generation=generation, branches=branches,
                              output=SimpleNamespace(primary_product_id="action"))
    # The private prefix remains owned after its prepare forward completes.
    prefix = SimpleNamespace(page_slots=(100, 101)) if negative_tokens else None
    model._slot_plans = {generation.digest: SimpleNamespace(
        row_views=tuple(() for _ in branches),
        prefix_misses=(None, prefix) if negative_tokens else (None,))}
    latent = dict(video=torch.zeros(1, 48, 1, 2, 2), action=torch.zeros(1, 2, 64))
    context = SimpleNamespace(input=lambda name: SimpleNamespace(value=latent),
                              inputs=(), iteration_index=step)
    values = dict(diffusion_params={}, prefix_len=3,
                  negative_input_ids=list(range(negative_tokens)))
    leaf = model.plan_leaf(request, values, None, SimpleNamespace(context=context))
    assert leaf.demand.current_tokens == 7 * len(branches)
    assert leaf.demand.private_kv_pages == 2 * len(branches) + (2 if negative_tokens else 0)
    assert leaf.demand.attention_work == 7 * (3 + 7) + (7 * (negative_tokens + 7) if negative_tokens else 0)
    assert [row.executed_current_tokens for row in leaf.scheduler_rows] == [7] * len(branches)
