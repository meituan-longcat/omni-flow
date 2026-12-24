from __future__ import annotations

import types
import torch
import torch.nn as nn

from omni_flow.compute_flow.utils import shared_weight as shared
from omni_flow.compute_flow.utils.modeling.backend import (
    ModelParallelBinding,
    TensorParallelContext,
)


class _FakeParamsManager:
    def __init__(self):
        self.weights = {}
        self.loaded = set()
        self.active_readers = {}
        self.reconcile_calls = []
        self.lock_owner = None

    def acquire_device_load_lock(self, *, device, owner_id):
        assert self.lock_owner is None
        self.lock_owner = (device, owner_id)

    def release_device_load_lock(self, *, device, owner_id):
        assert self.lock_owner == (device, owner_id)
        self.lock_owner = None

    def alloc_shared_weight(self, *, name, shape, dtype, device):
        key = (device, name)
        if key in self.weights:
            return self.weights[key], False
        tensor = torch.empty(shape, dtype=dtype, device="cpu")
        self.weights[key] = tensor
        return tensor, True

    def mark_shared_weight_loaded(self, *, name, device):
        self.loaded.add((device, name))

    def get_shared_weight(self, *, name, device):
        key = (device, name)
        return self.weights.get(key) if key in self.loaded else None

    def reconcile_shared_weights(self, *, scope_prefix, device, keep_prefix=None, keep_names=None):
        assert self.lock_owner is not None
        self.reconcile_calls.append((scope_prefix, device, keep_prefix, tuple(keep_names) if keep_names is not None else None))
        keep_set = set(keep_names) if keep_names is not None else None
        to_evict = []
        kept = 0
        for key in list(self.weights):
            dev, name = key
            if dev != device or not name.startswith(scope_prefix):
                continue
            if (keep_prefix is not None and name.startswith(keep_prefix)) or (
                keep_set is not None and name in keep_set
            ):
                kept += 1
                continue
            if self.active_readers.get(key):
                kept += 1
                continue
            to_evict.append(key)
        for key in to_evict:
            self.weights.pop(key, None)
            self.loaded.discard(key)
        return len(to_evict), kept


def _make_model():
    model = nn.Module()
    model.weight = nn.Parameter(torch.zeros(4, 4))
    return model


def test_same_strategy_reuses_weights_and_skips_checkpoint_load():
    pm = _FakeParamsManager()
    manager = types.SimpleNamespace(params_manager=pm)
    binding = ModelParallelBinding(tensor=TensorParallelContext(world_size=2, rank=0))
    strategy = shared.build_strategy_prefix(backend="sglang", tp_size=2, tp_rank=0)

    load_calls = []

    def _load(model):
        load_calls.append("load")
        with torch.no_grad():
            model.weight.fill_(3.5)

    m1 = shared.load_model_shared(
        manager, "/ckpt/demo", "cpu",
        build_model=_make_model,
        load_weights=_load,
        parallel_binding=binding,
        strategy_prefix=strategy,
        skip_load_when_all_bound=True,
    )
    assert len(load_calls) == 1
    assert torch.allclose(m1.weight, torch.full((4, 4), 3.5))

    # Role switch with identical TP/EP/rank/backend reuses resident weights without reloading.
    m2 = shared.load_model_shared(
        manager, "/ckpt/demo", "cpu",
        build_model=_make_model,
        load_weights=_load,
        parallel_binding=binding,
        strategy_prefix=strategy,
        skip_load_when_all_bound=True,
    )
    assert len(load_calls) == 1
    assert torch.allclose(m2.weight, torch.full((4, 4), 3.5))
    assert isinstance(m2.weight, shared.SkipWriteParameter)


def test_strategy_change_evicts_old_prefix_before_reloading():
    pm = _FakeParamsManager()
    manager = types.SimpleNamespace(params_manager=pm)
    binding_tp2 = ModelParallelBinding(tensor=TensorParallelContext(world_size=2, rank=0))
    binding_tp4 = ModelParallelBinding(tensor=TensorParallelContext(world_size=4, rank=0))
    s_tp2 = shared.build_strategy_prefix(backend="tokenspeed", tp_size=2, tp_rank=0)
    s_tp4 = shared.build_strategy_prefix(backend="tokenspeed", tp_size=4, tp_rank=0)

    values = iter([2.0, 4.0])

    def _load(model):
        val = next(values)
        with torch.no_grad():
            model.weight.fill_(val)

    shared.load_model_shared(
        manager, "/ckpt/demo", "cpu",
        build_model=_make_model,
        load_weights=_load,
        parallel_binding=binding_tp2,
        strategy_prefix=s_tp2,
        skip_load_when_all_bound=True,
    )
    old_names = [name for _, name in pm.weights]
    assert any(s_tp2 in name for name in old_names)

    m_new = shared.load_model_shared(
        manager, "/ckpt/demo", "cpu",
        build_model=_make_model,
        load_weights=_load,
        parallel_binding=binding_tp4,
        strategy_prefix=s_tp4,
        skip_load_when_all_bound=True,
    )
    new_names = [name for _, name in pm.weights]
    assert not any(s_tp2 in name for name in new_names)
    assert any(s_tp4 in name for name in new_names)
    assert torch.allclose(m_new.weight, torch.full((4, 4), 4.0))


def test_same_strategy_reuse_still_runs_postprocess_and_evicts_orphaned_other_model():
    pm = _FakeParamsManager()
    manager = types.SimpleNamespace(params_manager=pm)
    binding = ModelParallelBinding(tensor=TensorParallelContext(world_size=2, rank=0))
    strategy = shared.build_strategy_prefix(
        backend="sglang", tp_size=2, tp_rank=0, layout_signature="q_fp8_dt_bf16"
    )

    post_calls = []
    order = []

    def _make_derived_model():
        model = _make_model()
        model.derived = None

        def _post_load():
            order.append("post_load_weights")
            model.derived = model.weight.T.contiguous()

        model.post_load_weights = _post_load
        return model

    def _load(model):
        with torch.no_grad():
            model.weight.fill_(1.25)
        model.post_load_weights()

    def _post(model):
        post_calls.append(True)
        order.append("postprocess")
        model.runtime_ready = True

    # Seed an orphaned tensor from a different model (cross-model role switch)
    pm.weights[("cpu", "_ckpt_old_model.eng_sglang__tp2_r0.weight")] = torch.ones(2, 2)
    pm.loaded.add(("cpu", "_ckpt_old_model.eng_sglang__tp2_r0.weight"))

    m1 = shared.load_model_shared(
        manager, "/ckpt/new_model", "cpu",
        build_model=_make_derived_model,
        load_weights=_load,
        postprocess=_post,
        parallel_binding=binding,
        strategy_prefix=strategy,
        skip_load_when_all_bound=True,
    )
    assert getattr(m1, "runtime_ready", False) is True
    assert m1.derived is not None and torch.allclose(m1.derived, torch.full((4, 4), 1.25))
    assert not any("_ckpt_old_model" in name for _, name in pm.weights)

    order.clear()
    m2 = shared.load_model_shared(
        manager, "/ckpt/new_model", "cpu",
        build_model=_make_derived_model,
        load_weights=_load,
        postprocess=_post,
        parallel_binding=binding,
        strategy_prefix=strategy,
        skip_load_when_all_bound=True,
    )
    assert getattr(m2, "runtime_ready", False) is True
    assert m2.derived is not None and torch.allclose(m2.derived, torch.full((4, 4), 1.25))
    assert order == ["post_load_weights", "postprocess"]
    assert len(post_calls) == 2


def test_composite_fused_storage_publishes_all_slices_and_reuses_on_follower():
    pm = _FakeParamsManager()
    manager = types.SimpleNamespace(params_manager=pm)
    binding = ModelParallelBinding(tensor=TensorParallelContext(world_size=1, rank=0))
    strategy = shared.build_strategy_prefix(backend="sglang", tp_size=1, tp_rank=0)

    class _FusedProjModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj_a = nn.Parameter(torch.zeros(4, 4))
            self.proj_b = nn.Parameter(torch.zeros(2, 4))
            self._fused = None

        def finalize_fused(self):
            fused = torch.cat([self.proj_a.data, self.proj_b.data], dim=0).contiguous()
            self.proj_a.data = fused[:4]
            self.proj_b.data = fused[4:]
            self._fused = fused

        def post_load_weights(self):
            self.finalize_fused()

    def _load(model):
        with torch.no_grad():
            model.proj_a.fill_(2.0)
            model.proj_b.fill_(5.0)
        model.finalize_fused()

    m1 = shared.load_model_shared(
        manager, "/ckpt/fused", "cpu",
        build_model=_FusedProjModel,
        load_weights=_load,
        parallel_binding=binding,
        strategy_prefix=strategy,
        skip_load_when_all_bound=True,
    )
    assert torch.allclose(m1._fused[:4], torch.full((4, 4), 2.0))
    assert torch.allclose(m1._fused[4:], torch.full((2, 4), 5.0))

    m2 = shared.load_model_shared(
        manager, "/ckpt/fused", "cpu",
        build_model=_FusedProjModel,
        load_weights=_load,
        parallel_binding=binding,
        strategy_prefix=strategy,
        skip_load_when_all_bound=True,
    )
    assert torch.allclose(m2._fused[:4], torch.full((4, 4), 2.0))
    assert torch.allclose(m2._fused[4:], torch.full((2, 4), 5.0))


def test_partial_distributed_reuse_keeps_matching_ep_and_replicated_weights_across_tp_change():
    pm = _FakeParamsManager()
    manager = types.SimpleNamespace(params_manager=pm)

    class _AttnLinear(nn.Module):
        def __init__(self, tp_size: int, tp_rank: int):
            super().__init__()
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            p = nn.Parameter(torch.zeros(8 // tp_size, 4))
            p.output_dim = 0
            self.weight = p

    class _MoeExperts(nn.Module):
        def __init__(self, ep_size: int, ep_rank: int, moe_tp_size: int = 1, moe_tp_rank: int = 0):
            super().__init__()
            self.moe_ep_size = ep_size
            self.moe_ep_rank = ep_rank
            self.moe_tp_size = moe_tp_size
            self.moe_tp_rank = moe_tp_rank
            p = nn.Parameter(torch.zeros(4 // ep_size, 4, 4))
            p.output_dim = 1
            self.w13_weight = p

    class _HybridModel(nn.Module):
        def __init__(self, attn_tp: int, attn_rank: int, ep_size: int, ep_rank: int):
            super().__init__()
            self.attn = _AttnLinear(attn_tp, attn_rank)
            self.experts = _MoeExperts(ep_size, ep_rank, moe_tp_size=1, moe_tp_rank=0)
            self.norm = nn.Parameter(torch.zeros(4))

    load_log = []

    def _make_loader(attn_val: float, expert_val: float, norm_val: float):
        def _load(model):
            load_log.append((attn_val, expert_val, norm_val))
            with torch.no_grad():
                model.attn.weight.fill_(attn_val)
                model.experts.w13_weight.fill_(expert_val)
                model.norm.fill_(norm_val)
        return _load

    # 1. Cold load under TP=2, EP=2 (rank 0)
    s_tp2_ep2 = shared.SharedWeightStrategy(
        backend="sglang", tp_size=2, tp_rank=0, attn_tp_size=2, attn_tp_rank=0,
        ep_size=2, ep_rank=0, moe_tp_size=1, moe_tp_rank=0, layout_signature="dt_bf16",
    )
    m1 = shared.load_model_shared(
        manager, "/ckpt/qwen4", "cpu",
        build_model=lambda: _HybridModel(2, 0, 2, 0),
        load_weights=_make_loader(2.0, 7.0, 9.0),
        parallel_binding=ModelParallelBinding(
            tensor=TensorParallelContext(world_size=2, rank=0),
            expert=TensorParallelContext(world_size=2, rank=0),
        ),
        strategy_context=s_tp2_ep2,
        skip_load_when_all_bound=True,
    )
    assert len(load_log) == 1
    expert_ptr_1 = m1.experts.w13_weight.data_ptr()
    norm_ptr_1 = m1.norm.data_ptr()

    # 2. Switch to DP=2 (attn_tp=1) + EP=2 (rank 0):
    #    - MoE experts (EP=2 rank 0) & replicated norm MUST be reused zero-copy!
    #    - Attention TP=2 weight MUST be evicted and reloaded as TP=1!
    s_dp2_ep2 = shared.SharedWeightStrategy(
        backend="sglang", tp_size=2, tp_rank=0, attn_tp_size=1, attn_tp_rank=0,
        ep_size=2, ep_rank=0, moe_tp_size=1, moe_tp_rank=0, layout_signature="dt_bf16",
    )
    m2 = shared.load_model_shared(
        manager, "/ckpt/qwen4", "cpu",
        build_model=lambda: _HybridModel(1, 0, 2, 0),
        load_weights=_make_loader(1.0, 999.0, 888.0),
        parallel_binding=ModelParallelBinding(
            tensor=TensorParallelContext(world_size=2, rank=0),
            expert=TensorParallelContext(world_size=2, rank=0),
        ),
        strategy_context=s_dp2_ep2,
        skip_load_when_all_bound=True,
    )
    assert len(load_log) == 2
    # Experts and norm reused the exact same shared storage and swallowed SkipWrite fills.
    assert isinstance(m2.experts.w13_weight, shared.SkipWriteParameter)
    assert isinstance(m2.norm, shared.SkipWriteParameter)
    assert m2.experts.w13_weight.data_ptr() == expert_ptr_1
    assert m2.norm.data_ptr() == norm_ptr_1
    assert torch.allclose(m2.experts.w13_weight, torch.full_like(m2.experts.w13_weight, 7.0))
    assert torch.allclose(m2.norm, torch.full_like(m2.norm, 9.0))
    # Attention weight reloaded with new shape (8, 4) and new value 1.0; old TP=2 weight evicted.
    assert tuple(m2.attn.weight.shape) == (8, 4)
    assert torch.allclose(m2.attn.weight, torch.full((8, 4), 1.0))
    assert not any("tp2_r0" in name for _, name in pm.weights)

    # 3. Reload identical DP=2 + EP=2 -> 100% reuse, zero checkpoint load calls.
    m3 = shared.load_model_shared(
        manager, "/ckpt/qwen4", "cpu",
        build_model=lambda: _HybridModel(1, 0, 2, 0),
        load_weights=_make_loader(555.0, 555.0, 555.0),
        parallel_binding=ModelParallelBinding(
            tensor=TensorParallelContext(world_size=2, rank=0),
            expert=TensorParallelContext(world_size=2, rank=0),
        ),
        strategy_context=s_dp2_ep2,
        skip_load_when_all_bound=True,
    )
    assert len(load_log) == 2
    assert m3.experts.w13_weight.data_ptr() == expert_ptr_1
    assert m3.norm.data_ptr() == norm_ptr_1
    assert torch.allclose(m3.attn.weight, torch.full((8, 4), 1.0))

    # 4. Change EP=2 -> EP=4 (rank 0): expert weights MUST NOT collide/reuse; attn & norm still reuse!
    s_dp2_ep4 = shared.SharedWeightStrategy(
        backend="sglang", tp_size=4, tp_rank=0, attn_tp_size=1, attn_tp_rank=0,
        ep_size=4, ep_rank=0, moe_tp_size=1, moe_tp_rank=0, layout_signature="dt_bf16",
    )
    m4 = shared.load_model_shared(
        manager, "/ckpt/qwen4", "cpu",
        build_model=lambda: _HybridModel(1, 0, 4, 0),
        load_weights=_make_loader(777.0, 44.0, 777.0),
        parallel_binding=ModelParallelBinding(
            tensor=TensorParallelContext(world_size=4, rank=0),
            expert=TensorParallelContext(world_size=4, rank=0),
        ),
        strategy_context=s_dp2_ep4,
        skip_load_when_all_bound=True,
    )
    assert len(load_log) == 3
    assert m4.norm.data_ptr() == norm_ptr_1
    assert isinstance(m4.attn.weight, shared.SkipWriteParameter)
    assert torch.allclose(m4.attn.weight, torch.full((8, 4), 1.0))
    assert tuple(m4.experts.w13_weight.shape) == (1, 4, 4)
    assert torch.allclose(m4.experts.w13_weight, torch.full((1, 4, 4), 44.0))
    assert not any("ep2_r0" in name for _, name in pm.weights)
    assert any("ep4_r0" in name for _, name in pm.weights)


def test_deferred_orphan_reclaim_preserves_companion_draft_weights():
    pm = _FakeParamsManager()
    manager = types.SimpleNamespace(params_manager=pm)
    strategy = shared.SharedWeightStrategy(backend="sglang", tp_size=1, tp_rank=0, ep_size=1, ep_rank=0)
    binding = ModelParallelBinding(
        tensor=TensorParallelContext(world_size=1, rank=0),
        expert=TensorParallelContext(world_size=1, rank=0),
    )

    class _TinyModel(nn.Module):
        def __init__(self, shape=(4, 4)):
            super().__init__()
            self.proj = nn.Parameter(torch.empty(shape, dtype=torch.float32))

    # Seed main model, companion speculative draft model, and an unrelated orphan model.
    shared.load_model_shared(
        manager, "/ckpt/main", "cpu",
        build_model=lambda: _TinyModel((4, 4)),
        load_weights=lambda m: m.proj.data.fill_(3.0),
        parallel_binding=binding,
        strategy_context=strategy,
        skip_load_when_all_bound=True,
    )
    for key in pm.weights:
        pm.active_readers[key] = 1
    shared.load_model_shared(
        manager, '["/ckpt/main","mtp"]', "cpu",
        build_model=lambda: _TinyModel((2, 4)),
        load_weights=lambda m: m.proj.data.fill_(5.0),
        parallel_binding=binding,
        strategy_context=strategy,
        skip_load_when_all_bound=True,
        reclaim_orphaned_models=True,
    )
    pm.weights[("cpu", "_ckpt_stale.eng_sglang.proj.rep")] = torch.ones((2, 2))
    pm.active_readers.clear()

    # Replacement worker reuses main with reclaim_orphaned_models=False -> draft weights survive!
    main_loads = []
    m_main = shared.load_model_shared(
        manager, "/ckpt/main", "cpu",
        build_model=lambda: _TinyModel((4, 4)),
        load_weights=lambda m: (main_loads.append(1), m.proj.data.fill_(99.0)),
        parallel_binding=binding,
        strategy_context=strategy,
        skip_load_when_all_bound=True,
        reclaim_orphaned_models=False,
    )
    assert len(main_loads) == 0
    assert torch.allclose(m_main.proj, torch.full((4, 4), 3.0))
    assert any("mtp" in name for _, name in pm.weights)
    for key in pm.weights:
        if key[1].startswith("_ckpt_main."):
            pm.active_readers[key] = 1

    # Companion draft model loads with reclaim_orphaned_models=True -> 100% draft reuse + orphan evicted!
    draft_loads = []
    m_draft = shared.load_model_shared(
        manager, '["/ckpt/main","mtp"]', "cpu",
        build_model=lambda: _TinyModel((2, 4)),
        load_weights=lambda m: (draft_loads.append(1), m.proj.data.fill_(88.0)),
        parallel_binding=binding,
        strategy_context=strategy,
        skip_load_when_all_bound=True,
        reclaim_orphaned_models=True,
    )
    assert len(draft_loads) == 0
    assert torch.allclose(m_draft.proj, torch.full((2, 4), 5.0))
    assert any(name.startswith("_ckpt_main.") for _, name in pm.weights)
    assert not any("_ckpt_stale" in name for _, name in pm.weights)


def test_sglang_tp_group_replicated_linear_moe_tp_and_sharded_loader_axes():
    pm = _FakeParamsManager()
    manager = types.SimpleNamespace(params_manager=pm)

    class _FakeGroup:
        def __init__(self, world_size: int, rank_in_group: int):
            self.world_size = world_size
            self.rank_in_group = rank_in_group

    def _make_sharded_loader(shard_axis: int, tp_size: int, tp_rank: int):
        def loader(param, loaded_weight):
            return None
        # Bind shard_axis / tp_size / tp_rank into closure freevars like SGLang's sharded_weight_loader.
        def _wrapped(param, loaded_weight):
            _ = (shard_axis, tp_size, tp_rank)
            return loader(param, loaded_weight)
        return _wrapped

    class ReplicatedLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4, 4))
            self.bias = nn.Parameter(torch.zeros(4))
            self.bias.output_dim = 0

    class _GroupLinear(nn.Module):
        """Mimics SGLang ColumnParallelLinear: stores tp_group, NOT tp_size/tp_rank."""
        def __init__(self, attn_tp: int, attn_rank: int):
            super().__init__()
            self.tp_group = _FakeGroup(attn_tp, attn_rank)
            self.weight = nn.Parameter(torch.zeros(8 // attn_tp, 4))
            self.weight.output_dim = 0

    class _FusedMoEUnquant(nn.Module):
        """Mimics SGLang FusedMoE: w13_weight has NO output_dim/input_dim attribute."""
        def __init__(self, ep_size: int, ep_rank: int, moe_tp_size: int, moe_tp_rank: int):
            super().__init__()
            self.moe_ep_size = ep_size
            self.moe_ep_rank = ep_rank
            self.moe_tp_size = moe_tp_size
            self.moe_tp_rank = moe_tp_rank
            self.w13_weight = nn.Parameter(torch.zeros(4 // ep_size, 8 // moe_tp_size, 4))

    class _LinearAttnShardedNorm(nn.Module):
        """Mimics SGLang Mixer2RMSNormGated / A_log: sharded_weight_loader with no output_dim/is_sharded."""
        def __init__(self, tp_size: int, tp_rank: int):
            super().__init__()
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            self.weight = nn.Parameter(torch.zeros(8 // tp_size))
            self.weight.weight_loader = _make_sharded_loader(0, tp_size, tp_rank)

    class _FullModel(nn.Module):
        def __init__(self, attn_tp: int, attn_rank: int, ep_size: int, ep_rank: int, moe_tp: int, moe_tp_rank: int):
            super().__init__()
            self.kv_a = ReplicatedLinear()
            self.qkv = _GroupLinear(attn_tp, attn_rank)
            self.experts = _FusedMoEUnquant(ep_size, ep_rank, moe_tp, moe_tp_rank)
            self.gdn_norm = _LinearAttnShardedNorm(attn_tp, attn_rank)

    # 1. Verify MoE w13_weight WITHOUT output_dim distinguishes moe_tp_rank=0 vs rank=1!
    s_ep2_mtp2_r0 = shared.SharedWeightStrategy(
        backend="sglang", tp_size=4, tp_rank=0, attn_tp_size=2, attn_tp_rank=0,
        ep_size=2, ep_rank=0, moe_tp_size=2, moe_tp_rank=0, layout_signature="q_fp8_dt_bf16",
    )
    s_ep2_mtp2_r1 = shared.SharedWeightStrategy(
        backend="sglang", tp_size=4, tp_rank=1, attn_tp_size=2, attn_tp_rank=1,
        ep_size=2, ep_rank=0, moe_tp_size=2, moe_tp_rank=1, layout_signature="q_fp8_dt_bf16",
    )
    m_r0 = _FullModel(2, 0, 2, 0, 2, 0)
    m_r1 = _FullModel(2, 1, 2, 0, 2, 1)
    k_exp_r0 = shared.build_share_name("/ckpt/m", "experts.w13_weight", m_r0.experts.w13_weight, strategy_context=s_ep2_mtp2_r0, owner_module=m_r0.experts)
    k_exp_r1 = shared.build_share_name("/ckpt/m", "experts.w13_weight", m_r1.experts.w13_weight, strategy_context=s_ep2_mtp2_r1, owner_module=m_r1.experts)
    assert "ep2_r0.mtp2_r0." in k_exp_r0
    assert "ep2_r0.mtp2_r1." in k_exp_r1
    assert k_exp_r0 != k_exp_r1

    # 2. Verify sharded_weight_loader (Mixer2RMSNormGated / A_log) NEVER collides as .rep!
    k_gdn_r0 = shared.build_share_name("/ckpt/m", "gdn_norm.weight", m_r0.gdn_norm.weight, strategy_context=s_ep2_mtp2_r0, owner_module=m_r0.gdn_norm)
    k_gdn_r1 = shared.build_share_name("/ckpt/m", "gdn_norm.weight", m_r1.gdn_norm.weight, strategy_context=s_ep2_mtp2_r1, owner_module=m_r1.gdn_norm)
    assert ".rep." not in k_gdn_r0
    assert ".tp2_r0_d0_off0_len4." in k_gdn_r0
    assert ".tp2_r1_d0_off4_len4." in k_gdn_r1
    assert k_gdn_r0 != k_gdn_r1

    # 3. Verify ReplicatedLinear (even with bias.output_dim=0) stays tp1 across TP=4 vs TP=1!
    s_tp1 = shared.SharedWeightStrategy(
        backend="sglang", tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0,
        ep_size=1, ep_rank=0, moe_tp_size=1, moe_tp_rank=0, layout_signature="q_fp8_dt_bf16",
    )
    m_tp1 = _FullModel(1, 0, 1, 0, 1, 0)
    k_rep_bias_tp4 = shared.build_share_name("/ckpt/m", "kv_a.bias", m_r0.kv_a.bias, strategy_context=s_ep2_mtp2_r0, owner_module=m_r0.kv_a)
    k_rep_bias_tp1 = shared.build_share_name("/ckpt/m", "kv_a.bias", m_tp1.kv_a.bias, strategy_context=s_tp1, owner_module=m_tp1.kv_a)
    assert k_rep_bias_tp4 == k_rep_bias_tp1

    # 4. Verify tp_group-only QKV in DP=2(attn_tp=1), EP=2 reuses 100% with standalone TP=1!
    s_dp2_ep2_r1 = shared.SharedWeightStrategy(
        backend="sglang", tp_size=2, tp_rank=1, attn_tp_size=1, attn_tp_rank=0,
        ep_size=2, ep_rank=1, moe_tp_size=1, moe_tp_rank=0, layout_signature="q_fp8_dt_bf16",
    )
    m_dp2_r1 = _FullModel(1, 0, 2, 1, 1, 0)
    k_qkv_dp2 = shared.build_share_name("/ckpt/m", "qkv.weight", m_dp2_r1.qkv.weight, strategy_context=s_dp2_ep2_r1, owner_module=m_dp2_r1.qkv)
    k_qkv_tp1 = shared.build_share_name("/ckpt/m", "qkv.weight", m_tp1.qkv.weight, strategy_context=s_tp1, owner_module=m_tp1.qkv)
    assert ".tp1." in k_qkv_dp2
    assert k_qkv_dp2 == k_qkv_tp1

    # 5. Co-located single-node PD (live TP=1 Prefill + incoming TP=2 Decode + dead TP=4 stale shard):
    #    retains live TP=1 weights, shares ReplicatedLinear zero-copy, evicts dead TP=4 stale weights!
    binding1 = ModelParallelBinding(tensor=TensorParallelContext(world_size=1, rank=0), expert=TensorParallelContext(world_size=1, rank=0))
    binding2 = ModelParallelBinding(tensor=TensorParallelContext(world_size=2, rank=0), expert=TensorParallelContext(world_size=1, rank=0))
    p_model = shared.load_model_shared(
        manager, "/ckpt/pd", "cpu",
        build_model=lambda: _FullModel(1, 0, 1, 0, 1, 0),
        load_weights=lambda m: (m.kv_a.weight.data.fill_(3.0), m.kv_a.bias.data.fill_(4.0), m.qkv.weight.data.fill_(5.0), m.experts.w13_weight.data.fill_(6.0), m.gdn_norm.weight.data.fill_(7.0)),
        parallel_binding=binding1,
        strategy_context=s_tp1,
        skip_load_when_all_bound=True,
    )
    for key in list(pm.weights):
        pm.active_readers[key] = 1
    # Inject an orphaned 0-reader TP=4 stale shard under the same checkpoint root.
    stale_key = ("cpu", "_ckpt_pd.eng_sglang__sig_q_fp8_dt_bf16.qkv.weight.tp4_r0_d0_off0_len2.sh2x4_float32")
    pm.weights[stale_key] = torch.ones((2, 4))
    pm.loaded.add(stale_key)

    s_tp2 = shared.SharedWeightStrategy(
        backend="sglang", tp_size=2, tp_rank=0, attn_tp_size=2, attn_tp_rank=0,
        ep_size=1, ep_rank=0, moe_tp_size=1, moe_tp_rank=0, layout_signature="q_fp8_dt_bf16",
    )
    d_model = shared.load_model_shared(
        manager, "/ckpt/pd", "cpu",
        build_model=lambda: _FullModel(2, 0, 1, 0, 1, 0),
        load_weights=lambda m: (m.kv_a.weight.data.fill_(99.0), m.kv_a.bias.data.fill_(99.0), m.qkv.weight.data.fill_(11.0), m.experts.w13_weight.data.fill_(99.0), m.gdn_norm.weight.data.fill_(12.0)),
        parallel_binding=binding2,
        strategy_context=s_tp2,
        skip_load_when_all_bound=True,
    )
    # Orphaned TP=4 shard evicted; live TP=1 Prefill qkv weight retained; ReplicatedLinear & EP=1 experts shared zero-copy!
    assert stale_key not in pm.weights
    assert any(".qkv.weight.tp1." in name for _, name in pm.weights)
    assert d_model.kv_a.weight.data_ptr() == p_model.kv_a.weight.data_ptr()
    assert d_model.kv_a.bias.data_ptr() == p_model.kv_a.bias.data_ptr()
    assert d_model.experts.w13_weight.data_ptr() == p_model.experts.w13_weight.data_ptr()
    assert torch.allclose(d_model.qkv.weight, torch.full((4, 4), 11.0))
    assert torch.allclose(d_model.gdn_norm.weight, torch.full((4,), 12.0))


def test_tokenspeed_sharded_loader_tuple_tp_group_and_expert_scales():
    """Verify TokenSpeed conventions: tuple tp_group, 2-arg sharded_weight_loader, w13_scale."""
    def _ts_sharded_loader(shard_axis: int, tp_rank: int):
        def loader(param, loaded_weight):
            _ = (shard_axis, tp_rank)
            return None
        return loader

    class _TsLinear(nn.Module):
        def __init__(self, tp_size: int, tp_rank: int):
            super().__init__()
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            self.tp_group = tuple(range(tp_size)) if tp_size > 1 else None
            self.weight = nn.Parameter(torch.zeros(8 // tp_size, 4))
            self.weight.output_dim = 0

    class _TsNorm(nn.Module):
        def __init__(self, tp_size: int, tp_rank: int):
            super().__init__()
            self.tp_size = tp_size
            self.tp_rank = tp_rank
            self.weight = nn.Parameter(torch.zeros(8 // tp_size))
            self.weight.weight_loader = _ts_sharded_loader(0, tp_rank)

    class _TsExperts(nn.Module):
        def __init__(self, ep_size: int, ep_rank: int, moe_tp_size: int, moe_tp_rank: int):
            super().__init__()
            self.ep_size = ep_size
            self.ep_rank = ep_rank
            self.moe_tp_size = moe_tp_size
            self.moe_tp_rank = moe_tp_rank
            self.w13_scale = nn.Parameter(torch.zeros(4 // ep_size, 8 // moe_tp_size))

    s_r0 = shared.SharedWeightStrategy(
        backend="tokenspeed", tp_size=4, tp_rank=0, attn_tp_size=2, attn_tp_rank=0,
        ep_size=2, ep_rank=0, moe_tp_size=2, moe_tp_rank=0, layout_signature="q_fp8_dt_bf16",
    )
    s_r1 = shared.SharedWeightStrategy(
        backend="tokenspeed", tp_size=4, tp_rank=1, attn_tp_size=2, attn_tp_rank=1,
        ep_size=2, ep_rank=0, moe_tp_size=2, moe_tp_rank=1, layout_signature="q_fp8_dt_bf16",
    )
    lin_tp1 = _TsLinear(1, 0)
    lin_tp2_r0 = _TsLinear(2, 0)
    k_lin_tp1 = shared.build_share_name("/ckpt/ts", "dense.weight", lin_tp1.weight, strategy_context=s_r0, owner_module=lin_tp1)
    k_lin_tp2 = shared.build_share_name("/ckpt/ts", "dense.weight", lin_tp2_r0.weight, strategy_context=s_r0, owner_module=lin_tp2_r0)
    assert ".tp1." in k_lin_tp1
    assert ".tp2_r0_d0_off0_len4." in k_lin_tp2

    # TokenSpeed 2-arg sharded_weight_loader (no tp_size in closure) MUST still distinguish rank 0 vs rank 1!
    norm_r0, norm_r1 = _TsNorm(2, 0), _TsNorm(2, 1)
    k_n0 = shared.build_share_name("/ckpt/ts", "gdn.norm.weight", norm_r0.weight, strategy_context=s_r0, owner_module=norm_r0)
    k_n1 = shared.build_share_name("/ckpt/ts", "gdn.norm.weight", norm_r1.weight, strategy_context=s_r1, owner_module=norm_r1)
    assert ".rep." not in k_n0
    assert ".tp2_r0_d0_off0_len4." in k_n0
    assert ".tp2_r1_d0_off4_len4." in k_n1

    # TokenSpeed w13_scale MUST be classified as expert and encode both ep & mtp axes!
    exp_r0, exp_r1 = _TsExperts(2, 0, 2, 0), _TsExperts(2, 0, 2, 1)
    k_s0 = shared.build_share_name("/ckpt/ts", "ffn.w13_scale", exp_r0.w13_scale, strategy_context=s_r0, owner_module=exp_r0)
    k_s1 = shared.build_share_name("/ckpt/ts", "ffn.w13_scale", exp_r1.w13_scale, strategy_context=s_r1, owner_module=exp_r1)
    assert ".ep2_r0.mtp2_r0." in k_s0
    assert ".ep2_r0.mtp2_r1." in k_s1
    assert k_s0 != k_s1


def test_follower_backfill_handles_composite_multi_param_storage_and_prevalidates_views():
    class _FusedProjection(nn.Module):
        def __init__(self):
            super().__init__()
            backing = torch.arange(1, 25, dtype=torch.float32).reshape(6, 4)
            self.backing = backing
            self.part_a = nn.Parameter(backing[:4])
            self.part_b = nn.Parameter(backing[4:])

    class _DanglingView(nn.Module):
        def __init__(self):
            super().__init__()
            backing = torch.arange(1, 17, dtype=torch.float32).reshape(4, 4)
            self.outer_view = backing
            self.weight = nn.Parameter(backing[:2])

    manager = types.SimpleNamespace(params_manager=_FakeParamsManager())
    fused = _FusedProjection()
    before = {
        "part_a": (0.0, 0.0, 0.0),
        "part_b": (0.0, 0.0, 0.0),
    }
    shared.follower_backfill_weights(
        manager, fused, "/ckpt/fused", "cpu", ["part_a", "part_b"], before
    )
    assert len(manager.params_manager.weights) == 2
    assert set(manager.params_manager.weights.keys()) == manager.params_manager.loaded

    manager_err = types.SimpleNamespace(params_manager=_FakeParamsManager())
    dangling = _DanglingView()
    shared.follower_backfill_weights(
        manager_err, dangling, "/ckpt/dangling", "cpu", ["weight"], {"weight": (0.0, 0.0, 0.0)}
    )
    # View rejection must happen BEFORE alloc_shared_weight so zero unfinished
    # tensors are left behind under the device load lock.
    assert len(manager_err.params_manager.weights) == 0
    assert len(manager_err.params_manager.loaded) == 0
