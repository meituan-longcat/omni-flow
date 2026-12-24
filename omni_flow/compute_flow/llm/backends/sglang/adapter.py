"""Shared SGLang cache entry points, resource topology and startup weight binding."""

import importlib
import json
import dataclasses
from typing import Any, Callable, Optional

import torch

from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager

from omni_flow.compute_flow.utils.modeling.sglang import MODEL_BACKEND, tensor_parallel_context
from omni_flow.compute_flow.utils.modeling.parallel import TensorParallelContext


def unpack_request_resources(info):
    """Project named MM grants into the existing worker view, without MM IO.

    Legacy Python producers still send the worker view directly. A native
    producer must supply each field exactly once; mixing representations is
    rejected before consuming any grant.
    """
    if "resources" not in info:
        return
    resources = info["resources"]
    if not isinstance(resources, dict) or not resources:
        raise ValueError("native resources must be a nonempty named map")
    allowed = {
        "history": {"history_read", "history_read_by_rank", "history_write"},
        "kv": {"allocation_layout", "slots", "slots_by_rank", "slots_by_pool",
               "slot_token_offset", "page_ids", "kv_content_lookahead",
               "native_forward_handoff", "native_forward_handoffs"},
    }
    fields, kinds = {}, set()
    for name, descriptor in resources.items():
        if not isinstance(name, str) or not name or not isinstance(descriptor, dict):
            raise ValueError("invalid named resource descriptor")
        kind = descriptor.get("kind")
        if not isinstance(kind, str) or kind not in allowed or kind in kinds:
            raise ValueError("unsupported or duplicate resource kind")
        kinds.add(kind)
        values = {key: value for key, value in descriptor.items() if key != "kind"}
        if values.keys() - allowed[kind] or values.keys() & info.keys():
            raise ValueError("unknown or duplicated resource authority fields")
        fields.update(values)
    del info["resources"]
    info.update(fields)


def serving_parallel_binding():
    """Capture actual SRT TP/EP groups at its explicit shared-load boundary."""
    from omni_flow.compute_flow.utils.modeling.backend import ModelParallelBinding
    parallel_state = importlib.import_module("sglang.srt.distributed.parallel_state")
    group = parallel_state.get_moe_ep_group()
    expert = TensorParallelContext(world_size=int(group.world_size),
        rank=int(group.rank_in_group), process_group=getattr(group, "device_group", None))
    return ModelParallelBinding(tensor=tensor_parallel_context(), expert=expert)


def kv_data_parallel_rank():
    """Use the scheduler's routing DP identity, independently of CUDA ordinal."""
    from sglang.srt.runtime_context import get_parallel
    parallel = get_parallel()
    rank = parallel.attn_dp_rank if parallel.attn_dp_enabled else parallel.dp_rank
    if rank is None and parallel.num_dp_ranks == 1:
        return 0
    if type(rank) is not int or not 0 <= rank < parallel.num_dp_ranks:
        raise ValueError('KV registration requires an explicit valid data parallel rank')
    return rank


def kv_replica_participants():
    """Project independent DP's launch identities into its native KV group."""
    from sglang.srt.runtime_context import get_parallel
    parallel = get_parallel()
    pipeline = kv_pipeline_membership()
    if pipeline is not None:
        return tuple(member for stage in pipeline['stages'] for member in stage)
    if parallel.num_dp_ranks <= 1:
        return None
    size = (parallel.attn_tp_size * parallel.attn_cp_size
            if parallel.attn_dp_enabled else parallel.tp_size)
    first = kv_data_parallel_rank() * size * parallel.pp_size
    return tuple(range(first, first + size))


def kv_pipeline_membership():
    """Project launch ranks into stage-local KV coverage, not a larger TP axis.

    Attention DP's members are interleaved between stages. Independent DP has
    a separate WORLD and uses the same participant offset as serving_revision.
    This declaration alone does not enable pipeline request admission.
    """
    from sglang.srt.runtime_context import get_parallel
    parallel = get_parallel()
    if parallel.pp_size == 1:
        return None
    dp_rank = kv_data_parallel_rank()
    attention_dp = parallel.attn_dp_enabled
    width = (parallel.attn_tp_size * parallel.attn_cp_size
             if attention_dp else parallel.tp_size)
    base = parallel.launch_world_rank - parallel.pp_rank * parallel.tp_size - parallel.tp_rank
    replica_offset = 0 if attention_dp else dp_rank * parallel.tp_size * parallel.pp_size
    within_stage = dp_rank * width if attention_dp else 0
    stages = [list(range(base + stage * parallel.tp_size + within_stage,
                         base + stage * parallel.tp_size + within_stage + width))
              for stage in range(parallel.pp_size)]
    group = kv_resource_group()
    if (list(group.ranks) != stages[parallel.pp_rank]
            or group.world_size != width
            or stages[parallel.pp_rank][group.rank_in_group] != parallel.launch_world_rank):
        raise ValueError('pipeline KV placement differs from actual stage process group')
    return dict(stage=parallel.pp_rank,
                stages=[[rank + replica_offset for rank in stage] for stage in stages])


def kv_resource_group():
    """The engine group that executes the same request's resource operations."""
    from sglang.srt.runtime_context import get_parallel
    parallel = get_parallel()
    if not parallel.attn_dp_enabled:
        return parallel.tp_group
    if parallel.attn_cp_size > 1:
        group = parallel.request_stage_group
        expected = parallel.attn_tp_size * parallel.attn_cp_size
        first = (parallel.launch_world_rank - parallel.tp_rank
                 + kv_data_parallel_rank() * expected)
        ranks = list(range(first, first + expected))
        if (parallel.tp_size != expected * parallel.attn_dp_size
                or group.world_size != expected or list(group.ranks) != ranks
                or not 0 <= group.rank_in_group < expected
                or ranks[group.rank_in_group] != parallel.launch_world_rank):
            raise ValueError('request resource group does not cover TP and CP')
        return group
    return parallel.attn_tp_group


def _resolve_dcp_interleave_size(parallel_ctx):
    try:
        raw = getattr(parallel_ctx, "dcp_interleave_size", None)
    except (ValueError, RuntimeError):
        raw = None
    if type(raw) is int and raw > 1:
        return raw
    return 1


def _resolve_linear_num_heads(model_config):
    """Resolve generic linear/mamba head count from HF text config (if present)."""
    hf = getattr(model_config, "hf_text_config", None) or getattr(model_config, "hf_config", None)
    if hf is None:
        return None
    for attr in ("linear_num_value_heads", "mamba_num_heads", "linear_num_heads"):
        value = getattr(hf, attr, None)
        if type(value) is int and value > 0:
            return value
    return None


def _resolve_full_num_kv_heads(model_config, model_runner=None):
    """Resolve generic full-attention KV head count for GQA replica-owner deduplication."""
    if model_runner is not None and bool(getattr(model_runner, "use_mla_backend", False)):
        return None
    getter = getattr(model_config, "get_total_num_kv_heads", None)
    if not callable(getter):
        return None
    try:
        value = int(getter())
    except (TypeError, ValueError):
        return None
    return value if value > 1 else None


def participant_info(scheduler):
    cache = getattr(scheduler.tp_worker.model_runner, 'request_cache', None)
    if cache is None:
        return []
    client = getattr(cache.params_manager, '_native_client', None)
    if client is None:
        return []
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    world_rank = parallel.launch_world_rank
    dp_rank = kv_data_parallel_rank()
    # Independent DP replicas each own a separate WORLD; encode their explicit
    # launch coordinate. Attention DP is already inside the launch WORLD.
    participant = world_rank
    if not parallel.attn_dp_enabled:
        participant += dp_rank * parallel.tp_size * parallel.pp_size
    epoch, identity = client.owner
    descriptor = dict(participant=participant, owner=dict(epoch=epoch, id=identity),
        bundle_keys=(['target', 'draft'] if scheduler.draft_worker is not None else ['engine']),
        world_rank=world_rank, dp_rank=dp_rank,
        kv_page_size=(cache.page_size if cache.enable_omni_kv_cache else None))
    from omni_flow.compute_flow.llm.input_tokens import model_input_token_domain
    runner = scheduler.tp_worker.model_runner
    descriptor['input_token_domain'] = model_input_token_domain(
        runner.model, runner.model_config.vocab_size)
    pool = getattr(getattr(scheduler.tp_worker.model_runner, 'req_to_token_pool', None),
                   'mamba_pool', None)
    if cache.enable_omni_kv_cache:
        from .checkpoint_buffers import schema, partitions
        from omni_flow.compute_flow.llm.distributed_hybrid_layout import (
            resolve_component_parallel_domains,
        )
        descriptor['state_checkpoint_fields'] = schema(cache)
        descriptor['state_checkpoint_field_partitions'] = partitions(cache)
        local_tp_size = int(getattr(cache, 'tp_size', None) or parallel.tp_size)
        cache_tp_rank = getattr(cache, 'tp_rank', None)
        local_tp_rank = int(cache_tp_rank if cache_tp_rank is not None else parallel.tp_rank)
        topology = _build_sglang_topology(
            parallel,
            tp_size=local_tp_size,
            tp_rank=local_tp_rank,
            pp_size=int(parallel.pp_size),
            pp_rank=int(parallel.pp_rank),
            dp_rank=int(dp_rank),
        )
        domains = resolve_component_parallel_domains(
            topology,
            num_kv_heads=_resolve_full_num_kv_heads(runner.model_config, runner),
            linear_num_heads=_resolve_linear_num_heads(runner.model_config),
            token_interleave_size=_resolve_dcp_interleave_size(parallel),
        )
        # Startup consistency check between engine-registered page_stripe
        # and the canonical component_parallel_domains contract.
        actual_stripe = getattr(cache, 'kv_page_stripe', None)
        expected_shard = domains['full_attention'].get('token_shard', {'kind': 'full'})
        if expected_shard.get('kind') == 'cyclic':
            if (
                actual_stripe is None
                or int(actual_stripe.get('stride', 0)) != int(expected_shard['stride'])
                or int(actual_stripe.get('first', -1)) != int(expected_shard['first'])
            ):
                raise ValueError(
                    f"full_attention page_stripe {actual_stripe!r} disagrees with "
                    f"component_parallel_domains {domains['full_attention']!r}"
                )
        elif actual_stripe is not None:
            raise ValueError(
                f"unexpected full_attention page_stripe {actual_stripe!r} when token_shard is full"
            )
        descriptor['component_parallel_domains'] = domains
        descriptor['linear_state_present'] = bool(descriptor['state_checkpoint_fields'])
        # Native TensorCopy slices logical tensors at element boundaries,
        # including strided destinations; no model/page-size assumption.
        import torch
        from omni_flow.data_flow.client.resources import _FROM_NATIVE
        descriptor['state_checkpoint_field_contiguous_bytes'] = {
            name: torch.empty((), dtype=_FROM_NATIVE[spec['dtype']]).element_size()
            for name, spec in descriptor['state_checkpoint_fields'].items()}
        descriptor['kv_content_lookahead'] = getattr(cache, '_native_content_lookahead', 0)
        descriptor['state_workspace_slots'] = {view.resource_group_id('linear_state', 'state_slots'): 1
            for view in getattr(cache, '_native_draft_views', ())
            if (getattr(view, 'accepted_state_materialization', False)
                and getattr(view.model_runner.req_to_token_pool, 'mamba_pool', None) is not None)}
        descriptor['state_checkpoint_field_lookahead'] = {
            name: view.content_lookahead
            for view in getattr(cache, '_native_draft_views', ())
            if getattr(view, 'accepted_state_materialization', False)
            for name in schema(view)}
        descriptor['state_checkpoint_verify_materialized'] = pool is None
        from sglang.srt.mem_cache.allocation_sizing import get_decode_reserve
        from sglang.srt.runtime_context import get_spec
        descriptor['decode_workspace_tokens'] = (
            get_decode_reserve() if get_spec().speculative_algorithm else 0)
    if cache.enable_omni_kv_cache and pool is not None:
        state = pool.mamba_cache
        linear = getattr(scheduler.tp_worker.model_runner.attn_backend, 'linear_attn_backend', None)
        siblings_ready = all(
            any(True for _ in sibling.iter_verify_intermediate_entries())
            for sibling in getattr(pool, '_slot_siblings', ())
            if callable(getattr(sibling, 'iter_verify_intermediate_entries', None))
        )
        descriptor['state_checkpoint_verify_materialized'] = bool(
            getattr(state, 'intermediate_ssm', None) is not None
            and getattr(state, 'intermediate_conv_window', None) is not None
            and siblings_ready
            and linear is not None and getattr(linear, 'accept_lens_pool', None) is None)

    return [descriptor]


def _build_sglang_topology(
    parallel_ctx,
    *,
    tp_size: int,
    tp_rank: int,
    pp_size: int,
    pp_rank: int,
    dp_rank: int,
):
    """Build canonical `DistributedParallelTopology` from SGLang runtime parallel context."""
    from omni_flow.compute_flow.llm.distributed_hybrid_layout import (
        DistributedParallelTopology,
    )

    effective_dp_size = max(
        int(getattr(parallel_ctx, "dp_size", 1) or 1),
        int(getattr(parallel_ctx, "attn_dp_size", 1) or 1),
        int(dp_rank) + 1,
    )
    raw_head_tp_size = getattr(parallel_ctx, "attn_head_tp_size", None)
    raw_head_tp_rank = getattr(parallel_ctx, "attn_head_tp_rank", None)
    raw_lin_tp_size = getattr(parallel_ctx, "linear_tp_size", None)
    raw_lin_tp_rank = getattr(parallel_ctx, "linear_tp_rank", None)
    raw_kvp_rep_size = getattr(parallel_ctx, "kvp_replica_size", None)
    raw_kvp_rep_rank = getattr(parallel_ctx, "kvp_replica_rank", None)
    return DistributedParallelTopology(
        tp_size=int(tp_size),
        tp_rank=int(tp_rank),
        attn_tp_size=int(getattr(parallel_ctx, "attn_tp_size", tp_size) or tp_size),
        attn_tp_rank=int(getattr(parallel_ctx, "attn_tp_rank", tp_rank) or 0),
        attn_cp_size=int(getattr(parallel_ctx, "attn_cp_size", 1) or 1),
        attn_cp_rank=int(getattr(parallel_ctx, "attn_cp_rank", 0) or 0),
        attn_dcp_size=int(getattr(parallel_ctx, "attn_dcp_size", 1) or 1),
        attn_dcp_rank=int(getattr(parallel_ctx, "attn_dcp_rank", 0) or 0),
        pp_size=int(pp_size),
        pp_rank=int(pp_rank),
        dp_size=effective_dp_size,
        dp_rank=int(dp_rank),
        enable_cp_tp_group_sharing=bool(getattr(parallel_ctx, "enable_cp_tp_group_sharing", False)),
        attn_head_tp_size=int(raw_head_tp_size) if raw_head_tp_size is not None else None,
        attn_head_tp_rank=int(raw_head_tp_rank) if raw_head_tp_rank is not None else None,
        linear_tp_size=int(raw_lin_tp_size) if raw_lin_tp_size is not None else None,
        linear_tp_rank=int(raw_lin_tp_rank) if raw_lin_tp_rank is not None else None,
        kvp_replica_size=int(raw_kvp_rep_size) if raw_kvp_rep_size is not None else 1,
        kvp_replica_rank=int(raw_kvp_rep_rank) if raw_kvp_rep_rank is not None else 0,
    )

def configure_sglang_model_layout(self, model_config, model_runner, *, replica_participants=None, resource_group=None,
                           pipeline=None, data_parallel_rank=None):
    """Declare the complete shared KV axes before either adapter allocates."""
    self.registration_pipeline_group = None
    # Includes every attention DP, unlike the per-DP resource group.
    from sglang.srt.runtime_context import get_parallel
    self.registration_deployment_group = get_parallel().tp_group
    if pipeline is not None:
        group = get_parallel().pp_group
        if (group.world_size != len(pipeline["stages"])
                or group.rank_in_group != pipeline["stage"]):
            raise ValueError("DP registration pipeline group differs from declared topology")
        self.registration_pipeline_group = group
    self.model_config = model_config
    self.model_runner = model_runner
    self.tp_group = model_runner.tp_group if resource_group is None else resource_group
    self.tp_rank = model_runner.tp_rank if resource_group is None else resource_group.rank_in_group
    self.tp_size = model_runner.tp_size if resource_group is None else resource_group.world_size
    # Freeze actual physical TP/CP membership, then PP stage order, before
    # registering any component. Logical rank/content identity stays unchanged.
    member_rank = self.tp_rank if pipeline is None else pipeline["stage"] * self.tp_size + self.tp_rank
    member = self.params_manager.model_pool_slot_member(model_runner.device, rank=member_rank)
    slot_domain = (self.tp_group.all_gather_object(member)
                   if self.tp_size > 1 else [member])
    if self.registration_pipeline_group is not None:
        slot_domain = [member for stage in self.registration_pipeline_group.all_gather_object(slot_domain)
                       for member in stage]
    # Cold backing is shared across the engine's attention-DP domains. Use
    # the complete physical engine placement so independent engines on one
    # MM cannot claim the same cold pool under different deployment fences.
    deployment_group = self.registration_deployment_group
    cold_slot_domain = slot_domain
    if deployment_group is not self.tp_group:
        stage = 0 if pipeline is None else pipeline["stage"]
        rank = stage * deployment_group.world_size + deployment_group.rank_in_group
        cold_slot_domain = deployment_group.all_gather_object(dict(member, rank=rank))
        if self.registration_pipeline_group is not None:
            cold_slot_domain = [
                member for stage_members in
                self.registration_pipeline_group.all_gather_object(cold_slot_domain)
                for member in stage_members
            ]
    canonical_heads = (["0"] if model_runner.use_mla_backend else
                       [str(head) for head in range(model_config.get_total_num_kv_heads())])
    parallel_ctx = get_parallel()
    resolved_dp = int(data_parallel_rank) if data_parallel_rank is not None else int(getattr(parallel_ctx, "dp_rank", 0) or 0)
    pp_size = len(pipeline["stages"]) if pipeline is not None else int(getattr(parallel_ctx, "pp_size", 1) or 1)
    pp_rank = int(pipeline["stage"]) if pipeline is not None else int(getattr(parallel_ctx, "pp_rank", 0) or 0)
    topology = _build_sglang_topology(
        parallel_ctx,
        tp_size=int(self.tp_size),
        tp_rank=int(self.tp_rank),
        pp_size=pp_size,
        pp_rank=pp_rank,
        dp_rank=resolved_dp,
    )
    parallel_strategy = topology.to_parallel_strategy(
        num_kv_heads=_resolve_full_num_kv_heads(model_config, model_runner),
        linear_num_heads=_resolve_linear_num_heads(model_config),
        token_interleave_size=_resolve_dcp_interleave_size(parallel_ctx),
    )
    explicit_stride = getattr(parallel_ctx, "linear_replica_stride", None)
    if explicit_stride is not None:
        self._linear_replica_stride = int(explicit_stride)
    elif (
        topology.linear_tp_size is not None
        and 0 < int(topology.linear_tp_size) < int(self.tp_size)
        and int(self.tp_size) % int(topology.linear_tp_size) == 0
        and topology.effective_linear_tp_rank() == int(self.tp_rank) % int(topology.linear_tp_size)
    ):
        self._linear_replica_stride = int(topology.linear_tp_size)
    else:
        self._linear_replica_stride = None
    if replica_participants is not None or pipeline is not None or data_parallel_rank is not None:
        placement = {} if pipeline is None else dict(pipeline=pipeline)
        if data_parallel_rank is not None:
            placement["data_parallel_rank"] = data_parallel_rank
        self.params_manager.configure_model_layout(
            self.tp_size, [canonical_heads],
            replica_participants=replica_participants, slot_domain=slot_domain,
            cold_slot_domain=cold_slot_domain, parallel_strategy=parallel_strategy, **placement)
    else:
        self.params_manager.configure_model_layout(self.tp_size, [canonical_heads],
            slot_domain=slot_domain, cold_slot_domain=cold_slot_domain,
            parallel_strategy=parallel_strategy)
    self._parallel_strategy = parallel_strategy
    # Native request grants enumerate the entire replica, while model-pool
    # coverage and engine collectives retain their stage-local TP rank.
    self._request_rank = self.tp_rank if pipeline is None else self.tp_rank + sum(
        len(stage) for stage in pipeline["stages"][:pipeline["stage"]])


def load_shared_weights_model(*, weight_root, target_device, build_model,
                              load_weights, postprocess, parallel_binding_factory=None,
                              shared_weights_default=None):
    """One-time engine loading hook, sharing the existing global-param owner."""
    if shared_weights_default is None:
        shared_weights_default = MODEL_BACKEND.shared_weights_default
    if not SharedKVAndWeightManager.is_shared_weight_enabled(default=shared_weights_default):
        return None
    from omni_flow.compute_flow.utils.shared_weight import (
        SharedWeightStrategy,
        load_model_shared,
    )

    binding = (parallel_binding_factory or serving_parallel_binding)()
    extra_kwargs = {}
    tp_ctx = getattr(binding, "tensor", None)
    if tp_ctx is not None and hasattr(tp_ctx, "world_size") and hasattr(tp_ctx, "rank"):
        ep_ctx = getattr(binding, "expert", None)
        pp_size, pp_rank = 1, 0
        moe_tp_size, moe_tp_rank = None, None
        attn_tp_size, attn_tp_rank = None, None
        ep_size = int(ep_ctx.world_size) if ep_ctx is not None else 1
        ep_rank = int(ep_ctx.rank) if ep_ctx is not None else 0
        layout_parts = []
        try:
            from sglang.srt.runtime_context import get_parallel, get_server_args
            parallel = get_parallel()
            pp_size = int(getattr(parallel, "pp_size", 1) or 1)
            pp_rank = int(getattr(parallel, "pp_rank", 0) or 0)
            if getattr(parallel, "moe_ep_size", None) is not None:
                ep_size = int(parallel.moe_ep_size)
            if getattr(parallel, "moe_ep_rank", None) is not None:
                ep_offset = int(getattr(parallel, "ep_join_rank_offset", 0) or 0)
                ep_rank = ep_offset + int(parallel.moe_ep_rank)
            moe_tp_size = getattr(parallel, "moe_tp_size", None)
            moe_tp_rank = getattr(parallel, "moe_tp_rank", None)
            if getattr(parallel, "attn_tp_size", None) is not None:
                attn_tp_size = int(parallel.attn_tp_size)
            if getattr(parallel, "attn_tp_rank", None) is not None:
                attn_tp_rank = int(parallel.attn_tp_rank)
            sa = None
            try:
                sa = get_server_args()
            except Exception:
                sa = None
            quant = (
                getattr(sa, "quantization", None)
                or getattr(parallel, "quantization", None)
            )
            if quant:
                layout_parts.append(f"q_{quant}")
            dtype_val = (
                getattr(sa, "dtype", None)
                or getattr(parallel, "dtype", None)
            )
            if dtype_val:
                layout_parts.append(f"dt_{dtype_val}")
            moe_backend = getattr(sa, "moe_runner_backend", None)
            if moe_backend and str(moe_backend) != "auto":
                layout_parts.append(f"mb_{moe_backend}")
            fp8_backend = getattr(sa, "fp8_gemm_backend", None)
            if fp8_backend and str(fp8_backend) != "auto":
                layout_parts.append(f"fp8_{fp8_backend}")
        except Exception:
            pass
        extra_kwargs["strategy_context"] = SharedWeightStrategy(
            backend="sglang",
            tp_size=int(tp_ctx.world_size),
            tp_rank=int(tp_ctx.rank),
            attn_tp_size=attn_tp_size,
            attn_tp_rank=attn_tp_rank,
            ep_size=ep_size,
            ep_rank=ep_rank,
            pp_size=pp_size,
            pp_rank=pp_rank,
            moe_tp_size=int(moe_tp_size) if moe_tp_size is not None else None,
            moe_tp_rank=int(moe_tp_rank) if moe_tp_rank is not None else None,
            layout_signature="_".join(layout_parts) if layout_parts else None,
        )
        extra_kwargs["skip_load_when_all_bound"] = True
    manager = SharedKVAndWeightManager.get_instance()
    has_speculative = False
    try:
        from sglang.srt.runtime_context import get_server_args
        sa = get_server_args()
        if getattr(sa, "speculative_algorithm", None):
            has_speculative = True
    except Exception:
        pass
    if not has_speculative:
        with SharedKVAndWeightManager._instances_lock:
            for inst in SharedKVAndWeightManager._instances.values():
                sa = getattr(inst, "server_args", None)
                if getattr(sa, "speculative_algorithm", None):
                    has_speculative = True
                    break
    if has_speculative and not str(weight_root).startswith("["):
        extra_kwargs["reclaim_orphaned_models"] = False
    return load_model_shared(
        manager, weight_root, target_device,
        build_model=build_model, load_weights=load_weights, postprocess=postprocess,
        parallel_binding=binding,
        **extra_kwargs,
    )


@dataclasses.dataclass
class ExtendCustomMaskCtx:
    """Backend-supplied context for an extend custom-mask builder.

    Carries everything a builder needs from the attention backend so the
    builder stays free of backend internals: the run device, the backend's
    pre-allocated ``mask_indptr`` buffer (may be ``None``), and whether the
    deterministic 1-stage unified kernel is active (builders that target the
    2-stage extend-column layout should bail out under deterministic mode).
    """
    device: Any
    mask_indptr_buf: Optional[torch.Tensor]
    enable_deterministic: bool


class SglangCacheAdapter(SharedKVAndWeightManager):
    """Common SRT cache entry points over the existing shared MM owner.

    Generation and direct forward retain separate instances, keyed by their
    actual class in SharedKVAndWeightManager. No additional registry is created.
    """

    load_shared_weights_model = staticmethod(load_shared_weights_model)
    configure_model_layout = configure_sglang_model_layout

    def slot_projector(self, *, page_size=None, device=None):
        """Return the cached vectorized page-slot projector for this worker."""
        from omni_flow.compute_flow.llm.backends.slot_projection import SlotProjector
        resolved_page = int(page_size if page_size is not None else getattr(self, "page_size", 0) or 0)
        resolved_device = torch.device(device if device is not None else getattr(self, "run_device", "cpu"))
        projector = getattr(self, "_slot_projector", None)
        if (
            projector is None
            or projector.page_size != resolved_page
            or projector.device != resolved_device
        ):
            projector = SlotProjector(page_size=resolved_page, device=resolved_device)
            self._slot_projector = projector
        return projector

    def finalize_model_pools(self, runner):
        """Seal this adapter's registered pools and install its private padding."""
        from .native_pool_lifecycle import finalize_model_pools
        finalize_model_pools(self, runner)

    @classmethod
    def register_extend_custom_mask_builder(cls, name: str, fn: Callable) -> None:
        """Register an extend custom-mask builder under ``name`` (idempotent).

        ``fn`` signature: ``fn(forward_batch, qo_indptr, bs, ctx) -> (mask,
        mask_indptr)`` where ``ctx`` is an :class:`ExtendCustomMaskCtx`. It must
        return ``(None, None)`` when not applicable to the current batch.
        """
        del cls
        from omni_flow.compute_flow.utils.attention_masks import register_custom_mask as register_sglang_custom_mask

        register_sglang_custom_mask(name, fn)

    def build_extend_custom_mask(
        self, forward_batch, qo_indptr, bs, *, device,
        mask_indptr_buf, enable_deterministic,
    ):
        """Dispatch to registered builders; first non-(None, None) wins.

        Returns ``(None, None)`` when no builder applies — the attention
        backend then falls back to its default causal extend path.
        """
        ctx = ExtendCustomMaskCtx(
            device=device,
            mask_indptr_buf=mask_indptr_buf,
            enable_deterministic=enable_deterministic,
        )
        from omni_flow.compute_flow.utils.attention_masks import dispatch_custom_mask as dispatch_sglang_custom_mask

        return dispatch_sglang_custom_mask(forward_batch, qo_indptr, bs, ctx)

    @classmethod
    def get_instance(cls,
            server_args=None, gpu_id: int=None, run_device = None, create: bool=None):
        with cls._instances_lock:
            inst = cls._instances.get(cls)
            if inst is None:
                # 首次创建必须提供完整配置
                if all(p is None for p in [server_args, gpu_id, create, run_device]):
                    raise ValueError("首次创建 RequestCache 实例时，必须提供所有配置参数")
                inst = cls(server_args, gpu_id=gpu_id, run_device=run_device, create=create)
                cls._instances[cls] = inst
                return inst
            if not all(p is None for p in [server_args, gpu_id, run_device, create]):
                raise ValueError("已经创建，无需传递参数")
            return inst
