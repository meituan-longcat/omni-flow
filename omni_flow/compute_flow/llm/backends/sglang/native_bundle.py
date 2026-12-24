"""Startup numerical layouts for target/draft views of original native resources.

Request-time bundle ownership and partial checkpoint completion live exclusively
in the original Rust NativeNumericalBundleDriver/ForwardLedger.
"""

def auxiliary_registration(namespace, sub_names_list, *, resource_group, slot_group=None):
    """Project field identity and independent resource groups at startup.

    Token planes deliberately retain their canonical slot group: target and
    auxiliary kernels use the same token locations. Window and recurrent state
    have their own physical coordinates and must never alias target storage.
    This describes registration only, not accepted-state materialization.
    """
    if not isinstance(namespace, str) or not namespace:
        raise ValueError('auxiliary registration requires a nonempty namespace')
    if not sub_names_list or not sub_names_list[0]:
        raise ValueError('auxiliary registration requires explicit field identities')
    kind = resource_group.get('kind') if isinstance(resource_group, dict) else None
    group = resource_group.get('group_id') if isinstance(resource_group, dict) else None
    if kind not in ('token_pages', 'window_pages', 'state_slots') or not isinstance(group, str) or not group:
        raise ValueError('auxiliary registration requires an explicit resource group')
    names = [[f'{namespace}.{part}' for part in sub_names_list[0]],
             *[list(axis) for axis in sub_names_list[1:]]]
    resource = dict(resource_group)
    if kind != 'token_pages':
        resource['group_id'] = f'{namespace}.{group}'
        slot_group = f'{namespace}.{group if slot_group is None else slot_group}'
    return dict(sub_names_list=names, resource_group=resource, slot_group=slot_group)


def auxiliary_state_slot_pairs(placements, *, source_group, destination_group, reserved_workspace=0):
    """Translate shared engine state indices using two native owned grants.

    Index roles are explicit native placement metadata. No position modulo,
    target-slot reuse, allocation or lifetime authority is introduced here.
    Component coordinates must agree within each independently owned group.
    """
    if type(reserved_workspace) is not int or reserved_workspace < 0:
        raise ValueError('reserved state workspace must be a nonnegative integer')
    if source_group == destination_group:
        raise ValueError('auxiliary state requires an independent resource group')
    groups = {}
    for group in (source_group, destination_group):
        rows = [row for row in placements if row.resource_group == group]
        if not rows:
            raise ValueError('auxiliary state requires both native placement groups')
        first = rows[0]
        signature = (first.slots, first.slot_roles, first.canonical_positions, first.position_space)
        for row in rows:
            if row.resource_kind != 'state_slots' or row.slot_roles is None:
                raise ValueError('auxiliary state requires native state-slot roles')
            if (row.slots, row.slot_roles, row.canonical_positions, row.position_space) != signature:
                raise ValueError('auxiliary state components disagree on physical coordinates')
        if (len(first.slots) != len(first.slot_roles) or len(set(first.slots)) != len(first.slots)
                or any(type(slot) is not int or slot < 1 for slot in first.slots)
                or first.slot_roles.count('resident') != 1
                or any(role not in ('resident', 'workspace') for role in first.slot_roles)):
            raise ValueError('auxiliary state has invalid native slot geometry')
        groups[group] = {role: tuple(slot for slot, actual in zip(first.slots, first.slot_roles)
                                     if actual == role) for role in ('resident', 'workspace')}
    source, destination = groups[source_group], groups[destination_group]
    if reserved_workspace:
        if len(destination['workspace']) < reserved_workspace:
            raise ValueError('auxiliary state lacks its reserved compute workspace')
        destination = dict(destination, workspace=destination['workspace'][:-reserved_workspace])
    if any(len(source[role]) != len(destination[role]) for role in source):
        raise ValueError('auxiliary state role counts differ from engine state indices')
    return tuple((left, right) for role in ('resident', 'workspace')
                 for left, right in zip(source[role], destination[role], strict=True))


class DraftCacheView:
    """Distinct draft tensor namespace; target owns request admission and grants.

    Full token planes share the original canonical slots and publication fence.
    Stateful draft layouts require their own explicit accepted-state projection.
    """
    enable_omni_kv_cache = True
    enable_request_cache = False
    kv_page_stripe = None

    def __init__(self, target, runner):
        if target.input_tensor_specs and getattr(target, 'speculative_feedback_contract', None) is None:
            raise ValueError('draft resource views require an explicit typed feedback contract')
        self.target = target
        self.params_manager = target.params_manager
        self.model_runner, self.model_config, self.model = runner, runner.model_config, runner.model
        from sglang.srt.distributed import get_tp_group
        group = get_tp_group()
        if (group.rank_in_group, group.world_size) != (target.tp_rank, target.tp_size):
            raise ValueError('auxiliary runner must share the admitted tensor-parallel topology')
        self.tp_group, self.tp_rank, self.tp_size = target.tp_group, target.tp_rank, target.tp_size
        self.attn_tp_group = target.attn_tp_group
        self.run_device, self.gpu_id, self.page_size = target.run_device, target.gpu_id, target.page_size
        self.server_args = runner.server_args
        self.namespace = f'auxiliary.{len(getattr(target, "_native_draft_views", ()))}'
        self._native_padding_views = []
        if not hasattr(target, '_native_draft_views'):
            target._native_draft_views = []
        target._native_draft_views.append(self)
        target._native_bundle_requires_draft = True
        self.content_lookahead = None

    def declare_content_lookahead(self, tokens):
        if type(tokens) is not int or not 0 <= tokens <= 256 or getattr(self.target, '_native_bundle_sealed', False):
            raise ValueError('auxiliary content dependency must be declared before pool sealing')
        if self.content_lookahead is not None and self.content_lookahead != tokens:
            raise ValueError('auxiliary content dependency changed')
        self.content_lookahead = tokens
        self.target._native_content_lookahead = max(getattr(self.target, '_native_content_lookahead', 0), tokens)

    def alloc_global_params(self, name, sub_names, layer_ids, page_count, page_size,
                            head_ids, shapes, dtype, device, **kwargs):
        if isinstance(device, str) and device in ('cuda', 'npu'):
            from omni_flow.compute_flow.utils.device import normalize_accelerator_device
            device = normalize_accelerator_device(device)
        canonical = ([0] if self.model_runner.use_mla_backend else
                     list(range(self.model_config.get_total_num_kv_heads())))
        registration = auxiliary_registration(self.namespace, [sub_names, layer_ids],
            resource_group=kwargs.pop('resource_group', None),
            slot_group=kwargs.pop('slot_group', None))
        return self.params_manager.alloc_global_params(name, **registration,
            page_count=page_count, page_size=page_size, mid_shape=(1,),
            slice_names_list=[head_ids], canonical_slice_names_list=[canonical],
            post_shape=shapes, dtype=dtype, device=device, **kwargs)

    def register_linear_state_params(self, name, *, sub_names_list, resource_group,
                                     slot_group=None, **kwargs):
        registration = auxiliary_registration(self.namespace, sub_names_list,
            resource_group=resource_group, slot_group=slot_group)
        return self.params_manager.alloc_global_params(name, **registration, **kwargs)

    def register_token_plane_params(self, name, *, sub_names_list, resource_group,
                                    slot_group=None, **kwargs):
        registration = auxiliary_registration(self.namespace, sub_names_list,
            resource_group=resource_group, slot_group=slot_group)
        return self.params_manager.alloc_global_params(name, **registration, **kwargs)

    def resource_group_id(self, group_id, kind):
        return auxiliary_registration(self.namespace, [['field']],
            resource_group=dict(group_id=group_id, kind=kind))['resource_group']['group_id']

    def bind_token_pool(self, pool, geometry):
        from .pool_binding import bind_token_pool_geometry
        return bind_token_pool_geometry(self, pool, geometry)

    def state_partition(self, state_shape, shape, *, field, rank, size, replica_stride=None):
        from .state_layout import state_partition
        if replica_stride is None:
            replica_stride = getattr(self, "_linear_replica_stride", None)
        return state_partition(
            state_shape, shape, field=field, rank=rank, size=size,
            replica_stride=replica_stride,
        )

    def configure_accepted_state_materialization(self):
        """Install the explicit eager accepted-state compute contract at startup.

        The caller must first require native checkpoint identities to include
        ``content_lookahead``; a prefix-only checkpoint must never enable this.
        """
        from .state_checkpoint import linear_checkpoint_schema
        from sglang.srt.runtime_context import get_parallel, get_spec
        runner = self.model_runner
        req_pool = runner.req_to_token_pool
        target_pool = self.target.model_runner.req_to_token_pool
        state = getattr(req_pool, 'mamba_pool', None)
        if state is not None and (req_pool is target_pool or state is getattr(target_pool, 'mamba_pool', None)):
            raise ValueError('accepted auxiliary state requires its independent physical pool')
        if state is None and not getattr(self, '_native_window_checkpoint_views', {}):
            raise ValueError('accepted auxiliary state requires declared state or window storage')
        if req_pool.req_to_token is not target_pool.req_to_token:
            raise ValueError('accepted auxiliary state must share admitted token coordinates')
        if len(self.target._native_draft_views) != 1:
            raise ValueError('multiple auxiliary states need an explicit hidden dependency contract')
        parallel, speculative = get_parallel(), get_spec()
        if any(getattr(parallel, name) != 1 for name in ('dp_size', 'attn_dp_size', 'pp_size', 'attn_cp_size', 'attn_dcp_size')):
            raise ValueError('accepted auxiliary state currently requires TP-only execution')
        if speculative.speculative_use_rejection_sampling or speculative.speculative_eagle_topk != 1:
            raise ValueError('accepted auxiliary state currently requires a deterministic chain proposal')
        if self.content_lookahead != 1:
            raise ValueError('accepted auxiliary state requires the declared one-token shifted-input contract')
        if state is not None:
            linear_checkpoint_schema(state)
            req_pool._external_mamba_reserved_workspace = 1
        self.accepted_state_materialization = True

    @staticmethod
    def standard_sample_outputs(model, tokens):
        return None
