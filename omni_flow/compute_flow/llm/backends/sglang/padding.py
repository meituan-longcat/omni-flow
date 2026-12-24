"""Startup reservation and projection of native private padding into SGLang rows."""
from dataclasses import dataclass
import json

from omni_flow.data_flow.client.forward.placement import parse_component_placements


@dataclass(frozen=True)
class PaddingRows:
    group_id: str
    kind: str
    parent_slot: int
    page_size: int
    discard_parent_slot: int | None = None
    physical_page_size: int | None = None
    page_stripe_stride: int = 1
    page_stripe_first: int = 0

    @property
    def first_row(self):
        if self.page_stripe_stride > 1:
            return (self.parent_slot * self.page_stripe_stride + self.page_stripe_first) * self.page_size
        return self.parent_slot * self.page_size

    @property
    def first_physical_row(self):
        return self.parent_slot * (self.physical_page_size or self.page_size)


def project_padding(manifest, receipt, *, rank):
    """Validate every actual component; never infer a slot from pool capacity.

    SGLang currently gives each full/window/state group separate physical
    planes. An overlaid plane needs an explicit multi-parent partition and is
    rejected here rather than reusing another logical group's dummy state.
    """
    manifest = json.loads(manifest) if isinstance(manifest, str) else manifest
    components = manifest['components']
    by_pool = {component['pool']: component for component in components}
    if len(by_pool) != len(components):
        raise ValueError('padding requires distinct native component pools')
    rows = parse_component_placements(receipt, pools=list(by_pool), rank=rank)
    result = {}
    for row in rows:
        component = by_pool[row.pool]
        resource = component.get('resource_group')
        if not isinstance(resource, dict):
            raise ValueError('SGLang padding requires explicit resource group metadata')
        group, kind = resource['group_id'], resource['kind']
        if kind not in ('token_pages', 'window_pages', 'state_slots'):
            raise ValueError('SGLang padding layout is not a separate token/state plane')
        count = 2 if kind == "state_slots" else 1
        if (len(row.slots) != count or row.canonical_positions != tuple(range(count))
                or len(set(row.slots)) != count or any(slot < 1 for slot in row.slots)):
            raise ValueError("padding requires distinct native parents for read and discard roles")
        layout = component['layout']['tensor']
        page_size = layout['page_size']
        if type(page_size) is not int or page_size < 1:
            raise ValueError('padding page size must be a positive integer')
        if kind == 'state_slots' and page_size != 1:
            raise ValueError('state padding uses actual state slots, not token pages')
        if any(slot >= component['slots'] for slot in row.slots):
            raise ValueError('padding parent exceeds mapped native component capacity')
        import omni_flow_data_flow_v2_native as native
        logical_rows, physical_rows = native.layout_token_geometry(json.dumps(component['layout']))
        if logical_rows != page_size:
            raise ValueError('native padding geometry differs from registered logical page')
        stripe = component.get('page_stripe') or {}
        stripe_stride = int(stripe.get('stride', 1) or 1)
        stripe_first = int(stripe.get('first', 0) or 0)
        value = PaddingRows(group, kind, row.slots[0], page_size,
                            row.slots[1] if count == 2 else None, physical_rows,
                            stripe_stride, stripe_first)
        previous = result.setdefault(group, value)
        if previous != value:
            raise ValueError('padding physical rows differ within one engine resource group')
    return result


def install_private_padding(runner):
    """Startup allocation and numerical projection of native private scratch."""
    cache = runner.request_cache
    manager = cache.params_manager
    manifest = manager.model_manifests["kv_cache"]
    counts = {item["pool"]: (2 if item["resource_group"]["kind"] == "state_slots" else 1)
              for item in manifest["components"]}
    pools = manager._model_pools("kv_cache")
    registration = json.loads(pools.workspace_scope_json())
    cohort = (cache.tp_group.all_gather_object(registration)
              if cache.tp_size > 1 else [registration])
    pipeline = getattr(cache, 'registration_pipeline_group', None)
    if pipeline is not None:
        cohort = [member for stage in pipeline.all_gather_object(cohort) for member in stage]
    receipt = pools.reserve_padding(json.dumps(counts), cohort_json=json.dumps(cohort))
    groups = project_padding(manifest, receipt, rank=getattr(cache, 'request_rank', cache.tp_rank))
    for group_id, tensor in cache._native_padding_views:
        grant = groups[group_id]
        physical_rows = grant.physical_page_size or grant.page_size
        tensor[grant.first_physical_row:grant.first_physical_row + physical_rows].zero_()
        if grant.discard_parent_slot is not None:
            tensor[grant.discard_parent_slot:grant.discard_parent_slot + 1].zero_()
    full = groups.get("full")
    if full is not None:
        runner.external_padding_token = full.first_row
        runner.external_padding_physical_token = full.first_physical_row
        runner.req_to_token_pool.external_padding_token = full.first_row
        runner.req_to_token_pool.external_padding_physical_token = full.first_physical_row
        runner.req_to_token_pool.req_to_token[0].fill_(full.first_row)
        allocator = runner.token_to_kv_pool_allocator
        mapping = getattr(allocator, "full_to_swa_index_mapping", None)
        if mapping is not None:
            window = groups[allocator.group_id]
            mapping[full.first_row:full.first_row + full.page_size].fill_(window.first_row)
            runner.token_to_kv_pool.external_padding_window_token = window.first_row
    state = groups.get("linear_state")
    if state is not None:
        req_pool = runner.req_to_token_pool
        req_pool.req_index_to_mamba_index_mapping[0] = state.discard_parent_slot
        req_pool.mamba_pool.external_zero_state_slot = state.parent_slot
        req_pool.mamba_pool.external_discard_state_slot = state.discard_parent_slot
    install_pool_padding = getattr(runner.token_to_kv_pool, "install_external_padding", None)
    if callable(install_pool_padding) and (state is not None or full is not None):
        install_pool_padding(
            runner.req_to_token_pool,
            full.first_physical_row if full is not None else None,
        )
    for view in getattr(cache, '_native_draft_views', ()):
        draft_pool = view.model_runner.token_to_kv_pool
        install_draft_padding = getattr(draft_pool, "install_external_padding", None)
        if callable(install_draft_padding):
            draft_full_group = getattr(
                getattr(draft_pool, "full_kv_pool", draft_pool),
                "external_resource_group",
                None,
            )
            draft_full = groups.get(draft_full_group, full) if draft_full_group else full
            install_draft_padding(
                view.model_runner.req_to_token_pool,
                draft_full.first_physical_row if draft_full is not None else None,
            )
        draft_swa = getattr(draft_pool, 'swa_kv_pool', None)
        if draft_swa is not None and getattr(view, '_native_window_checkpoint_views', {}):
            from .slots import install_auxiliary_window_projection
            install_auxiliary_window_projection(runner.token_to_kv_pool_allocator,
                draft_pool, full_padding=full,
                window_padding=groups[draft_swa.external_resource_group])
        destination = view.model_runner.req_to_token_pool
        if destination is runner.req_to_token_pool or not hasattr(destination, 'mamba_allocator'):
            continue
        from .slots import install_external_state_translation
        source_group = runner.req_to_token_pool.mamba_allocator.group_id
        destination_group = destination.mamba_allocator.group_id
        install_external_state_translation(runner.req_to_token_pool, destination,
            source_padding=groups[source_group], destination_padding=groups[destination_group])
    runner.external_padding_groups = groups
    manager.activate_global_params()
