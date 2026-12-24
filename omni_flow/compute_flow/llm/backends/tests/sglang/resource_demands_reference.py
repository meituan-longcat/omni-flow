"""Frozen Python demand arithmetic for migration parity review only.

Production uses native ResourcePolicy; this module is never a runtime fallback.
The cases below preserve the pre-migration reference independently of Rust.
"""
from omni_flow.compute_flow.llm.engine import EngineIntegrationUnavailable
from omni_flow.data_flow.client.protocol.sequence import ResourceDemand


def _count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _pages(tokens, page_size):
    return (tokens + page_size - 1) // page_size


def snapshot_resource_demands(groups, snapshot, *, output_tokens,
                              chunk_tokens=0, draft_tokens=0,
                              linear_tracking_slots=0,
                              linear_auxiliary_mapped=False, state_workspace_slots=None):
    """Compute independent demands from actual registered group geometry.

    ``draft_tokens`` is additional uncommitted lookahead, not draft batch size.
    ``linear_tracking_slots`` is the peak count, including lazy ping-pong slots
    that will be allocated later. Speculative/replay state needs its own mapped
    domain before it can be admitted. A single token-page group keeps the legacy
    native prefix/COW calculation, with no second capacity policy here.
    """
    groups = tuple(groups)
    if not state_workspace_slots and (not groups or (len(groups) == 1 and groups[0]['kind'] == 'token_pages' and not draft_tokens)):
        return ()
    total = _count(snapshot.total_len, 'total_len')
    prefix = _count(snapshot.prefix_len, 'prefix_len')
    if prefix > total:
        raise ValueError('prefix_len exceeds total_len')
    output_tokens = _count(output_tokens, 'output_tokens')
    chunk_tokens = _count(chunk_tokens, 'chunk_tokens')
    draft_tokens = _count(draft_tokens, 'draft_tokens')
    linear_tracking_slots = _count(linear_tracking_slots, 'linear_tracking_slots')
    state_workspace_slots = dict(state_workspace_slots or {})
    state_groups = {group['group_id'] for group in groups if group['kind'] == 'state_slots'}
    if not set(state_workspace_slots) <= state_groups:
        raise ValueError('state workspace declarations must name registered state groups')
    for group_id, count in state_workspace_slots.items():
        _count(count, f'state workspace for {group_id}')
    extend = total - prefix
    chunk = min(extend, chunk_tokens) if chunk_tokens else extend
    demands = []
    for group in groups:
        kind, group_id = group['kind'], group['group_id']
        components = group['components']
        if not components:
            raise ValueError('resource group has no registered components')
        tensors = [item['layout']['tensor'] for item in components]
        page_sizes = {item['page_size'] for item in tensors}
        if len(page_sizes) != 1:
            raise ValueError('resource group has inconsistent logical slot units')
        size = next(iter(page_sizes))
        if type(size) is not int or size <= 0:
            raise ValueError('resource group page size must be positive')
        if kind == 'token_pages':
            resident = _pages(total + output_tokens, size)
            workspace = _pages(draft_tokens + size - 1, size) if draft_tokens else 0
        elif kind == 'window_pages':
            windows = {item.get('sliding_window') for item in tensors}
            if len(windows) != 1:
                raise ValueError('window group has inconsistent windows')
            window = next(iter(windows))
            if type(window) is not int or window <= 0:
                raise ValueError('window group needs its actual positive window')
            # A retained tail may straddle two partially occupied boundary pages.
            tail = min(total + output_tokens, window)
            resident = _pages(tail + size - 1, size) if tail else 0
            scratch = chunk + draft_tokens
            workspace = _pages(scratch + size - 1, size) if scratch else 0
        elif kind == 'state_slots':
            if size != 1:
                raise ValueError('linear state slots must not be token pages')
            if draft_tokens and not linear_auxiliary_mapped:
                raise EngineIntegrationUnavailable(
                    'speculative linear state requires mapped auxiliary state domains')
            resident, workspace = 1, linear_tracking_slots + state_workspace_slots.get(group_id, 0)
        else:
            raise EngineIntegrationUnavailable(
                f'SGLang resource demand for {kind!r} needs an explicit engine layout')
        demands.append(ResourceDemand(group_id, resident, workspace))
    if len({item.group_id for item in demands}) != len(demands):
        raise ValueError('resource group IDs must be unique')
    return tuple(demands)


def demands_from_server_args(groups, snapshot, *, output_tokens, server_args, materialized_verify=False, decode_workspace_tokens=0, state_workspace_slots=None):
    """Read resolved engine configuration; no runtime pool mutation or MM IO."""
    if not groups or (len(groups) == 1 and groups[0]['kind'] == 'token_pages' and not decode_workspace_tokens):
        return ()
    from sglang.srt.arg_groups.overrides import resolving_view
    server_args = resolving_view(server_args)
    has_state = any(group['kind'] == 'state_slots' for group in groups)
    has_window = any(group['kind'] == 'window_pages' for group in groups)
    restored = bool(snapshot.checkpoint_restore and snapshot.checkpoint_restore.get('kind') == 'checkpoint_restore'
                    and snapshot.checkpoint_restore.get('end') == snapshot.prefix_len)
    if has_window and snapshot.prefix_len and not restored:
        raise EngineIntegrationUnavailable('window prefix reuse requires a native restored window snapshot')
    if has_state and snapshot.prefix_len and not restored:
        raise EngineIntegrationUnavailable(
            'linear prefix reuse requires a native restored state checkpoint')
    if has_state and (server_args.enable_linear_replayssm or
                      server_args.enable_linear_replayssm_spec):
        raise EngineIntegrationUnavailable('linear replay buffers are not externally mapped')
    from sglang.srt.arg_groups.model_override_base import mamba_extra_buffer_of
    tracking = ((1 if server_args.disable_overlap_schedule else 2)
                if has_state and mamba_extra_buffer_of(server_args) else 0)
    draft = _count(decode_workspace_tokens, 'decode_workspace_tokens')
    if server_args.speculative_algorithm and not draft:
        raise EngineIntegrationUnavailable('speculative admission requires the worker reservation bound')
    return snapshot_resource_demands(
        groups, snapshot, output_tokens=output_tokens,
        chunk_tokens=max(0, server_args.chunked_prefill_size or 0),
        draft_tokens=draft, linear_tracking_slots=tracking,
        linear_auxiliary_mapped=materialized_verify, state_workspace_slots=state_workspace_slots)
