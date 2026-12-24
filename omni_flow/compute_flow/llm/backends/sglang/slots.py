"""Translate already admitted native page grants into engine token locations.

These adapters never allocate MM pages, wait for capacity, or free native
storage. A missing grant must be resolved by async admission before compute.
"""
from sglang.srt.integration.numerical_slot_release import numerical_slot_method
from omni_flow.compute_flow.llm.backends.slot_projection import (
    SlotProjector,
    physical_slot_base,
)
import torch
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator


def _prepared_request(request):
    """Exact original native state, not a mutable Python placement receipt."""
    import omni_flow_data_flow_v2_native as native
    prepared = getattr(request, "native_prepared_request", None)
    if not isinstance(prepared, native.NativePreparedRequest):
        raise TypeError("external numerical slots require the original NativePreparedRequest")
    return prepared


class ExternalSlotAllocator(BaseTokenToKVPoolAllocator):
    requires_request_slots = True

    def __init__(self, *, size, page_size, dtype, device, kvcache,
                 physical_token_capacity, reserved_tokens, index_token_capacity=None,
                 physical_page_size=None, slot_projector=None):
        super().__init__(size, page_size, dtype, device, kvcache, False)
        if page_size <= 0 or reserved_tokens < 0 or reserved_tokens % page_size:
            raise ValueError("reserved tokens must be whole nonnegative pages")
        index_token_capacity = physical_token_capacity if index_token_capacity is None else index_token_capacity
        physical_page_size = page_size if physical_page_size is None else physical_page_size
        if index_token_capacity < size + reserved_tokens:
            raise ValueError("index space cannot hold usable capacity and padding")
        if (physical_page_size <= 0 or physical_token_capacity % physical_page_size
                or index_token_capacity % page_size):
            raise ValueError("index and physical pool page geometry invalid")
        phys_pages = physical_token_capacity // physical_page_size
        idx_pages = index_token_capacity // page_size
        if idx_pages < phys_pages or idx_pages % phys_pages != 0:
            raise ValueError("index and physical pool page counts differ")
        self.index_token_capacity = index_token_capacity
        self.physical_page_size = physical_page_size
        self.physical_token_capacity = physical_token_capacity
        self.reserved_tokens = reserved_tokens
        self.num_pages = size // page_size
        self._slot_projector = (
            slot_projector
            if slot_projector is not None
            else SlotProjector(page_size=page_size, device=device)
        )

    def available_size(self):
        # Admission already owns capacity. This is only an engine batch budget;
        # it is never evidence that native MM can admit another request.
        return self.size

    def clear(self):
        pass

    @numerical_slot_method
    def free(self, free_index):
        pass

    def alloc(self, need_size):
        raise RuntimeError("external slots require a prepared request grant")

    def _map(self, reqs, starts, ends):
        slot_tables = []
        offsets = []
        for req in reqs:
            info = req.input_extra_infos['omni_flow']
            slot_tables.append(info['slots'])
            offsets.append(info.get('slot_token_offset', 0))
        projector = getattr(self, '_slot_projector', None)
        if projector is None:
            projector = SlotProjector(page_size=self.page_size, device=self.device)
            self._slot_projector = projector
        result = projector.expand_token_ranges(
            slot_tables,
            starts,
            ends,
            offsets,
            reserved_tokens=self.reserved_tokens,
            index_capacity=self.index_token_capacity,
        )
        for projection in getattr(self, '_auxiliary_window_projections', ()):
            projection.map(reqs, starts, ends)
        return result

    def map_extend(self, reqs, prefix_lens, seq_lens, num_tokens):
        result = self._map(reqs, prefix_lens, seq_lens)
        if result.numel() != num_tokens:
            raise ValueError("external extend token count differs from scheduled batch")
        return result

    def map_decode(self, reqs, seq_lens, token_per_req):
        if token_per_req != 1:
            raise ValueError("external slot decode currently requires one token per request")
        return self._map(reqs, seq_lens, [int(length) + 1 for length in seq_lens])


class ExternalSWASlotAllocator(ExternalSlotAllocator):
    """Project acquired window grants; native owners restore and publish state."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        pool = self.get_kvcache()
        swa = pool.swa_kv_pool
        if getattr(pool, 'swa_req_ring_size', None) is not None:
            raise NotImplementedError('request-row SWA rings require an explicit native ring layout')
        self.window = swa.external_sliding_window
        self.swa_page_size = getattr(swa, 'external_logical_page_size', swa.page_size)
        if (type(self.window) is not int or self.window <= 0
                or self.swa_page_size <= 0 or self.page_size % self.swa_page_size != 0):
            raise ValueError('external window geometry must match its native page unit')
        self.group_id = getattr(swa, 'external_resource_group', f'window:{self.window}')
        self.size_swa = swa.size
        self.swa_physical_capacity = swa.external_physical_token_capacity
        # Full-pool indices passed into `full_to_swa_index_mapping` (both from
        # `SlotProjector.expand_window_mapping` and from SGLang's widened
        # `req_to_token` / `out_cache_loc` under DCP>1) live in the full pool's
        # widened index space (`index_token_capacity`), NOT the DCP-compressed
        # physical row count (`physical_token_capacity`).
        self.full_to_swa_index_mapping = torch.zeros(
            self.index_token_capacity + 1, dtype=torch.int64, device=self.device)
        self.full_to_swa_index_mapping[-1] = -1
        pool.register_mapping(self.full_to_swa_index_mapping)

    def full_available_size(self):
        return self.size

    def swa_available_size(self):
        return self.size_swa

    def swa_capacity_and_available(self, *, full_capacity, swa_capacity):
        del full_capacity, swa_capacity
        return ((self.size, self.size), (self.size_swa, self.size_swa))

    def free_swa(self, indices):
        pass

    def translate_loc_from_full_to_swa(self, indices):
        return self.full_to_swa_index_mapping[indices]

    def _map(self, reqs, starts, ends):
        result = super()._map(reqs, starts, ends)
        self._map_window(reqs, starts, ends)
        return result

    def _map_window(self, reqs, starts, ends):
        full_slot_tables = []
        window_slot_tables = []
        full_offsets = []
        for req in reqs:
            info = req.input_extra_infos['omni_flow']
            # Offset changes full-pool physical coordinates only. Window
            # positions remain logical and their independent native receipt
            # already names physical window slots.
            slots, roles = _prepared_request(req).window_slots(self.group_id)
            del roles
            full_slot_tables.append(info['slots'])
            window_slot_tables.append(slots)
            full_offsets.append(info.get('slot_token_offset', 0))
        projector = getattr(self, '_slot_projector', None)
        if projector is None:
            projector = SlotProjector(page_size=self.page_size, device=self.device)
            self._slot_projector = projector
        source, target = projector.expand_window_mapping(
            full_slot_tables,
            window_slot_tables,
            starts,
            ends,
            full_offsets,
            window=self.window,
            reserved_tokens=self.reserved_tokens,
            full_physical_capacity=self.index_token_capacity,
            swa_physical_capacity=self.swa_physical_capacity,
            swa_page_size=getattr(self, 'swa_page_size', self.page_size),
        )
        # Validate the whole batch before changing the engine's index table.
        if source is not None:
            self.full_to_swa_index_mapping[source] = target


class AuxiliaryWindowProjection:
    """A borrowed native window index table; the shared allocator owns admission."""
    def __init__(self, allocator, pool, *, full_padding, window_padding):
        swa = pool.swa_kv_pool
        self.group_id = swa.external_resource_group
        self.window = swa.external_sliding_window
        self.page_size, self.device = allocator.page_size, allocator.device
        self.swa_page_size = getattr(swa, 'external_logical_page_size', swa.page_size)
        self.reserved_tokens = allocator.reserved_tokens
        self.index_token_capacity = getattr(
            allocator, 'index_token_capacity', allocator.physical_token_capacity
        )
        self.physical_token_capacity = allocator.physical_token_capacity
        self.swa_physical_capacity = swa.external_physical_token_capacity
        self._slot_projector = getattr(allocator, '_slot_projector', None)
        if (self.swa_page_size <= 0 or self.page_size % self.swa_page_size != 0 or self.window <= 0
                or self.group_id != window_padding.group_id):
            raise ValueError('auxiliary window projection differs from native layout')
        self.full_to_swa_index_mapping = torch.zeros(
            self.index_token_capacity + 1, dtype=torch.int64, device=self.device)
        self.full_to_swa_index_mapping[-1] = -1
        self.full_to_swa_index_mapping[
            full_padding.first_row:full_padding.first_row + full_padding.page_size
        ].fill_(window_padding.first_row)
        pool.register_mapping(self.full_to_swa_index_mapping)
        pool.external_padding_window_token = window_padding.first_row

    def map(self, reqs, starts, ends):
        ExternalSWASlotAllocator._map_window(self, reqs, starts, ends)


def install_auxiliary_window_projection(allocator, pool, *, full_padding, window_padding):
    projection = AuxiliaryWindowProjection(allocator, pool,
        full_padding=full_padding, window_padding=window_padding)
    allocator._auxiliary_window_projections = (
        *getattr(allocator, '_auxiliary_window_projections', ()), projection)
    return projection


class ExternalStateSlotAllocator:
    """Project native linear-state receipts without maintaining a free list."""

    requires_request_slots = True

    def __init__(self, *, size, device, group_id='linear_state'):
        self.size, self.device, self.group_id = size, device, group_id

    def available_size(self):
        # Engine batching bound only; Rust has already admitted each receipt.
        return self.size

    schedulable_available_size = available_size

    def translate(self, slot_ids):
        return slot_ids

    def slots_fit(self, count):
        return self.available_size() >= count

    def alloc(self, count):
        raise RuntimeError('external linear state requires a native per-request grant')

    def alloc_group_begin(self, count):
        pass

    def alloc_group_end(self):
        pass

    def clear(self):
        pass

    @numerical_slot_method
    def free(self, indices, *, owned=False):
        # State reset and physical release belong to the native completion owner.
        pass

    def preserves_request_state(self, req):
        return _prepared_request(req).preserves_resource_group(self.group_id)

    def request_slots(self, req, *, tracking_slots=0):
        resident, workspace = _prepared_request(req).state_slots(self.group_id)
        # The original native state validates all component/role identities.
        # Project only fixed numerical coordinates, never grants/capabilities.
        if len(resident) != 1 or len(workspace) != tracking_slots:
            raise ValueError('native linear grant differs from required state/tracking geometry')
        if any(not 1 <= slot <= self.size for slot in (*resident, *workspace)):
            raise ValueError('linear state grant references padding or exceeds numerical capacity')
        return (torch.tensor(resident, dtype=torch.int64, device=self.device),
                torch.tensor(workspace, dtype=torch.int64, device=self.device))


def create_external_allocator(pool, *, slot_projector=None):
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    token_pool = pool
    allocator_class = ExternalSlotAllocator
    if isinstance(pool, SWAKVPool):
        if not hasattr(pool.swa_kv_pool, 'external_physical_token_capacity'):
            raise ValueError("external window allocator requires mapped native SWA storage")
        allocator_class = ExternalSWASlotAllocator
        token_pool = pool.full_kv_pool
    if isinstance(pool, HybridLinearKVPool):
        if not hasattr(pool.mamba_pool, 'external_state_slot_capacity'):
            raise ValueError("external hybrid allocator requires mapped native state storage")
        token_pool = pool.full_kv_pool
    if not hasattr(token_pool, 'external_physical_token_capacity'):
        raise ValueError("external allocator requires a physically mapped native pool")
    if pool.size != token_pool.size or pool.page_size != token_pool.page_size:
        raise ValueError("hybrid full-token geometry differs from its native mapping")
    logical_page = getattr(token_pool, 'external_logical_page_size', pool.page_size)
    index_capacity = getattr(token_pool, 'external_index_token_capacity', token_pool.external_physical_token_capacity)
    reserved = getattr(token_pool, 'external_reserved_index_tokens', token_pool.external_reserved_tokens)
    physical_page = getattr(token_pool, 'external_physical_page_size', pool.page_size)
    return allocator_class(
        size=index_capacity - reserved, page_size=logical_page, dtype=pool.dtype,
        device=pool.device, kvcache=pool,
        physical_token_capacity=token_pool.external_physical_token_capacity,
        reserved_tokens=reserved, index_token_capacity=index_capacity,
        physical_page_size=physical_page,
        slot_projector=slot_projector,
    )


def install_external_state_translation(source_pool, destination_pool, *, source_padding, destination_padding):
    """Install a fixed-address numerical projection between independent grants.

    Shared request/token indices remain in the source state coordinate space.
    This table does not allocate, retain or release any native state slot.
    """
    source = source_pool.mamba_allocator
    destination = destination_pool.mamba_allocator
    if (not getattr(source, 'requires_request_slots', False)
            or not getattr(destination, 'requires_request_slots', False)
            or source.group_id == destination.group_id):
        raise ValueError('state translation requires independent native state groups')
    if (source_pool.req_to_token is not destination_pool.req_to_token
            or source_pool.req_index_to_mamba_index_mapping is not destination_pool.req_index_to_mamba_index_mapping):
        raise ValueError('state translation requires shared logical request/state indices')
    if getattr(source_pool, 'mamba_v2p_table', None) is not None:
        raise ValueError('native state source indices must be physical source coordinates')
    if getattr(destination_pool, '_external_mamba_v2p', None) is not None:
        raise ValueError('external state translation is already installed')
    if source_padding.group_id != source.group_id or destination_padding.group_id != destination.group_id:
        raise ValueError('state padding differs from declared native groups')
    pairs = ((source_padding.parent_slot, destination_padding.parent_slot),
             (source_padding.discard_parent_slot, destination_padding.discard_parent_slot))
    if (any(type(left) is not int or not 1 <= left <= source.size
            or type(right) is not int or not 1 <= right <= destination.size for left, right in pairs)
            or len({left for left, _ in pairs}) != 2 or len({right for _, right in pairs}) != 2):
        raise ValueError('state translation requires distinct authorized padding slots')
    table = torch.full((source.size + 1,), -1, dtype=torch.int32, device=destination.device)
    for left, right in pairs:
        table[left] = right
    destination_pool._external_mamba_v2p = table
    destination_pool._external_mamba_source_group = source.group_id
    destination_pool._external_mamba_source_capacity = source.size
    destination_pool._external_mamba_padding_pairs = pairs
    destination_pool.mamba_pool.external_zero_state_slot = destination_padding.parent_slot
    destination_pool.mamba_pool.external_discard_state_slot = destination_padding.discard_parent_slot


def bind_external_state_translation(destination_pool, placements):
    """Project one admitted request's state roles before any compute consumer."""
    from .native_bundle import auxiliary_state_slot_pairs
    table = getattr(destination_pool, '_external_mamba_v2p', None)
    if table is None:
        raise ValueError('external state translation must be installed before request admission')
    pairs = auxiliary_state_slot_pairs(placements,
        source_group=destination_pool._external_mamba_source_group,
        destination_group=destination_pool.mamba_allocator.group_id,
        reserved_workspace=getattr(destination_pool, '_external_mamba_reserved_workspace', 0))
    source_padding = {left for left, _ in destination_pool._external_mamba_padding_pairs}
    destination_padding = {right for _, right in destination_pool._external_mamba_padding_pairs}
    if (any(left >= len(table) or left in source_padding for left, _ in pairs)
            or any(slot > destination_pool.mamba_allocator.size or slot in destination_padding
                   for row in placements if row.resource_group == destination_pool.mamba_allocator.group_id
                   for slot in row.slots)):
        # Extra workspace is not translated, but it must still be a distinct
        # authorized physical slot rather than padding or an out-of-range row.
        raise ValueError('native state translation exceeds capacity or aliases padding')
    indices = torch.tensor([left for left, _ in pairs], dtype=torch.long, device=table.device)
    values = torch.tensor([right for _, right in pairs], dtype=table.dtype, device=table.device)
    table[indices] = values
    return table.device
