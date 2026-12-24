"""OmniFlow-owned ExternalPrefixCache for SGLang ``create_tree_cache``."""

from __future__ import annotations

from typing import Any, Optional
import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    DecLockRefParams,
    DecLockRefResult,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.managers.schedule_batch import Req


def physical_slot_base(slot, page_size, offset, reserved_tokens):
    """Validate an explicit slot coordinate before reading or writing its page."""
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("native slot token offset must be a nonnegative integer")
    if isinstance(slot, bool) or not isinstance(slot, int) or slot < 0:
        raise ValueError("native slot must be a nonnegative integer")
    base = slot * page_size + offset
    if base < reserved_tokens:
        raise ValueError("native slot references reserved padding")
    return base


class OmniExternalPrefixCache(BasePrefixCache):
    """Translates OmniFlow MM prefix grants on ``req.input_extra_infos['omni_flow']``
    into SGLang's ``BasePrefixCache`` interface without owning pages or eviction."""

    requires_req = True

    def __init__(self, params: CacheInitParams, request_cache: Any):
        self.disable = params.disable
        self.req_to_token_pool = params.req_to_token_pool
        self.token_to_kv_pool_allocator = params.token_to_kv_pool_allocator
        self.page_size = (
            self.token_to_kv_pool_allocator.page_size
            if self.token_to_kv_pool_allocator is not None
            else params.page_size
        )
        self.is_eagle = params.is_eagle
        self.enable_kv_cache_events = params.enable_kv_cache_events
        self.kv_event_queue = []
        self.device = (
            self.token_to_kv_pool_allocator.device
            if self.token_to_kv_pool_allocator
            else torch.device("cpu")
        )
        self.request_cache = request_cache
        self._page_offsets: Optional[torch.Tensor] = None
        if params.enable_metrics:
            self.init_metrics_collector()

    def reset(self):
        pass

    def _prefix_geometry(self, req: Req, limit: int):
        info = req.input_extra_infos["omni_flow"]
        prefix = info["prefix_len"]
        if isinstance(prefix, bool) or not isinstance(prefix, int) or prefix < 0:
            raise ValueError("external prefix requires a nonnegative integer length")
        count = min(prefix, limit)
        page_count = (count + self.page_size - 1) // self.page_size
        if page_count > len(info["slots"]):
            raise ValueError("external prefix length exceeds supplied native slots")
        allocator = self.token_to_kv_pool_allocator
        offset = info.get("slot_token_offset", 0)
        reserved = getattr(allocator, "reserved_tokens", self.page_size)
        bases = [
            physical_slot_base(slot, self.page_size, offset, reserved)
            for slot in info["slots"][:page_count]
        ]
        capacity = getattr(
            allocator,
            "index_token_capacity",
            getattr(allocator, "physical_token_capacity", None),
        )
        if capacity is not None and any(
            base + min(self.page_size, count - index * self.page_size) > capacity
            for index, base in enumerate(bases)
        ):
            raise ValueError("external prefix lies outside physical pool")
        return count, bases

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        count = 0
        if params.req is not None and len(params.key):
            count, _ = self._prefix_geometry(params.req, len(params.key))
        return MatchResult(
            device_prefix_len=count,
            last_device_node=None,
            last_host_node=None,
            best_match_node=None,
            cache_protected_len=count,
        )

    def prefix_device_indices(self, req: Req) -> torch.Tensor:
        expand = getattr(self.request_cache, "expand_prefix_slots", None)
        if callable(expand):
            info = req.input_extra_infos["omni_flow"]
            prefix = info["prefix_len"]
            if isinstance(prefix, bool) or not isinstance(prefix, int) or prefix < 0:
                raise ValueError("external prefix requires a nonnegative integer length")
            if prefix < req.prefix_len:
                raise ValueError("matched external prefix exceeds its native grant")
            allocator = self.token_to_kv_pool_allocator
            reserved = getattr(allocator, "reserved_tokens", self.page_size)
            capacity = getattr(
                allocator,
                "index_token_capacity",
                getattr(allocator, "physical_token_capacity", None),
            )
            return expand(
                info["slots"],
                req.prefix_len,
                offset=info.get("slot_token_offset", 0),
                reserved_tokens=reserved,
                index_capacity=capacity,
                page_size=self.page_size,
                device=self.device,
            )
        count, bases = self._prefix_geometry(req, req.prefix_len)
        if count != req.prefix_len:
            raise ValueError("matched external prefix exceeds its native grant")
        if count == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        pages = torch.tensor(bases, dtype=torch.int64, device=self.device)
        offsets = self._page_offsets
        target_device = torch.device(self.device)
        if offsets is None or offsets.device != target_device or offsets.numel() != self.page_size:
            offsets = torch.arange(self.page_size, dtype=torch.int64, device=target_device)
            self._page_offsets = offsets
        return (pages[:, None] + offsets).reshape(-1)[:count]

    def checkpoint(self, req: Req, *, up_to: int, **kwargs):
        req.kv.cache_protected_len = up_to

    def defer_release(self, req: Req, *, checkpoint: bool):
        return bool(req.kv.holds_kv or req.kv.holds_mamba)

    def root_node_handle(self, extra_key=None):
        return None

    def evict(self, params: EvictParams) -> EvictResult:
        return EvictResult()

    def inc_lock_ref(self, node: Any) -> IncLockRefResult:
        return IncLockRefResult()

    def dec_lock_ref(
        self, node: Any, params: Optional[DecLockRefParams] = None
    ) -> DecLockRefResult:
        return DecLockRefResult()

    def evictable_size(self):
        return 0

    def protected_size(self):
        return 0

    def total_size(self):
        return 0

    def pretty_print(self):
        print(f"OmniExternalPrefixCache(#tokens={self.total_size()})")

    def take_events(self):
        if not self.enable_kv_cache_events:
            return []
        events = self.kv_event_queue
        self.kv_event_queue = []
        return events


ExternalPrefixCache = OmniExternalPrefixCache
