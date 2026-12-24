"""External state slots must be translated even when installed after init."""
from types import SimpleNamespace
import torch
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.layers.attention.linear.inkling_sconv_backend import (
    InklingShortConvAttnBackend, InklingShortConvMetadata,
)


def test_slot_and_tracking_translation_after_external_owner_install():
    pool = object.__new__(HybridReqToTokenPool)
    pool.req_index_to_mamba_index_mapping = torch.tensor([0, 3])
    backend = object.__new__(InklingShortConvAttnBackend)
    backend.req_to_token_pool = pool
    backend._cache_indices_buf = torch.empty(2, dtype=torch.int64)
    backend._graph_track_indices = torch.empty(2, dtype=torch.int64)
    backend.sconv_metadata = InklingShortConvMetadata()
    batch = SimpleNamespace(req_pool_indices=torch.tensor([1]),
                            mamba_track_indices=torch.tensor([2, -1]))
    assert backend._slot_gather_recordable
    backend._prepare_slot_indices(batch)
    assert backend._cache_indices.tolist() == [3]
    pool._external_mamba_v2p = torch.tensor([7, 8, 9, 12])
    assert not backend._slot_gather_recordable
    backend._prepare_slot_indices(batch)
    assert backend._cache_indices.tolist() == [12]
    assert backend.sconv_metadata.track_cache_indices.tolist() == [9, -1]
    assert batch.mamba_track_indices.tolist() == [2, -1]
