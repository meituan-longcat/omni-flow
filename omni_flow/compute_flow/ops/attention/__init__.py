# SPDX-License-Identifier: Apache-2.0
"""External extend-attention operators (FA3 full/segmented, varlen KV pack, compact fallback)."""

from .compact_triton import compact_extend_attention_fwd
from .extend_dispatcher import (
    ExternalExtendPlan,
    build_external_extend_plan,
    run_external_extend_attention,
)
from .segment_plan import (
    EXTEND_BLOCK_SPANS_CPU_KEY,
    FA3SegmentSpec,
    PrefixKVCache,
    build_fa3_spans_from_cpu_metadata,
)
from .varlen_kv_pack import (
    pack_varlen_extend_only_kv,
    pack_varlen_prefix_extend_kv,
)
from .varlen import varlen_attention_fwd

__all__ = (
    "EXTEND_BLOCK_SPANS_CPU_KEY",
    "ExternalExtendPlan",
    "FA3SegmentSpec",
    "PrefixKVCache",
    "build_external_extend_plan",
    "build_fa3_spans_from_cpu_metadata",
    "compact_extend_attention_fwd",
    "pack_varlen_extend_only_kv",
    "pack_varlen_prefix_extend_kv",
    "run_external_extend_attention",
    "varlen_attention_fwd",
)
