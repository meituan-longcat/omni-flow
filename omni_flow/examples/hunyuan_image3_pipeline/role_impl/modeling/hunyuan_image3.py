"""HunyuanImage3 AR backbone for community SGLang (omni-flow/sglang submodule).

This is the *community-sglang* port of the original ``hunyuan_image3_ar.py``
which targets fluentllm.  Both files coexist:

  - ``hunyuan_image3_ar.py``  : fluentllm-flavoured (DecoderCommMananger,
                                 fluentllm MoELayer, fp8 fused-MoE kernel
                                 padding, etc).  Used when PYTHONPATH points
                                 to ``fluentllm/python/sglang``.
  - ``hunyuan_image3.py``     : community-sglang-flavoured.  Used when
                                 PYTHONPATH points to ``omni-flow/sglang/python``.

Why a port at all?  We need the AR backbone to live inside the *same* sglang
that hosts ``multimodal_gen`` (so that AR + DiT share one process and one
weight copy).  ``omni-flow/sglang`` is the only sglang fork that ships
``multimodal_gen``; fluentllm does not.  See the design discussion at the
top of ``hunyuan_image3_ar.py`` for the full motivation.

What changed vs. the fluentllm version?
---------------------------------------
1. **MoE primitive**: fluentllm ``MoELayer`` (a high-level GEMM-wrapper) is
   replaced with community sglang's ``FusedMoE``.  The fp32-routing
   ``custom_routing_function`` is preserved verbatim (signature is
   identical between forks).
2. **Decoder comm orchestration**: fluentllm's ``DecoderCommMananger``
   (a 426-line abstraction over per-layer comm-strategy combinations) is
   not present in community sglang and not needed for our TP=2 (attn+dense)
   + EP=2 (moe) layout.  The decoder layer falls back to the standard
   community-sglang pattern: ``RowParallelLinear`` and ``FusedMoE`` issue
   their own all-reduce when ``reduce_results=True``; we set
   ``reduce_results=False`` everywhere we want to combine before reducing
   and then call ``tensor_model_parallel_all_reduce`` once at the end of
   the MoE block (matches qwen3_moe / hunyuan.py upstream pattern).
3. **fp8 fused-MoE kernel padding**: removed.  Community sglang's
   ``FusedMoE`` does not have the fluentllm template-instantiated kernel
   constraints, so we do **not** pad ``moe_intermediate_size`` from 3072 →
   3584.  Weights load at native shape.
4. **GQA TP>1 monkey-patches**: removed.  Community sglang does not have
   the two fluentllm bugs we worked around.
5. **``global_server_args_dict``**: replaced with community sglang's
   per-attribute access path.  In community sglang the equivalent dict
   does not exist by that name; we read ``enable_dp_attention`` etc from
   ``sglang.srt.environ`` / ``server_args`` shims at use sites.
6. **``DecoderCommMananger``**: removed entirely (see #2).
7. **``get_colorful_logger``**: replaced with stdlib logging; community
   sglang does not export it.
8. **Imports moved**: ``expert_distribution`` / ``expert_location`` live
   under ``sglang.srt.eplb.*`` in community sglang.  ``LazyValue`` /
   ``add_prefix`` live under ``sglang.srt.utils.common``.

What stayed the same?
---------------------
* The complete multimodal contract with omni-flow's graph DSL:
  - ``image_token_id`` substitution with vision-Role's image embeddings in
    model ``forward`` under ``multimodal_fill_mask``
  - 2-D mRoPE positions over ``<img>`` regions: compact block/grid segments are stored in generic session metadata;
    the model reconstructs only the active forward slice with the HF
    ``build_2d_rope`` formula. Gated on
    ``OMNI_FLOW_HUNYUAN_MROPE=1``.
* The custom interleaved 2-D RoPE (HunyuanImage3-specific maths,
  unrelated to which sglang we run on).
* The fp32 router with the HF-mirrored softmax + clamp+divide
  ``_hunyuan_image3_fp32_routing``.
* The full set of weight-loading transforms:
  - ``model.wte`` → ``embed_tokens`` rename
  - ``model.ln_f`` → ``norm`` rename
  - ``mlp.gate.wg`` → ``mlp.gate`` rename
  - ``query_layernorm`` / ``key_layernorm`` → ``q_norm`` / ``k_norm``
  - Combined ``qkv_proj`` → ``QKVParallelLinear`` shard split
  - Combined ``gate_and_up_proj`` → ``MergedColumnParallelLinear`` split
  - Per-expert ``gate_and_up_proj`` / ``down_proj`` mapping with EP-aware
    skipping for non-local experts
  - ``_SKIP_LOAD_PREFIXES`` for vision/VAE/DiT-only weights (kept here
    so AR-only deploys do not load them; the future DiT-mode patch will
    flip these on)
* ``HunyuanImage3ARForCausalLM.forward`` shape and call signature
  (input_embeds path for prefill, input_ids path for decode).
* The ``EntryClass`` registration with sglang's external model registry.

Architecture summary (from config.json)
---------------------------------------
- 32 decoder layers, all MoE (moe_layer_num_skipped=0).
- GQA: 32 q-heads / 8 kv-heads, head_dim=128, hidden=4096.
- use_qk_norm=True (RMSNorm over each head_dim slot).
- Interleaved 2D RoPE (rope_scaling.type="custom") — y on even freqs, x on odd.
- 64 experts, top-8, routing in fp32 (HunyuanTopKGate.wg dtype=fp32).
- use_mixed_mlp_moe=True (each layer has a shared_mlp alongside experts).
- gate_and_up_proj is a single fused weight (SwiGLU split at runtime).
- attention_bias=False, mlp_bias=False.
- use_cla=False.
- vocab_size=133120, no tie_word_embeddings.
"""

from __future__ import annotations
from omni_flow.compute_flow.utils.modeling.regions import tensor_graph_region

import logging
import os
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig

# --- community sglang imports -----------------------------------------------
# Distributed primitives.
from sglang.srt.distributed.parallel_state import (get_tensor_model_parallel_world_size)
from sglang.srt.distributed import (tensor_model_parallel_all_reduce)

# Attention TP shard helpers (DP-attention aware).
from sglang.srt.distributed.parallel_state import (
    get_attn_tp_group as get_attention_tp_group,
    get_attn_tensor_model_parallel_rank as get_attention_tp_rank,
    get_attn_tensor_model_parallel_world_size as get_attention_tp_size,
)

# Layer primitives.
from omni_flow.compute_flow.utils.modeling import RMSNorm
from omni_flow.compute_flow.diffusion.backends.torch.cache_dit_state import (
    TorchCacheDitRegistry,
)
from omni_flow.compute_flow.llm.modeling_base import (
    MULTIMODAL_FILL_MASK_KEY,
    MultimodalEmbeddingOverlayMixin,
)
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_HASH_IDS_KEY,
    SEQUENCE_INPUT_EMBS_KEY,
)
ATTENTION_BLOCK_IDS_KEY = "attention_block_ids"
FORWARD_POSITIONS_KEY = "forward_positions"
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)

# Expert distribution / location moved to sglang.srt.eplb.* in community sglang.
from sglang.srt.eplb.expert_distribution import (
    get_global_expert_distribution_recorder,
)
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation

# Forward batch + weight loader.
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader

# Misc utils. ``LazyValue`` and ``add_prefix`` live under ``utils.common`` in
# community sglang; ``utils.__init__`` may or may not re-export them.  Import
# from the canonical path.
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_layers
from sglang.srt.utils.common import LazyValue


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DP-attention awareness
# ---------------------------------------------------------------------------
# Original fluentllm code reads ``global_server_args_dict["enable_dp_attention"]``
# at construction time to choose between ``ReplicatedLinear`` (DP-attention
# enabled) and ``ParallelLMHead`` (standard) for the LM head.  Community
# sglang does not export that dict at the same path; we probe via the
# ``dp_attention`` module — if the helpers above were importable, the runtime
# is DP-attention-aware, and we can ask whether DP attention is *actually*
# enabled by checking the attention TP group size vs the world TP size.
# Practical default: DP attention disabled.  Hunyuan-Image-3 deploys we
# care about run at TP=2 EP=2 with no DP attention; we keep the override
# path open via env var ``OMNI_FLOW_HUNYUAN_DP_ATTENTION=1`` for parity
# with the fluentllm version.
def _is_dp_attention_enabled() -> bool:
    if os.environ.get("OMNI_FLOW_HUNYUAN_DP_ATTENTION") == "1":
        return True
    # Heuristic: when DP attention is enabled, the attention TP group is a
    # strict subset of the dense TP world (i.e. attention TP < dense TP).
    # When it's disabled, they match.  Either way, the LM head choice in
    # the original code only differed by replication strategy; with
    # DP=disabled the standard ``ParallelLMHead`` is correct.
    try:
        return get_attention_tp_size() < get_tensor_model_parallel_world_size()
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Interleaved 2D RoPE (HunyuanImage3 specific)
# ---------------------------------------------------------------------------
class HunyuanImage3RotaryEmbedding(nn.Module):
    """Interleaved 2D Rotary Embedding for HunyuanImage3.

    Reference: HF modeling_hunyuan_image_3.build_2d_rope and
    vllm-omni/.../hunyuan_image3.py:HunyuanImage3RotaryEmbedding.

    For head_dim ``D`` (must be divisible by 4) and seq_len ``N``::

        theta_k = base ** (-(2k)/D),                 k = 0..D/2
        # split into half (even) for y, half (odd) for x
        idx[2k]   = y_pos[i] * theta[2k]
        idx[2k+1] = x_pos[i] * theta[2k+1]

    The class accepts ``positions`` either as a 1-D ``[N]`` tensor (text-only,
    falls back to standard 1-D RoPE with y_pos == x_pos) or as a 3-D mrope
    tensor ``[3, N]`` (dim-0=T, dim-1=H, dim-2=W) rebuilt from
    compact session block/grid metadata using the HF ``build_2d_rope`` formula. Only H and W are read;
    T is unused but kept to match the ``[3, N]`` tensor shape that
    vLLM/SGLang's mrope path expects.

    This class is identical between the fluentllm and community-sglang ports —
    the maths only depends on the ``positions`` tensor shape, not on which
    sglang fork is hosting it.
    """

    def __init__(self, head_dim: int, rope_theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"head_dim must be divisible by 4, got {head_dim}")
        self.head_dim = head_dim
        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        # inv_freq has length head_dim/2; even indices -> y, odd -> x.
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Resolve y/x positions. Two accepted shapes:
        #   - [3, N]: mrope-style (T, H, W); we only use H/W.
        #   - [N]:    plain 1-D positions (text-only); H = W = positions.
        if positions.dim() == 2 and positions.shape[0] == 3:
            y_pos = positions[1].float()
            x_pos = positions[2].float()
        else:
            flat = positions.reshape(-1).float()
            y_pos = flat
            x_pos = flat

        num_tokens = y_pos.shape[0]
        dtype = query.dtype
        q_shape = query.shape
        k_shape = key.shape

        inv_freq = self.inv_freq.to(device=y_pos.device, dtype=torch.float32)
        inv_freq_y = inv_freq[0::2]  # even -> y
        inv_freq_x = inv_freq[1::2]  # odd  -> x

        y_freqs = y_pos.unsqueeze(-1) * inv_freq_y.unsqueeze(0)
        x_freqs = x_pos.unsqueeze(-1) * inv_freq_x.unsqueeze(0)

        # Interleave: [y*θ₀, x*θ₁, y*θ₂, x*θ₃, ...]
        freqs = torch.stack([y_freqs, x_freqs], dim=-1).reshape(num_tokens, -1)

        emb = torch.cat([freqs, freqs], dim=-1)  # [N, head_dim]
        cos = emb.cos().to(dtype).unsqueeze(1)  # [N, 1, head_dim]
        sin = emb.sin().to(dtype).unsqueeze(1)

        query = query.view(num_tokens, -1, self.head_dim)
        key = key.view(num_tokens, -1, self.head_dim)
        query = query * cos + self._rotate_half(query) * sin
        key = key * cos + self._rotate_half(key) * sin

        return query.view(q_shape), key.view(k_shape)


# ---------------------------------------------------------------------------
# Attention: GQA + qk-norm + interleaved 2D RoPE
# ---------------------------------------------------------------------------
class HunyuanImage3Attention(nn.Module):
    """HunyuanImage3 attention block.

    Shape and dataflow are identical to the fluentllm version; only the
    sglang-side primitives differ:
    - ``QKVParallelLinear`` / ``RowParallelLinear`` are imported from
      community sglang (signature compatible).
    - ``RadixAttention`` likewise.
    - The custom ``HunyuanImage3RotaryEmbedding`` does not depend on any
      sglang fork.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        layer_id: int = 0,
        rope_theta: float = 10000.0,
        max_position_embeddings: int = 22800,
        rms_norm_eps: float = 1e-5,
        attention_bias: bool = False,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.attn_tp_size = get_attention_tp_size()
        self.attn_tp_rank = get_attention_tp_rank()
        self.total_num_heads = num_heads
        if self.total_num_heads % self.attn_tp_size != 0:
            raise ValueError(
                f"num_heads={self.total_num_heads} not divisible by "
                f"attn_tp_size={self.attn_tp_size}"
            )
        self.num_heads = self.total_num_heads // self.attn_tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= self.attn_tp_size:
            if self.total_num_kv_heads % self.attn_tp_size != 0:
                raise ValueError(
                    f"num_kv_heads={self.total_num_kv_heads} not divisible by "
                    f"attn_tp_size={self.attn_tp_size}"
                )
        else:
            if self.attn_tp_size % self.total_num_kv_heads != 0:
                raise ValueError(
                    f"attn_tp_size={self.attn_tp_size} not divisible by "
                    f"num_kv_heads={self.total_num_kv_heads}"
                )
        self.num_kv_heads = max(1, self.total_num_kv_heads // self.attn_tp_size)
        self.head_dim = head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        self.layer_id = layer_id

        # NOTE: community sglang's QKVParallelLinear does NOT take
        # ``tp_rank`` / ``tp_size`` kwargs (it queries the dist group
        # itself).  fluentllm version did.  Drop those kwargs here.
        self.qkv_proj = QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=attention_bias,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
        )
        # ``reduce_results=True``：让 RowParallelLinear 自己 issue all-reduce
        # 把跨 attn_tp_size 的部分和合并起来。fluentllm 版通过 DecoderCommMananger
        # 在 attn 之后做这个合并，新版没有 comm manager，必须让 o_proj 自己合。
        # 不合就会让 partial sum 直接进 residual+post_norm+MLP，数值完全错（实测
        # logits 失准 → 输出乱码）。MoE 那边因为 experts+shared_mlp 要相加再 reduce，
        # 仍然保留 reduce_results=False，不影响。
        self.o_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=hidden_size,
            bias=attention_bias,
            quant_config=quant_config,
            reduce_results=True,
            prefix=add_prefix("o_proj", prefix),
        )

        # Custom interleaved 2D RoPE (HunyuanImage3 specific).
        self.rotary_emb = HunyuanImage3RotaryEmbedding(
            head_dim=self.head_dim, rope_theta=self.rope_theta
        )

        # Official semantics are causal for text/meta and bidirectional only
        # within one image block. The per-token custom mask is mandatory; never
        # fall back to whole-sequence bidirectional attention.
        _attn_type = AttentionType.DECODER
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            prefix=add_prefix("attn", prefix),
            attn_type=_attn_type,
        )

        # use_qk_norm=True (config.json): RMSNorm over each head_dim slot.
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def _apply_qk_norm(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_by_head = q.reshape(-1, self.head_dim).contiguous()
        q_by_head = self.q_norm(q_by_head)
        q = q_by_head.view(q.shape)
        k_by_head = k.reshape(-1, self.head_dim).contiguous()
        k_by_head = self.k_norm(k_by_head)
        k = k_by_head.view(k.shape)
        return q, k

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # HF order: RoPE first, then qk_norm.  See
        # modeling_hunyuan_image_3.py HunyuanAttention.forward —
        # apply_rotary_pos_emb is called *before* query_layernorm /
        # key_layernorm.  Reversing this changes the post-norm
        # statistics and substantially perturbs attention scores.
        q, k = self.rotary_emb(positions, q, k)
        q, k = self._apply_qk_norm(q, k)
        attn_output = self.attn(q, k, v, forward_batch)
        output, _ = self.o_proj(attn_output)
        return output


# ---------------------------------------------------------------------------
# Custom fp32 routing function (HunyuanImage3 specific)
# ---------------------------------------------------------------------------
def _hunyuan_image3_fp32_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """fp32 softmax → top-k → renormalize (clamp(min=1e-8)).

    Mirrors HF ``HunyuanTopKGate.easy_topk`` exactly
    (modeling_hunyuan_image_3.py L1132-1139).  Signature matches sglang's
    ``custom_routing_function`` contract — both fluentllm and community
    sglang use ``(hidden_states, gating_output, topk, renormalize)``.

    We always perform the clamp+divide normalisation in fp32 regardless of
    the ``renormalize`` flag; the kwarg is accepted for protocol-compat.
    """
    del renormalize  # fp32 clamp+divide is unconditional below.
    gates = torch.softmax(gating_output.float(), dim=-1)
    topk_weights, topk_indices = torch.topk(gates, topk, dim=-1)
    weight_sums = topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights / weight_sums.clamp(min=1e-8)
    topk_weights = topk_weights.to(torch.float32)
    topk_indices = topk_indices.to(torch.int32)
    return topk_weights, topk_indices


# ---------------------------------------------------------------------------
# Standard SwiGLU MLP (used as shared_mlp inside MoE blocks)
# ---------------------------------------------------------------------------
@tensor_graph_region
class HunyuanImage3MLP(nn.Module):
    """SwiGLU MLP using community sglang's MergedColumnParallelLinear /
    RowParallelLinear.

    Hunyuan ckpt stores gate+up as a single ``gate_and_up_proj`` weight,
    so we fuse them into ``MergedColumnParallelLinear`` and split at
    load_weights time.  ``reduce_results`` controls whether the down_proj
    issues its own all-reduce, or defers reduction to a later combine.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str = "silu",
        quant_config: Optional[QuantizationConfig] = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hidden_act != "silu":
            raise ValueError(f"Hunyuan MLP only supports silu, got {hidden_act}")
        self.gate_up_proj = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=add_prefix("down_proj", prefix),
        )
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        gate, up = gate_up.chunk(2, dim=-1)
        x = self.act_fn(gate) * up
        out, _ = self.down_proj(x)
        return out


# ---------------------------------------------------------------------------
# MoE block
# ---------------------------------------------------------------------------
class HunyuanImage3MoE(nn.Module):
    """Sparse MoE with fp32 routing and a shared MLP companion.

    Per-layer structure (HF modeling_hunyuan_image_3.HunyuanMoE):
        - ``gate.wg`` : Linear(hidden, num_experts), dtype=fp32
        - ``shared_mlp`` : HunyuanMLP(intermediate_size * num_shared_expert)
            (only present when use_mixed_mlp_moe=True)
        - ``experts.{i}`` : HunyuanMLP(moe_intermediate_size) for i=0..num_experts-1

    The community-sglang ``FusedMoE`` does not have fluentllm's
    template-instantiated kernel constraints, so we do **not** pad
    ``moe_intermediate_size`` from 3072 → 3584.  Weights load at native
    shape.  The all-reduce after MoE+shared sum is issued once at the end
    of ``forward`` (mirrors community ``hunyuan.py`` upstream pattern).
    """

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.tp_size = get_tensor_model_parallel_world_size()

        num_experts = (
            config.num_experts
            if isinstance(config.num_experts, int)
            else config.num_experts[layer_id]
        )

        top_k = (
            config.moe_topk
            if isinstance(config.moe_topk, int)
            else config.moe_topk[layer_id]
        )
        moe_inter = (
            config.moe_intermediate_size
            if isinstance(config.moe_intermediate_size, int)
            else config.moe_intermediate_size[layer_id]
        )

        # FP32 router gate (matches HF: ``wg = nn.Linear(..., dtype=fp32)``).
        self.gate = ReplicatedLinear(
            config.hidden_size,
            num_experts,
            bias=False,
            quant_config=None,  # router is never quantised
            params_dtype=torch.float32,
            prefix=add_prefix("gate", prefix),
        )

        # TopK with fp32 routing (renormalize=False because our custom
        # routing already does the clamp+divide normalisation in fp32).
        self.topk = TopK(
            top_k=top_k,
            layer_id=layer_id,
            renormalize=False,
            use_grouped_topk=False,
            custom_routing_function=_hunyuan_image3_fp32_routing,
            output_format=TopKOutputFormat.STANDARD,
        )

        # Experts.  ``reduce_results=False`` because we want to add the
        # shared_mlp output before the final all-reduce.
        self.experts = FusedMoE(
            num_experts=num_experts,
            hidden_size=config.hidden_size,
            intermediate_size=moe_inter,
            layer_id=layer_id,
            top_k=top_k,
            reduce_results=False,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
        )

        # Shared MLP (use_mixed_mlp_moe=True for Hunyuan).
        if getattr(config, "use_mixed_mlp_moe", False):
            num_shared = (
                config.num_shared_expert
                if isinstance(config.num_shared_expert, int)
                else config.num_shared_expert[layer_id]
            )
            shared_inter = config.intermediate_size * num_shared
            self.shared_mlp = HunyuanImage3MLP(
                hidden_size=config.hidden_size,
                intermediate_size=shared_inter,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,  # combined with MoE before all-reduce
                prefix=add_prefix("shared_mlp", prefix),
            )
        else:
            self.shared_mlp = None

        self.top_k = top_k
        self.num_experts = num_experts

    def get_moe_routed_weights(self) -> List[torch.Tensor]:
        """Routed-experts-of-layer for sglang's LazyValue contract."""
        return [
            x.data
            for name, x in self.experts.named_parameters()
            if name not in ["correction_bias"] and "shared_experts" not in name
        ]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_dim = hidden_states.shape[-1]
        hidden_states = hidden_states.view(-1, hidden_dim)

        # Shared MLP runs on every token (no gating).
        shared_output = None
        if self.shared_mlp is not None and hidden_states.shape[0] > 0:
            shared_output = self.shared_mlp(hidden_states)

        # FP32 router: ``self.gate.weight`` is already fp32, but cast input
        # to be safe (matches HF ``with autocast(enabled=False)`` + manual
        # cast).
        router_logits, _ = self.gate(hidden_states.float())

        if hidden_states.shape[0] > 0:
            topk_output = self.topk(hidden_states, router_logits)
        else:
            topk_output = self.topk.empty_topk_output(hidden_states.device)

        final_hidden_states = self.experts(hidden_states, topk_output)
        if shared_output is not None:
            final_hidden_states = final_hidden_states + shared_output
        if self.tp_size > 1:
            final_hidden_states = tensor_model_parallel_all_reduce(
                final_hidden_states
            )

        return final_hidden_states.view(orig_shape)


# ---------------------------------------------------------------------------
# Decoder layer
# ---------------------------------------------------------------------------
class HunyuanImage3DecoderLayer(nn.Module):
    """Pre-norm decoder block: input_layernorm → attn → +residual →
    post_attention_layernorm → mlp → +residual.

    All 32 layers are MoE (config.moe_layer_num_skipped=0).

    Comm-strategy difference from fluentllm version: no
    ``DecoderCommMananger``.  The MoE block's terminal
    ``tensor_model_parallel_all_reduce`` plus ``RowParallelLinear``'s
    internal reduces (when ``reduce_results=True``) cover all comm.
    For our TP=2 (attn+dense) + EP=2 (moe) layout this is sufficient.
    """

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_id = layer_id

        head_dim = getattr(
            config,
            "attention_head_dim",
            getattr(
                config,
                "head_dim",
                config.hidden_size // config.num_attention_heads,
            ),
        )
        rope_theta = getattr(config, "rope_theta", 10000.0)
        max_pos = getattr(config, "max_position_embeddings", 22800)

        self.self_attn = HunyuanImage3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=head_dim,
            layer_id=layer_id,
            rope_theta=rope_theta,
            max_position_embeddings=max_pos,
            rms_norm_eps=config.rms_norm_eps,
            attention_bias=getattr(config, "attention_bias", False),
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )

        # Hunyuan: every layer is MoE (moe_layer_num_skipped=0).
        skip = getattr(config, "moe_layer_num_skipped", 0)
        self.is_moe_layer = layer_id >= skip
        if self.is_moe_layer:
            self.mlp = HunyuanImage3MoE(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
            )
        else:
            self.mlp = HunyuanImage3MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
            )

        self.input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Self attention.
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual
            )
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )

        # Fully connected.
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual



def _compute_mrope_positions_dit(
    *,
    n_tokens: int,
    prompt_len: int,
    meta_rows: int,
    token_h: int,
    token_w: int,
    device: torch.device,
) -> torch.Tensor:
    """Build [3, N] mRoPE positions for DiT-mode generation.

    Layout (sglang.srt 1-D extend stream):

        positions[0:prompt_len]                   text — t=h=w=arange(prompt_len)
        positions[prompt_len:prompt_len+meta_rows]
            meta tokens (timestep/guidance/...) — t=h=w=arange(prompt_len, +meta_rows)
        positions[prompt_len+meta_rows:n_tokens]
            image patches (token_h * token_w rows). Per HF
            ``modeling_hunyuan_image_3.build_2d_rope``:
                L      = prompt_len + meta_rows
                beta_y = L + (h*w - h)/2
                beta_x = L + (h*w - w)/2
            For patch (r, c):
                t = L            (region anchor)
                h = beta_y + r
                w = beta_x + c

    Returned tensor matches the shape consumed by
    :class:`HunyuanImage3RotaryEmbedding` (uses dim-1 as y, dim-2 as x).
    """
    n_patches = token_h * token_w
    expected = prompt_len + meta_rows + n_patches
    if expected != n_tokens:
        raise ValueError(
            f"[hunyuan3 DiT] mRoPE layout mismatch: "
            f"prompt_len({prompt_len}) + meta_rows({meta_rows}) + "
            f"token_h*token_w({token_h}x{token_w}={n_patches}) = {expected}, "
            f"but n_tokens={n_tokens}"
        )

    t_pos = torch.zeros(n_tokens, dtype=torch.long, device=device)
    h_pos = torch.zeros(n_tokens, dtype=torch.long, device=device)
    w_pos = torch.zeros(n_tokens, dtype=torch.long, device=device)

    text_meta_end = prompt_len + meta_rows
    arr = torch.arange(text_meta_end, dtype=torch.long, device=device)
    t_pos[:text_meta_end] = arr
    h_pos[:text_meta_end] = arr
    w_pos[:text_meta_end] = arr

    L = float(text_meta_end)
    beta_y = L + (n_patches - token_h) / 2.0
    beta_x = L + (n_patches - token_w) / 2.0
    rows = torch.arange(token_h, dtype=torch.long, device=device).repeat_interleave(token_w)
    cols = torch.arange(token_w, dtype=torch.long, device=device).repeat(token_h)
    t_pos[text_meta_end:] = int(L)
    h_pos[text_meta_end:] = (beta_y + rows.float()).long()
    w_pos[text_meta_end:] = (beta_x + cols.float()).long()

    return torch.stack([t_pos, h_pos, w_pos], dim=0)


def _last_contiguous_token_block(
    input_ids: torch.Tensor,
    token_id: int,
    block_len: int,
) -> Optional[Tuple[int, int]]:
    """Return the final contiguous ``token_id`` block of exact length.

    Hunyuan TI2I rows contain source-image ``<img>`` blocks before the final
    generated-image block. Looking at the total ``<img>`` count therefore
    cannot identify the generated target; the chat template guarantees that
    its patch placeholders are the last contiguous block of the requested
    length.
    """
    if block_len <= 0:
        return None
    positions = (input_ids == int(token_id)).nonzero(as_tuple=False).flatten()
    if int(positions.numel()) < int(block_len):
        return None
    target = positions[-int(block_len):]
    start = int(target[0].item())
    end = int(target[-1].item()) + 1
    if end - start != int(block_len):
        return None
    expected = torch.arange(start, end, device=target.device, dtype=target.dtype)
    if not torch.equal(target, expected):
        return None
    return start, end


def _finalize_hidden_states(norm, hidden_states, residual):
    """Apply SGLang RMSNorm across both single- and dual-output contracts."""

    if residual is None:
        return norm(hidden_states)
    hidden_states, _ = norm(hidden_states, residual)
    return hidden_states


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------
class HunyuanImage3Model(nn.Module):
    """Backbone (32 layers) — embeddings + decoder stack + final RMSNorm.

    HF ckpt uses ``model.wte`` and ``model.ln_f`` for embeddings and final
    norm respectively.  We keep sglang's standard names (``embed_tokens`` /
    ``norm``) and rename at load_weights time.
    """

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self._image_token_id = getattr(config, "image_token_id", 128006)

        # Community sglang's VocabParallelEmbedding does not take an
        # ``enable_tp`` kwarg; TP-vs-DP behaviour is governed by the
        # configured tp_size at construction.  If you need DP-attention
        # mode here, fork the construction; the default path below
        # matches qwen3_moe / hunyuan upstream.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("embed_tokens", prefix),
        )
        # Use SGLang's layer factory so standard weight-offload policies are
        # applied during construction.  Building a raw ModuleList bypasses
        # the configured offloader and makes the colocated AR + diffusion
        # deployment require two fully resident backbone copies.
        self.layers = make_layers(
            config.num_hidden_layers,
            lambda idx, prefix: HunyuanImage3DecoderLayer(
                    config=config,
                    layer_id=idx,
                    quant_config=quant_config,
                    prefix=prefix,
                ),
            prefix=add_prefix("layers", prefix),
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.cache_dit_registry = TorchCacheDitRegistry()

    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # For AR extend, rebuild only the current 2-D mRoPE slice from compact
        # session block/grid metadata. Decode tokens remain ordinary 1-D.
        # DiT supplies its own [3, N] positions and must not be overridden.
        #
        # IMPORTANT: DiT mode (``HunyuanImage3ForCausalLM.forward``)
        # already computed the correct DiT 2D positions via
        # ``_compute_mrope_positions_dit`` and passed them in via
        # ``positions``. Don't overwrite with rc_pos (which is built by
        # LLM AR path's prefix_matching and irrelevant to DiT). Detect
        # DiT mode by the [3, N] shape of incoming positions — DiT path
        # always passes 3-row mRoPE; AR path passes 1-D arange.
        _is_dit_positions = (
            positions is not None and positions.dim() == 2 and positions.shape[0] == 3
        )
        _mrope_env = os.environ.get("OMNI_FLOW_HUNYUAN_MROPE") == "1"
        if (
            input_ids is not None
            and forward_batch.forward_mode.is_extend()
            and _mrope_env
            and not _is_dit_positions
        ):
            rc_input = getattr(forward_batch, "request_cache_input", None) or {}
            rc_pos = rc_input.get(FORWARD_POSITIONS_KEY)
            if rc_pos is not None:
                if rc_pos.dim() != 2 or tuple(rc_pos.shape) != (input_ids.shape[0], 3):
                    raise ValueError(
                        "invalid forward_positions shape: "
                        f"got={tuple(rc_pos.shape)} expected=({input_ids.shape[0]}, 3)"
                    )
                positions = rc_pos.t().contiguous().to(
                    dtype=torch.long, device=input_ids.device,
                )
                logger.info(
                    "[HunyuanImage3Model] mRoPE override applied "
                    "(rc_pos shape=%s)", list(rc_pos.shape),
                )
        # Single-shot diagnostic so we can confirm the DiT path NEVER
        # falls into the mRoPE override branch.
        if forward_batch.forward_mode.is_extend() and not hasattr(self, "_mrope_diag_logged"):
            logger.info(
                "[HunyuanImage3Model] forward extend: positions.shape=%s "
                "is_dit_positions=%s mrope_env=%s",
                list(positions.shape) if positions is not None else None,
                _is_dit_positions, _mrope_env,
            )
            self._mrope_diag_logged = True

        if input_embeds is None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = input_embeds

        residual: Optional[torch.Tensor] = None
        cache_invocation = self.cache_dit_registry.begin(
            forward_batch, layer_count=len(self.layers)
        )
        cache_probe = None
        cache_skipped = False
        for i in range(len(self.layers)):
            with get_global_expert_distribution_recorder().with_current_layer(i):
                layer = self.layers[i]
                hidden_states, residual = layer(
                    positions, hidden_states, forward_batch, residual,
                )
            if (
                cache_invocation is not None
                and i + 1 == cache_invocation.state.front_block_count
            ):
                cache_probe = (
                    hidden_states
                    if residual is None
                    else hidden_states + residual
                )
                if self.cache_dit_registry.decision(
                    cache_invocation, cache_probe, forward_batch=forward_batch
                ):
                    hidden_states = cache_invocation.state.reuse(cache_probe)
                    residual = None
                    cache_skipped = True
                    break

        if cache_invocation is not None and not cache_skipped:
            assert cache_probe is not None
            canonical = (
                hidden_states
                if residual is None
                else hidden_states + residual
            )
            cache_invocation.state.publish(cache_probe, canonical)
            self.cache_dit_registry.enforce_budget(
                cache_invocation, forward_batch
            )
        if cache_invocation is not None:
            self.cache_dit_registry.finish(cache_invocation)

        if not forward_batch.forward_mode.is_idle():
            hidden_states = _finalize_hidden_states(
                self.norm, hidden_states, residual
            )
        return hidden_states


# ---------------------------------------------------------------------------
# ForCausalLM (sglang entry)
# ---------------------------------------------------------------------------
# Skip prefixes — these belong to the multimodal preencoders.  The vision
# Role loads vision_model.* / vision_aligner.* itself.
#
# When the diffusion role drives this model class via the LLM-backbone
# (``OMNI_FLOW_DIFFUSION_USE_LLM_BACKBONE=1``), the DiT-mode components
# (``patch_embed`` / ``time_embed`` / ``time_embed_2`` / ``timestep_emb`` /
# ``timestep_r_emb`` / ``guidance_emb`` / ``final_layer``) are
# instantiated and their weights loaded — see
# :class:`HunyuanImage3ForCausalLM.__init__`. The skip-prefix tuple is
# computed dynamically based on that env flag so the standalone LLM
# serving path keeps the original AR-only memory profile.
_AR_ONLY_SKIP_PREFIXES: Tuple[str, ...] = (
    "vae.",
    "vision_model.",
    "vision_aligner.",
    "patch_embed.",
    # NOTE: ``timestep_emb.`` is intentionally NOT skipped on the AR-only
    # path. The understand (TI2T) path needs timestep_emb(t=0) to fill the
    # cond image's <timestep> meta token (see
    # HunyuanImage3ForCausalLM._inject_cond_timestep_embeds). It's a tiny
    # MLP (~35MB), so loading it on the AR backbone is cheap.
    "time_embed.",
    "time_embed_2.",
    "guidance_emb.",
    "timestep_r_emb.",
    "final_layer.",
)
_DIT_AVAILABLE_PREFIXES: Tuple[str, ...] = (
    "patch_embed.",
    "timestep_emb.",
    "time_embed.",
    "time_embed_2.",
    "guidance_emb.",
    "timestep_r_emb.",
    "final_layer.",
)


def _dit_mode_enabled() -> bool:
    """``OMNI_FLOW_DIFFUSION_USE_LLM_BACKBONE=1`` switches this model class into
    DiT mode (loads time/patch embedders + final_layer; forward routes
    through them when ``forward_batch.extra`` carries images).
    """
    return os.environ.get("OMNI_FLOW_DIFFUSION_USE_LLM_BACKBONE", "0") == "1"


def _skip_load_prefixes() -> Tuple[str, ...]:
    if _dit_mode_enabled():
        return tuple(p for p in _AR_ONLY_SKIP_PREFIXES if p not in _DIT_AVAILABLE_PREFIXES)
    return _AR_ONLY_SKIP_PREFIXES


# Back-compat alias — keep this name so external callers (e.g. quantizer
# scripts that grep for ``_SKIP_LOAD_PREFIXES``) still find something.
# Prefer ``_skip_load_prefixes()`` for new code so the env-aware logic
# kicks in.
_SKIP_LOAD_PREFIXES: Tuple[str, ...] = _AR_ONLY_SKIP_PREFIXES


class HunyuanImage3ForCausalLM(MultimodalEmbeddingOverlayMixin, nn.Module):
    """HunyuanImage3 AR backbone for community sglang.

    Configurable via standard sglang server args:
    - ``--tp-size N`` / ``--ep-size N`` for tensor / expert parallelism
    - ``--quantization fp8/awq/gptq/...`` for weight quantisation
      (transparently consumed by all linear / MoE layers via QuantizationConfig)

    Implements the OmniFlow joined-input ``forward`` contract.

    Class name differs from the fluentllm version (``HunyuanImage3ARForCausalLM``)
    to avoid registry conflicts when both files are present.  ``EntryClass``
    at the bottom registers this class for sglang's external-model lookup.
    """

    fall_back_to_pt_during_load = False

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }
    embedding_padding_modules = ["lm_head"]

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self._omni_model_config = config
        self.quant_config = quant_config

        self._head_dim = getattr(
            config,
            "attention_head_dim",
            getattr(
                config,
                "head_dim",
                config.hidden_size // config.num_attention_heads,
            ),
        )
        self.image_token_id = getattr(config, "image_token_id", 128006)

        self.model = HunyuanImage3Model(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
        )

        # LM head — community sglang uses ``ParallelLMHead`` by default.
        # When DP-attention is enabled we'd switch to ``ReplicatedLinear``;
        # we keep the standard path (DP-attention disabled).
        if _is_dp_attention_enabled():
            self.lm_head = ReplicatedLinear(
                config.hidden_size,
                config.vocab_size,
                bias=False,
                prefix=add_prefix("lm_head", prefix),
            )
            self.logits_processor = LogitsProcessor(config, skip_all_gather=True)
        else:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=add_prefix("lm_head", prefix),
            )
            self.logits_processor = LogitsProcessor(config)

        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

        # DiT-mode components — only instantiated when the model is
        # driven by the diffusion role's LLM backbone. Standalone LLM
        # serving leaves these as ``None`` so the forward path is
        # exactly what it was before.
        self._dit_enabled = _dit_mode_enabled()
        if self._dit_enabled:
            self._build_dit_modules(config)
        else:
            self.patch_embed = None
            self.time_embed = None
            self.time_embed_2 = None
            # Cond-image <timestep> meta token needs timestep_emb(t=0) even on
            # the AR-only (understand/TI2T) path. Build just this tiny MLP
            # (~35MB); its weights load because ``timestep_emb.`` is not in
            # the AR skip-prefix tuple. The big DiT modules stay unbuilt.
            from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_dit import (  # noqa: E501
                TimestepEmbedder,
            )
            self.timestep_emb = TimestepEmbedder(hidden_size=config.hidden_size)
            self.timestep_r_emb = None
            self.guidance_emb = None
            self.final_layer = None

        self._routed_experts_weights_of_layer = LazyValue(
            lambda: {
                layer_id: layer.mlp.get_moe_routed_weights()
                for layer_id, layer in enumerate(self.model.layers)
                if isinstance(layer.mlp, HunyuanImage3MoE)
            }
        )

    def _init_model_forward_input_buffers(self):
        return {
            **super()._init_model_forward_input_buffers(),
            FORWARD_POSITIONS_KEY: (3, torch.long),
            ATTENTION_BLOCK_IDS_KEY: (1, torch.int64, -1),
        }

    def fill_input_buffer_prefill(self, **kwargs):
        return fill_hunyuan_input_buffer_prefill(**kwargs)

    def fill_input_buffer_decode(self, **kwargs):
        return fill_hunyuan_input_buffer_decode(**kwargs)

    def capture_one_decode(self, forward_batch, model_runner) -> None:
        """Initialize every Hunyuan model input for CUDA Graph capture."""
        del model_runner
        buffers = forward_batch.request_cache_input
        buffers[MULTIMODAL_FILL_MASK_KEY].zero_()
        buffers[FORWARD_POSITIONS_KEY].zero_()
        buffers[ATTENTION_BLOCK_IDS_KEY].fill_(-1)

    @property
    def routed_experts_weights_of_layer(self):
        return self._routed_experts_weights_of_layer.value

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    # ── DiT-mode (image-generation) helpers ─────────────────────────────

    def _build_dit_modules(self, config) -> None:
        """Instantiate the DiT-mode submodules (patch_embed / time_embed /
        time_embed_2 / timestep_emb / [timestep_r_emb] / [guidance_emb]
        / final_layer). Their weights are loaded by ``load_weights``
        when the env-aware skip-prefix tuple permits.
        """
        from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_dit import (
            TimestepEmbedder, UNetDown, UNetUp,
        )

        img_proj_type = getattr(config, "img_proj_type", "unet")
        if img_proj_type != "unet":
            raise ValueError(f"Unsupported img_proj_type={img_proj_type!r}")

        vae_cfg = config.vae
        if isinstance(vae_cfg, dict):
            latent_channels = int(vae_cfg["latent_channels"])
        else:
            latent_channels = int(getattr(vae_cfg, "latent_channels"))
        # HunyuanImage-3 DiT: each latent position maps 1:1 to a DiT patch
        # (vae_downsample_factor=16 already did the spatial reduction).
        # config.json's ``patch_size: null`` is dropped by PretrainedConfig,
        # so ``getattr`` falls back here — the correct default is 1, not 2.
        # patch_size=2 would downsample 76x52→38x26=988 patches while the
        # denoise stage expects 76x52=3952, leaving 2964/3953 <img> tokens
        # with meaningless embed_tokens output instead of patch_embed output
        # (root cause of water-ripple / blurry artifacts).
        patch_size = int(getattr(config, "patch_size", None) or 1)
        patch_embed_hidden_dim = int(
            getattr(config, "patch_embed_hidden_dim", config.hidden_size)
        )

        self.patch_embed = UNetDown(
            patch_size=patch_size,
            emb_channels=config.hidden_size,
            in_channels=latent_channels,
            hidden_channels=patch_embed_hidden_dim,
            out_channels=config.hidden_size,
        )
        self.time_embed = TimestepEmbedder(hidden_size=config.hidden_size)
        self.time_embed_2 = TimestepEmbedder(hidden_size=config.hidden_size)
        self.timestep_emb = TimestepEmbedder(hidden_size=config.hidden_size)
        # cfg_distilled / use_meanflow are checkpoint-specific flags;
        # always instantiate the modules (they just stay unused if
        # the per-step extras don't carry guidance / timesteps_r).
        # The HF reference gates these on config flags but we keep it
        # simple here — if the weight is in the checkpoint it loads,
        # otherwise nn.Module.load_state_dict ignores missing submodules.
        if bool(getattr(config, "cfg_distilled", False)):
            self.guidance_emb = TimestepEmbedder(hidden_size=config.hidden_size)
        else:
            self.guidance_emb = None
        if bool(getattr(config, "use_meanflow", False)):
            self.timestep_r_emb = TimestepEmbedder(hidden_size=config.hidden_size)
        else:
            self.timestep_r_emb = None
        self.final_layer = UNetUp(
            patch_size=patch_size,
            emb_channels=config.hidden_size,
            in_channels=config.hidden_size,
            hidden_channels=patch_embed_hidden_dim,
            out_channels=latent_channels,
            out_norm=True,
        )

    # ── DiT pre/post forward ───────────────────────────────────────────

    def _inject_cond_image_embeds(
        self,
        *,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor,
        extra: Dict[str, Any],
    ) -> torch.Tensor:
        """Replace cond image ``<img>`` placeholder rows in input_embeds.

        The chat template lays out per-row tokens as::

            [system / user_text /
             cond_img_1 placeholders /
             cond_img_2 placeholders /
             ...
             cond_img_M placeholders /
             user_text_tail / assistant prefix /
             gen_image meta / DiT patch placeholders]

        All ``<img>`` slots in this layout share the same
        ``image_token_id``. ``_dit_pre_forward`` already handles the
        trailing DiT patch slots (n_patches positions). This method
        handles everything *before* that — the cond image runs.

        Per-image emb lists (cond_image_type=vae_vit, the Instruct ckpt
        default):
          * ``vae_latents[i]`` (Tensor[N_patches_i, hidden]) — decoder
            Role has already run its ``patch_embed`` (UNetDown), so
            these are in LLM hidden_size; ``N_patches_i = T.shape[0]``
            replaces the redundant ``vae_token_lengths`` field
          * ``image_embeds[i]`` (Tensor[N_vit_i, hidden]) — vision
            Role's ViT/projector output; ``N_vit_i = T.shape[0]``

        Each cond image contributes ``N_patches_i + N_vit_i`` rows to
        its ``cond_joint_image`` placeholder block. Replacement order
        within the block matches the chat-template layout:
        ``[vae_i, vit_i]``.

        Pure pass-through (returns input_embeds unchanged) when:
          - no ``image_embeds`` and no ``vae_latents`` in extra (T2I, no cond)
          - no ``image_token_id`` resolvable (model config issue — log + skip)

        Returns the patched input_embeds (same shape as input).
        """
        image_embeds = extra.get("image_embeds")
        vae_latents = extra.get("vae_latents")
        if image_embeds is None and vae_latents is None:
            return input_embeds  # T2I path

        img_token_id = getattr(self.config, "image_token_id", None)
        if img_token_id is None:
            logger.warning(
                "[HunyuanImage3 DiT] cond image inject: no image_token_id "
                "on config; skipping cond image splice"
            )
            return input_embeds

        # Per-row layout: input_embeds is (B * per_row_len, hidden).
        # ``_dit_pre_forward`` infers B from images.shape[0] (cfg cond+uncond);
        # we mirror that here so cond image splice is per-row symmetric.
        images = extra.get("images")
        if images is None:
            return input_embeds
        B = int(images.shape[0])
        total_rows = int(input_embeds.shape[0])
        if total_rows % B != 0:
            logger.warning(
                "[HunyuanImage3 DiT] cond image inject: input_embeds rows="
                "%d not divisible by batch=%d; skipping splice",
                total_rows, B,
            )
            return input_embeds
        per_row_len = total_rows // B

        # n_patches (DiT trailing slots) — same calc as _dit_pre_forward.
        # Excluded from cond image splice. We compute it the same way:
        # patch grid is images.shape[-2:] // patch_size.
        n_patches = (
            int(images.shape[-2]) // self._dit_patch_size()
        ) * (
            int(images.shape[-1]) // self._dit_patch_size()
        )

        # Per-image cond emb lists. ``vae_latents`` and ``image_embeds``
        # arrive as ``List[Tensor]`` — one element per cond image, with
        # ``T.shape[0]`` directly giving that image's token count. No
        # ``vit_token_lengths`` / ``vae_token_lengths`` needed: the
        # framework's per-frame fan-out already preserves per-image
        # boundaries (vision/decoder.encode are invoked once per cond
        # image; framework accumulates outputs into a list with one
        # element per invocation).
        #
        # Chat template emits `[vae_0, vit_0, vae_1, vit_1, ..., vae_{M-1},
        # vit_{M-1}]` — vae and vit chunks alternate per image inside one
        # cond_joint_image section.

        def _normalize_emb_list(v) -> List[torch.Tensor]:
            if v is None:
                return []
            items = v if isinstance(v, list) else [v]
            out: List[torch.Tensor] = []
            for t in items:
                if not isinstance(t, torch.Tensor):
                    t = torch.as_tensor(t)
                if t.numel() == 0:
                    continue
                out.append(t.to(
                    device=input_embeds.device, dtype=input_embeds.dtype,
                ))
            return out

        vae_emb_per_img = _normalize_emb_list(vae_latents)
        vit_emb_per_img = _normalize_emb_list(image_embeds)
        n_imgs = max(len(vae_emb_per_img), len(vit_emb_per_img))
        if n_imgs == 0:
            return input_embeds

        # Splice into input_embeds. For each batch row:
        out = input_embeds.clone()
        out_view = out.view(B, per_row_len, input_embeds.shape[-1])
        ids_view = input_ids.view(B, per_row_len)
        for b in range(B):
            row_ids = ids_view[b]
            img_mask = (row_ids == img_token_id)
            img_positions = img_mask.nonzero(as_tuple=False).flatten()
            n_img = int(img_positions.numel())
            # Trailing n_patches positions are reserved for DiT.
            n_cond = max(0, n_img - n_patches)
            if n_cond <= 0:
                continue
            cursor = 0  # which row in our per-image splice list to write next
            cond_pos = img_positions[:n_cond]
            for i in range(n_imgs):
                vae_seq = vae_emb_per_img[i] if i < len(vae_emb_per_img) else None
                vit_seq = vit_emb_per_img[i] if i < len(vit_emb_per_img) else None
                # vae block first (chat template puts vae before vit in
                # cond_joint_image section).
                if vae_seq is not None and vae_seq.shape[0] > 0:
                    n = int(vae_seq.shape[0])
                    if cursor + n > n_cond:
                        logger.warning(
                            "[HunyuanImage3 DiT] cond_img[%d] vae chunk "
                            "n=%d would overflow available cond <img> "
                            "slots (have %d cond left); truncating",
                            i, n, n_cond - cursor,
                        )
                        n = max(0, n_cond - cursor)
                        if n > 0:
                            target = cond_pos[cursor:cursor + n]
                            out_view[b, target, :] = vae_seq[:n].to(out.dtype)
                            cursor += n
                        break
                    target = cond_pos[cursor:cursor + n]
                    out_view[b, target, :] = vae_seq.to(out.dtype)
                    cursor += n
                if vit_seq is not None and vit_seq.shape[0] > 0:
                    n = int(vit_seq.shape[0])
                    if cursor + n > n_cond:
                        logger.warning(
                            "[HunyuanImage3 DiT] cond_img[%d] vit chunk "
                            "n=%d would overflow available cond <img> "
                            "slots (have %d cond left); truncating",
                            i, n, n_cond - cursor,
                        )
                        n = max(0, n_cond - cursor)
                        if n > 0:
                            target = cond_pos[cursor:cursor + n]
                            out_view[b, target, :] = vit_seq[:n].to(out.dtype)
                            cursor += n
                        break
                    target = cond_pos[cursor:cursor + n]
                    out_view[b, target, :] = vit_seq.to(out.dtype)
                    cursor += n
            if cursor != n_cond:
                logger.warning(
                    "[HunyuanImage3 DiT] batch_row=%d cond <img> slot "
                    "count (%d) != total cond image embed rows (%d). "
                    "Some cond <img> slots may still hold default "
                    "embed_tokens output; check that the per-image "
                    "vae_latents / image_embeds list lengths match the "
                    "chat-template-generated placeholders.",
                    b, n_cond, cursor,
                )
        logger.info(
            "[HunyuanImage3 DiT] cond image splice scan: B=%d per_row_len=%d "
            "n_patches=%d cond_slots_per_row=%s cond_imgs=%d "
            "vit_lens=%s vae_lens=%s",
            B, per_row_len, n_patches,
            [max(0, int((ids_view[b] == img_token_id).sum().item()) - n_patches)
             for b in range(B)],
            n_imgs,
            [int(t.shape[0]) for t in vit_emb_per_img],
            [int(t.shape[0]) for t in vae_emb_per_img],
        )
        return out

    def _dit_pre_forward(
        self,
        input_embeds: torch.Tensor,
        extra: Dict[str, Any],
    ) -> torch.Tensor:
        """Inject patch-embedded latents + time / guidance embeddings.

        sglang.srt input_embeds is 1-D ``[total_tokens, hidden]``. We
        support both:

          * **single-batch**: ``images`` has B=1 and ``input_embeds`` is
            laid out as ``[text..., meta..., patches]`` once.
          * **multi-batch**: ``images`` has B≥2 (e.g. CFG cond+uncond)
            and ``input_embeds`` is the per-batch concatenation
            ``[row0_text, row0_meta, row0_patches, row1_text, ...]``.
            All rows must share the same ``per_row_len = total // B``.

        Required keys in ``extra``:
          - ``images``     (torch.Tensor[B, C, H, W]): noisy latent block
          - ``timesteps``  (torch.Tensor[B] or scalar): per-image timestep
        Optional:
          - ``first_step`` (bool): default True
          - ``guidance``      (torch.Tensor[B] or scalar)
          - ``timesteps_r``   (torch.Tensor[B] or scalar)

        Per-row layout in input_embeds:
          [prompt_embeds (already in row's prefix),
           timestep_emb,
           (guidance_emb if cfg_distilled),
           (timesteps_r_emb if use_meanflow),
           image_emb (patch_embed output, ``num_patches`` rows)]

        Returns the patched input_embeds (same shape as input).
        """
        images = extra["images"]
        timesteps = extra["timesteps"]
        first_step = bool(extra.get("first_step", True))

        device = input_embeds.device
        dtype = input_embeds.dtype
        if not isinstance(images, torch.Tensor):
            images = torch.as_tensor(images, device=device)
        if not isinstance(timesteps, torch.Tensor):
            timesteps = torch.as_tensor(timesteps, device=device)
        if timesteps.dim() == 0:
            timesteps = timesteps.unsqueeze(0)
        images = images.to(device=device, dtype=dtype)
        timesteps = timesteps.to(device=device)
        B = images.shape[0]

        # 1. patch_embed: (B, C, H, W) → (B, num_patches, hidden).
        t_emb = self.time_embed(timesteps)              # (B, hidden)
        image_seq, _, _ = self.patch_embed(images, t_emb)  # (B, num_patches, hidden)
        n_patches = image_seq.shape[1]

        # 2. Build the meta-token rows (timestep / guidance / timesteps_r).
        timestep_emb = self.timestep_emb(timesteps).unsqueeze(1)  # (B, 1, hidden)
        meta_blocks = [timestep_emb]
        if self.guidance_emb is not None and extra.get("guidance") is not None:
            guidance = extra["guidance"]
            if not isinstance(guidance, torch.Tensor):
                guidance = torch.as_tensor(guidance, device=device)
            if guidance.dim() == 0:
                guidance = guidance.unsqueeze(0)
            guidance = guidance.to(device=device).reshape(-1)
            # If guidance was provided as a single scalar but B > 1
            # (CFG batch), broadcast it.
            if guidance.shape[0] == 1 and B > 1:
                guidance = guidance.expand(B)
            guidance_emb = self.guidance_emb(guidance)             # (B, hidden)
            meta_blocks.append(
                guidance_emb.reshape(B, -1, image_seq.shape[-1])
            )
        if self.timestep_r_emb is not None and extra.get("timesteps_r") is not None:
            t_r = extra["timesteps_r"]
            if not isinstance(t_r, torch.Tensor):
                t_r = torch.as_tensor(t_r, device=device)
            if t_r.dim() == 0:
                t_r = t_r.unsqueeze(0)
            t_r = t_r.to(device=device).reshape(-1)
            t_r_emb = self.timestep_r_emb(t_r)                     # (B, hidden)
            meta_blocks.append(
                t_r_emb.reshape(B, -1, image_seq.shape[-1])
            )

        meta_rows = sum(int(b.shape[1]) for b in meta_blocks)
        injected_per_row = meta_rows + n_patches

        # Compute the packed per-row layout. SGLang concatenates extend rows
        # without padding, so prompt lengths may differ across requests even
        # though every row has the same generated-image patch count.
        total_rows = int(input_embeds.shape[0])
        row_lengths = extra.get("_dit_row_lengths")
        if row_lengths is None:
            if total_rows % B != 0:
                raise RuntimeError(
                    f"[hunyuan3 DiT] input_embeds rows={total_rows} not "
                    f"divisible by batch={B} and packed row lengths are absent"
                )
            row_lengths = [total_rows // B] * B
        else:
            row_lengths = [int(value) for value in row_lengths]
        if len(row_lengths) != B or sum(row_lengths) != total_rows:
            raise RuntimeError(
                "[hunyuan3 DiT] packed row lengths do not match embeddings: "
                f"rows={total_rows}, batch={B}, row_lengths={row_lengths}"
            )
        if any(injected_per_row > row_len for row_len in row_lengths):
            raise RuntimeError(
                f"[hunyuan3 DiT] packed rows {row_lengths} are too short; "
                "pre_forward needs to inject "
                f"{injected_per_row} ({meta_rows} meta + {n_patches} "
                "image) tokens per row"
            )
        row_offsets = []
        cursor = 0
        for row_len in row_lengths:
            row_offsets.append(cursor)
            cursor += row_len

        # Concat per-batch [meta_rows + image_rows] → (B, injected_per_row, hidden)
        meta_b = torch.cat(meta_blocks, dim=1)              # (B, meta_rows, hidden)
        injected_b = torch.cat([meta_b, image_seq], dim=1)  # (B, injected_per_row, hidden)

        # Splice using exact ``<img>`` positions from input_ids if
        # available — chat-template layout is
        #   ... <boi> <img_size> <img_ratio> <timestep> <img>×N <eoi> ...
        # so naively writing to the trailing ``injected_per_row`` slots
        # mis-targets ``<eoi>``/``</answer>`` (image_seq overshoots) and
        # buries ``<timestep>`` under ``<img_ratio>`` (timestep_emb
        # off-by-2). Locate the ``<img>`` block via image_token_id and
        # scatter precisely. Falls back to the trailing-slot heuristic
        # when input_ids isn't passed (smoke path).
        out = input_embeds.clone()

        input_ids = extra.get("_input_ids")
        img_token_id = getattr(self.config, "image_token_id", None)
        # Dynamic-only input is [meta | patches]; full-row recompute still uses
        # exact placeholder positions.
        used_precise_scatter = False
        img_starts: list[int] = []
        if input_ids is not None and img_token_id is not None:
            # For each row, find the final contiguous ``<img>`` block. T2I has
            # only this block; TI2I additionally has one or more source-image
            # VAE/ViT blocks earlier in the row. The generated target is always
            # the final block and its ``<timestep>`` slot sits immediately
            # before it.
            target_blocks: list[Tuple[int, int]] = []
            for b in range(B):
                row_start = row_offsets[b]
                row_ids = input_ids[row_start : row_start + row_lengths[b]]
                target_block = _last_contiguous_token_block(
                    row_ids, int(img_token_id), n_patches
                )
                if target_block is None:
                    raise RuntimeError(
                        "[hunyuan3 DiT] production input_ids do not contain "
                        f"a final contiguous generated <img> block of {n_patches} "
                        f"tokens in row {b}; refusing the inaccurate tail-splice "
                        "fallback"
                    )
                img_start, img_end = target_block
                meta_start = img_start - meta_rows
                if meta_start < 0:
                    raise RuntimeError(
                        "[hunyuan3 DiT] generated <img> block has no room for "
                        f"{meta_rows} metadata tokens in row {b}"
                    )
                target_blocks.append((img_start, img_end))

            # Validate every row before mutating ``out_view`` so a malformed
            # later CFG row cannot leave an earlier row partially scattered.
            for b, (img_start, img_end) in enumerate(target_blocks):
                row_start = row_offsets[b]
                # Place 4096 image patches on the actual <img> slots.
                out[row_start + img_start : row_start + img_end, :] = (
                    image_seq[b].to(out.dtype)
                )
                # Place meta tokens immediately before the <img> block.
                # For default config (timestep only) this writes into
                # the <timestep> slot. For meanflow / cfg_distilled we
                # also overwrite <img_ratio> / <img_size> with t_r /
                # guidance, which matches HF's
                # gen_timestep_scatter_index behaviour (each meta_row
                # corresponds to one of the special slots in reverse
                # order from <timestep> back).
                meta_start = img_start - meta_rows
                out[row_start + meta_start : row_start + img_start, :] = (
                    meta_b[b].to(out.dtype)
                )
                img_starts.append(img_start)
            used_precise_scatter = True
            extra["_dit_img_starts"] = img_starts
        if not used_precise_scatter:
            # Only retained for synthetic/model-smoke callers that do not
            # provide token IDs. Production T2I/TI2I must take the precise
            # block path above; otherwise trailing <eoi>/</answer> rows are
            # overwritten and the timestep/latent embeddings are shifted.
            for b, row_start in enumerate(row_offsets):
                row_end = row_start + row_lengths[b]
                out[row_end - injected_per_row : row_end, :] = injected_b[b].to(
                    out.dtype
                )

        # Stash for post_forward.
        extra["_dit_meta_rows"] = meta_rows
        extra["_dit_n_patches"] = n_patches
        extra["_dit_row_lengths"] = row_lengths
        extra["_dit_row_offsets"] = row_offsets
        extra["_dit_batch_size"] = B
        extra["_dit_token_h"] = images.shape[-2] // self._dit_patch_size()
        extra["_dit_token_w"] = images.shape[-1] // self._dit_patch_size()
        if first_step:
            logger.info(
                "[HunyuanImage3 DiT] _dit_pre_forward: B=%d row_lengths=%s "
                "meta_rows=%d n_patches=%d injected_per_row=%d "
                "token_h=%d token_w=%d patch_size=%d "
                "img_starts=%s precise_scatter=%s",
                B, row_lengths, meta_rows, n_patches, injected_per_row,
                extra["_dit_token_h"], extra["_dit_token_w"],
                self._dit_patch_size(),
                extra.get("_dit_img_starts"), used_precise_scatter,
            )
            prefix_rows = [value - injected_per_row for value in row_lengths]
            if any(prefix_rows):
                logger.debug(
                    "[HunyuanImage3 DiT] tail splice preserves %s prefix rows "
                    "and injects %d meta+patch rows",
                    prefix_rows, injected_per_row,
                )
        return out

    def _dit_post_forward(
        self,
        hidden_states: torch.Tensor,
        extra: Dict[str, Any],
    ) -> "LogitsProcessorOutput":
        """Apply ``final_layer`` (UNetUp) on the image-token rows of
        ``hidden_states`` and pack the (flattened) prediction into a
        ``LogitsProcessorOutput`` so sglang.srt's downstream
        ``ModelRunnerOutput.logits_output.hidden_states`` carries it.

        Multi-batch support: when ``_dit_pre_forward`` recorded
        ``_dit_batch_size > 1`` (CFG cond+uncond), pull the trailing
        ``n_patches`` rows from each row's slice. The diffusion stage
        knows the latent shape and reshapes the flat hidden_states
        back to (B, C, H, W).
        """
        n_patches = int(extra["_dit_n_patches"])
        token_h = int(extra["_dit_token_h"])
        token_w = int(extra["_dit_token_w"])
        B = int(extra.get("_dit_batch_size", 1))
        row_lengths = [
            int(value)
            for value in extra.get("_dit_row_lengths", [hidden_states.shape[0]])
        ]
        row_offsets = [
            int(value)
            for value in extra.get("_dit_row_offsets", [0])
        ]
        timesteps = extra["timesteps"]
        if not isinstance(timesteps, torch.Tensor):
            timesteps = torch.as_tensor(timesteps, device=hidden_states.device)
        if timesteps.dim() == 0:
            timesteps = timesteps.unsqueeze(0)

        # Slice each cfg row's image-token block — prefer precise
        # ``img_start`` positions saved by ``_dit_pre_forward``; fall
        # back to trailing-slot heuristic for the smoke path.
        img_starts = extra.get("_dit_img_starts")
        if img_starts is not None and len(img_starts) == B:
            image_hidden = torch.stack([
                hidden_states[
                    row_offsets[b] + img_starts[b] :
                    row_offsets[b] + img_starts[b] + n_patches,
                    :,
                ]
                for b in range(B)
            ], dim=0)  # (B, n_patches, hidden)
        elif B == 1:
            image_hidden = hidden_states[-n_patches:].unsqueeze(0)
        else:
            image_hidden = torch.stack(
                [
                    hidden_states[
                        row_offsets[b] + row_lengths[b] - n_patches :
                        row_offsets[b] + row_lengths[b],
                        :,
                    ]
                    for b in range(B)
                ],
                dim=0,
            )

        t_emb = self.time_embed_2(timesteps.to(hidden_states.device))
        # final_layer expects (B, n_patches, hidden) → (B, C, H, W).
        diff_pred = self.final_layer(image_hidden, t_emb, token_h, token_w)
        # Flatten so it travels through hidden_states channel; the stage
        # owns reshape (it knows latent shape).
        flat = diff_pred.reshape(-1, 1)

        return LogitsProcessorOutput(
            next_token_logits=None,
            hidden_states=flat,
        )

    def _dit_patch_size(self) -> int:
        # Cached config probe for ``_dit_pre_forward``'s token_h/w calc.
        # Default 1 (not 2): config.json's ``patch_size: null`` is dropped by
        # PretrainedConfig; HunyuanImage-3 DiT maps each latent position 1:1
        # to a DiT patch (vae_downsample_factor already did the reduction).
        if not hasattr(self, "_cached_dit_patch_size"):
            self._cached_dit_patch_size = int(
                getattr(self.config, "patch_size", None) or 1
            )
        return self._cached_dit_patch_size

    def _cond_timestep_token_id(self) -> int:
        # The <timestep> meta token (id 128017) sits right before a cond
        # image's VAE tokens in the chat template. Stable tokenizer constant;
        # config doesn't carry it, so cache the known value (no tokenizer load).
        if not hasattr(self, "_cached_cond_timestep_token_id"):
            self._cached_cond_timestep_token_id = int(
                getattr(self.config, "timestep_token_id", 128017)
            )
        return self._cached_cond_timestep_token_id

    def _inject_cond_timestep_embeds(self, input_ids, input_embeds):
        """Overwrite the <timestep> cond-meta token rows in ``input_embeds``
        with ``timestep_emb(t=0)``, mirroring the official
        ``instantiate_continuous_tokens`` + ``cond_timestep_scatter_index``
        (modeling_hunyuan_image_3.py:2202). A cond image is a clean (un-noised)
        image, so its timestep is 0. The raw learned embedding of the
        <timestep> token is never consumed by the model at that position.

        AR layout: ``input_ids``/``input_embeds`` are 1-D ``[total_tokens]`` /
        ``[total_tokens, hidden]``. No-op when no <timestep> token is present
        (text-only / decode steps) or when ``timestep_emb`` isn't loaded.
        """
        if self.timestep_emb is None or input_embeds is None or input_ids is None:
            return input_embeds
        ts_id = self._cond_timestep_token_id()
        mask = input_ids == ts_id
        n = int(mask.sum().item())
        if n == 0:
            return input_embeds
        t_zero = torch.zeros(n, device=input_ids.device, dtype=torch.float32)
        ts_emb = self.timestep_emb(t_zero).to(input_embeds.dtype)  # (n, hidden)
        out = input_embeds.clone()
        out[mask] = ts_emb
        return out

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> LogitsProcessorOutput:
        """Forward.

        Two modes share this entry:

        * **AR-text** (default): the model first performs native embedding
          lookup for every input ID, then overlays RequestCache encoder rows
          only where ``multimodal_fill_mask`` is true. Text, separator and
          decode-token rows therefore always retain native embeddings.

        * **DiT** (image generation): ``forward_batch.extra`` carries
          ``images`` / ``timesteps`` / optional ``first_step`` /
          ``guidance`` / ``timesteps_r`` / ``attention_mask``. We run
          ``_dit_pre_forward`` to inject patch-embedded latents +
          time / guidance embeddings into ``input_embeds``, run the
          shared backbone layers, then ``_dit_post_forward`` to apply
          ``final_layer`` (UNetUp) and produce a diffusion prediction.
          The prediction is flattened and returned through
          ``LogitsProcessorOutput.hidden_states`` so the diffusion
          stage's ``backbone.forward`` reshapes it back to (B,C,H,W).
        
        
        omni-flow 多模态注入路径:
          - join_input 把 vision 输出的 ``image_embeds`` 写入 history_info 的
            ``input_embs`` 字段（对应 image-run 的 placeholder 位置）。
          - sglang RequestCache.read_from_request_cache 把 input_embs
            拷贝到 ``forward_batch.request_cache_input["input_embs"]``。
          - 本 forward 先计算 ``embed_tokens(input_ids)``，再使用定长 bool mask
            仅覆盖 ``<img>`` 位置。该 ``torch.where`` 路径保持 CUDA Graph
            capture/replay 形状不变，separator 和所有普通 token 不被缓存零行覆盖。

        上层显式传入 ``input_embeds`` 时保持原有优先级；否则统一走
        native lookup + mask overlay。decode 单 token 步的 mask 为 false，因此自然
        保留 native embedding。
        """
        extra = getattr(forward_batch, "extra", None) or {}
        dit_mode = self._dit_enabled and (extra.get("images") is not None)

        # Joined history stores real encoder rows only at multimodal token
        # positions. Native lookup supplies ordinary text/separator/decode
        # rows, and the fixed-shape mask overlays only the multimodal rows.
        # This removes the separate graph embedding stage. DiT's direct path
        # has no joined AR history and therefore
        # remains a plain native lookup before its own latent injection.
        if input_embeds is None:
            native_embeds = self.model.embed_tokens(input_ids)
            input_embeds = (
                native_embeds
                if dit_mode
                else self.merge_request_cache_embeddings(
                    native_embeds, forward_batch
                )
            )

        if dit_mode:
            extra["_input_ids"] = input_ids
            row_lengths = getattr(forward_batch, "extend_seq_lens_cpu", None)
            if row_lengths is not None:
                extra["_dit_row_lengths"] = [
                    int(value)
                    for value in (
                        row_lengths.tolist()
                        if hasattr(row_lengths, "tolist")
                        else row_lengths
                    )
                ]
            # E2E TI2I: cond image embeddings injection.
            #
            # When the prompt contains cond image placeholder runs (each
            # is ``<boi><img>×K<eoi>`` in chat-template output, K depending
            # on cond_image_type — vae+vit joint emits separate vae+vit
            # K's), the entry passes:
            #   - ``image_embeds`` (List[Tensor[N_vit_i, hidden]]) — one
            #     ViT/projector tensor per cond image
            #   - ``vae_latents`` (List[Tensor[N_patches_i, hidden]]) —
            #     one VAE+patch_embed tensor per cond image
            # Per-image token counts come from ``T.shape[0]`` directly,
            # so no separate length lists are needed.
            # We splice these onto input_embeds by ``image_token_id``
            # mask: the leading K positions (= total cond <img> tokens)
            # get cond-image rows; the last n_patches positions remain
            # for ``_dit_pre_forward`` to write the DiT noisy latents.
            input_embeds = self._inject_cond_image_embeds(
                input_ids=input_ids,
                input_embeds=input_embeds,
                extra=extra,
            )
            if extra.get("image_embeds") is not None or extra.get("vae_latents") is not None:
                input_embeds = self._inject_cond_timestep_embeds(input_ids, input_embeds)
            input_embeds = self._dit_pre_forward(input_embeds, extra)
            # Override positions with DiT 2D mRoPE layout. HunyuanImage3
            # rotary embedding accepts [3, N] (T, H, W); the rest of the
            # backbone is shape-agnostic. Skipping this leaves text RoPE
            # on image-token rows — numerical correctness is poor.
            #
            # Image-attention bidirectional gap: HF reference uses
            # causal+bidirectional-within-image-slice. RadixAttention
            # only exposes causal here, so for now causal is used end-
            # to-end — image tokens still attend to all earlier text /
            # meta / image tokens, which preserves most of the signal.
            # Full bidirectional support requires a custom attn-backend
            # path and is deferred.
            n_tokens = int(input_embeds.shape[0])
            B = int(extra.get("_dit_batch_size", 1))
            row_lengths = [
                int(value)
                for value in extra.get("_dit_row_lengths", [n_tokens])
            ]
            row_offsets = [
                int(value)
                for value in extra.get("_dit_row_offsets", [0])
            ]
            meta_rows = int(extra["_dit_meta_rows"])
            n_patches = int(extra["_dit_n_patches"])
            # Per-row mRoPE: when precise scatter located <img> start,
            # ``prompt_len`` is everything before the meta block (which
            # sits immediately before <img>). Otherwise fall back to
            # the trailing-slot assumption.
            img_starts = extra.get("_dit_img_starts")
            token_h = int(extra["_dit_token_h"])
            token_w = int(extra["_dit_token_w"])

            def _shape_pairs(value):
                items = value if isinstance(value, list) else [value]
                pairs = []
                for item in items:
                    if item is None:
                        continue
                    if not isinstance(item, torch.Tensor):
                        item = torch.as_tensor(item)
                    vals = item.detach().to("cpu", dtype=torch.int64).reshape(-1, 2)
                    pairs.extend((int(x[0]), int(x[1])) for x in vals.tolist())
                return pairs

            def _sequence_lengths(value):
                items = value if isinstance(value, list) else [value]
                return [int(x.shape[0]) for x in items if isinstance(x, torch.Tensor)]

            vae_shapes = _shape_pairs(extra.get("vae_spatial_shapes"))
            vit_shapes = _shape_pairs(extra.get("vit_spatial_shapes"))
            vae_lengths = _sequence_lengths(extra.get("vae_latents"))
            vit_lengths = _sequence_lengths(extra.get("image_embeds"))
            positions_rows = []
            for b in range(B):
                if img_starts is not None and len(img_starts) == B:
                    img_start_b = int(img_starts[b])
                    prompt_len_b = img_start_b - meta_rows
                else:
                    prompt_len_b = row_lengths[b] - meta_rows - n_patches
                # Note: _compute_mrope_positions_dit assumes layout
                # [prompt | meta | patches] with no trailing tokens
                # after patches. With precise scatter, real layout is
                # [prompt | meta | patches | trailing] (trailing =
                # <eoi></answer>...). Trailing tokens are short (≤2 in
                # the chat template) and use 1-D positions; we extend
                # the position tensor with arange covering them so
                # total length equals per_row_len.
                base = _compute_mrope_positions_dit(
                    n_tokens=prompt_len_b + meta_rows + n_patches,
                    prompt_len=prompt_len_b,
                    meta_rows=meta_rows,
                    token_h=token_h,
                    token_w=token_w,
                    device=input_embeds.device,
                )
                trailing_n = row_lengths[b] - (
                    prompt_len_b + meta_rows + n_patches
                )
                if trailing_n > 0:
                    last_pos = (prompt_len_b + meta_rows + n_patches)
                    tail = torch.arange(
                        last_pos, last_pos + trailing_n,
                        dtype=base.dtype, device=base.device,
                    )
                    tail3 = torch.stack([tail, tail, tail], dim=0)  # (3, trailing_n)
                    base = torch.cat([base, tail3], dim=1)

                # A full-row DiT recompute contains source-image VAE and ViT
                # placeholders before the generated image. Match the exact 2-D
                # mRoPE baked by LLM join_input for those blocks; leaving them
                # as 1-D text positions makes cond/uncond CFG incomparable.
                iid = extra.get("_input_ids")
                img_token_id = getattr(self.config, "image_token_id", None)
                cond_ranges = []
                if iid is not None and img_token_id is not None:
                    row_start = row_offsets[b]
                    row_ids = iid[
                        row_start : row_start + row_lengths[b]
                    ]
                    all_img_pos = (row_ids == img_token_id).nonzero(
                        as_tuple=False
                    ).flatten()
                    cond_pos = all_img_pos[:-n_patches]
                    cursor = 0
                    n_cond_imgs = max(len(vae_lengths), len(vit_lengths))
                    for image_i in range(n_cond_imgs):
                        blocks = []
                        if image_i < len(vae_lengths):
                            shape = (
                                vae_shapes[image_i]
                                if image_i < len(vae_shapes)
                                else (token_h, token_w)
                            )
                            blocks.append(("vae", vae_lengths[image_i], shape))
                        if image_i < len(vit_lengths):
                            shape = (
                                vit_shapes[image_i]
                                if image_i < len(vit_shapes)
                                else (1, vit_lengths[image_i])
                            )
                            blocks.append(("vit", vit_lengths[image_i], shape))
                        for kind, block_len, shape in blocks:
                            if cursor + block_len > int(cond_pos.numel()):
                                break
                            target = cond_pos[cursor:cursor + block_len]
                            cursor += block_len
                            if block_len <= 0:
                                continue
                            grid_h, grid_w = int(shape[0]), int(shape[1])
                            valid_len = grid_h * grid_w
                            if valid_len <= 0 or valid_len > block_len:
                                logger.warning(
                                    "[HunyuanImage3 DiT] %s spatial shape %s "
                                    "exceeds block_len=%d",
                                    kind, shape, block_len,
                                )
                                continue
                            # Official build_2d_rope applies the 2-D grid only
                            # to h*w valid tokens. SigLIP keeps a fixed 1024-token
                            # placeholder block, so any trailing padded tokens
                            # deliberately retain their ordinary 1-D positions.
                            target = target[:valid_len]
                            anchor = int(target[0].item())
                            grid = torch.arange(
                                valid_len, dtype=base.dtype, device=base.device
                            )
                            base[0, target] = anchor
                            base[1, target] = (
                                anchor + (valid_len - grid_h) // 2
                                + grid // grid_w
                            )
                            base[2, target] = (
                                anchor + (valid_len - grid_w) // 2
                                + grid % grid_w
                            )
                            cond_ranges.append(
                                (kind, anchor, anchor + valid_len, shape)
                            )
                if cond_ranges:
                    extra["_dit_cond_mrope_ranges"] = cond_ranges
                positions_rows.append(base)

            # Inter-round prefix reuse: the cached history occupies absolute
            # positions [0, prefix_len); the current extend row must keep its
            # absolute mRoPE anchors so causal attention against the resident
            # prefix lines up. The per-row builder above anchored at 0, so shift
            # each row by ITS OWN resident-prefix length.
            #
            # ``pos_offset`` may be a scalar (legacy: same offset for all rows —
            # correct only when every row shares the prefix) or a **per-row list**
            # (CFG=2: cond row = base_offset, uncond row = 0 when it does NOT read
            # the prefix). Per-row is required for the CFG-OFF path: uncond has no
            # prefix so its positions must start at 0, not base_offset. 0 / empty
            # leaves positions byte-identical (legacy / recompute).
            _po = extra.get("pos_offset", 0)
            if isinstance(_po, (list, tuple)):
                per_row_offsets = [int(x or 0) for x in _po]
            else:
                per_row_offsets = [int(_po or 0)] * B
            for b in range(B):
                off = per_row_offsets[b] if b < len(per_row_offsets) else 0
                if off:
                    positions_rows[b] = positions_rows[b] + off
            positions = torch.cat(positions_rows, dim=1) if B > 1 else positions_rows[0]


        if not dit_mode and forward_batch.forward_mode.is_extend():
            # Cond-image <timestep> meta token → timestep_emb(t=0). Mirrors
            # official instantiate_continuous_tokens; the token's raw learned
            # embedding is never used at that position. Prefill-only (the
            # token never appears in decode steps).
            input_embeds = self._inject_cond_timestep_embeds(input_ids, input_embeds)

        hidden_states = self.model(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=input_embeds,
        )

        if dit_mode:
            return self._dit_post_forward(hidden_states, extra)

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    # ──────────────────────────────────────────────────────────────────
    # Stage-transition state machine (HF generate_image bot_task=think /
    # recaption / think_recaption equivalent). When entry sets
    # ``input_extra_infos["bot_task"]`` to one of those values, sample
    # watches each step's just-sampled token and forces the next few
    # tokens to a deterministic sequence so the LLM hands off cleanly
    # into the diffusion ratio range. Equivalent to HF's
    # ``_StageTransitionLogitsProcessor`` (HF biases logits to the
    # forced token's vocab; we just override the sample result — the
    # token reaches forward() unchanged either way).
    #
    # Per-req state lives at ``req.state_info_dict["hyi3_stage"]`` =
    # ``{"force_queue": [tid, tid, ...]}``. Tokens are popped from the
    # front each step.
    # ──────────────────────────────────────────────────────────────────
    def _ensure_stage_token_ids(self) -> None:
        """Lazy-load the Hunyuan tokenizer once per model instance and
        cache the special token ids needed by the stage state machine.

        sglang model_runner deliberately skips tokenizer init on the
        worker side (``skip_tokenizer_init=True``), so the model class
        normally doesn't see a tokenizer. We load it here with the
        same model_path the config carries, only the first time sample
        sees a request that asks for stage transitions.
        """
        if getattr(self, "_stage_token_ids_loaded", False):
            return
        # Two attempts: env override first (operator can pin path),
        # then config._name_or_path (the standard HF transformers
        # plumbing — ``from_pretrained`` sets this on the config).
        model_path = (
            os.environ.get("OMNI_FLOW_HUNYUAN3_MODEL_ROOT")
            or getattr(self.config, "_name_or_path", None)
        )
        ids: Dict[str, int] = {}
        if model_path:
            try:
                # Defer import: tokenizer code now lives at
                # omni_flow.examples.hunyuan_image3_pipeline.tokenization_hunyuan_image_3
                # (migrated off the upstream HF repo). Kept inside the
                # try block so a missing diffusers/transformers dep
                # doesn't break this Role at import time.
                from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.tokenization_hunyuan_image_3 import (
                    HunyuanImage3TokenizerFast,
                )
                tk = HunyuanImage3TokenizerFast.from_pretrained(
                    model_path, sequence_template="instruct",
                )
                base_size = (
                    tk.vae_reso_group.base_size
                    if hasattr(tk, "vae_reso_group")
                    else 1024
                )
                # Convert the four "raise stage" triggers + the four
                # "force queue contents" tokens to ids. Missing fields
                # are tolerated — when a token is None the state
                # machine simply won't fire that branch.
                ids = {
                    "end_of_think": getattr(tk, "end_of_think_token_id", None),
                    "end_of_recaption": getattr(tk, "end_of_recaption_token_id", None),
                    "recaption": getattr(tk, "recaption_token_id", None),
                    "answer": getattr(tk, "answer_token_id", None),
                    "boi": getattr(tk, "boi_token_id", None),
                    "img_size_base": tk.size_token_id(base_size) if hasattr(tk, "size_token_id") else None,
                }
                logger.info(
                    "[HunyuanImage3.sample] stage token ids loaded "
                    "(end_of_think=%s end_of_recaption=%s recaption=%s "
                    "answer=%s boi=%s img_size_base=%s)",
                    ids.get("end_of_think"), ids.get("end_of_recaption"),
                    ids.get("recaption"), ids.get("answer"),
                    ids.get("boi"), ids.get("img_size_base"),
                )
            except Exception as e:
                logger.warning(
                    "[HunyuanImage3.sample] failed to load tokenizer for "
                    "stage_transitions (model_path=%s, err=%s); "
                    "stage transitions disabled",
                    model_path, e,
                )
        else:
            logger.warning(
                "[HunyuanImage3.sample] no model_path available "
                "(set OMNI_FLOW_HUNYUAN3_MODEL_ROOT or ensure "
                "config._name_or_path is set); stage transitions "
                "disabled"
            )
        self._stage_token_ids: Dict[str, Optional[int]] = ids
        self._stage_token_ids_loaded = True

    def _maybe_force_stage_transition(
        self, forward_batch: ForwardBatch, next_token_ids: torch.Tensor,
    ) -> None:
        """Walk per-req state machines and override sampled tokens.

        Reads ``req.input_extra_infos["bot_task"]``: ∈ {"think",
        "recaption", "think_recaption"} (HF naming, see
        modeling_hunyuan_image_3.py:3280-3308). Anything else (or
        missing) → no-op.

        Trigger rules (mirrors HF L3284-L3308):
          - ``think_recaption`` + just sampled ``</think>``  →
              force-queue [``<recaption>``]
          - any of the three + just sampled ``</recaption>`` (or
            ``</think>`` for plain think) AND ``need_ratio=True``  →
              force-queue [``<answer>``, ``<boi>``,
              ``<img_size_BASE>``]. The next sample after that lands
              naturally in the ratio token range, where
              ``trigger_token_map`` aborts the engine — exactly the
              hand-off point HF achieves with
              ``final_stop_tokens=ratio_range``.
        """
        reqs = getattr(forward_batch, "reqs", None) or []
        if not reqs:
            return
        ids = getattr(self, "_stage_token_ids", None) or {}
        # Lower-bound: ``next_token_ids`` is shape (batch,). If the model
        # is running speculative decoding the shape may differ — bail
        # on shape mismatch rather than corrupt other paths.
        try:
            n_batch = int(next_token_ids.shape[0])
        except Exception:
            return
        if n_batch != len(reqs):
            return

        for i, req in enumerate(reqs):
            extras = getattr(req, "input_extra_infos", None) or {}
            bot_task = extras.get("bot_task")
            if bot_task not in ("think", "recaption", "think_recaption"):
                continue
            need_ratio = bool(extras.get("need_ratio", True))

            state = req.state_info_dict.setdefault(
                "hyi3_stage", {"force_queue": []},
            )
            queue: List[int] = state["force_queue"]

            # 1. Drain queue first — if we're mid-injection, override
            #    this step's sample with the queued token. Don't run
            #    the trigger logic; we'll re-evaluate next step.
            if queue:
                forced = int(queue.pop(0))
                next_token_ids[i] = forced
                continue

            # 2. Otherwise, look at the just-sampled token and see if
            #    it's a stage boundary that should enqueue tokens.
            try:
                tok_id = int(next_token_ids[i].item())
            except Exception:
                continue

            # think_recaption: at </think>, inject <recaption>.
            if (
                bot_task == "think_recaption"
                and ids.get("end_of_think") is not None
                and tok_id == ids["end_of_think"]
                and ids.get("recaption") is not None
            ):
                queue.append(int(ids["recaption"]))
                continue

            # All three modes: at end-of-cot boundary, if we still need
            # to land on a ratio token, inject <answer><boi><img_size_BASE>.
            # Boundary is </recaption> for the *_recaption modes; for
            # plain think it's </think>.
            if need_ratio and ids.get("answer") is not None \
                    and ids.get("boi") is not None \
                    and ids.get("img_size_base") is not None:
                end_id = (
                    ids.get("end_of_recaption") if "recaption" in bot_task
                    else ids.get("end_of_think")
                )
                if end_id is not None and tok_id == end_id:
                    queue.extend([
                        int(ids["answer"]),
                        int(ids["boi"]),
                        int(ids["img_size_base"]),
                    ])

    def sample(
        self,
        forward_batch: ForwardBatch,
        sample_func,
        text_logits_output: LogitsProcessorOutput,
    ):
        """sglang model_runner.sample 路径要求 model 暴露 sample 方法返回
        ``(next_token_ids, output_tensor_dict)``——第二项喂给 RequestCache，
        用作多轮 KV recompute 时的 history input embeddings。

        参考 deepseek_v2_omni_test.DeepseekV2OmniTestForCausalLM.sample 的契约：
        - 调框架的 sample_func 拿 next_token_ids（兼容 fluentllm 的 (ids, None)
          tuple 旧形态）
        - 把 next_token_ids 重新过 embed_tokens 拿 hidden_states，作为
          ``input_embs`` 缓存（下一轮 prefill 需要 emb 续接而不是 ids）
        - 把 next_token_ids 自己作为 ``sequence_hash_ids``（int64）
        hunyuan understanding 任务无 audio 输出，相比 deepseek 不返回 ``audio_tokens``。

        Stage transitions (auto / think_recaption mode):
        ``_maybe_force_stage_transition`` runs *after* sample_func so the
        forced tokens override the actual sampling result. Equivalent
        to HF's ``_StageTransitionLogitsProcessor`` — HF biases logits;
        we override the result post-sample. Both feed an identical
        token id into the next forward step, so the resulting KV is
        the same.
        """
        sampled = sample_func(text_logits_output, forward_batch)
        next_token_ids = sampled[0] if isinstance(sampled, tuple) else sampled

        # Lazy-load tokenizer-derived ids the first time we see a stage
        # request. Cheap on subsequent calls (one bool check + dict lookup).
        if any(
            (getattr(r, "input_extra_infos", None) or {}).get("bot_task")
            in ("think", "recaption", "think_recaption")
            for r in (getattr(forward_batch, "reqs", None) or [])
        ):
            self._ensure_stage_token_ids()
            self._maybe_force_stage_transition(forward_batch, next_token_ids)

        # Generated rows are text-only. Joined multimodal rows are immutable
        # prefix rows and remain sourced from history under the fill mask.
        hidden_states = self.model.embed_tokens(next_token_ids)
        return next_token_ids, {
            SEQUENCE_INPUT_HASH_IDS_KEY: next_token_ids,
            SEQUENCE_INPUT_EMBS_KEY: hidden_states,
        }

    # ---------------------------------------------------------------
    # Weight loading
    # ---------------------------------------------------------------
    def _split_qkv_weight(self, qkv: torch.Tensor) -> torch.Tensor:
        """Reshape Hunyuan ckpt's combined qkv_proj to vLLM/sglang's
        ``[q_total, hidden] || [k_total, hidden] || [v_total, hidden]`` layout.

        Source layout (HF):
            qkv_proj.weight is ``[(num_kv_heads * (group + 2)) * head_dim, hidden]``
            where group = num_q_heads // num_kv_heads, and rows are interleaved
            per kv-group: for each kv group, ``group`` q rows then 1 k row
            then 1 v row, all sliced into ``head_dim`` chunks.

        Target layout: q rows first (all heads), then k rows, then v rows.
        See vllm-omni:HunyuanModel._split_qkv_weight.
        """
        num_q = self.config.num_attention_heads
        num_kv = self.config.num_key_value_heads
        groups = num_q // num_kv
        head_dim = self._head_dim
        hidden = self.config.hidden_size

        qkv = qkv.reshape(num_kv, groups + 2, head_dim, hidden)
        q, k, v = torch.split(qkv, [groups, 1, 1], dim=1)
        q = q.reshape(-1, hidden)
        k = k.reshape(-1, hidden)
        v = v.reshape(-1, hidden)
        return torch.cat((q, k, v), dim=0)

    def _split_gate_up_weight(
        self, gate_and_up: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split Hunyuan's fused ``gate_and_up_proj`` weight into separate
        gate and up halves.

        HF ``HunyuanMLP.forward`` (modeling_hunyuan_image_3.py L1078-1082):
            gate_and_up = self.gate_and_up_proj(x)         # last dim 6144
            x1, x2 = gate_and_up.chunk(2, dim=-1)          # x1=[...,:3072], x2=[...,3072:]
            out = self.down_proj(x1 * self.act_fn(x2))     # silu applied to x2

        For SwiGLU, ``act_fn`` (silu) is applied to the *gate*, so x2=gate
        and x1=up.  The fused weight layout is::

            gate_and_up.weight[0:3072, :]    ← up
            gate_and_up.weight[3072:6144, :] ← gate

        Returns ``(gate, up)`` to match the sglang
        ``MergedColumnParallelLinear`` shard order: shard_id 0 = gate,
        shard_id 1 = up.
        """
        out_dim = gate_and_up.shape[0]
        if out_dim % 2 != 0:
            raise ValueError(f"gate_and_up first dim {out_dim} not even")
        half = out_dim // 2
        up = gate_and_up[:half]
        gate = gate_and_up[half:]
        return gate, up

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        """Load ckpt → sglang model.  Handles:
        - Top-level renames: ``model.wte`` → ``model.embed_tokens``,
          ``model.ln_f`` → ``model.norm``, ``mlp.gate.wg`` → ``mlp.gate``.
        - Combined ``qkv_proj`` split into q/k/v shards for QKVParallelLinear.
        - Combined ``gate_and_up_proj`` split into gate/up shards for
          MergedColumnParallelLinear (covers both shared_mlp and dense MLP).
        - Per-expert ``gate_and_up_proj`` / ``down_proj`` mapped via
          ``FusedMoE.make_expert_params_mapping`` (community sglang
          staticmethod, named arguments same as fluentllm's free function).
        - Skips multimodal pre-encoders (see ``_SKIP_LOAD_PREFIXES``).
        """
        params_dict = dict(self.named_parameters())
        loaded: Set[str] = set()

        # Community sglang exposes the expert mapping helper as a
        # staticmethod on FusedMoE (vs fluentllm's top-level free function).
        # Named-arg API is identical.
        expert_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
        )

        skip_prefixes = _skip_load_prefixes()
        for name, loaded_weight in weights:
            # 0. Skip multimodal pre-encoders. The set is env-aware:
            # DiT-mode (OMNI_FLOW_DIFFUSION_USE_LLM_BACKBONE=1) keeps the
            # patch_embed/time_embed/final_layer/... prefixes; AR-only
            # mode skips them.
            if any(name.startswith(p) for p in skip_prefixes):
                continue

            # 1. Top-level renames.
            if name == "model.wte.weight":
                name = "model.embed_tokens.weight"
            elif name == "model.ln_f.weight":
                name = "model.norm.weight"
            if ".mlp.gate.wg." in name:
                name = name.replace(".mlp.gate.wg.", ".mlp.gate.")

            # 2. Fused QKV: split into q/k/v shards and feed QKVParallelLinear.
            if name.endswith(".self_attn.qkv_proj.weight"):
                if name not in params_dict:
                    logger.warning(f"[HunyuanImage3] missing param for {name}")
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                merged = self._split_qkv_weight(loaded_weight)
                num_q = self.config.num_attention_heads * self._head_dim
                num_kv = self.config.num_key_value_heads * self._head_dim
                weight_loader(param, merged[:num_q], "q")
                weight_loader(param, merged[num_q : num_q + num_kv], "k")
                weight_loader(param, merged[num_q + num_kv :], "v")
                loaded.add(name)
                continue

            # 3. qk-norm renames: HF uses ``query_layernorm`` / ``key_layernorm``,
            #    we use ``q_norm`` / ``k_norm``.
            if ".self_attn.query_layernorm.weight" in name:
                name = name.replace(
                    ".self_attn.query_layernorm.weight",
                    ".self_attn.q_norm.weight",
                )
            elif ".self_attn.key_layernorm.weight" in name:
                name = name.replace(
                    ".self_attn.key_layernorm.weight",
                    ".self_attn.k_norm.weight",
                )

            # 4. Fused gate_and_up_proj for both shared_mlp and per-expert MLP.
            if ".gate_and_up_proj." in name:
                # 4a. Per-expert: ``...mlp.experts.{i}.gate_and_up_proj.weight``.
                if ".mlp.experts." in name:
                    matched_local = False
                    for (
                        param_name,
                        _ckpt_weight_name,
                        local_expert_id,
                        shard_id,
                    ) in expert_mapping:
                        if shard_id not in ("w1", "w3"):
                            continue
                        try:
                            global_expert_id = int(_ckpt_weight_name.split(".")[1])
                        except (IndexError, ValueError):
                            continue
                        ckpt_prefix = f"experts.{global_expert_id}.gate_and_up_proj"
                        if ckpt_prefix not in name:
                            continue
                        matched_local = True
                        gate_half, up_half = self._split_gate_up_weight(
                            loaded_weight
                        )
                        sub_weight = gate_half if shard_id == "w1" else up_half
                        sg_name = name.replace(
                            f"experts.{global_expert_id}.gate_and_up_proj.weight",
                            f"{param_name}weight",
                        )
                        if sg_name not in params_dict:
                            continue
                        param = params_dict[sg_name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        # Community sglang's FusedMoE weight_loader signature
                        # matches fluentllm: (param, loaded_weight, name=None,
                        # shard_id, expert_id).  We pass ``expert_id`` as the
                        # local id within this rank (EP-aware).
                        weight_loader(
                            param,
                            sub_weight,
                            name,
                            shard_id=shard_id,
                            expert_id=local_expert_id,
                        )
                        loaded.add(sg_name)
                    # Whether matched or not, this is an expert weight —
                    # never fall through to the dense MLP branch.
                    if matched_local:
                        continue
                    # Non-local expert under EP: silently skip.
                    continue
                # 4b. Dense / shared_mlp.
                sg_name = name.replace("gate_and_up_proj", "gate_up_proj")
                if sg_name not in params_dict:
                    logger.warning(
                        f"[HunyuanImage3] missing dense MLP param: {sg_name}"
                    )
                    continue
                param = params_dict[sg_name]
                weight_loader = getattr(
                    param, "weight_loader", default_weight_loader
                )
                gate_half, up_half = self._split_gate_up_weight(loaded_weight)
                weight_loader(param, gate_half, 0)
                weight_loader(param, up_half, 1)
                loaded.add(sg_name)
                continue

            # 5. Per-expert down_proj.
            if ".mlp.experts." in name and ".down_proj." in name:
                for (
                    param_name,
                    _ckpt_weight_name,
                    local_expert_id,
                    shard_id,
                ) in expert_mapping:
                    if shard_id != "w2":
                        continue
                    try:
                        global_expert_id = int(_ckpt_weight_name.split(".")[1])
                    except (IndexError, ValueError):
                        continue
                    ckpt_substr = f"experts.{global_expert_id}.down_proj"
                    if ckpt_substr not in name:
                        continue
                    sg_name = name.replace(
                        f"experts.{global_expert_id}.down_proj.weight",
                        f"{param_name}weight",
                    )
                    if sg_name not in params_dict:
                        continue
                    param = params_dict[sg_name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=local_expert_id,
                    )
                    loaded.add(sg_name)
                    break
                continue

            # 6. Generic load (matches our parameter name 1:1 after renames above).
            if name not in params_dict:
                continue
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded.add(name)

        # Warn on any expected param that wasn't filled.
        missing = set(params_dict.keys()) - loaded
        if missing:
            logger.warning(
                f"[HunyuanImage3] {len(missing)} params were not loaded; "
                f"sample: {sorted(missing)[:5]}"
            )

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        """Used by sglang ExpertLocationMetadata to validate
        ``num_experts % ep_size == 0`` and build the logical→physical expert
        routing tables.  HunyuanImage3 uses ``num_experts`` (not deepseek's
        ``n_routed_experts``) and has no group routing.  All 32 layers are
        MoE (``moe_layer_num_skipped=0``).
        """
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.num_experts,
            num_groups=None,
        )


EntryClass = [HunyuanImage3ForCausalLM]


def _validate_hunyuan_history_blocks(row_metadata, total_len: int):
    row_metadata = row_metadata or {}
    namespace = row_metadata.get("hunyuan_image3")
    if namespace is None:
        return []
    if not isinstance(namespace, dict) or int(namespace.get("version", 0)) != 1:
        raise ValueError("unsupported Hunyuan compact metadata version")
    total_len = int(total_len)
    blocks = list(namespace.get("blocks") or [])
    normalized = []
    previous_end = 0
    for index, block in enumerate(blocks):
        if not isinstance(block, dict):
            raise TypeError(f"Hunyuan block {index} must be a dict")
        start, end = int(block.get("start", -1)), int(block.get("end", -1))
        if not (previous_end <= start < end <= total_len):
            raise ValueError(
                f"invalid or overlapping Hunyuan block {index}: "
                f"[{start},{end}) previous_end={previous_end} total_len={total_len}"
            )
        attention = block.get("attention")
        if attention not in ("joint_full", "causal"):
            raise ValueError(f"unsupported Hunyuan attention mode: {attention!r}")
        segment_end = start
        for segment_index, segment in enumerate(block.get("positions") or []):
            if not isinstance(segment, dict):
                raise TypeError("Hunyuan position segment must be a dict")
            seg_start = int(segment.get("start", -1))
            seg_end = int(segment.get("end", -1))
            if not (start <= seg_start < seg_end <= end) or seg_start < segment_end:
                raise ValueError(
                    f"invalid Hunyuan position segment {index}:{segment_index}: "
                    f"[{seg_start},{seg_end}) block=[{start},{end})"
                )
            kind = segment.get("kind")
            if kind not in ("grid", "linear"):
                raise ValueError(f"unsupported Hunyuan position kind: {kind!r}")
            if kind == "grid":
                shape = segment.get("shape")
                if not isinstance(shape, (list, tuple)) or len(shape) != 2:
                    raise ValueError("Hunyuan grid segment requires shape=[h,w]")
                h_grid, w_grid = int(shape[0]), int(shape[1])
                if h_grid <= 0 or w_grid <= 0 or h_grid * w_grid > seg_end - seg_start:
                    raise ValueError(
                        "Hunyuan grid shape exceeds its position segment: "
                        f"shape={shape} segment=[{seg_start},{seg_end})"
                    )
            segment_end = seg_end
        normalized.append(block)
        previous_end = end
    return normalized


def _request_extra_info(req):
    extra = getattr(req, "input_extra_infos", None)
    if isinstance(extra, list):
        extra = extra[0] if extra else {}
    return extra if isinstance(extra, dict) else {}


def fill_hunyuan_input_buffer_prefill(
    *, buffers, req, history_offset, buffer_offset, length,
):
    """Fill one history-backed extend slice from request compact metadata."""
    if length <= 0:
        return {}
    extra = _request_extra_info(req)
    omni = extra.get("omni_flow") or {}
    metadata = omni.get("history_extra_metadata") or {}
    total_len = int(omni.get("prefill_len", history_offset + length))
    blocks = _validate_hunyuan_history_blocks(metadata, total_len)
    device = buffers[FORWARD_POSITIONS_KEY].device
    positions = buffers[FORWARD_POSITIONS_KEY][buffer_offset:buffer_offset + length]
    absolute = torch.arange(
        history_offset, history_offset + length, dtype=torch.long, device=device
    )
    positions[:, 0] = absolute
    positions[:, 1] = absolute
    positions[:, 2] = absolute
    for block in blocks:
        for segment in block.get("positions") or []:
            if segment.get("kind") != "grid":
                continue
            seg_start, seg_end = int(segment["start"]), int(segment["end"])
            h_grid, w_grid = (int(x) for x in segment["shape"])
            n_grid = h_grid * w_grid
            left = max(history_offset, seg_start)
            right = min(history_offset + length, seg_end, seg_start + n_grid)
            if left >= right:
                continue
            local = torch.arange(
                left - seg_start, right - seg_start,
                dtype=torch.long, device=device,
            )
            out = slice(left - history_offset, right - history_offset)
            positions[out, 0] = seg_start
            positions[out, 1] = seg_start + (n_grid - h_grid) // 2 + local // w_grid
            positions[out, 2] = seg_start + (n_grid - w_grid) // 2 + local % w_grid

    block_ids = buffers[ATTENTION_BLOCK_IDS_KEY][
        buffer_offset:buffer_offset + length, 0
    ]
    block_ids.fill_(-1)
    has_attention_block = False
    previous_end = 0
    for index, item in enumerate(extra.get("prefill_atomic_ranges") or []):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"invalid prefill atomic range {index}: {item!r}")
        block_start, block_end = int(item[0]), int(item[1])
        if not (previous_end <= block_start < block_end <= total_len):
            raise ValueError(
                f"invalid prefill atomic range {index}: [{block_start},{block_end}) "
                f"previous_end={previous_end} total_len={total_len}"
            )
        previous_end = block_end
        intersects = max(history_offset, block_start) < min(
            history_offset + length, block_end
        )
        if intersects and not (
            history_offset <= block_start
            and block_end <= history_offset + length
        ):
            raise ValueError(
                "chunk boundary splits a joint_full attention block: "
                f"chunk=[{history_offset},{history_offset + length}) "
                f"block=[{block_start},{block_end})"
            )
        if intersects:
            block_ids[block_start - history_offset:block_end - history_offset] = (
                block_start << 32
            ) | block_end
            has_attention_block = True

    updates = {
        FORWARD_POSITIONS_KEY: True,
        ATTENTION_BLOCK_IDS_KEY: True,
    }
    if has_attention_block:
        updates["custom_mask_required"] = True
    return updates


def fill_hunyuan_input_buffer_decode(
    *,
    buffers,
    req,
    decode_offset,
    generation_step=None,
    history_offset,
    buffer_offset,
    length,
):
    """Generated tokens are causal 1-D positions; no custom mask is needed."""
    # ``generation_step`` is part of the common RequestCache decode contract.
    # Hunyuan derives positions from the absolute history offset, so accepting
    # (and intentionally ignoring) it keeps this model hook compatible with
    # both overlap and non-overlap schedulers.
    del req, decode_offset, generation_step
    if length <= 0:
        return {}
    positions = buffers[FORWARD_POSITIONS_KEY][buffer_offset:buffer_offset + length]
    absolute = torch.arange(
        history_offset, history_offset + length,
        dtype=torch.long, device=positions.device,
    )
    positions[:, 0] = absolute
    positions[:, 1] = absolute
    positions[:, 2] = absolute
    buffers[ATTENTION_BLOCK_IDS_KEY][
        buffer_offset:buffer_offset + length, 0
    ].fill_(-1)
    return {
        FORWARD_POSITIONS_KEY: True,
        ATTENTION_BLOCK_IDS_KEY: True,
    }


def build_hunyuan_image3_joint_full_mask(forward_batch, qo_indptr, bs, ctx):
    """Per-request O(E) block metadata for HunyuanImage-3 ``joint_full``
    attention, or ``(None, None)`` when not applicable.

    LLM rows rebuild block ids from compact session metadata. Diffusion-only
    CFG rows may still provide an inline per-token block tensor because they
    have no history session. The Triton kernel evaluates
    ``causal | same_block`` without materializing an E x L tensor.

    Registered on the omni_flow RequestCache (see bottom of this module); the
    triton backend dispatches here via the dynamic request_cache shim.
    """
    rc = getattr(forward_batch, "request_cache_input", None) or {}
    if not rc:
        return None, None
    required = bool(rc.get("custom_mask_required", False))
    block_ids = rc.get(ATTENTION_BLOCK_IDS_KEY)
    if block_ids is None:
        if required:
            raise RuntimeError("attention block metadata missing from request")
        return None, None
    block_ids = block_ids.reshape(-1).to(device=ctx.device, dtype=torch.int64)

    total_extend = int(qo_indptr[-1].item())
    if block_ids.numel() != total_extend or total_extend == 0:
        if not required:
            return None, None
        raise RuntimeError(
            "invalid HunyuanImage3 custom-mask shape: "
            f"block_ids={block_ids.numel()} total_extend={total_extend}"
        )
    if not bool((block_ids >= 0).any()):
        if required:
            raise RuntimeError("HunyuanImage3 custom mask contains no attention block")
        return None, None
    from omni_flow.compute_flow.utils.attention_masks import (
        CompactAttentionMask,
    )

    return CompactAttentionMask(block_ids=block_ids)


# Registration is mandatory. Import/registration failures must abort startup;
# otherwise denoise silently falls back to an incorrect global mask.
from omni_flow.compute_flow.utils.attention_masks import register_custom_mask as register_sglang_custom_mask

register_sglang_custom_mask(
    "hunyuan_image3_joint_full", build_hunyuan_image3_joint_full_mask
)
