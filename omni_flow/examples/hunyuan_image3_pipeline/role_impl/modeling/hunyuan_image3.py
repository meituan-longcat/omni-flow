# =============================================================================
# TODO（接力交接 — 2026-05-19）
# =============================================================================
# 这个文件是阶段一交付，在阶段二（DiT 接入）开始前先把所有遗留信息归档于此。
# 接力同学按下面三块顺序处理：先解阻塞，再决定 DiT 接入方式，最后落地实现。
#
# -----------------------------------------------------------------------------
# 一、阶段一环境状态（2026-05-20 已验证，新机器 worker19）
# -----------------------------------------------------------------------------
# 阶段一已经把 AR backbone 重写为 omni-flow/sglang（同事 fork 的 sglang，路径
# /home/dongjingfu/code/omni-flow/sglang，分支 omni_flow_v0.5.10）的风格（这个
# 文件本体）。
#
# ✅ 环境已就绪（旧机器的依赖阻塞问题在 worker19 上不存在）：
#   - python3.12.3 系统全局
#   - torch           2.9.1+cu128   (/usr/local/lib/python3.12/site-packages)
#   - sglang          0.5.10rc0     (/usr/local/lib/python3.12/site-packages)
#   - transformers    5.3.0         (/usr/local/lib/python3.12/site-packages)
#   - Lfm2VlConfig 可正常 import（transformers 5.3.0 已内置）
#
# 加载 omni-flow/sglang fork（而非系统 pypi 版）的方法：
#   source omni_flow/deploy/create_env.sh   # 在同一 shell 内执行
#   # create_env.sh 会把 omni-flow/sglang/python 置于 PYTHONPATH 最前
#   # 验证：python3 -c "import sglang; print(sglang.__file__)"
#   #   期待: /home/dongjingfu/code/omni-flow/sglang/python/sglang/__init__.py
#
# 待完成的烟测清单（端到端从未跑过，需找有真实权重的机器验证）：
#   - python -c "from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling import hunyuan_image3;
#                print(hunyuan_image3.EntryClass)"
#   - 起 redis + ray，bash hunyuan_image3_understanding/start.sh
#   - bash hunyuan_image3_understanding/request.sh        # i2t 烟测
#   - bash hunyuan_image3_understanding/request_text.sh   # t2t 烟测
#   - 可选：OMNI_FLOW_HUNYUAN_DUMP_LAYERS=1 跟 fluentllm 版逐层对齐数值
#
# -----------------------------------------------------------------------------
# 二、阶段二总体方针：AR + DiT 共享一份 weight、一个 sglang 进程
# -----------------------------------------------------------------------------
# 设计目标：t2i / it2i 的"AR cot 阶段 + DiT 50 步去噪阶段"在同一个 sglang
# scheduler 子进程里跑、共享同一份 transformer backbone 权重、共享 KV pool。
# 不让 DiT 走独立 Ray actor / 独立进程加载第二份权重——那会吃掉 80GB×2 显存。
#
# 落地形式：在这个文件的 `HunyuanImage3ForCausalLM` 类里加 DiT 模式，
# **不新建 Role**：
#   - 现有：forward(input_ids, positions, forward_batch, input_embeds)
#       → AR mode，sglang 调度器原生路径，一切照旧
#   - 新加：forward_image(...) 走 vllm-omni `forward_call(mode="gen_image")`
#       的等价路径——patch_embed 把噪声 latent + image_mask scatter 进
#       hidden_states，复用 self.model（同一个 transformer backbone）forward，
#       final_layer 出 noise prediction
#   - 新加：generate_image(prompt_embeds, height, width, num_steps, ...) 跑
#       50 步 scheduler loop + CFG + VAE decode，返回 PNG bytes 或落盘路径
#
# 触发逻辑（graph DSL 端）：
#   AR.generate 完成后，entry / graph 看末尾 token 是否在 <img_ratio_*>
#   区间（128044..128076 + 130103..130106）。是则把 cot 文本 + ratio 路由到
#   同一个 LLM Role 的 generate_image 入口；否则按现有 i2t 路径直接返回文本。
#
# KV 复用（X2 方案，用户明确选择）：
#   AR 跑完后 prompt 段的 K/V 已经在 sglang `MHATokenToKVPool` 里。DiT 第一
#   步 forward 时**不重新 prefill prompt**，而是从 sglang KV pool 直接抽出
#   AR 写过的 K/V 喂给 DiT attention。具体接口：
#     - 通过 `forward_batch.req_pool_indices` 拿到当前 req 的 token pool 槽
#     - `token_to_kv_pool.get_kv_buffer(layer_id) -> (k_buf, v_buf)` 全局
#       buffer，按 slot id 索引
#     - 用 AR 写过的 slot 列表做 gather，得到 `[seq_len, kv_heads, head_dim]`
#       per-layer K/V，作为 DiT first-step prefix
#   这就是参考 vllm-omni 的 `inject_ar_kv_into_layers`（pipeline_hunyuan_image3.py:1312）
#   的语义，只是数据来源从 RDMA 跨进程改成本地 KV pool 读。
#
# -----------------------------------------------------------------------------
# 三、阶段二落地拆分（建议 4 个 commit）
# -----------------------------------------------------------------------------
# 参考实现：vllm-omni 的 `vllm_omni/diffusion/models/hunyuan_image3/`
#   - hunyuan_image3_transformer.py（3397 行，含 backbone + DiT 模块 + pipeline）
#   - autoencoder.py                （668 行，VAE）
#   - pipeline_hunyuan_image3.py    （1444 行，pipeline 包装 + ar2diffusion bridge）
#   - prompt_utils.py / system_prompt.py（536 行，t2i prompt 模板）
#
# **Commit A — port DiT plain torch 模块**（新文件 hunyuan_image3_dit.py，~2300 行）
#   只 port plain torch 部分，不接 sglang 也不动 KV pool。
#   `vllm_omni/diffusion/models/hunyuan_image3/hunyuan_image3_transformer.py` 中：
#     - helpers: timestep_embedding（在 model_executor/layers/timestep_embedding.py）
#                / conv_nd / normalization / linear / zero_module / rearrange / real_batched_index_select
#     - DiT modules: TimestepEmbedder / ResBlock / UNetDown / UNetUp
#                    / HunyuanImagePreprocessor / HunyuanImagePostprocessor / UnifiledCat
#                    / ClassifierFreeGuidance / LightProjector
#     - lookup tables: Resolution / ResolutionGroup / HUNYUAN_IMAGE3_EXTRA_RESOLUTIONS
#                      / ImageInfo / JointImageInfo（数据载体，t2i 主要用 ImageInfo）
#   `autoencoder.py` 668 行**全 port** —— VAE 是必需。
#   不 port：HunYuanMLP / HunYuanSparseMoeBlock / HunYuanAttention / HunyuanImage3DecoderLayer
#           / HunyuanImage3Model / HunyuanImage3PreTrainedModel —— 我们 sglang 风格的
#           HunyuanImage3Model 已经有等价物。
#   不 port：HunYuanRotary2DEmbedder / ImageKVCacheManager —— 这两个是 vllm 风格的 plain torch
#           attention 缓存，X2 方案下我们走 sglang RadixAttention，不需要。
#   不 port：HunyuanImage3ImageProcessor / cond_vit / cond_vae 相关 —— 是 i2i / 多图
#           编辑路径用的，t2i 阶段不需要。
#
# **Commit B — 在 hunyuan_image3.py 加 DiT 模式接口**（这个文件追加 ~600 行）
#   - 移除 `_SKIP_LOAD_PREFIXES` 中 `patch_embed.` / `time_embed.` / `time_embed_2.`
#     / `timestep_emb.` / `final_layer.` / `vae.`，让 sglang 加载这些权重
#     （同事的 `OMNI_FLOW_DIFFUSION_*` env 也可能要参考）
#   - `HunyuanImage3ForCausalLM.__init__` 里 import 并实例化 commit A port 的
#     模块：self.timestep_emb / self.patch_embed / self.time_embed / self.final_layer
#     / self.time_embed_2 / self.vae（按 vllm-omni pipeline_hunyuan_image3.py:346-374）
#   - `load_weights` 加 DiT 权重加载分支：检测 `vae.` / `patch_embed.` / `time_embed.`
#     等前缀按各自 nn.Module 装载。VAE 权重在主 safetensors 里，按 key 前缀过滤即可。
#   - 加 `forward_image(...)` 方法走 `mode="gen_image"` 路径，调 self.model 共享 backbone
#   - 加 `generate_image(prompt_embeds, height, width, num_inference_steps,
#     guidance_scale, seed, ...)` 公开方法实现 50 步 loop
#   - 加 X2 KV 复用：`_extract_ar_kv_from_pool(forward_batch) -> dict[layer_id, (K, V)]`
#     从 `forward_batch.token_to_kv_pool.get_kv_buffer(i)` 抽出来，按 slot 索引
#
# **Commit C — port prompt_utils + system_prompt**（~500 行，纯字符串和 token id 表）
#   直接拷贝 vllm-omni 的两个文件到 `omni_flow/examples/hunyuan_image3_pipeline/role_impl/modeling/hunyuan_image3_prompt.py`，
#   去掉 vllm 依赖（`from vllm.inputs import TextPrompt` 这种），entry.py 用它构造
#   带 `<think>` trigger 的 t2i prompt + `resolve_stop_token_ids` 为 sampling_params
#   设置 ratio 区间 stop。
#
# **Commit D — example t2i 路径**（~200 行改动）
#   - `entry.py`：根据 modality 字段决定 prompt 模板（参考 vllm-omni
#     `examples/offline_inference/hunyuan_image3/end2end.py` 的 _MODALITY_TASK_MAP）
#   - `graph.py`：在 llm.generate 之后看末尾 token，命中 ratio 区间则路由到
#     llm.generate_image（同 Role 不同方法，sglang 调度器复用）；否则走原
#     i2t 路径
#   - `request.sh`：加 t2i 示例
#   - `resource.yaml`：根据 vllm-omni recipe 调 GPU 数量、量化（fp8 推荐）
#   - `config.yaml`：DiT 50 步 loop 期间 sglang `max_running_requests=1` 防抢占
#
# -----------------------------------------------------------------------------
# 四、几个还没拍板的设计判断
# -----------------------------------------------------------------------------
# - **去噪 50 步 loop 跑在哪**：方案 A 是让 sglang `model.forward()` 内部
#   循环 50 步（每次 sglang generate 调用走完整 50 步 loop，从外部看像一次
#   长 forward）；方案 B 是 generate_image 在 LLM Role 里直接走 plain
#   torch loop、绕过 sglang 调度器、自己调 self.model.forward 50 次。
#   方案 B 简单但需要确保期间 sglang 不抢占，方案 A 更"原生"但要扩展 sglang
#   的 forward 模式。**倾向方案 B**，把这 50 步当作 LLM Role 的一次同步任务。
#
# - **图像 bytes 输出通道**：50 步跑完得到 [3, H, W] uint8 tensor 或 PIL.Image，
#   要从 sglang scheduler 子进程发回到 omni-flow RoleImpl 进程再到 entry。
#   候选：(1) base64 编进 generate 输出 token id 序列（hack）；(2) sglang
#   `aux_info` / `multimodal_output` 通道传 raw bytes（看接口支不支持）；
#   (3) 落盘到共享路径 `${OMNI_FLOW_DIFFUSION_OUTPUT_DIR}`，generate 只回
#   传文件名（最简单，参考 flux_diffusion_split/decoder_backend.py）。**倾向 (3)**。
#
# - **CFG（classifier-free guidance）**：guidance_scale > 1.0 时每步 forward
#   要跑 cond + uncond 两遍。vllm-omni 走的是"双倍 batch"——把 cond 和 uncond
#   prompt 拼成 batch_size=2，一次 forward 出两份。我们这边 max_running_requests=1
#   时也可以走这条；或者两次串行 forward（简单但慢一倍）。
#
# - **VAE 权重在哪**：vllm-omni 注释说 VAE 权重在主 safetensors 文件里，
#   按 `vae.` 前缀过滤。需要在 Commit B 验证：sglang 加载 model-0001..0032.safetensors
#   时遍历到的 `vae.encoder.` / `vae.decoder.` keys 能不能正确路由到 self.vae。
#   也可能 VAE 权重根本不在主 safetensors，需要单独从 `autoencoder_kl_3d.py` 旁的
#   独立 ckpt 加载——开干前先 inspect ckpt key 列表。
# =============================================================================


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
  - ``image_token_id`` substitution with vision-Role's image_embeds in
    ``embedding_lookup`` (handled upstream by ``sglang_backend``)
  - 2-D mRoPE positions over ``<img>`` regions: per-token (t, h, w) is
    written by ``preprocess.prefix_matching`` into the
    ``history_input_positions`` axis of ``history_info`` (using the HF
    ``build_2d_rope`` formula on each image region's ``(token_h, token_w)``);
    the model's forward path reads those positions directly from
    ``forward_batch.request_cache_input``. Gated on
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

import logging
import os
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig

# --- community sglang imports -----------------------------------------------
# Distributed primitives.
from sglang.srt.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)

# Attention TP shard helpers (DP-attention aware).
from sglang.srt.layers.dp_attention import (
    get_attention_tp_group,
    get_attention_tp_rank,
    get_attention_tp_size,
)

# Layer primitives.
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_HASH_IDS_KEY,
    HISTORY_INPUT_EMBS_KEY,
)
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.cache_keys import (
    HISTORY_INPUT_POSITIONS_KEY,
    HISTORY_IMAGE_BLOCK_ID_KEY,
)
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
from sglang.srt.utils.common import LazyValue, add_prefix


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
    tensor ``[3, N]`` (dim-0=T, dim-1=H, dim-2=W) read from
    ``history_input_positions`` (preprocess.prefix_matching builds per-token
    (t, h, w) using the HF ``build_2d_rope`` formula). Only H and W are read;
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

        # HunyuanImage-3 ref uses causal-text + bidirectional-within-
        # image-block attention (modeling_hunyuan_image_3.py:2878). DiT
        # forward is a single-step prefill of [prompt | meta | <img>×N |
        # trailing] — the only thing that benefits from causal masking
        # would be next-text-token prediction, which we don't do. So
        # promote to DECODER_BIDIRECTIONAL globally; prompt tokens see
        # later prompt tokens harmlessly (no autoregressive sampling
        # depends on them), while image patches gain the missing
        # bidirectional spatial context that produces the grid-pattern
        # artifact under causal-only attention.
        # Backend requirement: triton attention backend with
        # disable_cuda_graph=True and chunked_prefill_size=-1; only
        # then triton_backend.allow_bidirectional_attention_in_extend
        # latches True. Otherwise this attribute is ignored and
        # behaviour falls back to causal.
        #
        # B-phase note (joint_full): the canonical image-block attention
        # path is now the per-token ``history_image_block_id`` side channel
        # (preprocess.prefix_matching) → triton extend custom_mask, which
        # promotes only intra-image-block attention to full while keeping
        # text causal — matching HF ``_prepare_attention_mask_for_generation``
        # per-block, and NOT requiring chunked_prefill==-1. When a custom_mask
        # is built the triton backend forces is_causal=False, so this global
        # DECODER_BIDIRECTIONAL promote (a coarser whole-sequence latch that
        # only fires under chunked_prefill==-1) is superseded and cannot
        # double-apply. It is kept only as a fallback for that legacy config.
        _attn_type = (
            AttentionType.DECODER_BIDIRECTIONAL
            if os.environ.get("OMNI_FLOW_HUNYUAN3_BIDIRECTIONAL_ATTN", "1") == "1"
            else AttentionType.DECODER
        )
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
        self.layers = nn.ModuleList(
            [
                HunyuanImage3DecoderLayer(
                    config=config,
                    layer_id=layer_id,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{layer_id}", prefix),
                )
                for layer_id in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # mRoPE 2D positions: positions arrive as a read-only side
        # channel via ``forward_batch.request_cache_input``'s
        # ``history_input_positions`` axis. preprocess.prefix_matching
        # built them per-token at write time using the HF ``build_2d_rope``
        # formula:
        #   * text / audio / decode tokens → 1-D layout (t = h = w = pos)
        #   * image-region tokens → 2-D layout centered inside the
        #     region's (h_grid, w_grid)
        # Gated on ``OMNI_FLOW_HUNYUAN_MROPE=1`` so deployments that
        # don't have the vision Role wired through can keep the pure
        # 1-D RoPE behaviour. Only swaps positions in extend (prefill)
        # mode — decode tokens are always plain text and the standard
        # 1-D positions sglang passed in are correct.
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
            rc_input = getattr(forward_batch, "request_cache_input", None)
            rc_pos = None
            if rc_input is not None:
                rc_pos = rc_input.get(HISTORY_INPUT_POSITIONS_KEY)
            if rc_pos is not None and rc_pos.shape[0] == input_ids.shape[0]:
                # rc_pos is (N, 3) int32 [t, h, w]; mRoPE expects [3, N].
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
        for i in range(len(self.layers)):
            with get_global_expert_distribution_recorder().with_current_layer(i):
                layer = self.layers[i]
                hidden_states, residual = layer(
                    positions, hidden_states, forward_batch, residual,
                )

        if not forward_batch.forward_mode.is_idle():
            hidden_states, _ = self.norm(hidden_states, residual)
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


class HunyuanImage3ForCausalLM(nn.Module):
    """HunyuanImage3 AR backbone for community sglang.

    Configurable via standard sglang server args:
    - ``--tp-size N`` / ``--ep-size N`` for tensor / expert parallelism
    - ``--quantization fp8/awq/gptq/...`` for weight quantisation
      (transparently consumed by all linear / MoE layers via QuantizationConfig)

    Implements the omni-flow ``forward`` / ``embedding_lookup`` contract
    (see deepseek_v2_omni_test.py for the reference pattern).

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
        patch_size = int(getattr(config, "patch_size", 2))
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
            wrote_count = 0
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
                    wrote_count += n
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
                    wrote_count += n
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
            "[HunyuanImage3 DiT] cond image splice: B=%d per_row_len=%d "
            "n_patches=%d cond_imgs=%d vit_lens=%s vae_lens=%s",
            B, per_row_len, n_patches, n_imgs,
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

        # Compute per-row layout. ``input_embeds`` is the cfg-batched
        # concatenation; total rows must divide cleanly by B.
        total_rows = int(input_embeds.shape[0])
        if total_rows % B != 0:
            raise RuntimeError(
                f"[hunyuan3 DiT] input_embeds rows={total_rows} not "
                f"divisible by batch={B}. Stage must size input_ids "
                "to the same per-row length for every cfg row."
            )
        per_row_len = total_rows // B
        if injected_per_row > per_row_len:
            raise RuntimeError(
                f"[hunyuan3 DiT] each cfg row has {per_row_len} input "
                f"tokens, but pre_forward needs to inject "
                f"{injected_per_row} ({meta_rows} meta + {n_patches} "
                "image) at its tail. Stage must size input_ids accordingly."
            )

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
        out_view = out.view(B, per_row_len, image_seq.shape[-1])

        input_ids = extra.get("_input_ids")
        img_token_id = getattr(self.config, "image_token_id", None)
        # Default = trailing-slot scatter (proven to produce a recognizable
        # face). Precise scatter via input_ids is *opt-in* through
        # OMNI_FLOW_HUNYUAN3_PRECISE_SCATTER=1 — semantically more correct
        # but currently produces double-face / vertical-stripe artifacts
        # whose root cause is unidentified (probably interacts with another
        # bug elsewhere in this stack, e.g. attention mask / RoPE).
        _enable_precise = os.environ.get("OMNI_FLOW_HUNYUAN3_PRECISE_SCATTER") == "1"
        used_precise_scatter = False
        img_starts: list[int] = []
        if (
            input_ids is not None and img_token_id is not None
            and _enable_precise
        ):
            ids_view = input_ids.view(B, per_row_len)
            # For each row, find the contiguous ``<img>`` block. Assume
            # exactly one block per row (chat template guarantees this
            # for gen_image mode). The ``<timestep>`` slot is the
            # position immediately before that block.
            scattered_ok = True
            for b in range(B):
                row_ids = ids_view[b]
                img_mask = (row_ids == img_token_id)
                idxs = img_mask.nonzero(as_tuple=False).flatten()
                if int(idxs.numel()) != n_patches:
                    # Layout doesn't match expected single contiguous block.
                    scattered_ok = False
                    break
                img_start = int(idxs[0].item())
                img_end = int(idxs[-1].item()) + 1  # exclusive
                if img_end - img_start != n_patches:
                    scattered_ok = False
                    break
                # Place 4096 image patches on the actual <img> slots.
                out_view[b, img_start:img_end, :] = image_seq[b].to(out.dtype)
                # Place meta tokens immediately before the <img> block.
                # For default config (timestep only) this writes into
                # the <timestep> slot. For meanflow / cfg_distilled we
                # also overwrite <img_ratio> / <img_size> with t_r /
                # guidance, which matches HF's
                # gen_timestep_scatter_index behaviour (each meta_row
                # corresponds to one of the special slots in reverse
                # order from <timestep> back).
                meta_start = img_start - meta_rows
                if meta_start < 0:
                    scattered_ok = False
                    break
                out_view[b, meta_start:img_start, :] = meta_b[b].to(out.dtype)
                img_starts.append(img_start)
            if scattered_ok:
                used_precise_scatter = True
                extra["_dit_img_starts"] = img_starts
        if not used_precise_scatter:
            # Default path: write meta + image_seq into the trailing
            # ``injected_per_row`` slots. The chat template puts a few
            # special tokens (<eoi> / </answer>) AFTER the <img> block,
            # so this slightly mis-targets them — but the model is
            # robust to it and produces visually correct images.
            # OMNI_FLOW_HUNYUAN3_PRECISE_SCATTER=1 enables exact <img>-
            # block targeting via input_ids, but currently produces
            # double-face / vertical-stripe artifacts whose root cause
            # remains unidentified. Default off until that's fixed.
            out_view[:, -injected_per_row:, :] = injected_b.to(out.dtype)
        # ``out`` and ``out_view`` share storage so the assign is
        # already reflected in ``out``.

        # Stash for post_forward.
        extra["_dit_meta_rows"] = meta_rows
        extra["_dit_n_patches"] = n_patches
        extra["_dit_per_row_len"] = per_row_len
        extra["_dit_batch_size"] = B
        extra["_dit_token_h"] = images.shape[-2] // self._dit_patch_size()
        extra["_dit_token_w"] = images.shape[-1] // self._dit_patch_size()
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
        per_row_len = int(extra.get("_dit_per_row_len", hidden_states.shape[0]))
        B = int(extra.get("_dit_batch_size", 1))
        timesteps = extra["timesteps"]
        if not isinstance(timesteps, torch.Tensor):
            timesteps = torch.as_tensor(timesteps, device=hidden_states.device)
        if timesteps.dim() == 0:
            timesteps = timesteps.unsqueeze(0)

        # Slice each cfg row's image-token block — prefer precise
        # ``img_start`` positions saved by ``_dit_pre_forward``; fall
        # back to trailing-slot heuristic for the smoke path.
        img_starts = extra.get("_dit_img_starts")
        view = hidden_states.view(B, per_row_len, hidden_states.shape[-1])
        if img_starts is not None and len(img_starts) == B:
            image_hidden = torch.stack([
                view[b, img_starts[b]:img_starts[b] + n_patches, :]
                for b in range(B)
            ], dim=0)  # (B, n_patches, hidden)
        elif B == 1:
            image_hidden = hidden_states[-n_patches:].unsqueeze(0)
        else:
            image_hidden = view[:, -n_patches:, :].contiguous()  # (B, n_patches, hidden)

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
        if not hasattr(self, "_cached_dit_patch_size"):
            self._cached_dit_patch_size = int(getattr(self.config, "patch_size", 2))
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

        * **AR-text** (default): ``input_embeds`` arrives multimodal-aware
          (omni-flow's vision Role substituted image_embeds at <img>
          positions); we just run the backbone + lm_head + logits
          processor — same as before this comment was added.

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
        
        
        omni-flow 多模态注入路径（与 deepseek_v2_omni_test 对齐）:
          - merge_input 把 vision 输出的 ``image_embeds`` 写入 history_info 的
            ``history_input_embs`` 字段（对应 image-run 的 placeholder 位置）。
          - sglang RequestCache.read_from_request_cache 把 history_input_embs
            拷贝到 ``forward_batch.request_cache_input["history_input_embs"]``。
          - 本 forward 在 prefill/extend 路径优先消费这条 emb 通道,而不是用
            ``embed_tokens(input_ids)``——后者会把 ``pad_token_id`` 广播
            填充得到的 input_ids（128006 等占位 token）当真 token 过 embed,
            模型看到 placeholder embedding 而非 image embedding,输出乱码。

        ``input_embeds`` 入参（sglang 上层可能直接传）优先级最高;否则取
        request_cache_input。decode 单 token 步 forward_batch.request_cache_input
        缺失或长度为 0 时回退 embed_tokens(input_ids)（decode token 无 image
        marker,无需注入）。
        """
        extra = getattr(forward_batch, "extra", None) or {}
        dit_mode = self._dit_enabled and (extra.get("images") is not None)

        # request_cache_input["history_input_embs"] is populated for the
        # LLM AR multimodal path (vision Role's image embeds get cached
        # into history_info, then sglang RequestCache reads them back
        # at extend time). DiT mode produces its own embedding via
        # ``embed_tokens(input_ids) → _inject_cond_image_embeds →
        # _dit_pre_forward``, so the AR-side cache is irrelevant and
        # MUST NOT be used as input_embeds.
        if input_embeds is None and not dit_mode:
            rc_input = getattr(forward_batch, "request_cache_input", None)
            if rc_input is not None:
                rc_embs = rc_input.get(HISTORY_INPUT_EMBS_KEY)
                if rc_embs is not None and rc_embs.shape[0] == input_ids.shape[0]:
                    input_embeds = rc_embs
        if input_embeds is None:
            input_embeds = self.model.embed_tokens(input_ids)

        if dit_mode:
            extra["_input_ids"] = input_ids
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
            per_row_len = int(extra.get("_dit_per_row_len", n_tokens))
            meta_rows = int(extra["_dit_meta_rows"])
            n_patches = int(extra["_dit_n_patches"])
            # Per-row mRoPE: when precise scatter located <img> start,
            # ``prompt_len`` is everything before the meta block (which
            # sits immediately before <img>). Otherwise fall back to
            # the trailing-slot assumption.
            img_starts = extra.get("_dit_img_starts")
            token_h = int(extra["_dit_token_h"])
            token_w = int(extra["_dit_token_w"])
            positions_rows = []
            for b in range(B):
                if img_starts is not None and len(img_starts) == B:
                    img_start_b = int(img_starts[b])
                    prompt_len_b = img_start_b - meta_rows
                else:
                    prompt_len_b = per_row_len - meta_rows - n_patches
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
                trailing_n = per_row_len - (prompt_len_b + meta_rows + n_patches)
                if trailing_n > 0:
                    last_pos = (prompt_len_b + meta_rows + n_patches)
                    tail = torch.arange(
                        last_pos, last_pos + trailing_n,
                        dtype=base.dtype, device=base.device,
                    )
                    tail3 = torch.stack([tail, tail, tail], dim=0)  # (3, trailing_n)
                    base = torch.cat([base, tail3], dim=1)
                positions_rows.append(base)
            positions = torch.cat(positions_rows, dim=1) if B > 1 else positions_rows[0]

            # Inter-round prefix reuse: the cached history occupies absolute
            # positions [0, pos_offset); the current extend row must keep its
            # absolute mRoPE anchors so causal attention against the resident
            # prefix lines up. The per-row builder above anchored at 0, so
            # shift the whole block by pos_offset. 0 (default / legacy /
            # intra-step OFF) leaves positions byte-identical.
            pos_offset = int(extra.get("pos_offset", 0) or 0)
            if pos_offset:
                positions = positions + pos_offset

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
          ``history_input_embs`` 缓存（下一轮 prefill 需要 emb 续接而不是 ids）
        - 把 next_token_ids 自己作为 ``history_input_hash_ids``（int64）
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

        # XXX 隐患（多轮场景）：把 ``embed_tokens(next_token_ids)`` 当作下一轮
        # prefill 续接用的 history_input_embs。对纯文本 token 来说，新生成的 token
        # 本身就是从 vocab 出来的，embed_tokens(next_token) 与"真实 prefill 时该
        # 位置的 emb"语义一致 → OK；但若 next_token 落在 image_token_id 上
        # （目前 i2t 任务模型不会主动产 image_token，所以暂时不会发生），下一轮
        # 续接时 history_input_embs 那行就是普通 word emb，而不是 vision 编码后的
        # image_embeds 行，多轮 KV recompute 会失去图像上下文。修法：在 sample
        # 里也走一次"image_token_id 位置注入 image_embeds"的逻辑（与
        # embedding_lookup 修法配套）。
        hidden_states = self.model.embed_tokens(next_token_ids)
        return next_token_ids, {
            HISTORY_INPUT_HASH_IDS_KEY: next_token_ids,
            HISTORY_INPUT_EMBS_KEY: hidden_states,
        }

    def embedding_lookup(self, input_ids_list, device, kwargs) -> torch.Tensor:
        """Flat embedding lookup over a list of (variable-length) input id lists.

        ``request_cache.embedding_lookup`` calls this with a python list of
        token-id lists and concatenates the result.  We preserve that
        contract.

        TP-safety: ``VocabParallelEmbedding.forward`` does an all-reduce
        internally when ``tp_size > 1``, so the returned tensor is always
        full ``[N, hidden_size]`` regardless of TP rank.
        """
        # 多模态注入（i2t 路径）：kwargs 里若含 ``image_embeds``（vision Role 的
        # siglip2+projector 输出，shape=(num_img_tokens, hidden)），按
        # ``input_ids == image_token_id`` 的 mask 把对应行覆盖掉，让下游
        # ``forward`` 拿到的 input_embeds 已经是多模态合并版。entry.py 在 prompt
        # 里塞 1024 个 ``<img>`` 占位 token (id=128006)，与 vision 输出的 1024 行
        # image_embeds 一一对应（siglip2 naflex max_num_patches=1024）。
        flat: List[int] = []
        for ids in input_ids_list:
            flat.extend(ids)
        ids_tensor = torch.tensor(flat, dtype=torch.int64, device=device)
        embs = self.model.embed_tokens(ids_tensor)

        image_embeds = (kwargs or {}).get("image_embeds") if kwargs else None
        if image_embeds is not None:
            mask = ids_tensor == self.image_token_id
            num_img_slots = int(mask.sum().item())
            if num_img_slots > 0:
                if not isinstance(image_embeds, torch.Tensor):
                    image_embeds = torch.as_tensor(image_embeds)
                image_embeds = image_embeds.to(device=device, dtype=embs.dtype)
                if image_embeds.shape[0] != num_img_slots:
                    logger.warning(
                        f"[embedding_lookup] image_embeds.shape[0]={image_embeds.shape[0]} "
                        f"!= num_img_slots={num_img_slots}; truncate/pad to fit"
                    )
                    n = min(image_embeds.shape[0], num_img_slots)
                    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)[:n]
                    embs[idx] = image_embeds[:n]
                else:
                    embs[mask] = image_embeds
        return embs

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


def build_hunyuan_image3_joint_full_mask(forward_batch, qo_indptr, bs, ctx):
    """Per-request extend custom_mask for HunyuanImage-3 ``joint_full``
    attention, or ``(None, None)`` when not applicable.

    Reads the per-token ``history_image_block_id`` side channel from
    ``forward_batch.request_cache_input`` (attached before the attention
    backend's ``init_forward_metadata`` runs). Tokens sharing a non-negative
    block id attend to each other bidirectionally; everything else stays
    causal. Layout matches the triton 2-stage extend kernel: per request a
    row-major ``(extend_len, seq_len)`` bool buffer (seq_len = prefix +
    extend), the extend columns at ``[prefix:seq_len]`` carrying
    ``causal | same_block``; prefix columns are left 0 and ignored by the
    kernel. ``mask_indptr`` is the cumulative ``extend_len * seq_len`` per
    request, mirroring the target-verify path.

    Registered on the omni_flow RequestCache (see bottom of this module); the
    triton backend dispatches here via the dynamic request_cache shim.
    """
    rc = getattr(forward_batch, "request_cache_input", None)
    if not rc:
        return None, None
    # This mask layout targets the 2-stage extend kernel (extend columns at
    # [prefix:seq_len], prefix columns skipped). The deterministic 1-stage
    # unified kernel uses a different full-sequence layout, so don't emit a
    # mask there — fall back to causal (HunyuanImage-3 understand does not run
    # deterministic mode).
    if ctx.enable_deterministic:
        return None, None
    block_ids = rc.get(HISTORY_IMAGE_BLOCK_ID_KEY)
    if block_ids is None:
        return None, None
    device = ctx.device
    block_ids = block_ids.reshape(-1)
    total_extend = int(qo_indptr[-1].item())
    # Only the fresh extend tokens carry a block id; bail out on any shape
    # mismatch rather than risk a misaligned mask.
    if block_ids.numel() != total_extend or total_extend == 0:
        return None, None
    block_ids = block_ids.to(device=device, dtype=torch.int64)
    if int((block_ids >= 0).sum().item()) == 0:
        return None, None

    seq_lens_cpu = forward_batch.seq_lens[:bs].tolist()
    ext_lens_cpu = forward_batch.extend_seq_lens[:bs].tolist()
    qo_cpu = qo_indptr[: bs + 1].tolist()

    mask_parts = []
    seq_mask_len = []
    for r in range(bs):
        E = int(ext_lens_cpu[r])
        L = int(seq_lens_cpu[r])
        if E <= 0 or L < E:
            # Degenerate / inconsistent request: emit an all-pass row so the
            # offsets stay aligned; kernel will fall back to its own masking
            # for this tile.
            mask_parts.append(
                torch.ones((max(E, 0) * max(L, 0),), dtype=torch.bool,
                           device=device)
            )
            seq_mask_len.append(max(E, 0) * max(L, 0))
            continue
        bid = block_ids[qo_cpu[r] : qo_cpu[r] + E]
        idx = torch.arange(E, device=device)
        causal = idx[:, None] >= idx[None, :]
        same_block = (bid[:, None] == bid[None, :]) & (bid[:, None] >= 0)
        patt = causal | same_block
        m = torch.zeros((E, L), dtype=torch.bool, device=device)
        m[:, L - E : L] = patt
        mask_parts.append(m.reshape(-1))
        seq_mask_len.append(E * L)

    custom_mask = torch.cat(mask_parts)
    if ctx.mask_indptr_buf is not None:
        mask_indptr = ctx.mask_indptr_buf
    else:
        mask_indptr = torch.zeros((bs + 1,), dtype=torch.int64, device=device)
    mask_indptr[0] = 0
    mask_indptr[1 : bs + 1] = torch.tensor(
        seq_mask_len, dtype=torch.int64, device=device
    ).cumsum(0)
    mask_indptr = mask_indptr[: bs + 1]
    return custom_mask, mask_indptr


# Register the HunyuanImage-3 joint_full mask builder on the omni_flow
# RequestCache at import time. Non-Hunyuan runs never import this module, so
# the registry stays empty and the triton backend keeps its default causal
# extend path.
try:
    from omni_flow.compute_flow.llm.request_cache import RequestCache as _RequestCache

    _RequestCache.register_extend_custom_mask_builder(
        "hunyuan_image3_joint_full", build_hunyuan_image3_joint_full_mask
    )
except Exception as _e:  # pragma: no cover - registration is best-effort
    logger.warning(
        "[HunyuanImage3] failed to register joint_full extend mask builder: %s",
        _e,
    )
