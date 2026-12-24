"""Fused static-KV CUDA-graphed residual code predictor for Qwen3-Omni Talker."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

try:
    import sgl_kernel
    import triton
    import triton.language as tl

    _HAS_FUSED_BACKENDS = hasattr(sgl_kernel, "fused_qk_norm_rope") and hasattr(
        sgl_kernel, "fused_add_rmsnorm"
    )
except Exception:  # pragma: no cover
    sgl_kernel = None
    triton = None
    tl = None
    _HAS_FUSED_BACKENDS = False


if _HAS_FUSED_BACKENDS:

    @triton.jit
    def _kv_store_and_gqa_attn_kernel(
        QKV,
        K_CACHE,
        V_CACHE,
        OUT,
        L,
        POS_START,
        stride_qkv_row,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_ob,
        stride_ol,
        stride_oh,
        scale,
        Q_SIZE: tl.constexpr,
        KV_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        MAX_T: tl.constexpr,
        GQA: tl.constexpr,
    ):
        """One program per (batch, kv_head): store new K/V slots and compute causal GQA."""
        pid = tl.program_id(0)
        b = pid // NUM_KV_HEADS
        kvh = pid % NUM_KV_HEADS
        d = tl.arange(0, HEAD_DIM)
        t = tl.arange(0, MAX_T)
        kc_base = K_CACHE + b * stride_kb + kvh * stride_kh
        vc_base = V_CACHE + b * stride_kb + kvh * stride_kh

        for l in range(0, L):
            row = b * L + l
            k_new = tl.load(QKV + row * stride_qkv_row + Q_SIZE + kvh * HEAD_DIM + d)
            v_new = tl.load(
                QKV + row * stride_qkv_row + Q_SIZE + KV_SIZE + kvh * HEAD_DIM + d
            )
            tl.store(kc_base + (POS_START + l) * stride_kt + d, k_new)
            tl.store(vc_base + (POS_START + l) * stride_kt + d, v_new)

        tl.debug_barrier()
        end = POS_START + L
        t_mask = t < end
        k_all = tl.load(
            kc_base + t[:, None] * stride_kt + d[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        v_all = tl.load(
            vc_base + t[:, None] * stride_kt + d[None, :],
            mask=t_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        for l in range(0, L):
            row = b * L + l
            lim = POS_START + l + 1
            lm = t < lim
            for g in tl.static_range(GQA):
                qh = kvh * GQA + g
                q = tl.load(QKV + row * stride_qkv_row + qh * HEAD_DIM + d).to(
                    tl.float32
                )
                scores = tl.sum(k_all * q[None, :], axis=1) * scale
                scores = tl.where(lm, scores, float("-inf"))
                m = tl.max(scores, axis=0)
                w = tl.exp(scores - m)
                w = tl.where(lm, w, 0.0)
                w = w / tl.sum(w, axis=0)
                out = tl.sum(v_all * w[:, None], axis=0)
                tl.store(
                    OUT + b * stride_ob + l * stride_ol + qh * stride_oh + d,
                    out.to(tl.bfloat16),
                )


    @triton.jit
    def _kv_store_and_gqa_attn_dot_kernel(
        QKV,
        K_CACHE,
        V_CACHE,
        OUT,
        POS_START,
        stride_qkv_row,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_ob,
        stride_oh,
        scale,
        Q_SIZE: tl.constexpr,
        KV_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        MAX_T: tl.constexpr,
        GQA: tl.constexpr,
    ):
        """Tensor-core L=1 KV store + causal GQA (MAX_T=16, 2.8x faster than scalar sum)."""
        pid = tl.program_id(0)
        b = pid // NUM_KV_HEADS
        kvh = pid % NUM_KV_HEADS
        d = tl.arange(0, HEAD_DIM)
        t = tl.arange(0, MAX_T)
        m_idx = tl.arange(0, 16)
        kc_base = K_CACHE + b * stride_kb + kvh * stride_kh
        vc_base = V_CACHE + b * stride_kb + kvh * stride_kh

        k_new = tl.load(QKV + b * stride_qkv_row + Q_SIZE + kvh * HEAD_DIM + d)
        v_new = tl.load(
            QKV + b * stride_qkv_row + Q_SIZE + KV_SIZE + kvh * HEAD_DIM + d
        )
        tl.store(kc_base + POS_START * stride_kt + d, k_new)
        tl.store(vc_base + POS_START * stride_kt + d, v_new)
        tl.debug_barrier()

        end = POS_START + 1
        t_mask = t < end
        prev_mask = t < POS_START
        is_new = t == POS_START
        k_prev = tl.load(
            kc_base + t[:, None] * stride_kt + d[None, :],
            mask=prev_mask[:, None],
            other=0.0,
        )
        v_prev = tl.load(
            vc_base + t[:, None] * stride_kt + d[None, :],
            mask=prev_mask[:, None],
            other=0.0,
        )
        k_all = tl.where(is_new[:, None], k_new[None, :], k_prev)
        v_all = tl.where(is_new[:, None], v_new[None, :], v_prev)
        q_mask = m_idx < GQA
        q_all = tl.load(
            QKV
            + b * stride_qkv_row
            + (kvh * GQA + m_idx[:, None]) * HEAD_DIM
            + d[None, :],
            mask=q_mask[:, None],
            other=0.0,
        )
        scores = tl.dot(q_all, tl.trans(k_all)) * scale
        scores = tl.where(t_mask[None, :], scores, float("-inf"))
        m_max = tl.max(scores, axis=1)
        w = tl.exp(scores - m_max[:, None])
        w = tl.where(t_mask[None, :], w, 0.0)
        w = w / tl.sum(w, axis=1)[:, None]
        out = tl.dot(w, v_all.to(tl.float32), input_precision="ieee").to(tl.bfloat16)
        tl.store(
            OUT
            + b * stride_ob
            + (kvh * GQA + m_idx[:, None]) * stride_oh
            + d[None, :],
            out,
            mask=q_mask[:, None],
        )

    @triton.jit
    def _fused_argmax_embed_accum_kernel(
        LOGITS,
        EMB_W,
        CODE_OUT,
        EMB_OUT,
        FB_ACCUM,
        B,
        stride_l_row,
        stride_e_row,
        stride_out_row,
        stride_fb_row,
        stride_code_row,
        V: tl.constexpr,
        H: tl.constexpr,
    ):
        """Fused greedy codebook argmax + embedding lookup + fp32 feedback accumulation."""
        b = tl.program_id(0)
        if b >= B:
            return
        v = tl.arange(0, V)
        row_logits = tl.load(LOGITS + b * stride_l_row + v).to(tl.float32)
        best_idx = tl.argmax(row_logits, axis=0)
        tl.store(CODE_OUT + b * stride_code_row, best_idx.to(tl.int64))
        h = tl.arange(0, H)
        emb = tl.load(EMB_W + best_idx * stride_e_row + h)
        tl.store(EMB_OUT + b * stride_out_row + h, emb)
        fb = tl.load(FB_ACCUM + b * stride_fb_row + h)
        tl.store(FB_ACCUM + b * stride_fb_row + h, fb + emb.to(tl.float32))


@dataclass
class _CapturedBucket:
    bucket_size: int
    graph: Any
    first_codes: torch.Tensor
    talker_hidden: torch.Tensor
    residual_out: torch.Tensor
    feedback_out: torch.Tensor
    keepalive: tuple[torch.Tensor, ...]


class FastCodePredictor:
    """Packed-weight, static-KV, bucket-padded CUDA-graphed Qwen3-Omni code predictor."""

    def __init__(
        self,
        hf_code_predictor,
        embed0_weight: torch.Tensor,
        *,
        num_codebooks: int,
        top_k: int = 50,
        top_p: float = 0.8,
        greedy: bool | None = None,
    ) -> None:
        cfg = hf_code_predictor.config
        self.device = embed0_weight.device
        self.dtype = embed0_weight.dtype
        self.num_layers = int(len(hf_code_predictor.model.layers))
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.gqa = self.num_heads // self.num_kv_heads
        self.head_dim = int(cfg.head_dim)
        self.hidden_size = int(cfg.hidden_size)
        self.intermediate_size = int(cfg.intermediate_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.eps = float(cfg.rms_norm_eps)
        rope_params = getattr(cfg, "rope_parameters", None) or {}
        self.rope_theta = float(
            rope_params.get("rope_theta", getattr(cfg, "rope_theta", 1000000.0))
        )
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.num_codebooks = int(num_codebooks)
        self.max_seq = self.num_codebooks + 1
        self.max_t = 1 << (self.max_seq - 1).bit_length()
        self.top_k = int(top_k)
        self.top_p = float(top_p)
        if greedy is None:
            default_greedy = not bool(getattr(cfg, "do_sample", False))
            env_val = os.environ.get("OMNI_FLOW_CODE_PREDICTOR_GREEDY")
            greedy = default_greedy if env_val is None else (env_val == "1")
        self.greedy = bool(greedy)
        self.embed0_w = embed0_weight.detach()

        self.qkv_w: list[torch.Tensor] = []
        self.o_w: list[torch.Tensor] = []
        self.q_norm_w: list[torch.Tensor] = []
        self.k_norm_w: list[torch.Tensor] = []
        self.in_norm_w: list[torch.Tensor] = []
        self.post_norm_w: list[torch.Tensor] = []
        self.gate_up_w: list[torch.Tensor] = []
        self.down_w: list[torch.Tensor] = []
        for layer in hf_code_predictor.model.layers:
            self.qkv_w.append(
                torch.cat(
                    (
                        layer.self_attn.q_proj.weight.detach(),
                        layer.self_attn.k_proj.weight.detach(),
                        layer.self_attn.v_proj.weight.detach(),
                    ),
                    dim=0,
                ).contiguous()
            )
            self.o_w.append(layer.self_attn.o_proj.weight.detach().contiguous())
            self.q_norm_w.append(layer.self_attn.q_norm.weight.detach().contiguous())
            self.k_norm_w.append(layer.self_attn.k_norm.weight.detach().contiguous())
            self.in_norm_w.append(layer.input_layernorm.weight.detach().contiguous())
            self.post_norm_w.append(
                layer.post_attention_layernorm.weight.detach().contiguous()
            )
            self.gate_up_w.append(
                torch.cat(
                    (
                        layer.mlp.gate_proj.weight.detach(),
                        layer.mlp.up_proj.weight.detach(),
                    ),
                    dim=0,
                ).contiguous()
            )
            self.down_w.append(layer.mlp.down_proj.weight.detach().contiguous())
        self.final_norm_w = hf_code_predictor.model.norm.weight.detach().contiguous()
        self.embs = [
            emb.weight.detach().contiguous()
            for emb in hf_code_predictor.get_input_embeddings()
        ]
        self.heads = [
            head.weight.detach().contiguous() for head in hf_code_predictor.lm_head
        ]
        self._buckets: dict[int, _CapturedBucket] = {}
        self._bucket_sizes: tuple[int, ...] = ()

    @classmethod
    def is_supported(cls, hf_code_predictor, embed0_weight: torch.Tensor) -> bool:
        if not _HAS_FUSED_BACKENDS or not embed0_weight.is_cuda:
            return False
        if embed0_weight.dtype != torch.bfloat16:
            return False
        cfg = getattr(hf_code_predictor, "config", None)
        if cfg is None:
            return False
        head_dim = int(getattr(cfg, "head_dim", 0))
        num_heads = int(getattr(cfg, "num_attention_heads", 0))
        num_kv_heads = int(getattr(cfg, "num_key_value_heads", 0))
        return (
            head_dim > 0
            and (head_dim & (head_dim - 1)) == 0
            and num_kv_heads > 0
            and num_heads % num_kv_heads == 0
        )

    def _sample_step(self, logits: torch.Tensor) -> torch.Tensor:
        if self.greedy:
            return torch.argmax(logits, dim=-1).to(torch.long)
        scores = logits.float()
        width = min(self.top_k, int(scores.shape[-1]))
        if 0 < width < scores.shape[-1]:
            vals, idx = torch.topk(scores, width, dim=-1, sorted=True)
        else:
            vals, idx = torch.sort(scores, descending=True, dim=-1)
        probs = torch.softmax(vals, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove = cumulative - probs >= self.top_p
        remove[..., 0] = False
        vals = vals.masked_fill(remove, -torch.inf)
        sampled_rank = torch.multinomial(torch.softmax(vals, dim=-1), num_samples=1)
        return idx.gather(-1, sampled_rank).squeeze(-1).to(torch.long)

    def _forward_eager_static(
        self,
        first_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos_pair: torch.Tensor,
        pos_single: list[torch.Tensor],
        obuf2: torch.Tensor,
        obuf1: torch.Tensor,
        abuf2: torch.Tensor,
        abuf1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = int(first_codes.shape[0])
        first_embed = F.embedding(first_codes[:, 0], self.embed0_w)
        feedback_parts = [first_embed]
        x = torch.stack((talker_hidden[:, 0], first_embed), dim=1)
        residual_rows: list[torch.Tensor] = []

        def run_layers(h: torch.Tensor, pos_start: int, seq_len: int) -> torch.Tensor:
            bl = batch_size * seq_len
            flat = h.reshape(bl, self.hidden_size)
            residual = flat.clone()
            normed = sgl_kernel.rmsnorm(flat, self.in_norm_w[0], self.eps)
            pids = pos_pair if seq_len == 2 else pos_single[pos_start]
            obuf = obuf2 if seq_len == 2 else obuf1
            abuf = abuf2 if seq_len == 2 else abuf1
            for layer_idx in range(self.num_layers):
                qkv = F.linear(normed, self.qkv_w[layer_idx])
                sgl_kernel.fused_qk_norm_rope(
                    qkv,
                    self.num_heads,
                    self.num_kv_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    self.eps,
                    self.q_norm_w[layer_idx],
                    self.k_norm_w[layer_idx],
                    self.rope_theta,
                    True,
                    pids,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                )
                kc = k_cache[layer_idx]
                vc = v_cache[layer_idx]
                if seq_len == 1 and self.gqa <= 16 and self.num_codebooks <= 16:
                    obuf_3d = obuf.view(batch_size, self.num_heads, self.head_dim)
                    _kv_store_and_gqa_attn_dot_kernel[(batch_size * self.num_kv_heads,)](
                        qkv,
                        kc,
                        vc,
                        obuf_3d,
                        pos_start,
                        qkv.stride(0),
                        kc.stride(0),
                        kc.stride(1),
                        kc.stride(2),
                        obuf_3d.stride(0),
                        obuf_3d.stride(1),
                        self.scale,
                        Q_SIZE=self.q_size,
                        KV_SIZE=self.kv_size,
                        HEAD_DIM=self.head_dim,
                        NUM_KV_HEADS=self.num_kv_heads,
                        MAX_T=16,
                        GQA=self.gqa,
                        num_warps=2,
                    )
                else:
                    _kv_store_and_gqa_attn_kernel[(batch_size * self.num_kv_heads,)](
                        qkv,
                        kc,
                        vc,
                        obuf,
                        seq_len,
                        pos_start,
                        qkv.stride(0),
                        kc.stride(0),
                        kc.stride(1),
                        kc.stride(2),
                        obuf.stride(0),
                        obuf.stride(1),
                        obuf.stride(2),
                        self.scale,
                        Q_SIZE=self.q_size,
                        KV_SIZE=self.kv_size,
                        HEAD_DIM=self.head_dim,
                        NUM_KV_HEADS=self.num_kv_heads,
                        MAX_T=self.max_t,
                        GQA=self.gqa,
                    )
                attn_out = F.linear(obuf.view(bl, self.q_size), self.o_w[layer_idx])
                sgl_kernel.fused_add_rmsnorm(
                    attn_out, residual, self.post_norm_w[layer_idx], self.eps
                )
                gu = F.linear(attn_out, self.gate_up_w[layer_idx])
                sgl_kernel.silu_and_mul(gu, abuf)
                mlp_out = F.linear(abuf, self.down_w[layer_idx])
                next_norm = (
                    self.in_norm_w[layer_idx + 1]
                    if layer_idx + 1 < self.num_layers
                    else self.final_norm_w
                )
                sgl_kernel.fused_add_rmsnorm(mlp_out, residual, next_norm, self.eps)
                normed = mlp_out
            return normed.view(batch_size, seq_len, self.hidden_size)

        h = run_layers(x, 0, 2)
        last_h = h[:, 1, :]
        num_residual = self.num_codebooks - 1
        head_vocab = int(self.heads[0].shape[0]) if self.heads else 0
        use_fused_step = (
            self.greedy
            and _HAS_FUSED_BACKENDS
            and head_vocab > 0
            and (head_vocab & (head_vocab - 1)) == 0
            and (self.hidden_size & (self.hidden_size - 1)) == 0
        )
        if use_fused_step:
            res_out = torch.empty(
                (batch_size, num_residual), dtype=torch.long, device=first_codes.device
            )
            fb_accum = first_embed.float()
            next_emb_buf = torch.empty(
                (batch_size, self.hidden_size), dtype=self.dtype, device=first_codes.device
            )
            for step in range(num_residual):
                logits = F.linear(last_h, self.heads[step])
                code_col = res_out[:, step]
                _fused_argmax_embed_accum_kernel[(batch_size,)](
                    logits,
                    self.embs[step],
                    code_col,
                    next_emb_buf,
                    fb_accum,
                    batch_size,
                    logits.stride(0),
                    self.embs[step].stride(0),
                    next_emb_buf.stride(0),
                    fb_accum.stride(0),
                    code_col.stride(0),
                    V=head_vocab,
                    H=self.hidden_size,
                    num_warps=4,
                )
                if step + 1 < num_residual:
                    last_h = run_layers(next_emb_buf.unsqueeze(1), step + 2, 1)[:, 0, :]
            return res_out, fb_accum.to(self.dtype)

        for step in range(num_residual):
            logits = F.linear(last_h, self.heads[step])
            next_code = self._sample_step(logits)
            residual_rows.append(next_code)
            next_embed = F.embedding(next_code, self.embs[step])
            feedback_parts.append(next_embed)
            if step + 1 < num_residual:
                last_h = run_layers(next_embed.unsqueeze(1), step + 2, 1)[:, 0, :]

        feedback = torch.stack(feedback_parts, dim=1).sum(dim=1, dtype=torch.float32).to(self.dtype)
        return torch.stack(residual_rows, dim=1), feedback

    def _capture_bucket(self, bucket_size: int) -> _CapturedBucket:
        dev = self.device
        with torch.inference_mode(False), torch.no_grad():
            s_fc = torch.zeros((bucket_size, 1), dtype=torch.long, device=dev)
            s_th = torch.zeros(
                (bucket_size, 1, self.hidden_size), dtype=self.dtype, device=dev
            )
            k_cache = torch.zeros(
                (
                    self.num_layers,
                    bucket_size,
                    self.num_kv_heads,
                    self.max_seq,
                    self.head_dim,
                ),
                dtype=self.dtype,
                device=dev,
            )
            v_cache = torch.zeros_like(k_cache)
            pos_pair = torch.tensor([0, 1] * bucket_size, dtype=torch.int32, device=dev)
            pos_single = [
                torch.full((bucket_size,), pos, dtype=torch.int32, device=dev)
                for pos in range(self.max_seq)
            ]
            obuf2 = torch.empty(
                (bucket_size, 2, self.num_heads, self.head_dim),
                dtype=self.dtype,
                device=dev,
            )
            obuf1 = torch.empty(
                (bucket_size, 1, self.num_heads, self.head_dim),
                dtype=self.dtype,
                device=dev,
            )
            abuf2 = torch.empty(
                (bucket_size * 2, self.intermediate_size), dtype=self.dtype, device=dev
            )
            abuf1 = torch.empty(
                (bucket_size, self.intermediate_size), dtype=self.dtype, device=dev
            )

            from omni_flow.compute_flow.utils.cuda_graph import capture_device_graph

            graph, (res_out, fb_out) = capture_device_graph(
                dev,
                lambda: self._forward_eager_static(
                    s_fc,
                    s_th,
                    k_cache,
                    v_cache,
                    pos_pair,
                    pos_single,
                    obuf2,
                    obuf1,
                    abuf2,
                    abuf1,
                ),
                warmup_steps=2,
                fork_rng=True,
            )
        logger.info(
            "captured FastCodePredictor CUDA Graph bucket_size=%d greedy=%s",
            bucket_size,
            self.greedy,
        )
        return _CapturedBucket(
            bucket_size=bucket_size,
            graph=graph,
            first_codes=s_fc,
            talker_hidden=s_th,
            residual_out=res_out,
            feedback_out=fb_out,
            keepalive=(
                k_cache,
                v_cache,
                pos_pair,
                *pos_single,
                obuf2,
                obuf1,
                abuf2,
                abuf1,
            ),
        )

    def precapture(self, batch_sizes: Sequence[int]) -> None:
        sizes = tuple(sorted({int(bs) for bs in batch_sizes if int(bs) > 0}))
        if not sizes:
            return
        self._bucket_sizes = sizes
        for bs in sizes:
            if bs not in self._buckets:
                self._buckets[bs] = self._capture_bucket(bs)

    def _select_bucket(self, batch_size: int, candidate_buckets: Sequence[int]) -> int | None:
        buckets = self._bucket_sizes or tuple(
            sorted({int(bs) for bs in candidate_buckets if int(bs) > 0})
        )
        if not buckets:
            buckets = (1, 2, 4, 8, 12, 16, 24, 32)
        for bucket in buckets:
            if bucket >= batch_size:
                return bucket
        return None

    def forward(
        self,
        first_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        *,
        candidate_buckets: Sequence[int] = (),
        use_graph: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if first_codes.ndim == 1:
            first_codes = first_codes.unsqueeze(1)
        if talker_hidden.ndim == 2:
            talker_hidden = talker_hidden.unsqueeze(1)
        batch_size = int(first_codes.shape[0])
        from omni_flow.compute_flow.utils.device import is_current_stream_capturing

        if use_graph and not is_current_stream_capturing(first_codes.device):
            bucket_size = self._select_bucket(batch_size, candidate_buckets)
            if bucket_size is not None:
                captured = self._buckets.get(bucket_size)
                if captured is None:
                    captured = self._capture_bucket(bucket_size)
                    self._buckets[bucket_size] = captured
                captured.first_codes[:batch_size].copy_(first_codes)
                captured.talker_hidden[:batch_size].copy_(talker_hidden)
                if batch_size < bucket_size:
                    captured.first_codes[batch_size:].zero_()
                    captured.talker_hidden[batch_size:].zero_()
                captured.graph.replay()
                return (
                    captured.residual_out[:batch_size].clone(),
                    captured.feedback_out[:batch_size].clone(),
                )
        # Eager fallback (e.g., batch_size > max bucket or during outer capture)
        dev = self.device
        k_cache = torch.zeros(
            (self.num_layers, batch_size, self.num_kv_heads, self.max_seq, self.head_dim),
            dtype=self.dtype,
            device=dev,
        )
        v_cache = torch.zeros_like(k_cache)
        pos_pair = torch.tensor([0, 1] * batch_size, dtype=torch.int32, device=dev)
        pos_single = [
            torch.full((batch_size,), pos, dtype=torch.int32, device=dev)
            for pos in range(self.max_seq)
        ]
        obuf2 = torch.empty(
            (batch_size, 2, self.num_heads, self.head_dim), dtype=self.dtype, device=dev
        )
        obuf1 = torch.empty(
            (batch_size, 1, self.num_heads, self.head_dim), dtype=self.dtype, device=dev
        )
        abuf2 = torch.empty(
            (batch_size * 2, self.intermediate_size), dtype=self.dtype, device=dev
        )
        abuf1 = torch.empty(
            (batch_size, self.intermediate_size), dtype=self.dtype, device=dev
        )
        return self._forward_eager_static(
            first_codes,
            talker_hidden,
            k_cache,
            v_cache,
            pos_pair,
            pos_single,
            obuf2,
            obuf1,
            abuf2,
            abuf1,
        )


def hash_audio_code_rows_fast(
    semantic_ids: torch.Tensor, audio_codes: torch.Tensor
) -> torch.Tensor:
    from omni_flow.compute_flow.llm.tts.modeling import hash_audio_code_rows

    return hash_audio_code_rows(semantic_ids, audio_codes)
