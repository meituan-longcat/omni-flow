# SPDX-License-Identifier: Apache-2.0
"""SGLang-native OpenVLA-OFT decoder with continuous proprio overlay."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Optional

import torch
from torch import nn

from omni_flow.compute_flow.utils.modeling import (
    load_module_from_torch_checkpoint,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from .sglang_model import OpenVLAForCausalLM


ZERO_TOKEN_MASK_KEY = "openvla_zero_token_mask"
PROPRIO_ROWS_KEY = "openvla_proprio_rows"
PROPRIO_MASK_KEY = "openvla_proprio_mask"
ATTENTION_BLOCK_IDS_KEY = "openvla_oft_attention_block_ids"


class _ProprioProjector(nn.Module):
    def __init__(self, hidden_size: int, proprio_dim: int = 8) -> None:
        super().__init__()
        self.fc1 = nn.Linear(proprio_dim, hidden_size, bias=True)
        self.fc2 = nn.Linear(hidden_size, hidden_size, bias=True)
        self.act_fn1 = nn.GELU()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act_fn1(self.fc1(value)))


class OpenVLAOFTForCausalLM(OpenVLAForCausalLM):
    """OpenVLA Llama plus the OFT checkpoint's proprio input projection."""

    def __init__(
        self,
        config: Any,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.proprio_projector = _ProprioProjector(int(self.config.hidden_size))
        checkpoint = os.environ.get("OMNI_FLOW_OPENVLA_OFT_PROPRIO_PROJECTOR")
        if not checkpoint:
            raise RuntimeError(
                "OpenVLA-OFT requires OMNI_FLOW_OPENVLA_OFT_PROPRIO_PROJECTOR"
            )
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        load_module_from_torch_checkpoint(
            self.proprio_projector,
            path,
            prefix="module.",
            strict=True,
        )

    def _init_model_forward_input_buffers(self):
        values = super()._init_model_forward_input_buffers()
        values.update(
            {
                ZERO_TOKEN_MASK_KEY: (1, torch.bool),
                PROPRIO_ROWS_KEY: (8, torch.float32),
                PROPRIO_MASK_KEY: (1, torch.bool),
                ATTENTION_BLOCK_IDS_KEY: (1, torch.int64),
            }
        )
        return values

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        get_embedding: bool = False,
        **kwargs,
    ):
        if input_embeds is None:
            hidden = self.language_model.model.embed_tokens(input_ids)
            cache = getattr(forward_batch, "request_cache_input", None) or {}
            zero_mask = cache.get(ZERO_TOKEN_MASK_KEY)
            if zero_mask is not None:
                hidden = hidden.masked_fill(
                    zero_mask.to(device=hidden.device, dtype=torch.bool).view(-1, 1),
                    0,
                )
            hidden = self.merge_request_cache_embeddings(hidden, forward_batch)
            rows = cache.get(PROPRIO_ROWS_KEY)
            mask = cache.get(PROPRIO_MASK_KEY)
            if rows is not None and mask is not None:
                mask = mask.to(device=hidden.device, dtype=torch.bool).view(-1, 1)
                projected = self.proprio_projector(
                    rows.to(
                        device=hidden.device,
                        dtype=self.proprio_projector.fc1.weight.dtype,
                    )
                ).to(dtype=hidden.dtype)
                hidden = torch.where(mask, projected, hidden)
            input_embeds = hidden
        return self.language_model(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            get_embedding=get_embedding,
            **kwargs,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        return super().load_weights(weights)


EntryClass = [OpenVLAOFTForCausalLM]


def build_openvla_oft_bidirectional_mask(forward_batch, qo_indptr, bs, ctx):
    """Build the OFT checkpoint's full, non-causal prefill mask.

    The official OFT Transformers fork disables Llama's causal mask for the
    complete multimodal sequence, not only for the 56 action placeholders.
    The checkpoint was trained with that behavior.  Keep the compact marker
    in RequestCache and materialize the backend mask only at execution time,
    following the same Compute Flow hook used by Hunyuan's block attention.
    """

    cache = getattr(forward_batch, "request_cache_input", None) or {}
    markers = cache.get(ATTENTION_BLOCK_IDS_KEY)
    if markers is None:
        return None, None
    if ctx.enable_deterministic:
        raise RuntimeError(
            "OpenVLA-OFT bidirectional attention does not support "
            "deterministic extend"
        )
    total_extend = int(qo_indptr[-1].item())
    markers = markers.reshape(-1)
    if markers.numel() != total_extend or total_extend == 0:
        raise RuntimeError(
            "OpenVLA-OFT attention metadata/input length mismatch: "
            f"{markers.numel()} != {total_extend}"
        )
    seq_lens = forward_batch.seq_lens[:bs].tolist()
    extend_lens = forward_batch.extend_seq_lens[:bs].tolist()
    parts: list[torch.Tensor] = []
    lengths: list[int] = []
    for row in range(bs):
        extend_len = int(extend_lens[row])
        seq_len = int(seq_lens[row])
        if extend_len <= 0 or seq_len != extend_len:
            # Native radix reuse is disabled for OFT, so every request must
            # execute as one complete prefill.  A prefix here would silently
            # violate the reference's bidirectional computation.
            raise RuntimeError(
                "OpenVLA-OFT requires a full prefill: "
                f"row={row} extend={extend_len} sequence={seq_len}"
            )
        parts.append(
            torch.ones(
                extend_len * seq_len, dtype=torch.bool, device=ctx.device
            )
        )
        lengths.append(extend_len * seq_len)
    mask = torch.cat(parts)
    indptr = (
        ctx.mask_indptr_buf
        if ctx.mask_indptr_buf is not None
        else torch.zeros(bs + 1, dtype=torch.int64, device=ctx.device)
    )
    indptr[0] = 0
    indptr[1 : bs + 1] = torch.tensor(
        lengths, dtype=torch.int64, device=ctx.device
    ).cumsum(0)
    return mask, indptr[: bs + 1]


from omni_flow.compute_flow.llm.request_cache import RequestCache as _RequestCache

_RequestCache.register_extend_custom_mask_builder(
    "openvla_oft_bidirectional", build_openvla_oft_bidirectional_mask
)

__all__ = [
    "ATTENTION_BLOCK_IDS_KEY",
    "OpenVLAOFTForCausalLM",
    "PROPRIO_MASK_KEY",
    "PROPRIO_ROWS_KEY",
    "ZERO_TOKEN_MASK_KEY",
    "build_openvla_oft_bidirectional_mask",
]
