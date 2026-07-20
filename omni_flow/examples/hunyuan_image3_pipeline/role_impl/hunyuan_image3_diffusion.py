# SPDX-License-Identifier: Apache-2.0
"""HunyuanImage-3 diffusion backend (LLM-backbone path).

:class:`DiffusionSglangBackend` already owns the generic LLM-backbone
machinery (embedded sglang.srt ModelRunner, scheduler-only pipeline,
``generate_image`` entry, ``_attach_extra_request_data``). The only
model-specific piece is the denoising stage trio, whose embedded-DiT
forward is HunyuanImage-3-specific. This subclass plugs that trio in
via :meth:`_build_backbone_stages`.

Activate by giving the diffusion role an ``llm_backbone_params`` config
block (or ``use_llm_backbone: true``); ``model_class`` should point at
``HunyuanImage3ForCausalLM``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch

from omni_flow.compute_flow.diffusion.sglang_backend import DiffusionSglangBackend


class HunyuanImage3DiffusionBackend(DiffusionSglangBackend):
    """DiffusionSglangBackend specialised with the HunyuanImage-3 stages."""

    def _build_backbone_stages(self, scheduler) -> List[Tuple[str, Any]]:
        # Deferred import: building PipelineStage subclasses pulls
        # sglang.multimodal_gen.runtime into the import graph, which
        # deadlocks when launch.py resolves role_classes in parallel
        # threads. The stage module exposes a lazy factory for this.
        from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_diffusion_stage import (  # noqa: E501
            get_hunyuan_diffusion_stage_classes,
        )

        (
            TimestepStage,
            LatentStage,
            DenoisingStage,
        ) = get_hunyuan_diffusion_stage_classes()
        return [
            ("timestep_preparation_stage", TimestepStage(scheduler=scheduler)),
            ("latent_preparation_stage", LatentStage(scheduler=scheduler)),
            ("denoising_stage", DenoisingStage(scheduler=scheduler)),
        ]

    def _collect_backbone_request_extras(
        self, norm: Dict[str, Any], ids_raw, ext_kwargs: Dict[str, Any]
    ) -> None:
        # ── Cond image tensors (e2e TI2I path) ────────────────────────
        # Entry collects cond image data from message_list (user uploads
        # + assistant历史生图回流), runs them through vision Role
        # (ViT/projector → image_embeds, one Tensor per cond image) and
        # decoder Role (encode, VAE + patch_embed → vae_latents already
        # in LLM hidden_size, one Tensor per cond image). framework
        # per-frame fan-out keeps per-image boundaries → both streams
        # arrive here as ``List[Tensor]`` with one element per image.
        # The denoise stage forwards them on every step into
        # ``HunyuanImage3ForCausalLM.forward``'s extras dict, where DiT
        # mode iterates the list to splice each image onto its ``<img>``
        # placeholder rows. Per-image token count = ``T.shape[0]`` —
        # no separate length-list field needed.
        #
        # All fields are optional — when absent the model runs the
        # legacy text-only T2I path.
        #
        # ``text_emb`` (e2e graph path): pre-computed input_embeds from
        # llm.get_embedding (with vision-substituted image_embeds at
        # cond-image <img> rows). Threaded through req.extra
        # ["input_embeds"] and shipped via the IPC ForwardSpec
        # ``input_embeds_meta`` field (C4) so the worker bypasses
        # ``model.embed_tokens(input_ids)``.
        for k in (
            "image_embeds",       # List[Tensor[N_vit_i, hidden]] — one per image
            "vae_latents",        # List[Tensor[N_patches_i, hidden]] — one per image
                                  # (post-patch_embed; decoder Role projects)
            "prompt_embs",           # torch.Tensor[N_prompt_tokens, hidden]
        ):
            if k in norm and norm[k] is not None:
                ext_kwargs[k] = norm[k]
        # 外部图字段 ``prompt_embs``（llm.embedding_lookup 输出，含 vision 替换后
        # 的 image_embeds）→ 内部 ext_kwargs["prompt_embs"]（base ``_attach_extra_request_data``
        # CFG=2 e2e path: cat uncond prompt_embs onto cond prompt_embs so the
        # downstream stage sees a single (2N, hidden) tensor matching the
        # 2-row input_ids_concat. ``prompt_uncond_embs`` arrives as a
        # parallel tensor next to ``prompt_embs`` (cond) — graph-side
        # llm.get_embedding ran the lookup twice with name_map_pairs.
        uncond_emb = norm.get("prompt_uncond_embs")
        cond_emb = ext_kwargs.get("prompt_embs")
        if (isinstance(uncond_emb, torch.Tensor)
                and isinstance(cond_emb, torch.Tensor)
                and len(ids_raw) == 2):
            if uncond_emb.device != cond_emb.device:
                uncond_emb = uncond_emb.to(device=cond_emb.device, non_blocking=True)
            if uncond_emb.dtype != cond_emb.dtype:
                uncond_emb = uncond_emb.to(dtype=cond_emb.dtype)
            ext_kwargs["prompt_embs"] = torch.cat([cond_emb, uncond_emb], dim=0)
