# SPDX-License-Identifier: Apache-2.0
"""HunyuanImage-3 pipeline stages (LLM-backbone path).

Three stages, all bypass sglang's default counterparts because the
default ones are tightly coupled to ``server_args.pipeline_config`` /
``prompt_embeds`` / a diffusers-style on-disk layout. HunyuanImage-3
ships as a single HuggingFace transformers repo with the DiT embedded
inside the LLM weights — none of those defaults apply.

Stages:

  * :class:`HunyuanImage3TimestepPreparationStage` — calls
    ``scheduler.set_timesteps(N)`` and writes
    ``req.timesteps`` / ``req.num_inference_steps``.

  * :class:`HunyuanImage3LatentPreparationStage` — fabricates
    ``req.latents`` as Gaussian noise of shape ``(B, C, H/f, W/f)``.

  * :class:`HunyuanImage3DenoisingStage` — for-loop over
    ``req.timesteps`` calling
    :meth:`SrtModelRunnerBackbone.forward` once per step.

All three pull cross-stage handles (``llm_backbone`` / ``input_ids``)
out of ``req.extra`` — the diffusion backend populates that dict.

Heavy sglang.multimodal_gen.runtime imports are deferred to avoid
multi-threaded import deadlock when launch.py loads role_class in
parallel.
"""
from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING

import torch
from diffusers.utils.torch_utils import randn_tensor

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
    from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

logger = logging.getLogger(__name__)


def _PipelineStage_cls():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
    return PipelineStage


_cached_stage_classes = None


def get_hunyuan_diffusion_stage_classes():
    """Build the three stage classes on demand.

    Returns (TimestepStage, LatentStage, DenoisingStage) tuple.
    Defining PipelineStage subclasses at module-import time pulls
    sglang.multimodal_gen.runtime into the import graph during
    role_class resolution. launch.py resolves role_classes from
    multiple threads in parallel, which deadlocks Python's import
    lock. Building the classes lazily avoids this.
    """
    global _cached_stage_classes
    if _cached_stage_classes is not None:
        return _cached_stage_classes

    PipelineStage = _PipelineStage_cls()

    # ─────────────────────────────────────────────────────────────────
    # Timestep preparation
    # ─────────────────────────────────────────────────────────────────

    class HunyuanImage3TimestepPreparationStage(PipelineStage):
        """Set up the discrete timestep schedule on the scheduler."""

        def __init__(self, scheduler) -> None:
            super().__init__()
            self.scheduler = scheduler

        def forward(self, batch, server_args) -> Any:
            n = int(batch.sampling_params.num_inference_steps or 50)
            self.scheduler.set_timesteps(n)
            ts = self.scheduler.timesteps
            if not isinstance(ts, torch.Tensor):
                ts = torch.tensor(list(ts), dtype=torch.float32)
            batch.timesteps = ts
            batch.num_inference_steps = int(ts.shape[0])
            sigmas_attr = getattr(self.scheduler, "sigmas", None)
            shift_attr = getattr(self.scheduler, "shift", None)
            init_noise_sigma_attr = getattr(self.scheduler, "init_noise_sigma", None)

            def _head_tail(x, head=5, tail=3):
                if x is None:
                    return None
                xl = x.tolist() if isinstance(x, torch.Tensor) else list(x)
                if len(xl) <= head + tail:
                    return xl
                return xl[:head] + ["..."] + xl[-tail:]

            logger.info(
                "[HunyuanImage3TimestepPreparationStage] set %d timesteps; "
                "shift=%r init_noise_sigma=%r; "
                "timesteps=%s sigmas=%s",
                int(ts.shape[0]), shift_attr, init_noise_sigma_attr,
                _head_tail(ts), _head_tail(sigmas_attr),
            )
            return batch

    # ─────────────────────────────────────────────────────────────────
    # Latent preparation
    # ─────────────────────────────────────────────────────────────────

    class HunyuanImage3LatentPreparationStage(PipelineStage):
        """Fabricate Gaussian-noise latents of the right shape."""

        def __init__(self, scheduler) -> None:
            super().__init__()
            self.scheduler = scheduler

        def forward(self, batch, server_args) -> Any:
            sampling = batch.sampling_params
            height = int(getattr(sampling, "height", None) or 1024)
            width = int(getattr(sampling, "width", None) or 1024)
            seed = int(getattr(sampling, "seed", None) or 0)

            extra = getattr(batch, "extra", {}) or {}
            latent_channels = int(extra.get("latent_channels", 32))
            vae_f = int(extra.get("vae_downsample_factor", 16))
            batch_size = int(extra.get("batch_size", 1))

            backbone = extra.get("llm_backbone")
            if backbone is None:
                raise RuntimeError(
                    "[HunyuanImage3LatentPreparationStage] req.extra['llm_backbone'] "
                    "is None; LatentPreparation needs it for device placement."
                )
            device = backbone.device
            dtype = torch.bfloat16

            gen = torch.Generator(device=device).manual_seed(seed)

            token_h = extra.get("token_height")
            token_w = extra.get("token_width")
            if token_h is not None and token_w is not None:
                h_lat = int(token_h)
                w_lat = int(token_w)
                grid_src = "chat_template"
            else:
                h_lat = max(1, height // vae_f)
                w_lat = max(1, width // vae_f)
                grid_src = "h_w_div_f"
            shape = (batch_size, latent_channels, h_lat, w_lat)
            latents = randn_tensor(
                shape, generator=gen, device=device, dtype=dtype,
            )

            if hasattr(self.scheduler, "init_noise_sigma"):
                latents = latents * self.scheduler.init_noise_sigma

            batch.latents = latents
            batch.raw_latent_shape = tuple(latents.shape)
            try:
                f = latents.detach().to(torch.float32).flatten()
                logger.info(
                    "[HunyuanImage3LatentPreparationStage] init_latents stats: "
                    "mean=%.6f std=%.6f first3=[%.6f, %.6f, %.6f] last3=[%.6f, %.6f, %.6f]",
                    float(f.mean()), float(f.std()),
                    float(f[0]), float(f[1]), float(f[2]),
                    float(f[-3]), float(f[-2]), float(f[-1]),
                )
            except Exception:
                pass
            logger.info(
                "[HunyuanImage3LatentPreparationStage] latents shape=%s dtype=%s "
                "device=%s seed=%d (img=%dx%d, f=%d, grid_src=%s)",
                shape, dtype, device, seed, height, width, vae_f, grid_src,
            )
            return batch

    # ─────────────────────────────────────────────────────────────────
    # Denoising
    # ─────────────────────────────────────────────────────────────────

    class HunyuanImage3DenoisingStage(PipelineStage):
        """Denoising loop driven by ``SrtModelRunnerBackbone.forward``."""

        def __init__(self, scheduler) -> None:
            super().__init__()
            self.scheduler = scheduler
            self.interrupt = False

        @staticmethod
        def _expand_for_cfg(latents: torch.Tensor, cfg_factor: int) -> torch.Tensor:
            if cfg_factor == 1:
                return latents
            return torch.cat([latents] * cfg_factor, dim=0)

        @staticmethod
        def _resolve_extras(req):
            extra = getattr(req, "extra", {}) or {}
            backbone = extra.get("llm_backbone")
            if backbone is None:
                raise RuntimeError(
                    "[HunyuanImage3DenoisingStage] req.extra['llm_backbone'] is None"
                )
            raw = extra.get("input_ids")
            if raw is None:
                raise RuntimeError(
                    "[HunyuanImage3DenoisingStage] req.extra['input_ids'] is None"
                )

            rows: list[torch.Tensor]
            if isinstance(raw, torch.Tensor):
                t = raw if raw.dim() == 1 else raw.flatten()
                rows = [t.to(dtype=torch.int32, device=backbone.device)]
            elif isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], torch.Tensor):
                rows = [t.to(dtype=torch.int32, device=backbone.device).flatten()
                        for t in raw]
            else:
                rows = [torch.tensor(r, dtype=torch.int32, device=backbone.device)
                        for r in (raw if isinstance(raw[0], (list, tuple)) else [raw])]

            sampling = getattr(req, "sampling_params", None)
            guidance_scale = float(getattr(sampling, "guidance_scale", 1.0) or 1.0)
            cfg_distilled = bool(extra.get("cfg_distilled", False))
            return rows, guidance_scale, cfg_distilled, backbone

        def forward(self, batch, server_args) -> Any:
            rows, guidance_scale, cfg_distilled, backbone = self._resolve_extras(batch)
            device = backbone.device

            latents = batch.latents
            if latents is None:
                raise RuntimeError(
                    "[HunyuanImage3DenoisingStage] req.latents is None "
                    "(LatentPreparationStage should have populated it)"
                )
            timesteps = batch.timesteps
            if timesteps is None:
                raise RuntimeError(
                    "[HunyuanImage3DenoisingStage] req.timesteps is None "
                    "(TimestepPreparationStage should have populated it)"
                )

            do_cfg = (
                guidance_scale > 1.0
                and not cfg_distilled
                and len(rows) >= 2
            )
            cfg_factor = 2 if do_cfg else 1
            if not do_cfg:
                rows = rows[:1]
            latents = latents.to(device=device)

            guidance_t = None
            if cfg_distilled:
                guidance_t = torch.tensor(
                    [1000.0 * guidance_scale],
                    dtype=torch.bfloat16, device=device,
                )

            latent_channels = int(latents.shape[1])
            h_lat = int(latents.shape[-2])
            w_lat = int(latents.shape[-1])
            out_b = int(latents.shape[0]) * cfg_factor
            out_shape = [out_b * latent_channels * h_lat * w_lat, 1]

            n_meta = 1 + (1 if cfg_distilled else 0)
            n_patches = h_lat * w_lat
            min_total = n_meta + n_patches

            prepared: list[torch.Tensor] = []
            layout_modes: list[str] = []
            for row in rows[:cfg_factor]:
                row_len = int(row.shape[0])
                if row_len >= min_total + 1:
                    prepared.append(row)
                    layout_modes.append("tokenized")
                else:
                    pad = torch.zeros(min_total, dtype=row.dtype, device=device)
                    prepared.append(torch.cat([row, pad], dim=0))
                    layout_modes.append("padded")

            max_len = max(int(t.shape[0]) for t in prepared)
            for i, t in enumerate(prepared):
                if int(t.shape[0]) < max_len:
                    pad_n = max_len - int(t.shape[0])
                    pad = torch.zeros(pad_n, dtype=t.dtype, device=device)
                    prepared[i] = torch.cat([t, pad], dim=0)

            n_tokens_per_row = max_len
            input_ids_concat = torch.cat(prepared, dim=0)
            n_total = int(input_ids_concat.shape[0])

            n_text_per_row = n_tokens_per_row - min_total

            # ── slot / prefix plan ────────────────────────────────────────
            # Slot management lives entirely on the backend base class. This
            # model-specific stage only reports its token layout and consumes
            # the resulting plan: ``slot_ids`` (extend span, overwritten in
            # place each denoise step), ``prefix_slot_ids`` (resident history,
            # None when none), the extend/prefix/seq length triples, and
            # ``req_pool_indices``. The plan degenerates to the legacy
            # recompute-from-scratch layout (arange slots, prefix=0) whenever no
            # resident prefix applies, so the default path is byte-identical.
            build_slot_plan = (
                batch.extra.get("slot_plan_builder")
                if isinstance(getattr(batch, "extra", None), dict) else None
            )
            if build_slot_plan is None:
                raise RuntimeError(
                    "[HunyuanImage3DenoisingStage] req.extra['slot_plan_builder'] "
                    "is missing — the backbone parent must attach it before "
                    "running stages."
                )
            plan = build_slot_plan(
                n_tokens_per_row=n_tokens_per_row,
                cfg_factor=cfg_factor,
                n_total=n_total,
                device=device,
            )
            seq_lens = plan.seq_lens
            extend_prefix_lens = plan.extend_prefix_lens
            extend_seq_lens = plan.extend_seq_lens
            slot_ids = plan.slot_ids
            req_pool_indices = plan.req_pool_indices
            prefix_slot_ids = plan.prefix_slot_ids
            # Stash the plan for the parent's post-loop publish/persist
            # (``plan.prefix_alloc`` is None on the recompute path).
            if isinstance(getattr(batch, "extra", None), dict):
                batch.extra["slot_plan"] = plan
            logger.info(
                "[HunyuanImage3DenoisingStage] tokens layout (%s): "
                "text=%d meta=%d patches=%d (h_lat=%d w_lat=%d) "
                "per_row=%d total=%d cfg_factor=%d gs=%.2f",
                "/".join(layout_modes),
                n_text_per_row, n_meta, n_patches, h_lat, w_lat,
                n_tokens_per_row, n_total, cfg_factor, guidance_scale,
            )
            # 调试用 tensor 预览：默认降级为 debug，避免每次请求都触发一次
            # ``.cpu()`` 同步 + 大段日志打印拖慢生图速度；需要核对 token
            # 序列内容时把日志级别调到 DEBUG 即可看到。
            if logger.isEnabledFor(logging.DEBUG):
                try:
                    row0 = prepared[0].detach().cpu().tolist()
                    logger.debug(
                        "[HunyuanImage3DenoisingStage] row[0][:30]=%s row[0][-10:]=%s",
                        row0[:30], row0[-10:],
                    )
                    if cfg_factor >= 2:
                        row1 = prepared[1].detach().cpu().tolist()
                        logger.debug(
                            "[HunyuanImage3DenoisingStage] row[1][:30]=%s row[1][-10:]=%s",
                            row1[:30], row1[-10:],
                        )
                except Exception as _e:
                    logger.debug("[HunyuanImage3DenoisingStage] row preview failed: %s", _e)

            num_inference_steps = int(timesteps.shape[0])
            if hasattr(self.scheduler, "set_begin_index"):
                self.scheduler.set_begin_index(0)

            import os as _os, numpy as _np
            dump_dir = _os.environ.get("OMNI_FLOW_DUMP_DENOISE_STEPS")
            if dump_dir:
                _os.makedirs(dump_dir, exist_ok=True)
                _np.savez_compressed(
                    _os.path.join(dump_dir, "00_tokenize.npz"),
                    input_ids=rows[0].detach().cpu().numpy(),
                    cfg_factor=int(cfg_factor),
                )
                _sigmas_attr = getattr(self.scheduler, "sigmas", None)
                _shift_attr = getattr(self.scheduler, "shift", None)
                _init_noise_sigma_attr = getattr(
                    self.scheduler, "init_noise_sigma", None,
                )
                _save_kwargs = {
                    "timesteps": timesteps.detach().to(torch.float32).cpu().numpy(),
                    "num_inference_steps": int(num_inference_steps),
                }
                if isinstance(_sigmas_attr, torch.Tensor):
                    _save_kwargs["sigmas"] = (
                        _sigmas_attr.detach().to(torch.float32).cpu().numpy()
                    )
                if _shift_attr is not None:
                    _save_kwargs["shift"] = _np.asarray(float(_shift_attr))
                if _init_noise_sigma_attr is not None:
                    try:
                        _save_kwargs["init_noise_sigma"] = _np.asarray(
                            float(_init_noise_sigma_attr)
                        )
                    except (TypeError, ValueError):
                        pass
                _np.savez_compressed(
                    _os.path.join(dump_dir, "01_timesteps.npz"),
                    **_save_kwargs,
                )
                _np.savez_compressed(
                    _os.path.join(dump_dir, "02_init_latents.npz"),
                    latents=latents.detach().to(torch.float32).cpu().numpy(),
                )
                _np.savez_compressed(
                    _os.path.join(dump_dir, "00_fwd_meta.npz"),
                    input_ids_concat=input_ids_concat.detach().cpu().numpy(),
                    seq_lens=_np.asarray(seq_lens),
                    n_text_per_row=_np.asarray(n_text_per_row),
                    n_meta=_np.asarray(n_meta),
                    n_patches=_np.asarray(n_patches),
                    cfg_factor=_np.asarray(int(cfg_factor)),
                    h_lat=_np.asarray(int(h_lat)),
                    w_lat=_np.asarray(int(w_lat)),
                )

            for i in range(num_inference_steps):
                if self.interrupt:
                    logger.info(
                        "[HunyuanImage3DenoisingStage] interrupted at step %d/%d",
                        i, num_inference_steps,
                    )
                    break

                t = timesteps[i]
                latent_model_input = self._expand_for_cfg(latents, cfg_factor)
                latent_model_input = self.scheduler.scale_model_input(
                    latent_model_input, t,
                )
                if dump_dir:
                    _np.savez_compressed(
                        _os.path.join(dump_dir, f"step_{i:03d}_pre.npz"),
                        timestep=float(t.item()),
                        latent_model_input=latent_model_input.detach().to(
                            torch.float32).cpu().numpy(),
                    )
                t_expand = t.to(device).repeat(latent_model_input.shape[0])

                extras: dict[str, Any] = {
                    "images": latent_model_input.to(torch.bfloat16),
                    "timesteps": t_expand.to(torch.float32),
                    "first_step": (i == 0),
                }
                # Absolute position offset for the DiT 2D mRoPE. 0 on the
                # legacy/recompute path (row starts at position 0); == the
                # per-row resident-prefix length under inter-round reuse so the
                # current row's text/meta/patch positions keep their absolute
                # anchors after the cached prefix occupying [0, prefix_len).
                # **Per-row list** (not scalar): CFG=2 OFF path has cond
                # prefix=base_offset but uncond prefix=0 — uncond positions must
                # start at 0, so each row is shifted by its own extend_prefix_lens.
                pos_offset = list(extend_prefix_lens) if extend_prefix_lens else [0]
                if any(pos_offset):
                    extras["pos_offset"] = pos_offset
                if guidance_t is not None:
                    extras["guidance"] = guidance_t

                for k in ("image_embeds", "vae_latents"):
                    v = batch.extra.get(k) if isinstance(getattr(batch, "extra", None), dict) else None
                    if v is None:
                        continue
                    if isinstance(v, torch.Tensor):
                        extras[k] = [v.to(device=device, non_blocking=True)]
                    elif isinstance(v, list):
                        extras[k] = [
                            t.to(device=device, non_blocking=True)
                            if isinstance(t, torch.Tensor) else t
                            for t in v
                        ]

                text_emb = batch.extra.get("input_embeds") if isinstance(getattr(batch, "extra", None), dict) else None
                if i == 0:
                    logger.info(
                        "[HunyuanImage3DenoisingStage] step 0 input_embeds: "
                        "shape=%s ids_concat_shape=%s",
                        list(text_emb.shape) if isinstance(text_emb, torch.Tensor) else None,
                        list(input_ids_concat.shape),
                    )
                    if isinstance(text_emb, torch.Tensor):
                        logger.info(
                            "[HunyuanImage3DenoisingStage] step 0 input_embeds: "
                            "dtype=%s device=%s mean=%.4f std=%.4f finite=%s",
                            text_emb.dtype, text_emb.device,
                            float(text_emb.float().mean()),
                            float(text_emb.float().std()),
                            bool(torch.isfinite(text_emb.float()).all()),
                        )
                if isinstance(text_emb, torch.Tensor):
                    if text_emb.shape[0] != input_ids_concat.shape[0]:
                        logger.warning(
                            "[HunyuanImage3DenoisingStage] text_emb len=%d "
                            "doesn't match input_ids len=%d (cfg_factor=%d); "
                            "skipping input_embeds path — backbone will re-lookup",
                            int(text_emb.shape[0]), int(input_ids_concat.shape[0]),
                            cfg_factor,
                        )
                        text_emb = None
                    else:
                        text_emb = text_emb.to(device=device, dtype=torch.bfloat16, non_blocking=True)

                with torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16, enabled=True,
                ):
                    pred_flat = backbone.forward(
                        input_ids=input_ids_concat,
                        seq_lens=seq_lens,
                        extend_prefix_lens=extend_prefix_lens,
                        extend_seq_lens=extend_seq_lens,
                        slot_ids=slot_ids,
                        req_pool_indices=req_pool_indices,
                        forward_mode="extend",
                        capture_hidden_mode="last",
                        output_dtype=torch.bfloat16,
                        output_shape=out_shape,
                        extras=extras,
                        rid=getattr(batch, "rid", "") or "",
                        input_embeds=text_emb if isinstance(text_emb, torch.Tensor) else None,
                        prefix_slot_ids=prefix_slot_ids,
                    )

                pred = pred_flat.view(out_b, latent_channels, h_lat, w_lat).to(
                    dtype=torch.float32,
                )

                raw_pred_cond_dump = None
                raw_pred_uncond_dump = None
                if do_cfg:
                    pred_cond, pred_uncond = pred.chunk(2, dim=0)
                    if i == 0 or (i + 1) % 10 == 0 or i == num_inference_steps - 1:
                        diff = pred_cond - pred_uncond
                        logger.info(
                            "[denoise step %d] pred_cond mean=%.4f std=%.4f "
                            "pred_uncond mean=%.4f std=%.4f diff std=%.4f",
                            i,
                            float(pred_cond.mean()), float(pred_cond.std()),
                            float(pred_uncond.mean()), float(pred_uncond.std()),
                            float(diff.std()),
                        )
                    if dump_dir:
                        raw_pred_cond_dump = pred_cond.detach().to(torch.float32).cpu().numpy()
                        raw_pred_uncond_dump = pred_uncond.detach().to(torch.float32).cpu().numpy()
                    pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

                step_out = self.scheduler.step(
                    pred, t, latents.to(dtype=torch.float32),
                    return_dict=False,
                )
                if isinstance(step_out, torch.Tensor):
                    latents = step_out
                elif isinstance(step_out, tuple):
                    latents = step_out[0]
                else:
                    latents = step_out.prev_sample
                latents = latents.to(dtype=torch.bfloat16)

                if dump_dir:
                    pred_kwargs = {
                        "timestep": float(t.item()),
                        "pred": pred.detach().to(torch.float32).cpu().numpy(),
                    }
                    if raw_pred_cond_dump is not None:
                        pred_kwargs["raw_pred_cond"] = raw_pred_cond_dump
                    if raw_pred_uncond_dump is not None:
                        pred_kwargs["raw_pred_uncond"] = raw_pred_uncond_dump
                    _np.savez_compressed(
                        _os.path.join(dump_dir, f"step_{i:03d}_pred.npz"),
                        **pred_kwargs,
                    )
                    _np.savez_compressed(
                        _os.path.join(dump_dir, f"step_{i:03d}_post.npz"),
                        timestep=float(t.item()),
                        latents_after_step=latents.detach().to(
                            torch.float32).cpu().numpy(),
                    )

                del pred_flat, pred

            if dump_dir:
                _np.savez_compressed(
                    _os.path.join(dump_dir, "99_final_latents.npz"),
                    latents=latents.detach().to(torch.float32).cpu().numpy(),
                )

            batch.latents = latents
            return batch

    _cached_stage_classes = (
        HunyuanImage3TimestepPreparationStage,
        HunyuanImage3LatentPreparationStage,
        HunyuanImage3DenoisingStage,
    )
    return _cached_stage_classes
