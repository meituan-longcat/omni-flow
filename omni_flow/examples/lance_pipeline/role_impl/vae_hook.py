"""Lance Wan2.2 VAE encoder specialization for Compute Flow."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from omni_flow.compute_flow.encoder.vae_encoder.base import (
    VaeEncoderBatch,
    VaeEncoderHook,
    VaeEncoderResult,
)
from omni_flow.compute_flow.encoder.vae_encoder.registry import register_vae_encoder_hook
from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.utils.modeling import iter_safetensor_weights

from .source import build_request_batch, load_tokenizer, load_vae, request_payload


@dataclass(frozen=True)
class _PreparedVae:
    videos: list[torch.Tensor]
    video_sizes: torch.Tensor
    seed: int


class _LanceVaeProjector(nn.Module):
    """Small visual-generation projection split from the Lance backbone."""

    def __init__(
        self,
        *,
        hidden_size: int,
        latent_frames: int,
        max_latent_size: int,
    ) -> None:
        super().__init__()
        from .lance_embeddings import PositionEmbedding3D, TimestepEmbedder

        self.vae2llm = nn.Linear(48, hidden_size)
        self.time_embedder = TimestepEmbedder(hidden_size)
        self.latent_pos_embed = PositionEmbedding3D(
            latent_frames, max_latent_size, hidden_size
        )

    def forward(
        self,
        latent: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        # latent: [B,T,H,W,48]
        batch = int(latent.shape[0])
        flat = latent.reshape(batch, -1, int(latent.shape[-1]))
        timestep = self.time_embedder(
            torch.zeros(batch, device=latent.device, dtype=torch.float32)
        )[:, None, :]
        positions = self.latent_pos_embed(position_ids)[None, :, :]
        return self.vae2llm(flat) + timestep + positions


@register_vae_encoder_hook("lance")
class LanceVaeEncoderHook(VaeEncoderHook):
    model_family = "lance"
    media_payload_type = "bytes"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokenizer, self.new_token_ids, _ = load_tokenizer(self.model_path, self.config)
        self.vae = load_vae(
            self.model_path,
            device=self.device,
            dtype=self.dtype,
            config=self.config,
            mode="encoder",
            model_loader=self.load_managed_model,
        )
        self.sample_mode = str(
            self.config.get("latent_sample_mode", "sample")
        ).lower()
        if self.sample_mode not in {"sample", "mean"}:
            raise ValueError("latent_sample_mode must be 'sample' or 'mean'")
        with open(os.path.join(self.model_path, "llm_config.json"), encoding="utf-8") as handle:
            llm_config = json.load(handle)
        self.hidden_size = int(llm_config["hidden_size"])
        self.max_latent_size = int(self.config.get("max_latent_size", 64))
        checkpoint = os.path.join(self.model_path, "model.safetensors")
        from safetensors import safe_open

        with safe_open(checkpoint, framework="pt", device="cpu") as handle:
            pos_shape = tuple(
                handle.get_slice("latent_pos_embed.pos_embed").get_shape()
            )
        if pos_shape is None or pos_shape[0] % (self.max_latent_size**2):
            raise RuntimeError(
                f"invalid Lance latent position weight shape: {pos_shape}"
            )
        self.max_latent_frames = int(pos_shape[0]) // self.max_latent_size**2

        def build_projector():
            return _LanceVaeProjector(
                hidden_size=self.hidden_size,
                latent_frames=self.max_latent_frames,
                max_latent_size=self.max_latent_size,
            )

        def load_projector(module):
            weights = dict(
                iter_safetensor_weights(
                    checkpoint,
                    prefixes=("vae2llm.", "time_embedder.", "latent_pos_embed."),
                )
            )
            incompatible = module.load_state_dict(weights, strict=True)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise RuntimeError(
                    "Lance VAE projector checkpoint mismatch: "
                    f"missing={incompatible.missing_keys} "
                    f"unexpected={incompatible.unexpected_keys}"
                )

        self.projector = self.load_managed_model(
            build_model=build_projector,
            load_weights=load_projector,
            postprocess=lambda module: module.to(
                device=self.device, dtype=self.dtype
            ).eval().requires_grad_(False),
            weight_root=f"{self.model_path}::lance_vae_projector",
            target_device=self.device,
        )

    @staticmethod
    def _seed(
        options: Mapping[str, Any], request: Mapping[str, Any] | None = None,
    ) -> int:
        value = options.get("seed")
        extras = options.get("input_extra_infos") or {}
        diffusion = options.get("diffusion_params") or {}
        # Encoder facets carry canonical request controls in their validated
        # compact envelope. Keep legacy explicit options ahead of that default.
        for candidate in (extras, diffusion, request):
            if isinstance(candidate, str):
                try:
                    candidate = json.loads(candidate)
                except (TypeError, ValueError):
                    candidate = {}
            if value is None and isinstance(candidate, Mapping):
                value = candidate.get("seed")
        try:
            return int(value) if value is not None else 42
        except (TypeError, ValueError):
            return 42

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedVae:
        count = options.get("vae_count", 1)
        while isinstance(count, list) and len(count) == 1:
            count = count[0]
        if int(count or 0) == 0:
            return _PreparedVae(
                [], torch.empty((0, 3), dtype=torch.int32), self._seed(options)
            )
        request = request_payload(options, payload)
        batch, _model_args, _inference_args = build_request_batch(
            self.model_path,
            request,
            self.tokenizer,
            self.new_token_ids,
            self.config,
        )
        # Lance's validation dataset represents edit generation as
        # ``[reference, target]`` and therefore returns two VAE rows.  This
        # role is invoked for a ``cond_vae_image`` graph facet: only the first
        # row is immutable reference conditioning.  The target/noise row is
        # constructed by the diffusion role and must not be appended to the
        # condition prefix a second time.
        videos = list(batch.get("padded_videos") or [])
        video_sizes = batch["video_sizes"].to(torch.int32)
        if videos:
            videos = videos[:1]
            video_sizes = video_sizes[:1]
        return _PreparedVae(
            videos,
            video_sizes,
            self._seed(options, request),
        )

    def collate(self, prepared: Sequence[_PreparedVae]) -> VaeEncoderBatch:
        videos = [video for item in prepared for video in item.videos]
        seeds = [item.seed for item in prepared for _ in item.videos]
        lengths = torch.tensor(
            [len(item.videos) for item in prepared],
            device=self.device,
            dtype=torch.int32,
        )
        shapes = [tuple(video.shape) for video in videos]
        tensors = {}
        if videos and len(set(shapes)) == 1:
            tensors["videos"] = torch.stack(videos, dim=0).to(
                self.device, self.dtype, non_blocking=True
            )
        return VaeEncoderBatch(
            tensors=tensors,
            lengths=lengths,
            metadata={
                "videos": videos,
                "seeds": seeds,
                "sizes": [item.video_sizes for item in prepared],
                "homogeneous": len(set(shapes)) <= 1,
            },
        )

    def _position_ids(self, latent: torch.Tensor) -> torch.Tensor:
        t, h, w = [int(value) for value in latent.shape[-4:-1]]
        if t > self.max_latent_frames or h > self.max_latent_size or w > self.max_latent_size:
            raise ValueError(
                "Lance latent exceeds pretrained position table: "
                f"{t}x{h}x{w} > "
                f"{self.max_latent_frames}x{self.max_latent_size}x{self.max_latent_size}"
            )
        return (
            torch.arange(t, device=self.device)[:, None, None]
            * self.max_latent_size**2
            + torch.arange(h, device=self.device)[None, :, None]
            * self.max_latent_size
            + torch.arange(w, device=self.device)[None, None, :]
        ).reshape(-1)

    def _encode_group(
        self, videos: Sequence[torch.Tensor], seeds: Sequence[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pixels = torch.stack(list(videos), dim=0).to(
            device=self.device, dtype=self.dtype, non_blocking=True
        )
        # The upstream wrapper loops over samples and calls torch.randn_like,
        # coupling results to dynamic-batch order. Call the underlying Wan VAE
        # once and draw one deterministic row per request instead.
        with self.accelerator_autocast(
            dtype=self.dtype, enabled=self.device.type != "cpu"
        ):
            mean, logvar = self.vae.vae.encode(pixels)
            if self.sample_mode == "mean":
                latent = mean
            else:
                noise = torch.stack(
                    [
                        self.device_adapter.randn(
                            mean.shape[1:], seed=seed, dtype=mean.dtype
                        )
                        for seed in seeds
                    ],
                    dim=0,
                )
                latent = mean + torch.exp(0.5 * logvar) * noise
            latent = latent.permute(0, 2, 3, 4, 1).contiguous()
            embeddings = self.projector(latent, self._position_ids(latent))
        return embeddings, latent

    def forward(self, batch: VaeEncoderBatch):
        videos = batch.metadata["videos"]
        if not videos:
            return []
        seeds = batch.metadata["seeds"]
        if batch.metadata["homogeneous"]:
            return self._encode_group(videos, seeds)
        grouped: dict[tuple[int, ...], list[int]] = {}
        for index, video in enumerate(videos):
            grouped.setdefault(tuple(video.shape), []).append(index)
        outputs: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(videos)
        for indices in grouped.values():
            embeddings, latents = self._encode_group(
                [videos[index] for index in indices],
                [seeds[index] for index in indices],
            )
            for row, index in enumerate(indices):
                outputs[index] = (embeddings[row], latents[row])
        if any(value is None for value in outputs):
            raise RuntimeError("failed to restore Lance mixed-shape VAE batch")
        return outputs

    def graph_key(self, batch: VaeEncoderBatch):
        if not batch.metadata.get("homogeneous") or not batch.tensors:
            return None
        # Deterministic per-request random noise is created outside the static
        # graph for now; capture can be enabled after noise becomes an explicit
        # collated tensor input.
        return None

    def split(self, output: Any, batch: VaeEncoderBatch):
        results = []
        offset = 0
        for count, sizes in zip(batch.lengths.cpu().tolist(), batch.metadata["sizes"]):
            if not count:
                results.append(
                    VaeEncoderResult(
                        embeddings=torch.empty((0, 0, 0, 0, 0)),
                        spatial_shapes=torch.empty((0, 3), dtype=torch.int32),
                        token_count=0,
                        auxiliary={
                            "vae_video_sizes": torch.empty((0, 3), dtype=torch.int32),
                            "vae_raw_latents": torch.empty(
                                (0, 0, 0, 0, 48), dtype=torch.float32
                            ),
                        },
                    )
                )
                continue
            if isinstance(output, tuple):
                embeddings, raw_latents = output
                values = list(
                    zip(
                        embeddings[offset : offset + count].unbind(0),
                        raw_latents[offset : offset + count].unbind(0),
                    )
                )
            else:
                values = output[offset : offset + count]
            token_embeddings = torch.cat(
                [embedding.reshape(-1, self.hidden_size) for embedding, _ in values],
                dim=0,
            ).cpu()
            raw_latents = torch.stack(
                [latent for _, latent in values], dim=0
            ).cpu()
            grids = torch.tensor(
                [
                    [int(x.shape[0]), int(x.shape[1]), int(x.shape[2])]
                    for x in raw_latents
                ],
                dtype=torch.int32,
            )
            results.append(
                VaeEncoderResult(
                    # The encoder runs on layer-0 while the LLM/diffusion
                    # consumers run on other GPUs.  Lance intentionally has
                    # only a shared CPU tmp pool, so publish the complete VAE
                    # bundle there.  Mixing CUDA latents with CPU shape
                    # metadata is not a valid atomic tensor bundle.
                    embeddings=declare_output(token_embeddings, device="cpu"),
                    spatial_shapes=grids,
                    token_count=int(token_embeddings.shape[0]),
                    auxiliary={
                        "vae_video_sizes": sizes.to(torch.int32),
                        "vae_raw_latents": declare_output(
                            raw_latents, device="cpu"
                        ),
                    },
                )
            )
            offset += count
        return results


__all__ = ["LanceVaeEncoderHook"]
