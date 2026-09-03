"""Lance Wan2.2 decoder implemented on Compute Flow's VAE role."""

import os

import torch

from omni_flow.compute_flow.decoder.vae_decoder import (
    VaeDecoderBatch,
    VaeDecoderOutput,
    VaeDecoderRequest,
    VaeDecoderRole,
)

from .source import load_vae


class LanceDecoderRole(VaeDecoderRole):

    flatten_inputs = True

    def _initialize_decoder(self):
        self.vae = load_vae(
            self.model_path,
            device=self.device,
            dtype=self.dtype,
            config=self.backend_params,
            mode="decoder",
            model_loader=self.load_managed_model,
        )

    def _normalize_decode_request(self, meta, input_params):
        """Restore Lance's BTHWC layout after shared-memory publication.

        Diffusion outputs are transported as a two-dimensional token matrix.
        The graph also carries the original generation dimensions in
        ``decode_metadata_json``; use those dimensions here, at the
        model-specific ABI boundary, instead of teaching the generic VAE role
        about Lance's temporal/spatial tokenization.
        """

        request = super()._normalize_decode_request(meta, input_params)
        latent = request.latent
        if latent.ndim == 4 and int(latent.shape[-1]) == 48:
            return request
        if latent.ndim != 2 or int(latent.shape[-1]) != 48:
            raise ValueError(
                "Lance diffusion latent must be [T,H,W,48] or flattened "
                f"[T*H*W,48], got {tuple(latent.shape)}"
            )

        metadata = request.metadata
        token_frames = int(
            metadata.get(
                "token_frames",
                (max(1, int(metadata.get("num_frames", 1))) - 1) // 4 + 1,
            )
        )
        token_height = int(
            metadata.get(
                "token_height", max(1, int(metadata.get("height", 1024)) // 16)
            )
        )
        token_width = int(
            metadata.get(
                "token_width", max(1, int(metadata.get("width", 1024)) // 16)
            )
        )
        expected = token_frames * token_height * token_width
        if int(latent.shape[0]) != expected:
            raise ValueError(
                "Lance flattened latent length does not match decode metadata: "
                f"tokens={int(latent.shape[0])}, expected={expected} "
                f"for grid=({token_frames},{token_height},{token_width})"
            )
        return VaeDecoderRequest(
            latent=latent.reshape(token_frames, token_height, token_width, 48),
            metadata=metadata,
        )

    def _collate_decode_requests(self, requests):
        batch = super()._collate_decode_requests(requests)
        latent = batch.tensors.pop("latents")
        if latent.ndim != 5 or int(latent.shape[-1]) != 48:
            raise ValueError(
                "Lance diffusion latent must be [B,T,H,W,48], got "
                f"{tuple(latent.shape)}"
            )
        batch.tensors["vae_latents"] = latent.permute(0, 4, 1, 2, 3).contiguous()
        return batch

    def _decode_batch(self, batch: VaeDecoderBatch):
        return self.vae.vae.decode(batch.tensors["vae_latents"])

    @staticmethod
    def _is_video_task(metadata):
        task = str(metadata.get("task", "text2img")).lower()
        return task in {
            "text2video",
            "image2video",
            "video2video",
            "t2v",
            "i2v",
            "video_edit",
        }

    def _split_decode_batch(self, output, batch, metas):
        if not torch.is_tensor(output) or output.ndim != 5:
            raise TypeError(
                "Lance VAE decode must return BCTHW tensor, got "
                f"{type(output)!r}"
            )
        results = []
        for decoded, request, meta in zip(
            output.unbind(0), batch.metadata["requests"], metas
        ):
            if self._is_video_task(request.metadata):
                import imageio.v2 as imageio

                stem = f"{meta.session_id or 'sess'}_{(meta.gc_id or 'request')[-8:]}"
                path = os.path.join(self.output_dir, f"{stem}.mp4")
                os.makedirs(self.output_dir, exist_ok=True)
                frames = (
                    decoded.float()
                    .clamp(-1, 1)
                    .mul(0.5)
                    .add(0.5)
                    .mul(255)
                    .round()
                    .to(torch.uint8)
                    .permute(1, 2, 3, 0)
                    .cpu()
                    .numpy()
                )
                imageio.mimsave(
                    path,
                    frames,
                    fps=int(request.metadata.get("fps", 12)),
                    format="mp4",
                    codec="libx264",
                )
                results.append(VaeDecoderOutput(path=path))
            else:
                results.append(VaeDecoderOutput(image=decoded[:, 0]))
        return results


__all__ = ["LanceDecoderRole"]
