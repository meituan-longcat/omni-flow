import torch

from omni_flow.compute_flow.decoder.vae_decoder import (
    VaeDecoderBatch,
    VaeDecoderOutput,
    VaeDecoderRequest,
    VaeDecoderRole,
)

from .source import (
    bagel_vae_config,
    build_bagel_vae,
    load_bagel_vae_weights,
    prepare_bagel_vae,
)


class BagelDecoderRole(VaeDecoderRole):
    """BAGEL decoder-only VAE actor using the common Compute Flow shell."""

    flatten_inputs = True

    def _initialize_decoder(self) -> None:
        self.vae_config = bagel_vae_config()
        self.vae = self.load_managed_model(
            build_model=lambda: build_bagel_vae(dtype=self.dtype),
            load_weights=lambda model: load_bagel_vae_weights(
                model, self.model_path
            ),
            postprocess=lambda model: prepare_bagel_vae(
                model, device=self.device, dtype=self.dtype
            ),
            weight_root=f"{self.model_path}::bagel_vae",
            target_device=self.device,
        )

    def _decode_bucket_key(self, request: VaeDecoderRequest):
        return (
            tuple(request.latent.shape),
            str(request.latent.dtype),
            tuple(int(value) for value in request.metadata["decode_shape"]),
        )

    def _collate_decode_requests(self, requests):
        if not requests:
            raise ValueError("BAGEL VAE decoder batch cannot be empty")
        decode_shapes = {
            tuple(int(value) for value in request.metadata["decode_shape"])
            for request in requests
        }
        if len(decode_shapes) != 1:
            raise ValueError(
                f"BAGEL VAE batch has mixed decode shapes: {sorted(decode_shapes)}"
            )
        height, width = next(iter(decode_shapes))
        token_h, token_w = height // 16, width // 16
        flat = torch.stack([request.latent for request in requests], dim=0).to(
            device=self.device, dtype=self.dtype, non_blocking=True
        )
        expected_shape = (len(requests), token_h * token_w, 64)
        if tuple(flat.shape) != expected_shape:
            raise ValueError(
                "BAGEL diffusion latent/decode shape mismatch: "
                f"latent={tuple(flat.shape)} expected={expected_shape}"
            )
        vae_latent = flat.reshape(
            len(requests), token_h, token_w, 2, 2, 16
        )
        vae_latent = torch.einsum("bhwpqc->bchpwq", vae_latent).reshape(
            len(requests), 16, token_h * 2, token_w * 2
        )
        return VaeDecoderBatch(
            tensors={"vae_latents": vae_latent},
            metadata={"requests": list(requests)},
        )

    def _decode_graph_key(self, batch: VaeDecoderBatch):
        value = batch.tensors["vae_latents"]
        return (self.__class__.__name__, tuple(value.shape), str(value.dtype))

    def _decode_graph_forward(self, tensors):
        return (self.vae.decode(tensors["vae_latents"]) * 0.5 + 0.5).clamp(0, 1)

    def _decode_batch(self, batch: VaeDecoderBatch):
        return self._decode_graph_forward(batch.tensors)

    def _split_decode_batch(self, output, batch, metas):
        del batch, metas
        if not torch.is_tensor(output) or output.ndim != 4:
            raise TypeError(
                "BAGEL VAE decode must return BCHW tensor, got "
                f"{type(output)!r}"
            )
        return [VaeDecoderOutput(image=image) for image in output.unbind(0)]
