"""Stateful causal Wan 2.1 VAE decoder; each latent is decoded once."""

import torch
from .conditions import MEAN, STD


class IncrementalWanDecoder:
    def __init__(self, vae, *, total_latents, output_frames, device):
        self.vae, self.device = vae, torch.device(device)
        self.total, self.output_frames = total_latents, output_frames
        self.received = self.emitted = 0
        self.closed = False
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 16, 1, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 16, 1, 1, 1)
        vae.clear_cache()

    def push(self, latents, *, final=False):
        if self.closed or latents.ndim != 5 or latents.shape[0] != 1:
            raise ValueError("invalid or closed Wan decoder stream")
        if self.received + latents.shape[2] > self.total:
            raise ValueError("too many LingBot latents")
        latent = (latents.to(self.device, torch.float32) * self.std + self.mean)
        latent = self.vae.post_quant_conv(latent)
        parts = []
        # The released Wan2.1 VAE is FP32. Autocasting this path changes the
        # causal cache numerics and is measurably different from the reference.
        with torch.no_grad():
            for local in range(latent.shape[2]):
                self.vae._conv_idx = [0]
                first = self.received == 0 and local == 0
                decoded = self.vae.decoder(latent[:, :, local:local + 1],
                    feat_cache=self.vae._feat_map, feat_idx=self.vae._conv_idx,
                    first_chunk=first)
                remaining = self.output_frames - self.emitted - sum(x.shape[2] for x in parts)
                if remaining > 0:
                    parts.append(decoded[:, :, :remaining].float().clamp_(-1, 1).cpu())
        self.received += latents.shape[2]
        if parts:
            output = torch.cat(parts, dim=2)
            self.emitted += output.shape[2]
            yield output
        if final:
            if self.received != self.total or self.emitted != self.output_frames:
                raise RuntimeError("LingBot VAE stream ended at an unexpected geometry")
            self.close()

    def close(self):
        if not self.closed:
            self.vae.clear_cache()
        self.closed = True
