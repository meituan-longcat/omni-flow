"""Incremental official H3 temporal overlap, consuming committed latent chunks.

    It does not require a full latent video. Geometry is known at admission so
    final padding is trimmed exactly once.
"""

import torch


class IncrementalVideoDecoder:
    def __init__(self, vae, *, total_latents, device):
        self.vae, self.device = vae, torch.device(device)
        self.total = total_latents
        self.size = int(vae.tokens_chunk_size)
        self.drop = int(vae.config.token_drop)
        self.ratio = int(vae.temporal_compression_ratio)
        self.padding = (-(self.total + self.drop)) % self.size
        self.count = (self.total + self.drop + self.padding) // self.size - int(self.drop > 0)
        if self.count < 1:
            raise ValueError("H3 decoder requires at least one temporal clip")
        tail = vae.config.clip_length % self.ratio
        self.trim = sum(tail if tail and (self.total + k) % self.size == 0 else self.ratio
                        for k in range(self.padding))
        self.mean = torch.tensor(vae.config.latents_mean, device=self.device).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(vae.config.latents_std, device=self.device).view(1, -1, 1, 1, 1)
        self.buffer = self.overlap = self.pending = None
        self.received = self.start = self.index = self.emitted = 0
        self.closed = False

    def _completed(self, chunk):
        chunk = chunk.cpu()
        if self.pending is not None:
            chunk = torch.cat((self.pending, chunk), dim=2)
        keep = min(self.trim, chunk.shape[2])
        self.pending = chunk[:, :, -keep:].clone() if keep else None
        if chunk.shape[2] > keep:
            ready = chunk[:, :, :-keep] if keep else chunk
            self.emitted += ready.shape[2]
            yield ready

    def push(self, latents, *, final=False):
        if self.closed:
            raise ValueError("decoder is closed")
        if latents.ndim != 5 or latents.shape[0] != 1 or latents.shape[2] < 1:
            raise ValueError("expected nonempty BCTHW latents with batch=1")
        if self.received + latents.shape[2] > self.total:
            raise ValueError("too many decode latents")
        part = latents.detach().cpu()
        self.buffer = part.clone() if self.buffer is None else torch.cat((self.buffer, part), dim=2)
        self.received += part.shape[2]
        if final and self.received != self.total:
            raise ValueError("final decode chunk arrived before all latents")
        while self.index < self.count:
            stop = min(self.index * self.size + self.size + self.vae.token_overlap,
                       self.total + self.padding)
            needed = min(stop, self.total)
            if self.received < needed or (stop > self.total and not final):
                break
            part = self.buffer[:, :, :needed - self.start].to(self.device).float()
            if stop > self.total:
                part = torch.cat((part, part[:, :, -1:].repeat(1, 1, stop - self.total, 1, 1)), dim=2)
            with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.float16,
                                                 enabled=self.device.type == "cuda"):
                clip = self.vae._decode_clip(part * self.std + self.mean)
                completed = []
                for j in range(int(self.drop > 0) + 1):
                    chunk = clip[:, :, j * self.size * self.ratio:(j + 1) * self.size * self.ratio]
                    chunk = chunk[:, :, self.vae.frame_pre_padding:]
                    if j == 0:
                        if self.overlap is not None:
                            chunk = self.vae._blend(self.overlap, chunk, self.vae.frame_overlap, dim=-3)
                        completed.extend(self._completed(chunk))
                    else:
                        self.overlap = chunk.clone()
            self.index += 1
            new_start = min(self.index * self.size, self.total)
            self.buffer = self.buffer[:, :, new_start - self.start:].clone()
            self.start = new_start
            del clip, part
            yield from completed
        if final:
            if self.index != self.count:
                raise ValueError("incomplete temporal decoder")
            if self.overlap is not None:
                yield from self._completed(self.overlap)
            self.close()

    def close(self):
        self.buffer = self.overlap = self.pending = None
        self.closed = True
