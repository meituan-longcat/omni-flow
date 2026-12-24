"""Decoder session translating committed latents into stream events."""

from time import monotonic
import torch

from .contracts import SCHEMA, latent_geometry
from .decoder import IncrementalWanDecoder
from .media import pixels_to_rgb


class DecoderSession:
    def __init__(self, vae, metadata, *, device):
        self.request = metadata["request"]
        self.started_ns = metadata["started_ns"]
        _, padded, self.chunk_count = latent_geometry(self.request["num_frames"])
        self.decoder = IncrementalWanDecoder(vae, total_latents=padded,
            output_frames=self.request["num_frames"], device=device)
        self.next_chunk = self.frame_start = self.segment_index = 0
        self.last_access = monotonic()

    def push(self, latent, metadata, *, check):
        if metadata["request"] != self.request or metadata["chunk_index"] != self.next_chunk:
            raise ValueError("decoder generation identity or chunk order changed")
        index = self.next_chunk
        if latent.ndim != 5 or tuple(latent.shape[:3]) != (1, 16, 4):
            raise ValueError("invalid LingBot latent chunk")
        final = index + 1 == self.chunk_count
        for pixels in self.decoder.push(latent, final=final):
            check()
            rgb = pixels_to_rgb(pixels)
            yield rgb, self.event({"type": "segment", "sequence_no": self.segment_index,
                "frame_start": self.frame_start, "fps": self.request["fps"],
                "timestamp_seconds": self.frame_start / self.request["fps"],
                "latest_committed_chunk": index})
            self.frame_start += rgb.shape[0]
            self.segment_index += 1
        self.next_chunk += 1
        if final:
            if self.frame_start != self.request["num_frames"]:
                raise RuntimeError("decoded frame count differs from request")
            event = {"type": "completed", "frame_count": self.frame_start,
                     "segment_count": self.segment_index, "fps": self.request["fps"],
                     "weights_id": metadata["weights_id"]}
        else:
            event = {"type": "progress", "chunk_index": index,
                     "chunk_count": self.chunk_count,
                     "control_sequence": metadata["control_sequence"]}
        yield torch.empty((0, 1, 1, 3), dtype=torch.uint8), self.event({**event, "ack_chunk": index})
        self.last_access = monotonic()

    def event(self, value):
        return {"schema": SCHEMA, "generation_id": self.request["generation_id"],
                "started_ns": self.started_ns, **value}

    def close(self):
        self.decoder.close()

