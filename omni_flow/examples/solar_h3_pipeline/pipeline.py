"""Decoder-owned temporal session; media encoding belongs to the Muxer Role."""

from time import monotonic
import torch

from .contracts import SCHEMA, geometry
from .decoder import IncrementalVideoDecoder
from .media import pixels_to_rgb


class DecoderSession:
    def __init__(self, vae, metadata, *, device):
        self.request = metadata["request"]
        self.started_ns = metadata["started_ns"]
        self.decode_latents, self.rollout_latents, self.expected_decoded = geometry(self.request["num_frames"])
        self.decoder = IncrementalVideoDecoder(vae, total_latents=self.decode_latents, device=device)
        self.next_chunk = self.frame_start = self.segment_index = 0
        self.last_access = monotonic()

    def push(self, latent, metadata, *, check):
        if metadata["request"] != self.request or metadata["chunk_index"] != self.next_chunk:
            raise ValueError("decoder generation identity or chunk order changed")
        self.last_access = monotonic()
        index = self.next_chunk
        offset = index * 5
        valid = min(5, self.decode_latents - offset)
        if tuple(latent.shape) != (1, 24, 5, 48, 84) or valid <= 0:
            raise ValueError("invalid H3 latent chunk shape/index")
        for pixels in self.decoder.push(latent[:, :, :valid], final=offset + valid == self.decode_latents):
            check()
            pixels = pixels[:, :, :max(0, self.request["num_frames"] - self.frame_start)]
            if not pixels.shape[2]:
                continue
            rgb = pixels_to_rgb(pixels)
            yield rgb, self.event({"type": "segment", "sequence_no": self.segment_index,
                "frame_start": self.frame_start, "fps": self.request["fps"],
                "timestamp_seconds": self.frame_start / self.request["fps"],
                "latest_committed_chunk": index})
            self.frame_start += rgb.shape[0]
            self.segment_index += 1
        check()
        self.next_chunk += 1
        if self.next_chunk == self.rollout_latents // 5:
            if self.decoder.emitted != self.expected_decoded or self.frame_start != self.request["num_frames"]:
                raise RuntimeError("video frame count differs from admitted geometry")
            event = {"type": "completed", "frame_count": self.frame_start,
                     "segment_count": self.segment_index, "fps": self.request["fps"],
                     "weights_id": metadata["weights_id"]}
        else:
            event = {"type": "progress", "chunk_index": index,
                     "chunk_count": self.rollout_latents // 5,
                     "control_sequence": metadata["control_sequence"]}
        # An explicit end-of-chunk packet also acknowledges chunks for which
        # temporal lookahead has not yet produced any pixels. Never omit it.
        yield torch.empty((0, 1, 1, 3), dtype=torch.uint8), self.event({**event, "ack_chunk": index})
        self.last_access = monotonic()

    def event(self, value):
        return {"schema": SCHEMA, "generation_id": self.request["generation_id"],
                "started_ns": self.started_ns, **value}

    def close(self):
        self.decoder.close()
