"""RequestParser / Encoder / Diffusion / Decoder / Muxer actor integration."""

import json
import torch

from omni_flow.compute_flow.utils.graph_io import parse_json_value as parse_json
from omni_flow.compute_flow.decoder.streaming_video.roles import (
    StreamingVideoDecoderRoleBase,
    StreamingVideoDiffusionRoleBase,
    StreamingVideoEncoderRoleBase,
)
from omni_flow.compute_flow.decoder.streaming_video.video_mux import StreamingVideoMuxRole

from .camera import CameraController
from .conditions import prepare_condition, validate_condition
from .contracts import SCHEMA, latent_geometry
from .loading import load_decoder, load_diffusion, load_encoder
from .pipeline import DecoderSession
from .sampler import sample_chunks


from omni_flow.compute_flow.entry.preprocess.native_role import NativeRequestRole


class LingBotRequestParserRole(NativeRequestRole):
    REQUEST_IMPLEMENTATION = "lingbot_world.parse_request"

    def native_request_config(self):
        return {"max_frames": int((self.config.get("backend_params") or {}).get("max_frames", 9600))}


class LingBotEncoderRole(StreamingVideoEncoderRoleBase):
    def _load_encoder(self, params):
        return load_encoder(params)

    def _prepare_condition(self, request):
        return prepare_condition(request, self.components, device=self.device)

    def _format_encoded_values(self, values, metadata):
        values["stream_geometry"] = json.dumps(values["stream_geometry"])
        return super()._format_encoded_values(values, metadata)


class LingBotDiffusionRole(StreamingVideoDiffusionRoleBase):
    VIDEO_SCHEMA = SCHEMA

    def _load_diffusion(self, params):
        return load_diffusion(params)

    def _validate_condition(self, values, request):
        values["stream_geometry"] = parse_json(values["stream_geometry"], "stream_geometry")
        return validate_condition(values, request)

    def _create_camera(self, request):
        return CameraController(fps=request.fps, pause_when_idle=request.pause_when_idle)

    def _chunk_count(self, request):
        return latent_geometry(request.num_frames)[2]

    def _sample_chunks(self, values, request, *, camera, check):
        with torch.no_grad():
            return sample_chunks(self.runtime, values, request, camera=camera, check=check)


class LingBotDecoderRole(StreamingVideoDecoderRoleBase):
    DECODER_SESSION_THREAD_NAME = "lingbot-decoder-state"

    def _load_decoder(self, params):
        return load_decoder(params)

    def _create_decoder_session(self, metadata):
        return DecoderSession(self.vae, metadata, device=self.device)


class LingBotMuxRole(StreamingVideoMuxRole):
    """LingBot graph role name for the common streaming video mux."""
