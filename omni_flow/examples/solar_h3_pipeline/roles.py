"""RequestParser / Encoder / Diffusion / Decoder / Muxer actor integration."""

import torch

from omni_flow.compute_flow.decoder.streaming_video.roles import (
    StreamingVideoDecoderRoleBase,
    StreamingVideoDiffusionRoleBase,
    StreamingVideoEncoderRoleBase,
)
from omni_flow.compute_flow.decoder.streaming_video.video_mux import StreamingVideoMuxRole

from .camera import CameraController
from .conditions import build_inputs, prepare_condition, validate_condition
from .contracts import SCHEMA, geometry
from .loading import load_decoder, load_diffusion, load_encoder
from .pipeline import DecoderSession
from .sampler import sample_chunks


from omni_flow.compute_flow.entry.preprocess.native_role import NativeRequestRole


class SolarH3RequestParserRole(NativeRequestRole):
    REQUEST_IMPLEMENTATION = "solar_h3.parse_request"

    def native_request_config(self):
        return {"max_frames": int((self.config.get("backend_params") or {}).get("max_frames", 9600))}


class SolarH3EncoderRole(StreamingVideoEncoderRoleBase):
    def _load_encoder(self, params):
        return load_encoder(params)

    def _prepare_condition(self, request):
        return prepare_condition(request, self.components, device=self.device)

    def _format_encoded_values(self, values, metadata):
        values["camera_K"] = values.pop("K")
        return super()._format_encoded_values(values, metadata)


class SolarH3DiffusionRole(StreamingVideoDiffusionRoleBase):
    VIDEO_SCHEMA = SCHEMA

    def _load_diffusion(self, params):
        return load_diffusion(params)

    def _validate_condition(self, values, request):
        values["K"] = values.pop("camera_K")
        return validate_condition(values, request.num_frames)

    def _create_camera(self, request):
        return CameraController(fps=request.fps)

    def _chunk_count(self, request):
        return geometry(request.num_frames)[1] // 5

    def _sample_chunks(self, values, request, *, camera, check):
        with torch.no_grad():
            inputs, noise, rng = build_inputs(
                values, self.runtime.silence, request, device=self.runtime.device
            )
        return sample_chunks(
            self.runtime.model, inputs, noise, generator=rng, check=check, camera=camera
        )


class SolarH3DecoderRole(StreamingVideoDecoderRoleBase):
    DECODER_SESSION_THREAD_NAME = "solar-decoder-state"

    def _load_decoder(self, params):
        return load_decoder(params)

    def _create_decoder_session(self, metadata):
        return DecoderSession(self.vae, metadata, device=self.device)


class SolarH3MuxRole(StreamingVideoMuxRole):
    """Solar-H3 graph role name for the common streaming video mux."""
