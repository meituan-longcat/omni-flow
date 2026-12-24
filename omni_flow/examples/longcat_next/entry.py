"""LongCat Next startup declarations for native chat and model-catalog routes.

The example Rust policy owns reference audio placement, generation suffixes and
sampling presets. Shared native graph results decode the declared text channels
and retain decoder media fields until successful system completion.
"""


import mimetypes
import uuid
from typing import Any, Dict


from omni_flow.control_flow import native
from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.compute_flow.entry.native_route import PreparedChatHttpRoute, RustHttpRoute


_VOICE_CLONE_SYSTEM_PROMPT = (
    "Replicate the voice in the audio clip to formulate an answer."
)


_OPENAI_MODELS: Dict[str, Dict[str, Any]] = {
    "longcat-next-chat": {
        "family": "longcat-next", "family_label": "LongCat Next",
        "task": "dialog", "task_label": "Dialog",
        "mode": "chat", "mode_label": "Chat",
        "input_modalities": ["text", "image", "audio"],
        "output_modalities": ["text"],
        "sampling_params": {"max_new_tokens": 32, "temperature": 0.0},
        "multimodal_sampling_params": {
            "max_new_tokens": 128, "temperature": 0.0, "top_p": 1.0, "top_k": 1,
        },
    },
    "longcat-next-image": {
        "family": "longcat-next", "family_label": "LongCat Next",
        "task": "image_generation", "task_label": "Image Generation",
        "mode": "image", "mode_label": "Generate image",
        "input_modalities": ["text"],
        "output_modalities": ["image"],
        "sampling_params": {
            "max_new_tokens": 324, "temperature": 0.0, "top_p": 1.0, "top_k": 1,
        },
        "input_extra_infos": {
            "gen_image": True, "token_w": 18, "token_h": 18, "cfg_scale": 1.8,
            "multi_sampling_params": {
                "temperature": 0.5, "top_p": 0.75, "top_k": 1024,
                "repetition_penalty": 1.0,
            },
        },
        "generation_suffix": "<longcat_img_start>",
        "text_only": True,
    },
    "longcat-next-speech": {
        "family": "longcat-next", "family_label": "LongCat Next",
        "task": "speech_generation", "task_label": "Speech Generation",
        "mode": "speech", "mode_label": "Generate speech",
        "input_modalities": ["text", "audio"],
        "output_modalities": ["audio"],
        "sampling_params": {
            "max_new_tokens": 512, "temperature": 0.2, "top_p": 0.85,
            "top_k": 20, "repetition_penalty": 1.1,
        },
        "input_extra_infos": {
            "gen_audio": True, "delay": 0,
            "multi_sampling_params": {
                "temperature": 0.5, "top_p": 0.85, "top_k": 5,
                "repetition_penalty": 1.3,
            },
        },
        "generation_suffix": "<longcat_audiogen_start>",
        "reference_audio_system_prompt": _VOICE_CLONE_SYSTEM_PROMPT,
    },
}



_REQUEST_CONVERTER = native().RustImplementation("longcat_next.chat_envelope", {"models": _OPENAI_MODELS})


def build_openai_envelope(payload):
    """SDK convenience; HTTP binds the native converter directly."""
    return _REQUEST_CONVERTER.transform(payload)


mimetypes.init()
_MEDIA_TYPES = {extension.removeprefix("."): mime for extension, mime in mimetypes.types_map.items()
                if mime.startswith(("image/", "audio/"))}


class Entry(EntryImpl):
    OUTPUT_PROTOCOLS = {'send_request': {'kind': 'tokens',
                      'tools': True,
                      'terminal_fields': [{'name': 'image_file'}, {'name': 'audio_file'}],
                      'channels': [{'request_parser': True,
                                    'token_ids_field': 'output_tokens',
                                    'text_field': 'output_text'},
                                   {'request_parser': True,
                                    'token_ids_field': 'output_tokens_i',
                                    'text_field': 'output_text_i'},
                                   {'request_parser': True,
                                    'token_ids_field': 'output_tokens_a',
                                    'text_field': 'output_text_a'}]}}

    def __init__(self, graph_path, config: Dict, **kwargs):
        super().__init__(
            graph_path=graph_path,
            config=config,
            server_register_query_interval=0.1,
            auto_start_outer_http=False,
            **kwargs,
        )
        self._instance_id = uuid.uuid4().hex
        self.start_outer_http(mount_models=False, extra_routes=(
            ("POST", "/v1/chat/completions", self._handle_openai_chat),
            ("GET", "/v1/models", self._handle_openai_models),
        ))

    _handle_openai_models = RustHttpRoute("entry.models", config=lambda entry: {
        "models": _OPENAI_MODELS, "instance_id": entry._instance_id,
    })

    _handle_openai_chat = PreparedChatHttpRoute(_REQUEST_CONVERTER, chat_options={
        "output_text_keys": ["output_text", "output_text_i", "output_text_a"],
        "media_fields": ["image_file", "audio_file"], "media_frame_kinds": ["finish"],
        "extension_fields": ["replay_token", "replay_token_i", "replay_token_a"],
    })
    GRAPH_HTTP_MEDIA_TYPES = _MEDIA_TYPES
