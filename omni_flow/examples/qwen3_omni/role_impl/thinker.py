"""Omni Flow SGLang backend for the split Qwen3-Omni Thinker."""

from __future__ import annotations

from typing import Any, Dict

from omni_flow.compute_flow.llm.llm_backend import LlmBackend
from omni_flow.compute_flow.llm.multimodal_schema import (
    build_multimodal_mrope_prompt_declaration,
    configure_deepstack_mrope_schema,
)
from omni_flow.compute_flow.llm.request_schema import (
    parse_positive_int_param,
    register_sglang_model_package,
)
from omni_flow.examples.qwen3_omni.role_impl.encoders import DEEPSTACK_EMBEDS_KEY
from omni_flow.examples.qwen3_omni.role_impl.layout import (
    deepstack_layer_keys, MROPE_DECODE_BASE_KEY, MROPE_POSITIONS_KEY,
    TALKER_KV_CACHE,
)


_MODEL_PACKAGE = "omni_flow.examples.qwen3_omni.role_impl.modeling"
_MODEL_ARCH = "OmniQwen3OmniThinkerForCausalLM"
register_sglang_model_package(_MODEL_PACKAGE, arch=_MODEL_ARCH)


class Qwen3OmniThinkerBackend(LlmBackend):
    """Model schemas and native prompt service for token/probability output.

    Talker handoff and chat orchestration belong to the role below. Requests to
    this backend already carry graph-assembled token/modality inputs.
    """

    def _thinker_config(self) -> Dict[str, Any]:
        root = dict(self.model_config or {})
        return dict(root.get("thinker_config") or root)

    def _deepstack_layers(self):
        vision = dict(self._thinker_config().get("vision_config") or {})
        return deepstack_layer_keys(len(vision.get("deepstack_visual_indexes") or []))

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        configure_deepstack_mrope_schema(
            request_cache_config,
            model_hidden_size=model_hidden_size,
            model_dtype=model_dtype,
            mrope_positions_key=MROPE_POSITIONS_KEY,
            packed_deepstack_key=DEEPSTACK_EMBEDS_KEY,
            deepstack_layer_names=self._deepstack_layers(),
            split_deepstack_layers=True,
        )

    def _native_talker_cursor(self):
        return None

    def _native_talker_prefix_enabled(self):
        return False

    def _native_user_header(self):
        return []

    def _native_prompt_hook(self):
        # Startup only. The capsule retains Rust model code; request dispatch
        # and history reads never call this Python factory.
        import json
        from omni_qwen3_omni_input_native import position_service
        declaration, config = build_multimodal_mrope_prompt_declaration(
            model_section=self._thinker_config(),
            all_cache_info=self.all_cache_info,
            mrope_positions_key=MROPE_POSITIONS_KEY,
            mrope_decode_base_key=MROPE_DECODE_BASE_KEY,
            packed_deepstack_key=DEEPSTACK_EMBEDS_KEY,
            controls=["image_grid_thw", "video_grid_thw", "second_per_grid_ts",
                      "audio_feature_lengths", "image_count", "video_count", "audio_count"],
            token_id_keys=("image_token_id", "video_token_id", "vision_start_token_id",
                           "audio_token_id", "audio_start_token_id"),
            deepstack_layer_names=self._deepstack_layers(),
            split_deepstack_layers=True,
            include_position_id_per_seconds=True,
            required_forward_token_ids=self.config.get("required_forward_token_ids", ()),
            user_header=self._native_user_header(),
            append_inputs=bool(self.config.get("append_inputs", False)),
            session_hold=bool(self.config.get("session_hold", False)),
        )
        cursor = None
        if cursor is not None or self._native_talker_prefix_enabled():
            config["talker_prefix"] = True
            declaration.update(request_context=True, input_context=["input_extra_infos"], prefix_limit=True)
            declaration["metadata_fields"].extend(["talker_history", "talker_prompt_start_len"])
        return declaration, position_service(json.dumps(config), cursor)



class Qwen3OmniThinkerRole(Qwen3OmniThinkerBackend):
    """External-encoder Thinker with prefix/KV cache and Talker handoff."""

    def _configure_server_args_before_model_metadata(self):
        super()._configure_server_args_before_model_metadata()
        import json
        # This composite checkpoint declares the turn terminator at the root,
        # not as text-config EOS. The token-only backend has no tokenizer to
        # supply that former default to SGLang's normal stop handling.
        eos = self.model_config.get("im_end_token_id")
        if type(eos) is not int or eos < 0:
            raise ValueError("Thinker requires checkpoint im_end_token_id")
        overrides = json.loads(self.server_args.json_model_override_args or "{}")
        overrides.setdefault("eos_token_id", eos)
        self.server_args.json_model_override_args = json.dumps(overrides)


    def _native_talker_prefix_enabled(self):
        return getattr(self, "_thinker_pd_stage", "unified") != "decode"

    def _native_user_header(self):
        # The checkpoint declares these role tokens explicitly. Generate
        # consumes token IDs; request tokenization belongs to Entry and is
        # deliberately disabled in the SGLang backend.
        header = [self.model_config.get(name) for name in ("im_start_token_id", "user_token_id")]
        if any(type(value) is not int or value < 0 for value in header):
            raise ValueError("Thinker requires checkpoint im_start_token_id and user_token_id")
        return header

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        backend_params = config["backend_params"]
        self._talker_bridge_streaming_enabled = bool(
            backend_params.pop("talker_bridge_streaming_enabled", True)
        )
        self._talker_bridge_chunk_tokens = parse_positive_int_param(
            backend_params, "talker_bridge_chunk_tokens", 8
        )
        self._talker_bridge_initial_chunk_tokens = parse_positive_int_param(
            backend_params,
            "talker_bridge_initial_chunk_tokens",
            self._talker_bridge_chunk_tokens,
        )
        self._talker_continuous_stream_enabled = bool(
            backend_params.pop("talker_continuous_stream_enabled", False)
        )
        self._skip_text_only_hidden_states = bool(
            backend_params.pop("skip_text_only_hidden_states", False)
        )
        raw_stage = str(backend_params.pop("thinker_pd_stage", "unified") or "unified").strip().lower()
        if raw_stage not in ("unified", "prefill", "decode"):
            raise ValueError(
                f"thinker_pd_stage must be 'unified', 'prefill', or 'decode', got {raw_stage!r}"
            )
        self._thinker_pd_stage = raw_stage
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)


    def _install_native_generate(self):
        # Startup declaration only. The shared native selector uses the same
        # request flag for capture, allocation and first-prompt export.
        if getattr(self, "_thinker_pd_stage", "unified") != "decode":
            options = self.config.setdefault("scheduler_options", {})
            options["return_hidden_states"] = "all"
            hidden_ctrl = (
                "_omni_need_thinker_hidden"
                if getattr(self, "_skip_text_only_hidden_states", False)
                else "audio_enabled"
            )
            self.config.setdefault("auxiliary_output_controls", {})["hidden_states"] = hidden_ctrl
            layer = int((self.model_config.get("talker_config") or {}).get("accept_hidden_layer", 24))
            self.config["prefill_input_export"] = dict(
                context_field="thinker_prompt_context", enabled_control="audio_enabled",
                start_metadata="talker_prompt_start_len", input_ids_field="talker_prompt_ids",
                history_fields={MROPE_POSITIONS_KEY: "talker_prompt_mrope_positions"},
                content=dict(source="hidden_states", target="talker_prompt_content",
                             output=f"accept-hidden/layer={layer}/bf16/mrope-v1"))
        super()._install_native_generate()

    def _native_business_hook(self):
        from omni_qwen3_omni_input_native import thinker_service
        init_tok = getattr(
            self,
            "_talker_bridge_initial_chunk_tokens",
            self._talker_bridge_chunk_tokens,
        )
        cont = bool(getattr(self, "_talker_continuous_stream_enabled", False))
        skip_txt = bool(getattr(self, "_skip_text_only_hidden_states", False))
        pd_stage = getattr(self, "_thinker_pd_stage", "unified")
        res = self.memory_manager._resources.export_output_service()
        if pd_stage != "unified":
            return thinker_service(
                self._talker_bridge_chunk_tokens,
                self._talker_bridge_streaming_enabled,
                res,
                init_tok,
                cont,
                skip_txt,
                pd_stage,
            )
        if cont or skip_txt:
            return thinker_service(
                self._talker_bridge_chunk_tokens,
                self._talker_bridge_streaming_enabled,
                res,
                init_tok,
                cont,
                skip_txt,
            )
        try:
            return thinker_service(
                self._talker_bridge_chunk_tokens,
                self._talker_bridge_streaming_enabled,
                res,
                init_tok,
            )
        except TypeError:
            return thinker_service(
                self._talker_bridge_chunk_tokens,
                self._talker_bridge_streaming_enabled,
                res,
            )


__all__ = ["Qwen3OmniThinkerRole"]
