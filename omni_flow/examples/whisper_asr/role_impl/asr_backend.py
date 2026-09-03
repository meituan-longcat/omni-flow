"""SGLang decoder role for split Whisper ASR."""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping

import torch

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.utils import logging
from sglang.srt.models.registry import ModelRegistry
from omni_flow.examples.whisper_asr.role_impl.modeling.processor import (
    build_whisper_decoder_prefix,
)

_MODEL_PACKAGE = "omni_flow.examples.whisper_asr.role_impl.modeling"
# The actor can import SGLang's registry before Ray applies the environment to
# engine subprocesses. Register explicitly here; subprocesses use
# SGLANG_EXTERNAL_MODEL_PACKAGE from resource.yaml.
ModelRegistry.register(_MODEL_PACKAGE, overwrite=True)
logger = logging.getLogger(__name__)


class WhisperSglangBackend(SglangBackend):
    """Stream Whisper decoder tokens from precomputed encoder hidden states."""

    _SAMPLING_KEYS = {
        "max_new_tokens",
        "stop",
        "stop_token_ids",
        "stop_regex",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "frequency_penalty",
        "presence_penalty",
        "repetition_penalty",
        "min_new_tokens",
        "n",
        "ignore_eos",
        "skip_special_tokens",
        "spaces_between_special_tokens",
        "no_stop_trim",
        "stream_interval",
        "logit_bias",
        "sampling_seed",
        "timestamp_granularities",
    }

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        params = config["backend_params"]
        self.default_max_new_tokens = int(params.pop("default_max_new_tokens", 256))
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def _configure_server_args_before_model_metadata(self) -> None:
        # Generic split-tower SGLang startup is language-only. Whisper still
        # needs native encoder-decoder scheduler metadata and the MM processor,
        # even though the expensive audio encoder runs in a separate role.
        self.server_args.enable_multimodal = True
        # SGLang disables its native Whisper radix cache because the scheduler
        # normally expands encoder positions internally. OmniFlow has already
        # exposed that complete layout before allocating Global Param KV, so the
        # external OmniFlow radix adapter must remain enabled to consume it.
        self.server_args.disable_radix_cache = False
        if hasattr(self.server_args, "model_config"):
            delattr(self.server_args, "model_config")

    def _prepare_generate_input_params(
        self, *, input_params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Materialize Whisper's scheduler KV layout before common matching."""

        encoder_hidden_states = input_params.get("encoder_hidden_states")
        if encoder_hidden_states is None:
            raise ValueError("Whisper decoder requires encoder_hidden_states")
        if (
            not isinstance(encoder_hidden_states, torch.Tensor)
            or encoder_hidden_states.ndim != 2
        ):
            raise ValueError(
                "Whisper encoder_hidden_states must have shape "
                "[encoder_tokens, hidden]"
            )
        encoder_hidden_states = encoder_hidden_states.detach().to("cpu").clone(
            memory_format=torch.contiguous_format
        )

        prepared = dict(input_params)
        prepared["encoder_hidden_states"] = encoder_hidden_states
        if not self._has_kv_cache:
            return prepared

        from sglang.srt.managers.mm_utils import hash_feature

        decoder_ids = self._coerce_token_ids(input_params.get("input_ids"))
        if not decoder_ids:
            raise ValueError("Whisper global KV requires a decoder prefix")
        encoder_len = int(encoder_hidden_states.shape[0])
        expected_len = int(self._sglang_model_config.hf_config.max_source_positions)
        if encoder_len != expected_len:
            raise ValueError(
                "Whisper encoder output length must equal max_source_positions: "
                f"got {encoder_len}, expected {expected_len}"
            )
        page_size = int(self.server_args.page_size)
        if encoder_len % page_size != 0:
            raise ValueError(
                "Whisper Global KV requires a page-aligned encoder range: "
                f"encoder_len={encoder_len}, page_size={page_size}"
            )

        feature_hash = int(hash_feature(encoder_hidden_states))
        # Preserve the full 64-bit content hash entropy. These values are cache
        # identities only; real decoder token IDs are carried separately in
        # ``input_ids`` and are the only IDs seen by model forward.
        encoder_hash_ids = [
            (
                feature_hash
                ^ ((position + 1) * 0x9E3779B97F4A7C15)
            ) & 0xFFFFFFFFFFFFFFFF
            for position in range(encoder_len)
        ]
        expanded_ids = [0] * encoder_len + decoder_ids
        input_ids_key = (
            "joined_input_ids"
            if prepared.get("joined_input_ids") is not None
            else "input_ids"
        )
        prepared[input_ids_key] = expanded_ids
        prepared["joined_hash_ids"] = encoder_hash_ids + decoder_ids
        prepared["prefill_len"] = len(expanded_ids)
        return prepared

    def _engine_generate_extra_kwargs(self, *, input_params, plan):
        """Attach split-encoder states using Whisper's SGLang MM contract."""

        states = input_params["encoder_hidden_states"]
        expanded = bool(self._has_kv_cache)
        if expanded:
            encoder_len = int(states.shape[0])
            logger.info(
                "[whisper.kv_layout] total_len=%d encoder_len=%d "
                "prefix_len=%d engine_prefix_len=%d extend_len=%d",
                plan.prefill_len,
                encoder_len,
                plan.prefix_len,
                plan.engine_prefix_len,
                plan.engine_extend_len,
            )
        return {
            "audio_data": [
                {
                    "format": "precomputed_embedding",
                    "feature": states,
                    "kv_layout_expanded": expanded,
                    "encoder_pad_token_id": 0,
                }
            ]
        }

    def _adjust_matched_prefix_len(
        self,
        *,
        meta,
        input_params: Dict[str, Any],
        history_hash_ids,
        prefix_len: int,
        prefill_len: int,
    ) -> int:
        """Treat Whisper's encoder cross-KV range as one atomic cache unit.

        SGLang can resume after the encoder range only when all encoder cross-KV
        entries exist.  A page-aligned hit inside that range cannot be consumed:
        ``ScheduleBatch.prepare_encoder_info_extend`` deliberately accepts only
        zero or the complete encoder prefix.
        """

        del meta, input_params, history_hash_ids, prefill_len
        encoder_len = int(self._sglang_model_config.hf_config.max_source_positions)
        if 0 < prefix_len < encoder_len:
            return 0
        # SGLang's encoder-decoder scheduler can consume either no encoder KV
        # or the complete encoder range.  It cannot resume from a boundary
        # inside the short decoder-control prefix: after the common decode seam
        # moves a full hit back by one token, ``prepare_encoder_info_extend``
        # would subtract the encoder length from that partial decoder extend
        # and produce a negative token count.  Reuse the complete encoder KV,
        # then recompute the decoder-control prefix as one ordinary extend.
        if prefix_len > encoder_len:
            return encoder_len
        return prefix_len

    @staticmethod
    def _request_object(params: Mapping[str, Any]) -> Dict[str, Any]:
        raw = params.get("input_request", params)
        if isinstance(raw, str):
            raw = json.loads(raw)
        if not isinstance(raw, Mapping):
            raise TypeError("input_request must be a JSON object")
        return dict(raw)

    @staticmethod
    def _audio_payload(request: Mapping[str, Any]) -> Any:
        for key in ("audio", "audio_url", "audio_path"):
            if request.get(key) is not None:
                value = request[key]
                if isinstance(value, Mapping):
                    value = value.get("url") or value.get("data")
                return value
        for message in request.get("messages", []):
            content = message.get("content", []) if isinstance(message, Mapping) else []
            if not isinstance(content, list):
                continue
            for chunk in content:
                if not isinstance(chunk, Mapping):
                    continue
                if chunk.get("type") not in {"audio_url", "input_audio", "audio"}:
                    continue
                value = chunk.get(
                    "audio_url", chunk.get("input_audio", chunk.get("audio"))
                )
                if isinstance(value, Mapping):
                    value = value.get("url") or value.get("data")
                if value is not None:
                    return value
        raise ValueError("Whisper request contains no audio payload")

    def _decoder_controls(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        sampling = dict(request.get("sampling_params") or {})
        max_new_tokens = int(
            request.get("max_new_tokens")
            or sampling.get("max_new_tokens")
            or self.default_max_new_tokens
        )
        filtered = {
            key: value for key, value in sampling.items() if key in self._SAMPLING_KEYS
        }
        filtered.update(
            {
                "max_new_tokens": max_new_tokens,
                "language": str(request.get("language") or "en"),
                "task": str(request.get("task") or "transcribe"),
            }
        )
        if request.get("timestamp_granularities") is not None:
            filtered["timestamp_granularities"] = request["timestamp_granularities"]
        filtered.setdefault("temperature", 0.0)
        filtered.setdefault("top_p", 1.0)
        filtered.setdefault("skip_special_tokens", True)
        # Force one-token callbacks. SGLang may still combine bytes into an
        # empty text delta, but output_tokens remains token-granular.
        filtered["stream_interval"] = 1
        return filtered

    def parse_request(self, meta: RequestMeta, input_params: Dict[str, Any]):
        del meta
        params = self.memory_manager.get_real_tensor(input_params)
        request = self._request_object(params)
        audio = self._audio_payload(request)
        controls = self._decoder_controls(request)
        input_ids = build_whisper_decoder_prefix(
            tokenizer=self.engine.tokenizer_manager.tokenizer,
            hf_config=self._sglang_model_config.hf_config,
            language=controls.get("language"),
            task=controls.get("task"),
            timestamps=controls.get("timestamp_granularities"),
        )
        yield self.memory_manager.wrap_output_for_return(
            {
                "audio": audio,
                "input_ids": input_ids,
                "sampling_params": json.dumps(controls, ensure_ascii=False),
            }
        )


__all__ = ["WhisperSglangBackend"]
