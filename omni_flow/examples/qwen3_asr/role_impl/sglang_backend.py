"""Request hooks for split-tower Qwen3-ASR."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

# Ray may deserialize this actor after SGLang's global registries have already
# been imported. Register the checkpoint config before ServerArgs calls
# AutoConfig.from_pretrained(), then idempotently register the model package in
# this process. SGLANG_EXTERNAL_MODEL_PACKAGE remains set for Engine subprocesses.
from omni_flow.examples.qwen3_asr.role_impl.modeling import (
    configuration_qwen3_asr as _configuration_qwen3_asr,  # noqa: F401
)
from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from sglang.srt.models.registry import ModelRegistry

_MODEL_PACKAGE = "omni_flow.examples.qwen3_asr.role_impl.modeling"
_MODEL_ARCH = "Qwen3ASRSplitForConditionalGeneration"
if _MODEL_ARCH not in ModelRegistry.get_supported_archs():
    ModelRegistry.register(_MODEL_PACKAGE, overwrite=True)


class Qwen3ASRSglangBackend(SglangBackend):
    _MODALITY_TOKEN_KEYS = {
        "image": (),
        "video": (),
        "audio": ("audio_token_id", "audio_token_index"),
    }

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        """Resolve the Qwen3-ASR decoder width in its explicit cache schema."""

        del model_dtype
        placeholder = "${OMNI_FLOW_MODEL_HIDDEN_SIZE}"
        entries = request_cache_config.get("request_cache_name_dtype_dim", [])
        resolved_entries = []
        for entry in entries:
            if not isinstance(entry, str):
                resolved_entries.append(entry)
                continue
            parts = [part.strip() for part in entry.split(",")]
            if len(parts) == 3 and parts[0] == "history_input_embs":
                # Always trust the checkpoint-derived decoder width. This also
                # overrides a stale same-named environment variable that the
                # generic YAML loader may have expanded before actor creation.
                parts[2] = str(model_hidden_size)
                resolved_entries.append(",".join(parts))
            else:
                resolved_entries.append(
                    entry.replace(placeholder, str(model_hidden_size))
                )
        request_cache_config["request_cache_name_dtype_dim"] = resolved_entries

    def _resolve_token_id_by_name(self, tokenizer, attr: str):
        if attr in ("audio_token_id", "audio_token_index"):
            return tokenizer.convert_tokens_to_ids("<|audio_pad|>")
        return None

    def _messages_to_prompt_ids(
        self,
        messages: List[Dict[str, Any]],
        tokenizer,
        raw_text: bool = False,
        request: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        del messages, raw_text
        request = request or {}
        language = str(request.get("language") or "en").strip().lower()
        language = "Chinese" if language in ("zh", "cn", "chinese") else "English"
        prompt = (
            "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>"
            "<|im_end|>\n<|im_start|>assistant\n"
            f"language {language}<asr_text>"
        )
        encoded = tokenizer(prompt, add_special_tokens=False)
        return list(
            encoded.input_ids if hasattr(encoded, "input_ids") else encoded["input_ids"]
        )

    def _canonicalize_sampling_params(self, req_obj: Dict[str, Any]) -> None:
        params = req_obj.setdefault("sampling_params", {})
        if float(params.get("temperature", 0.0) or 0.0) == 0.0:
            params["temperature"] = 0.01
        params.setdefault("top_p", 1.0)


__all__ = ["Qwen3ASRSglangBackend"]
