"""Reusable model-side helpers for OmniFlow RequestCache inputs."""

from typing import Any, Dict, Iterable, Optional, Tuple

import torch

from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_EMBS_KEY,
    SEQUENCE_INPUT_IDS_KEY,
)


MULTIMODAL_FILL_MASK_KEY = "multimodal_fill_mask"


class MultimodalEmbeddingOverlayMixin:
    """Model-side contract for graph-safe multimodal embedding replacement.

    Put this mixin before the concrete SGLang/HF model in the MRO.  A model
    declares checkpoint defaults with ``multimodal_pad_token_ids`` and may set
    ``_omni_model_config`` to a config object.  RequestCache discovers the
    methods below without knowing the concrete architecture.
    """

    multimodal_pad_token_ids: Tuple[int, ...] = ()
    multimodal_pad_token_config_names: Tuple[str, ...] = (
        "image_pad_token_id", "audio_pad_token_id", "video_pad_token_id",
        "image_token_id", "audio_token_id", "video_token_id",
    )

    def get_multimodal_pad_token_ids(self) -> Tuple[int, ...]:
        values = list(self.multimodal_pad_token_ids)
        config = getattr(self, "_omni_model_config", None)
        if config is None:
            config = getattr(self, "config", None)
        for name in self.multimodal_pad_token_config_names:
            value = getattr(config, name, None) if config is not None else None
            if value is None:
                continue
            if isinstance(value, (list, tuple, set)):
                values.extend(value)
            else:
                values.append(value)
        return tuple(sorted({int(value) for value in values if value is not None}))

    def _init_model_forward_input_buffers(self) -> Dict[str, Tuple[int, torch.dtype]]:
        """Declare the fixed-shape mask buffer synthesized by RequestCache."""
        return {MULTIMODAL_FILL_MASK_KEY: (1, torch.bool)}

    @staticmethod
    def overlay_multimodal_embeddings(
        input_embeds: torch.Tensor,
        cached_embeds: torch.Tensor,
        fill_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Overlay cached modality rows using CUDA-Graph-safe fixed shapes."""
        mask = fill_mask.view(-1, 1)
        if mask.device != input_embeds.device or mask.dtype != torch.bool:
            mask = mask.to(device=input_embeds.device, dtype=torch.bool)
        if cached_embeds.device != input_embeds.device or cached_embeds.dtype != input_embeds.dtype:
            cached_embeds = cached_embeds.to(
                device=input_embeds.device, dtype=input_embeds.dtype
            )
        if cached_embeds.shape != input_embeds.shape:
            raise RuntimeError(
                f"cached embedding shape {tuple(cached_embeds.shape)} != "
                f"native embedding shape {tuple(input_embeds.shape)}"
            )
        if mask.shape[0] != input_embeds.shape[0]:
            raise RuntimeError(
                f"multimodal mask length {mask.shape[0]} != input length "
                f"{input_embeds.shape[0]}"
            )
        # Boolean advanced indexing performs a dynamic-sized nonzero().
        # torch.where keeps capture and replay shapes identical.
        return torch.where(mask, cached_embeds, input_embeds)

    def merge_request_cache_embeddings(
        self,
        native_embeds: torch.Tensor,
        forward_batch: Any,
        *,
        cached_key: str = SEQUENCE_INPUT_EMBS_KEY,
        mask_key: str = MULTIMODAL_FILL_MASK_KEY,
    ) -> torch.Tensor:
        """Merge RequestCache modality rows into already-computed embeddings.

        Missing cached embeddings means no override.  A cached tensor without
        a mask is the legacy contract where the cache already contains the
        complete embedding sequence, so it is returned directly.
        """
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        cached_embeds = inputs.get(cached_key)
        if cached_embeds is None:
            return native_embeds
        fill_mask = inputs.get(mask_key)
        if fill_mask is None or not self.get_multimodal_pad_token_ids():
            return cached_embeds
        return self.overlay_multimodal_embeddings(
            native_embeds, cached_embeds, fill_mask
        )

    def _default_native_token_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute CUDA-Graph-safe native token embeddings for standard LLMs."""
        vocab_size = getattr(self, "vocab_size", None)
        if vocab_size is None:
            config = getattr(self, "config", None)
            vocab_size = getattr(config, "vocab_size", None) if config is not None else None
        safe_ids = (
            input_ids.clamp(min=0, max=int(vocab_size) - 1)
            if vocab_size is not None and int(vocab_size) > 0
            else input_ids.clamp(min=0)
        )
        embed_getter = getattr(self, "get_embed_tokens", None) or getattr(
            self, "get_input_embeddings", None
        )
        if callable(embed_getter):
            return embed_getter()(safe_ids)
        inner_model = getattr(self, "model", None)
        embed_tokens = getattr(inner_model, "embed_tokens", None)
        if callable(embed_tokens):
            return embed_tokens(safe_ids)
        raise AttributeError(
            f"{type(self).__name__} must expose get_embed_tokens(), "
            "get_input_embeddings(), or model.embed_tokens for native prefill embeddings"
        )

    def resolve_prefill_embeddings(
        self,
        input_ids: torch.Tensor,
        forward_batch: Any,
        *,
        native_embed_fn: Optional[Any] = None,
        cached_key: str = SEQUENCE_INPUT_EMBS_KEY,
        mask_key: str = MULTIMODAL_FILL_MASK_KEY,
        fallback_cached_key: Optional[str] = None,
    ) -> Optional[torch.Tensor]:
        """Compose CUDA-Graph-safe prefill embeddings from native tokens and RequestCache.

        When ``native_embed_fn`` is provided, it is always used to build the base
        embeddings (for example, packed text/codec token layouts). Otherwise,
        returns ``None`` when no cached modality embeddings are present so the
        underlying model can take its normal token-ID path.
        """
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        cached = inputs.get(cached_key)
        if cached is None and fallback_cached_key is not None:
            cached = inputs.get(fallback_cached_key)
            if cached is not None:
                cached_key = fallback_cached_key
        if native_embed_fn is not None:
            native = native_embed_fn(input_ids)
            if cached is None:
                return native
            return self.merge_request_cache_embeddings(
                native, forward_batch, cached_key=cached_key, mask_key=mask_key
            )
        if cached is None:
            return None
        fill_mask = inputs.get(mask_key)
        if fill_mask is None or not self.get_multimodal_pad_token_ids():
            return cached
        native = self._default_native_token_embeddings(input_ids)
        return self.merge_request_cache_embeddings(
            native, forward_batch, cached_key=cached_key, mask_key=mask_key
        )

    def prepare_prefill_graph_body_inputs(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
    ) -> Dict[str, Any]:
        """Default prefill CUDA-Graph body-input adapter over static RequestCache views."""
        del positions
        embeddings = self.resolve_prefill_embeddings(input_ids, forward_batch)
        if embeddings is None:
            return {}
        return {"input_embeds": embeddings}

    @staticmethod
    def select_token_features(features, input_ids, token_ids):
        """Consume additive features only at their declared modality tokens.

        Sparse history holes deliberately leave the input buffer untouched.
        Fixed-shape selection suppresses stale values (including NaNs) without
        mutating that buffer, and remains safe during CUDA graph replay.
        """
        if features is None:
            return None
        if features.shape[0] != input_ids.numel():
            raise ValueError("feature rows must match the input token count")
        valid_ids = tuple(int(token_id) for token_id in token_ids if token_id is not None)
        if not valid_ids:
            return torch.zeros_like(features)
        mask = input_ids == valid_ids[0]
        for token_id in valid_ids[1:]:
            mask = mask | (input_ids == token_id)
        mask = mask.reshape(-1, *([1] * (features.ndim - 1)))
        return torch.where(mask, features, 0)

    @staticmethod
    def _zero_request_cache_rows(buffers, keys, buffer_offset: int, length: int):
        """Authoritatively initialize model-owned rows before one forward."""
        region = slice(buffer_offset, buffer_offset + length)
        updated = {}
        for key in keys:
            value = buffers.get(key)
            if isinstance(value, torch.Tensor):
                value[region].zero_()
                updated[key] = True
        return updated

    def fill_input_buffer_decode(
        self, *, buffers, req, decode_offset, generation_step=None,
        history_offset, buffer_offset, length
    ):
        """Use native token embeddings for text-only multimodal decode rows."""
        del req, decode_offset, generation_step, history_offset
        self._zero_request_cache_rows(
            buffers,
            (
                SEQUENCE_INPUT_IDS_KEY,
                SEQUENCE_INPUT_EMBS_KEY,
            ),
            buffer_offset,
            length,
        )
        return {}

    def capture_one_decode(self, forward_batch, model_runner) -> None:
        """Initialize every declared input during model CUDA Graph capture."""
        del model_runner
        for value in (
            getattr(forward_batch, "request_cache_input", {}) or {}
        ).values():
            if isinstance(value, torch.Tensor):
                value.zero_()
