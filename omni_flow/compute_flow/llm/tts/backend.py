"""TTS specialization of OmniFlow's native SGLang backend."""

from __future__ import annotations

import hashlib
import json
import logging
from copy import deepcopy
from typing import Any, Dict, Mapping, Tuple

import torch

from omni_flow.compute_flow.llm.sglang_backend import (
    SglangBackend,
    parse_request_cache_layout_declarations,
)
from omni_flow.control_flow.support.async_iterator import close_async_iterator

from .conditioning import TTS_CONDITION_TOKEN_ID, split_conditioning_spans
from .request import parse_tts_request
from .streaming import CodecFrameChunker
from .types import TtsRequest


logger = logging.getLogger(__name__)


class TtsSglangBackend(SglangBackend):
    """Use ``SglangBackend`` for TTS batching, KV, CUDA graph and streaming.

    ``prepare_conditioning`` is the TTS-only prompt interface.  It returns real
    prompt IDs plus sparse speaker/reference conditioning spans.  Normal text
    embeddings are constructed in model forward; only the marked spans are
    overlaid from ``history_input_embs``.  ``model.sample`` returns both codec
    codes and the feedback embedding for the next AR step.
    """

    model_family: str
    audio_code_width: int
    stream_audio_codes: bool = False
    codec_chunk_frames: int = 25
    # Text-only/VoiceDesign requests still need a fixed-width zero staging
    # tensor; the model-side mask keeps normal rows on native token lookup.
    _always_dense_join_emb = True

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        self.configure_runtime()
        params = config["backend_params"]
        declared_request_cache_config = params.get("request_cache_config")
        if not isinstance(declared_request_cache_config, Mapping):
            raise ValueError(
                "TTS backend_params.request_cache_config must be an explicitly "
                "declared, self-contained mapping"
            )
        # Generic history binding runs before the model hook and normalizes its
        # runtime schema. Validate against this untouched authoring snapshot so
        # that framework injection cannot hide a partial YAML declaration.
        self._authored_tts_request_cache_config = deepcopy(
            dict(declared_request_cache_config)
        )
        configured_family = (
            str(params.pop("model_family", self.model_family))
            .replace("-", "_")
            .lower()
        )
        if configured_family not in self.family_aliases():
            raise ValueError(
                f"{type(self).__name__} does not support "
                f"model_family={configured_family!r}"
            )
        self.default_max_new_tokens = int(params.pop("default_max_new_tokens", 2048))
        self.codec_chunk_frames = int(
            params.pop("codec_chunk_frames", self.codec_chunk_frames)
        )
        self.initial_codec_chunk_frames = int(
            params.pop("initial_codec_chunk_frames", 0)
        )
        if self.stream_audio_codes and self.codec_chunk_frames <= 0:
            raise ValueError("codec_chunk_frames must be > 0 for streaming TTS")
        if self.initial_codec_chunk_frames < 0:
            raise ValueError("initial_codec_chunk_frames must be >= 0")
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def configure_runtime(self) -> None:
        """Hook for model-local config registration before SGLang starts."""

    def family_aliases(self) -> set[str]:
        return {self.model_family}

    def normalize_request(self, raw: Any) -> TtsRequest:
        """Parse a request using only the model-independent TTS contract."""
        return parse_tts_request(raw, model_family=self.model_family)

    def conditioning_aux_info(self, requests: list[Any]) -> Dict[str, Any]:
        """Build model-owned metadata for the colocated conditioning hook."""
        return {"requests": requests}

    def sampling_overrides(
        self, request: Any, sampling: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Return model-specific native SGLang sampling fields."""
        del request, sampling
        return {}

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        """Validate the complete TTS schema authored in backend YAML.

        This hook deliberately does not register or append fields: doing so
        would make a dangling/partial YAML declaration appear valid only after
        framework history injection.
        """

        authored = getattr(
            self, "_authored_tts_request_cache_config", request_cache_config
        )
        required_sections = (
            "request_cache_name_dtype_dim",
            "request_cache_input_names",
            "request_cache_output_names",
            "request_cache_server_output_names",
            "request_cache_feedback_names",
        )
        missing_sections = [name for name in required_sections if name not in authored]
        if missing_sections:
            raise ValueError(
                "TTS request_cache_config must be self-contained; missing "
                f"sections: {missing_sections}"
            )

        layout = parse_request_cache_layout_declarations(
            authored["request_cache_name_dtype_dim"]
        )
        expected_layout = {
            self.history_input_ids_key: ("int32", 1),
            self.history_input_hash_ids_key: ("int32", 1),
            self.history_input_embs_key: (
                str(model_dtype).lower().removeprefix("torch."),
                int(model_hidden_size),
            ),
            "audio_codes": ("int64", int(self.audio_code_width)),
        }
        invalid_layout = {
            name: {"expected": expected, "actual": layout.get(name)}
            for name, expected in expected_layout.items()
            if layout.get(name) != expected
        }
        if invalid_layout:
            raise ValueError(
                "TTS request_cache_name_dtype_dim is incomplete or mismatched: "
                f"{invalid_layout}"
            )

        expected_members = {
            "request_cache_input_names": {
                self.history_input_ids_key,
                self.history_input_embs_key,
            },
            "request_cache_output_names": {
                self.history_input_ids_key,
                self.history_input_hash_ids_key,
                self.history_input_embs_key,
                "audio_codes",
            },
            "request_cache_server_output_names": {"audio_codes"},
        }
        for section_name, required_names in expected_members.items():
            values = authored[section_name]
            if not isinstance(values, (list, tuple)):
                raise ValueError(f"TTS {section_name} must be a list or tuple")
            missing_names = required_names.difference(values)
            if missing_names:
                raise ValueError(
                    f"TTS {section_name} is missing fields: "
                    f"{sorted(missing_names)}"
                )

        expected_feedback = [self.history_input_embs_key]
        configured_feedback = authored["request_cache_feedback_names"]
        if not isinstance(configured_feedback, (list, tuple)) or list(
            configured_feedback
        ) != expected_feedback:
            raise ValueError(
                "TTS request_cache_config requires exactly "
                f"request_cache_feedback_names={expected_feedback!r}, got "
                f"{configured_feedback!r}"
            )

    @staticmethod
    def _raw_request(values: Mapping[str, Any]) -> Any:
        return values.get(
            "tts_request", values.get("input_request", values.get("request_spec"))
        )

    def parse_request(self, meta: Any, input_params: Dict[str, Any]):
        """Validate once and emit the controls consumed by the native graph."""
        values = self.memory_manager.get_real_tensor(input_params)
        raw = self._raw_request(values)
        if raw is None:
            raise ValueError("parse_request requires tts_request")
        request = self.normalize_request(raw)
        raw_json = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        sampling = request.sampling.to_dict()
        max_new_tokens = int(
            sampling.pop("max_new_tokens", None) or self.default_max_new_tokens
        )
        seed = sampling.pop("seed", None)
        if seed is not None:
            sampling["sampling_seed"] = int(seed)
        sampling["max_new_tokens"] = max_new_tokens
        sampling.setdefault("temperature", 0.8)
        sampling.setdefault("top_p", 0.8)
        sampling.update(self.sampling_overrides(request, sampling))
        extra = {
            "tts_request": raw_json,
            "model_family": self.model_family,
        }
        content_hash = (
            int.from_bytes(
                hashlib.blake2b(raw_json.encode(), digest_size=4).digest(), "little"
            )
            & 0x7FFFFFFF
        )
        yield self.memory_manager.wrap_output_for_return(
            {
                "parsed_request": raw_json,
                "request_step": -1,
                "request_hash": content_hash,
                "max_new_tokens": max_new_tokens,
                "sampling_params": json.dumps(sampling),
                "input_extra_infos": json.dumps(extra, ensure_ascii=False),
            }
        )

    async def prepare_conditioning(
        self,
        batch: Dict[str, Tuple[Any, Dict[str, Any]]],
        batch_rid: str,
    ) -> Dict[str, Dict[str, Any]]:
        """Batch prompt preparation without using the generic role interface.

        The SGLang engine call is only a transport to the colocated model.  A
        model hook returns a dense temporary tensor together with real prompt
        IDs; this method exposes only rows marked with
        ``TTS_CONDITION_TOKEN_ID`` to ``join_input``.
        """
        dispatch_ids = list(batch)
        if not dispatch_ids:
            return {}
        requests: list[Any] = []
        request_hashes: list[int] = []
        metas: list[Any] = []
        for dispatch_id in dispatch_ids:
            meta, wrapped = batch[dispatch_id]
            metas.append(meta)
            values = self.memory_manager.get_real_tensor(wrapped)
            raw = self._raw_request(values)
            if raw is None:
                raise ValueError("prepare_conditioning requires parsed_request")
            requests.append(raw)
            request_hashes.append(int(values.get("request_hash", 0)))

        ret = await self.engine.embedding_lookup(
            batch_rid,
            text_list=None,
            input_ids_list=[[TTS_CONDITION_TOKEN_ID] for _ in dispatch_ids],
            aux_info=self.conditioning_aux_info(requests),
        )
        if ret is None:
            raise RuntimeError("TTS conditioning engine returned no result")
        real = self.memory_manager.get_real_tensor(ret)
        embeddings = real["embs"]
        ids_tensor = real["input_ids"]
        offsets = real["input_ids_offset"]
        bounds = [int(value) for value in offsets.tolist()]
        if len(bounds) != len(dispatch_ids) + 1:
            raise RuntimeError("TTS prompt preparation returned invalid offsets")

        results: Dict[str, Dict[str, Any]] = {}
        for index, dispatch_id in enumerate(dispatch_ids):
            lo, hi = bounds[index], bounds[index + 1]
            prompt_ids = ids_tensor[lo:hi]
            prompt_id_list = [int(value) for value in prompt_ids.tolist()]
            spans = split_conditioning_spans(prompt_id_list, embeddings[lo:hi])
            if spans:
                row_count = sum(span.length for span in spans)
                conditioning = self.memory_manager.create_output(
                    "modality_emb",
                    req_id=metas[index].gc_id,
                    session_id=metas[index].session_id,
                    shape=(row_count, int(embeddings.shape[1])),
                    dtype=embeddings.dtype,
                    device="cpu",
                )
                cursor = 0
                for span in spans:
                    conditioning[cursor : cursor + span.length].copy_(
                        span.embedding.to(device="cpu")
                    )
                    cursor += span.length
            base_hash = request_hashes[index]
            result = {
                "full_text_ids": prompt_ids,
                "modality_count": len(spans),
            }
            if spans:
                result.update(
                    {
                        "modality_emb": conditioning,
                        "modality_offset": [span.offset for span in spans],
                        "modality_source_length": [span.length for span in spans],
                        "pad_token_id": [TTS_CONDITION_TOKEN_ID for _ in spans],
                        "hash_id": [
                            (base_hash ^ (span.offset * 2654435761)) & 0x7FFFFFFF
                            for span in spans
                        ],
                    }
                )
            results[dispatch_id] = self.memory_manager.wrap_output_for_return(result)
        return results

    async def generate(self, meta: Any, input_params: Dict[str, Any]):
        """Map SGLang ``audio_codes`` server tensors to decoder codec frames."""
        input_values = self.memory_manager.get_real_tensor(input_params)
        initial_chunk_frames = self._request_initial_chunk_frames(input_values)
        codec_chunk_frames = self._request_codec_chunk_frames(input_values)
        chunker = (
            CodecFrameChunker(codec_chunk_frames, initial_chunk_frames)
            if self.stream_audio_codes
            else None
        )
        pending: torch.Tensor | None = None
        sequence_no = 0
        generated_frame_count = 0
        base_iterator = super().generate(meta, input_params)
        try:
            async for frame in base_iterator:
                values = self.memory_manager.get_real_tensor(frame)
                codes = values.get("audio_codes")
                if codes is not None:
                    codes = torch.as_tensor(codes, dtype=torch.long).cpu()
                    if codes.ndim == 1:
                        codes = codes.unsqueeze(0)
                    # Native model hooks mark semantic EOS rows with -1.
                    codes = codes[(codes >= 0).all(dim=-1)]
                    if codes.numel():
                        if chunker is None:
                            pending = (
                                codes
                                if pending is None
                                else torch.cat((pending, codes), 0)
                            )
                finished = bool(values.get("finish"))
                if chunker is not None:
                    for chunk in chunker.push(codes, final=finished):
                        generated_frame_count += int(chunk.codes.shape[0])
                        yield self._codec_frame(
                            chunk.codes,
                            meta,
                            sequence_no=sequence_no,
                            is_final=chunk.is_final,
                            input_values=input_values,
                            generated_frame_count=generated_frame_count,
                        )
                        sequence_no += 1
                    if finished:
                        if sequence_no == 0:
                            raise RuntimeError(
                                "TTS generation finished without audio codes"
                            )
                        return
                elif finished:
                    if pending is None or pending.numel() == 0:
                        raise RuntimeError(
                            "TTS generation finished without audio codes"
                        )
                    generated_frame_count = int(pending.shape[0])
                    yield self._codec_frame(
                        pending,
                        meta,
                        sequence_no=sequence_no,
                        is_final=True,
                        input_values=input_values,
                        generated_frame_count=generated_frame_count,
                    )
                    return
        finally:
            await close_async_iterator(base_iterator)

    def _request_codec_chunk_frames(self, values: Mapping[str, Any]) -> int:
        """Model hook for a per-request streaming chunk size."""
        del values
        return self.codec_chunk_frames

    def _request_initial_chunk_frames(self, values: Mapping[str, Any]) -> int:
        """Resolve the request override transported through SGLang metadata."""
        configured = self.initial_codec_chunk_frames
        extra = values.get("input_extra_infos")
        try:
            if isinstance(extra, str):
                extra = json.loads(extra)
            if not isinstance(extra, Mapping):
                return configured
            raw = extra.get("tts_request")
            if isinstance(raw, str):
                raw = json.loads(raw)
            if not isinstance(raw, Mapping):
                return configured
            value = raw.get("initial_codec_chunk_frames")
            value = 0 if value is None else int(value)
            return configured if value <= 0 else value
        except (TypeError, ValueError, json.JSONDecodeError):
            return configured

    def _codec_frame(
        self,
        codes: torch.Tensor,
        meta: Any,
        *,
        sequence_no: int,
        is_final: bool,
        input_values: Mapping[str, Any] | None = None,
        generated_frame_count: int | None = None,
    ) -> Any:
        codes = codes.detach().to(device="cpu").contiguous()
        shared_codes = self.memory_manager.create_output(
            "audio_codes",
            req_id=meta.gc_id,
            session_id=meta.session_id,
            shape=tuple(codes.shape),
            dtype=codes.dtype,
            device="cpu",
        )
        shared_codes.copy_(codes)
        input_values = input_values or {}
        generation_id = self.codec_generation_id(input_values, meta)
        frame_count = int(codes.shape[0])
        if generated_frame_count is None:
            generated_frame_count = frame_count
        output = {
            "audio_codes": shared_codes,
            "sequence_no": sequence_no,
            "is_final": is_final,
            "frame_count": frame_count,
            # Segments share an HTTP session but are independent AR
            # generations. Never leak decoder state between their prompts.
            "generation_id": generation_id,
            # Cross-role frames are flat. The decoder accepts JSON text
            # and reconstructs the model-specific mapping locally.
            "decoder_context": json.dumps(
                self.codec_decoder_context(input_values, meta),
                separators=(",", ":"),
            ),
        }
        metadata = self.codec_frame_metadata(
            input_values,
            meta,
            sequence_no=sequence_no,
            is_final=is_final,
            frame_count=frame_count,
            generated_frame_count=int(generated_frame_count),
        )
        if metadata:
            output["decoder_metadata"] = json.dumps(
                metadata,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        return self.memory_manager.wrap_output_for_return(output)

    def codec_frame_metadata(
        self,
        values: Mapping[str, Any],
        meta: Any,
        *,
        sequence_no: int,
        is_final: bool,
        frame_count: int,
        generated_frame_count: int,
    ) -> Dict[str, Any]:
        """Hook for checkpoint metadata attached to a decoded audio chunk."""
        del values, meta, sequence_no, is_final, frame_count, generated_frame_count
        return {}

    def codec_generation_id(
        self, values: Mapping[str, Any], meta: Any
    ) -> str:
        """Hook for segment identity transported to a stateful decoder."""
        del values
        graph_meta = getattr(meta, "meta", None)
        generation_id = (
            graph_meta.get("generation_id")
            if isinstance(graph_meta, Mapping)
            else None
        )
        return str(generation_id or meta.gc_id)

    def codec_decoder_context(
        self, values: Mapping[str, Any], meta: Any
    ) -> Dict[str, Any]:
        """Hook for model-specific decoder metadata.

        The common backend owns transport and streaming.  Concrete model
        families add only the small amount of state their decoder needs.
        """
        del values, meta
        return {
            "model_family": self.model_family,
            "stream": self.stream_audio_codes,
        }
