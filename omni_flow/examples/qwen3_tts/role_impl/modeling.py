"""Native SGLang model hooks for Qwen3-TTS."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Any, Callable

import torch

from omni_flow.compute_flow.llm.modeling_base import MultimodalEmbeddingOverlayMixin
from omni_flow.examples.qwen3_tts.compat import register_qwen3_tts_hf_config
from omni_flow.compute_flow.llm.tts.conditioning import TTS_CONDITION_TOKEN_ID
from omni_flow.compute_flow.llm.tts.modeling import (
    combine_decode_feedback_embeddings,
    hash_audio_code_rows,
    mask_finished_audio_codes,
    resolve_decode_feedback_embeddings,
)
from omni_flow.compute_flow.llm.tts.sampling import (
    new_sampling_seed,
)
from omni_flow.examples.qwen3_tts.request import normalize_qwen3_tts_request
from omni_flow.examples.qwen3_tts.role_impl.sampling import (
    derive_qwen3_tts_sampling_seeds,
)
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_EMBS_KEY,
    SEQUENCE_INPUT_HASH_IDS_KEY,
    SEQUENCE_INPUT_IDS_KEY,
)

register_qwen3_tts_hf_config()
from omni_flow.examples.qwen3_tts.role_impl.sglang_model import (  # noqa: E402
    Qwen3TTSTalker as _BaseQwen3TTSTalker,
)
from omni_flow.examples.qwen3_tts.role_impl.request_utils import (  # noqa: E402
    QWEN3_TTS_TASK_BASE,
    QWEN3_TTS_TASK_CUSTOM_VOICE,
    build_instruct_ids,
    build_qwen3_tts_state,
    encode_voice_reference,
    validate_model_task,
)

class Qwen3TTSTalker(MultimodalEmbeddingOverlayMixin, _BaseQwen3TTSTalker):
    """Add sparse prompt preparation and native model.sample hooks."""

    multimodal_pad_token_ids = (TTS_CONDITION_TOKEN_ID,)

    def get_input_token_domain(self):
        from omni_flow.compute_flow.llm.input_tokens import InputTokenDomain
        vocab = int(self.config.vocab_size)
        width = vocab + 1
        end = (int(self.config.text_vocab_size) + 1) * width
        if end > TTS_CONDITION_TOKEN_ID:
            raise ValueError("packed text/codec IDs overlap the conditioning marker")
        return InputTokenDomain(((0, vocab), (width, end),
                                 (TTS_CONDITION_TOKEN_ID, TTS_CONDITION_TOKEN_ID + 1)))

    _tts_wrapper: Any = None
    _codec_repetition_state_attr = "_omni_qwen3_tts_seen_codec_tokens"
    _default_codec_repetition_penalty = 1.05
    _reserved_codec_token_count = 1024

    @staticmethod
    def _normalize_predictor_graph_batch_sizes(
        server_args: object, *, max_batch_size: int
    ) -> tuple[int, ...]:
        from omni_flow.compute_flow.llm.backends.sglang.initialization import decode_graph_batch_sizes
        raw = decode_graph_batch_sizes(server_args)
        if raw == ():
            return ()
        if raw is None:
            raw = (1, 2, 4, *range(8, max_batch_size + 1, 4))
        sizes = sorted(
            {int(size) for size in raw if 1 <= int(size) <= max_batch_size}
        )
        if not sizes or sizes[-1] != max_batch_size:
            sizes.append(max_batch_size)
        return tuple(sizes)

    def _ensure_tts_wrapper(self) -> Any:
        if self._tts_wrapper is not None:
            return self._tts_wrapper
        from omni_flow.examples.qwen3_tts.compat import load_qwen3_tts_processor

        from qwen_tts import Qwen3TTSModel
        from sglang.srt.runtime_context import get_model
        checkpoint = get_model().model_path
        defaults_path = os.path.join(checkpoint, "generation_config.json")
        generate_defaults = {}
        if os.path.exists(defaults_path):
            with open(defaults_path, encoding="utf-8") as file:
                value = json.load(file)
            if isinstance(value, dict):
                generate_defaults = value
        self._tts_wrapper = Qwen3TTSModel(
            model=self,
            processor=load_qwen3_tts_processor(checkpoint),
            generate_defaults=generate_defaults,
        )
        return self._tts_wrapper

    def _ensure_speech_tokenizer(self) -> None:
        """Load reference-audio tokenizer only for Base voice cloning."""
        if self.speech_tokenizer is not None:
            return
        from sglang.srt.runtime_context import get_model
        from qwen_tts import Qwen3TTSTokenizer

        checkpoint = get_model().model_path
        device = str(next(self.parameters()).device)
        dtype = next(self.parameters()).dtype
        self.load_speech_tokenizer(
            Qwen3TTSTokenizer.from_pretrained(
                os.path.join(checkpoint, "speech_tokenizer"),
                device_map=device,
                dtype=dtype,
            )
        )

    def _encode_prompt_token(
        self, *, text_id: int | None = None, codec_id: int | None = None
    ) -> int:
        """Encode a reversible text/codec pair into one positive int32 ID."""
        if text_id is not None and not 0 <= int(text_id) < int(self.config.text_vocab_size):
            raise ValueError("text token outside text embedding vocabulary")
        if codec_id is not None and not 0 <= int(codec_id) < int(self.config.vocab_size):
            raise ValueError("codec token outside codec embedding vocabulary")
        if text_id is None:
            if codec_id is None:
                raise ValueError("Qwen3-TTS prompt token has no component")
            return int(codec_id)
        width = int(self.config.vocab_size) + 1
        codec_component = (
            int(self.config.vocab_size) if codec_id is None else int(codec_id)
        )
        token = (int(text_id) + 1) * width + codec_component
        if token >= TTS_CONDITION_TOKEN_ID:
            raise ValueError("Qwen3-TTS virtual prompt token exceeds int32 range")
        return token

    @staticmethod
    def _token_list(value: torch.Tensor) -> list[int]:
        return [int(token) for token in value.reshape(-1).tolist()]

    def _build_prompt_plan(
        self, state, wrapper, *, ref_code=None, ref_text: str | None = None
    ):
        """Return reversible native IDs and rows requiring sparse overlay."""
        input_id_tensor = wrapper._tokenize_texts(
            [wrapper._build_assistant_text(state.text)]
        )[0]
        input_ids = self._token_list(input_id_tensor)
        instruct = build_instruct_ids(wrapper, state.instructions)
        instruct_ids = self._token_list(instruct) if instruct is not None else []

        plan = [self._encode_prompt_token(text_id=token) for token in instruct_ids]
        plan.extend(
            self._encode_prompt_token(text_id=token) for token in input_ids[:3]
        )

        language_id = self._resolve_language_id(
            language=state.language,
            voice=state.voice.lower() if state.voice else None,
        )
        if language_id is None:
            codec_prefix = [
                int(self.config.codec_nothink_id),
                int(self.config.codec_think_bos_id),
                int(self.config.codec_think_eos_id),
            ]
        else:
            codec_prefix = [
                int(self.config.codec_think_id),
                int(self.config.codec_think_bos_id),
                int(language_id),
                int(self.config.codec_think_eos_id),
            ]

        has_speaker = state.task_type in (
            QWEN3_TTS_TASK_BASE,
            QWEN3_TTS_TASK_CUSTOM_VOICE,
        )
        codec_rows: list[int | None] = [*codec_prefix]
        speaker_row = len(codec_rows) if has_speaker else None
        if has_speaker:
            codec_rows.append(None)
        codec_rows.extend(
            [int(self.config.codec_pad_id), int(self.config.codec_bos_id)]
        )

        special_positions: list[int] = []
        for row, codec_id in enumerate(codec_rows[:-1]):
            text_id = (
                int(self.root_config.tts_bos_token_id)
                if row == len(codec_rows) - 2
                else int(self.root_config.tts_pad_token_id)
            )
            if speaker_row is not None and row == speaker_row:
                special_positions.append(len(plan))
                plan.append(TTS_CONDITION_TOKEN_ID)
            else:
                plan.append(
                    self._encode_prompt_token(text_id=text_id, codec_id=codec_id)
                )

        body_text = input_ids[3:-5]
        tts_eos = int(self.root_config.tts_eos_token_id)
        tts_pad = int(self.root_config.tts_pad_token_id)
        codec_pad = int(self.config.codec_pad_id)
        codec_bos = int(self.config.codec_bos_id)

        has_icl = (
            state.task_type == QWEN3_TTS_TASK_BASE
            and ref_code is not None
            and not state.x_vector_only_mode
        )
        if has_icl:
            ref_id = wrapper._tokenize_texts(
                [wrapper._build_ref_text(ref_text)]
            )[0]
            text_rows = [*self._token_list(ref_id)[3:-2], *body_text, tts_eos]
            # Official Qwen3-TTS ref codes are [frames, codebooks].
            vq_count = int(ref_code.shape[0])
            if state.non_streaming_mode:
                plan.extend(
                    self._encode_prompt_token(text_id=token, codec_id=codec_pad)
                    for token in text_rows
                )
                plan.append(
                    self._encode_prompt_token(text_id=tts_pad, codec_id=codec_bos)
                )
                for _ in range(vq_count):
                    special_positions.append(len(plan))
                    plan.append(TTS_CONDITION_TOKEN_ID)
            else:
                codec_count = vq_count + 1
                # Streaming ICL consumes only text rows aligned with available
                # reference-code rows. Remaining text is fed back during AR
                # decoding instead of being duplicated in the prefill.
                for row in range(codec_count):
                    text_id = text_rows[row] if row < len(text_rows) else tts_pad
                    if row == 0:
                        plan.append(
                            self._encode_prompt_token(
                                text_id=text_id, codec_id=codec_bos
                            )
                        )
                    elif row < codec_count:
                        special_positions.append(len(plan))
                        plan.append(TTS_CONDITION_TOKEN_ID)
                    else:
                        plan.append(self._encode_prompt_token(text_id=text_id))
        elif state.non_streaming_mode:
            plan.extend(
                self._encode_prompt_token(text_id=token, codec_id=codec_pad)
                for token in [*body_text, tts_eos]
            )
            plan.append(
                self._encode_prompt_token(text_id=tts_pad, codec_id=codec_bos)
            )
        else:
            if not body_text:
                raise ValueError("Qwen3-TTS streaming prompt has no text tokens")
            plan.append(
                self._encode_prompt_token(text_id=body_text[0], codec_id=codec_bos)
            )

        return plan, special_positions

    def _build_trailing_text_hidden(self, state, wrapper) -> torch.Tensor:
        """Build the request-local text stream consumed during AR feedback."""
        pad_embedding = self._tts_pad_embedding().reshape(1, -1)
        if state.non_streaming_mode:
            return pad_embedding

        input_id = wrapper._tokenize_texts(
            [wrapper._build_assistant_text(state.text)]
        )[0].to(device=self.device, dtype=torch.long)
        body_ids = input_id[3:-5]
        eos_id = torch.tensor(
            [int(self.root_config.tts_eos_token_id)],
            device=self.device,
            dtype=torch.long,
        )

        if state.task_type == QWEN3_TTS_TASK_BASE:
            voice_prompt, ref_text = encode_voice_reference(wrapper, state)
            ref_codes = voice_prompt.get("ref_code")
            icl_mode = bool((voice_prompt.get("icl_mode") or [False])[0])
            if ref_codes is not None and icl_mode and not state.x_vector_only_mode:
                ref_id = wrapper._tokenize_texts(
                    [wrapper._build_ref_text(ref_text)]
                )[0].to(device=self.device, dtype=torch.long)
                text_ids = torch.cat([ref_id[3:-2], body_ids, eos_id])
                # codec_bos occupies the first aligned row, followed by one
                # row per reference codec frame.
                codec_rows = int(ref_codes[0].shape[0]) + 1
                if len(text_ids) <= codec_rows:
                    return pad_embedding
                trailing_ids = text_ids[codec_rows:]
            else:
                trailing_ids = torch.cat([body_ids[1:], eos_id])
        else:
            trailing_ids = torch.cat([body_ids[1:], eos_id])

        if trailing_ids.numel() == 0:
            return pad_embedding
        return self.text_projection(
            self.get_text_embeddings()(trailing_ids)
        ).reshape(-1, int(self.config.hidden_size))

    def _request_text_feedback(
        self, req: Any, generation_step: int
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Return trailing text, pad embedding and current step for one request."""
        cache_name = "_omni_qwen3_tts_text_feedback"
        cached = getattr(req, cache_name, None)
        if cached is None:
            raw = self._request_extra(req)
            request = normalize_qwen3_tts_request(raw)
            state = build_qwen3_tts_state(request)
            trailing = self._build_trailing_text_hidden(
                state, self._ensure_tts_wrapper()
            ).detach()
            pad = self._tts_pad_embedding().detach()
            cached = (trailing, pad)
            setattr(req, cache_name, cached)
        trailing, pad = cached
        return trailing, pad, int(generation_step)

    def _request_sampling_seeds(self, req: Any) -> tuple[int, int]:
        """Return stable semantic/subtalker seeds for one generation."""
        cache_name = "_omni_qwen3_tts_sampling_seeds"
        cached = getattr(req, cache_name, None)
        if cached is not None:
            return cached

        raw = self._request_extra(req)
        seed = raw.get("seed")
        if seed is None:
            cached = (new_sampling_seed(), new_sampling_seed())
        else:
            cached = derive_qwen3_tts_sampling_seeds(seed)
        setattr(req, cache_name, cached)
        return cached

    def _tts_pad_embedding(self) -> torch.Tensor:
        token = torch.tensor(
            [int(self.root_config.tts_pad_token_id)],
            device=self.device,
            dtype=torch.long,
        )
        return self.text_projection(self.get_text_embeddings()(token))[0]

    def _reference_vq_embeddings(self, ref_code: torch.Tensor) -> torch.Tensor:
        """Build only the multi-codebook rows used by Base ICL prompts."""
        codes = ref_code.to(device=self.device, dtype=torch.long)
        if codes.ndim != 2 or codes.shape[1] != int(self.config.num_code_groups):
            raise ValueError(
                "Qwen3-TTS reference codes must have shape [frames, codebooks]"
            )
        parts = [self.get_input_embeddings()(codes[:, 0])]
        parts.extend(
            embedding(codes[:, index])
            for index, embedding in enumerate(
                self.code_predictor.model.codec_embedding, start=1
            )
        )
        return torch.stack(parts, dim=0).sum(dim=0)

    def _prepare_sparse_prompt(self, state, wrapper):
        """Return prompt IDs and special rows without building full embeddings."""
        validate_model_task(self, state)
        ref_code = None
        ref_text = state.ref_text
        conditioning_rows: list[torch.Tensor] = []

        if state.task_type == QWEN3_TTS_TASK_CUSTOM_VOICE:
            pad_embedding = self._tts_pad_embedding()
            speaker_map = {
                str(name).lower(): int(token)
                for name, token in (getattr(self.config, "spk_id", None) or {}).items()
            }
            speaker = str(state.voice).lower()
            if speaker not in speaker_map:
                supported = ", ".join(sorted(speaker_map))
                raise ValueError(
                    f"Unsupported Qwen3-TTS speaker {state.voice!r}; "
                    f"supported speakers: {supported}"
                )
            speaker_token = torch.tensor(
                [speaker_map[speaker]], device=self.device, dtype=torch.long
            )
            conditioning_rows.append(
                pad_embedding + self.get_input_embeddings()(speaker_token)[0]
            )
        elif state.task_type == QWEN3_TTS_TASK_BASE:
            self._ensure_speech_tokenizer()
            pad_embedding = self._tts_pad_embedding()
            voice_prompt, ref_text = encode_voice_reference(wrapper, state)
            speaker_embedding = self.generate_speaker_prompt(voice_prompt)[0]
            conditioning_rows.append(
                pad_embedding + speaker_embedding.reshape(-1)
            )
            ref_codes = voice_prompt.get("ref_code")
            icl_mode = bool((voice_prompt.get("icl_mode") or [False])[0])
            if ref_codes is not None and icl_mode and not state.x_vector_only_mode:
                ref_code = ref_codes[0]
                vq_embeddings = self._reference_vq_embeddings(ref_code)
                if state.non_streaming_mode:
                    text_components = pad_embedding.expand_as(vq_embeddings)
                else:
                    input_ids = self._token_list(
                        wrapper._tokenize_texts(
                            [wrapper._build_assistant_text(state.text)]
                        )[0]
                    )
                    ref_ids = self._token_list(
                        wrapper._tokenize_texts(
                            [wrapper._build_ref_text(ref_text)]
                        )[0]
                    )
                    text_rows = [*ref_ids[3:-2], *input_ids[3:-5]]
                    text_rows.append(int(self.root_config.tts_eos_token_id))
                    vq_text_ids = [
                        text_rows[index + 1]
                        if index + 1 < len(text_rows)
                        else int(self.root_config.tts_pad_token_id)
                        for index in range(int(vq_embeddings.shape[0]))
                    ]
                    text_tensor = torch.tensor(
                        vq_text_ids, device=self.device, dtype=torch.long
                    )
                    text_components = self.text_projection(
                        self.get_text_embeddings()(text_tensor)
                    )
                conditioning_rows.extend(
                    (text_components + vq_embeddings).unbind(0)
                )

        prompt_ids, special_positions = self._build_prompt_plan(
            state, wrapper, ref_code=ref_code, ref_text=ref_text
        )
        if len(conditioning_rows) != len(special_positions):
            raise RuntimeError(
                "Qwen3-TTS sparse conditioning rows do not match prompt markers: "
                f"{len(conditioning_rows)} != {len(special_positions)}"
            )
        return prompt_ids, special_positions, conditioning_rows

    def _native_prompt_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Perform ordinary text/codec embedding lookup inside model forward."""
        vocab_size = int(self.config.vocab_size)
        width = vocab_size + 1
        is_condition = input_ids == TTS_CONDITION_TOKEN_ID
        is_virtual = (input_ids >= width) & ~is_condition
        encoded = torch.where(is_virtual, input_ids, torch.zeros_like(input_ids))
        text_ids = torch.div(encoded, width, rounding_mode="floor") - 1
        codec_parts = torch.remainder(encoded, width)

        raw_codec = ~is_virtual & ~is_condition
        has_virtual_codec = is_virtual & (codec_parts < vocab_size)
        codec_ids = torch.where(raw_codec, input_ids, codec_parts).clamp(
            min=0, max=vocab_size - 1
        )
        codec_embeds = self.get_input_embeddings()(codec_ids)
        has_codec = raw_codec | has_virtual_codec
        codec_embeds = torch.where(
            has_codec.unsqueeze(-1), codec_embeds, torch.zeros_like(codec_embeds)
        )

        safe_text_ids = text_ids.clamp(
            min=0, max=int(self.config.text_vocab_size) - 1
        )
        text_embeds = self.text_projection(
            self.get_text_embeddings()(safe_text_ids)
        )
        text_embeds = torch.where(
            is_virtual.unsqueeze(-1), text_embeds, torch.zeros_like(text_embeds)
        )
        return codec_embeds + text_embeds

    def prepare_prefill_graph_body_inputs(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
    ) -> dict[str, Any]:
        del positions
        return {
            "input_embeds": self.resolve_prefill_embeddings(
                input_ids,
                forward_batch,
                native_embed_fn=self._native_prompt_embeddings,
            )
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        input_embeds: torch.Tensor | None = None,
        input_embeds_are_projected: bool = False,
    ):
        forward_mode = forward_batch.forward_mode
        if forward_mode.is_extend():
            input_embeds = self.resolve_prefill_embeddings(
                input_ids,
                forward_batch,
                native_embed_fn=self._native_prompt_embeddings,
            )
        elif forward_mode.is_decode():
            input_embeds = resolve_decode_feedback_embeddings(
                input_ids,
                forward_batch,
                hidden_size=int(self.config.hidden_size),
                input_embeds=input_embeds,
            )
        return super().forward(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            input_embeds_are_projected=input_embeds_are_projected,
        )

    def fill_input_buffer_decode(
        self, *, buffers, req, decode_offset, generation_step,
        history_offset, buffer_offset, length
    ):
        """Preserve codec feedback; RequestCache owns the generic mask."""
        steps = getattr(self, "_request_cache_generation_steps", None)
        if steps is None:
            steps = {}
            self._request_cache_generation_steps = steps
        steps[id(req)] = int(generation_step)
        del buffers, decode_offset, history_offset, buffer_offset, length
        return {}

    def capture_one_decode(self, forward_batch, model_runner) -> None:
        """Initialize fixed-shape RequestCache inputs before graph capture."""
        del model_runner
        self.warmup_predictor_cuda_graphs()
        buffers = forward_batch.request_cache_input
        buffers[SEQUENCE_INPUT_IDS_KEY].zero_()
        buffers[SEQUENCE_INPUT_EMBS_KEY].zero_()
        steps = getattr(self, "_request_cache_generation_steps", None)
        if steps is None:
            steps = {}
            self._request_cache_generation_steps = steps
        for req in getattr(forward_batch, "reqs", ()) or ():
            steps[id(req)] = 0

    @staticmethod
    def _request_extra(req: Any) -> dict[str, Any]:
        value = getattr(req, "input_extra_infos", {}) or {}
        if isinstance(value, str):
            value = json.loads(value)
        raw = value.get("tts_request", {})
        return json.loads(raw) if isinstance(raw, str) else dict(raw)

    def _codec_seen_tokens(
        self,
        req: Any,
        *,
        vocab_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Preserve history across scheduler request wrapper reconstruction."""
        states = getattr(self, "_codec_repetition_states", None)
        if states is None:
            states = {}
            self._codec_repetition_states = states
        key = self._codec_repetition_request_key(req)
        if key in getattr(self, "_codec_repetition_finalized_keys", {}):
            return torch.zeros(vocab_size, dtype=torch.bool, device=device)
        seen = states.get(key)
        if (
            seen is None
            or seen.shape != (vocab_size,)
            or seen.dtype != torch.bool
        ):
            seen = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        elif seen.device != device:
            seen = seen.to(device=device)
        states[key] = seen
        return seen

    @staticmethod
    def _codec_repetition_request_key(req: Any) -> tuple[str, str]:
        raw = getattr(req, "input_extra_infos", {}) or {}
        if isinstance(raw, str):
            raw = json.loads(raw)
        omni = raw.get("omni_flow", {}) if isinstance(raw, dict) else {}
        return (
            str(getattr(req, "rid", id(req))),
            str(omni.get("session_id", "")),
        )

    def _start_codec_repetition_state(self, req: Any) -> None:
        """Reset a stable session/request key at its prefill boundary."""
        key = self._codec_repetition_request_key(req)
        getattr(self, "_codec_repetition_states", {}).pop(key, None)
        getattr(self, "_codec_repetition_finalized_keys", {}).pop(key, None)

    def _finalize_codec_repetition_state(self, req: Any) -> None:
        """Drop device history and reject post-terminal overlap updates."""
        key = self._codec_repetition_request_key(req)
        getattr(self, "_codec_repetition_states", {}).pop(key, None)
        finalized = getattr(self, "_codec_repetition_finalized_keys", None)
        if finalized is None:
            finalized = {}
            self._codec_repetition_finalized_keys = finalized
        finalized[key] = None
        # Bound the late-write guard in long-lived serving actors.
        while len(finalized) > 4096:
            finalized.pop(next(iter(finalized)))

    def _codec_repetition_penalties(
        self, reqs: list[Any]
    ) -> list[float]:
        penalties = []
        for req in reqs:
            raw = self._request_extra(req)
            value = raw.get("repetition_penalty")
            if value is None:
                value = self._default_codec_repetition_penalty
            penalty = float(value)
            if not 0 < penalty <= 2:
                raise ValueError("repetition_penalty must be in (0, 2]")
            penalties.append(penalty)
        return penalties

    def _apply_codec_repetition_penalty(
        self,
        logits: torch.Tensor,
        reqs: list[Any],
    ) -> None:
        """Apply repetition penalty only to generated semantic codec IDs."""
        if logits.ndim != 2 or logits.shape[0] != len(reqs):
            raise ValueError(
                "Qwen3-TTS semantic logits and requests must have matching batches"
            )
        penalties = self._codec_repetition_penalties(reqs)
        if all(value == 1.0 for value in penalties):
            return

        vocab_size = int(logits.shape[1])
        seen = torch.stack(
            [
                self._codec_seen_tokens(
                    req,
                    vocab_size=vocab_size,
                    device=logits.device,
                )
                for req in reqs
            ],
            dim=0,
        )
        scaling = torch.tensor(
            penalties,
            dtype=torch.float32,
            device=logits.device,
        ).unsqueeze(1)
        scores = logits.float()
        penalized = torch.where(scores < 0, scores * scaling, scores / scaling)
        logits.copy_(torch.where(seen, penalized, scores).to(logits.dtype))

    def _suppress_reserved_codec_tokens(self, logits: torch.Tensor) -> None:
        """Match the official talker generation contract for reserved IDs."""
        if logits.ndim != 2:
            raise ValueError("Qwen3-TTS semantic logits must be rank 2")
        vocab_size = int(self.config.vocab_size)
        if logits.shape[1] != vocab_size:
            raise ValueError(
                "Qwen3-TTS semantic logits width does not match the configured "
                f"vocabulary: {logits.shape[1]} != {vocab_size}"
            )
        reserved_start = vocab_size - self._reserved_codec_token_count
        if reserved_start < 0:
            raise ValueError(
                "Qwen3-TTS semantic vocabulary is smaller than its reserved "
                f"token range: {vocab_size} < {self._reserved_codec_token_count}"
            )
        eos = int(self.config.codec_eos_token_id)
        if not reserved_start <= eos < vocab_size:
            raise ValueError(
                "Qwen3-TTS codec EOS must be inside the reserved token range: "
                f"eos={eos}, reserved=[{reserved_start}, {vocab_size})"
            )
        eos_scores = logits[:, eos].clone()
        logits[:, reserved_start:].fill_(-float("inf"))
        logits[:, eos].copy_(eos_scores)

    def _record_sampled_codec_tokens(
        self,
        sampled: torch.Tensor,
        reqs: list[Any],
        *,
        vocab_size: int,
    ) -> None:
        """Commit the sampled semantic token before the next overlap step."""
        token_ids = sampled.reshape(-1).to(torch.int64)
        if token_ids.numel() != len(reqs):
            raise ValueError(
                "Qwen3-TTS sampled codec IDs and requests must have matching batches"
            )
        if token_ids.device.type == "cpu" and token_ids.numel():
            minimum = int(token_ids.min().item())
            maximum = int(token_ids.max().item())
            if minimum < 0 or maximum >= vocab_size:
                raise ValueError(
                    "Qwen3-TTS sampled semantic codec ID is outside the LM-head "
                    f"vocabulary: [{minimum}, {maximum}] vs {vocab_size}"
                )
        for index, req in enumerate(reqs):
            if self._codec_repetition_request_key(req) in getattr(
                self, "_codec_repetition_finalized_keys", {}
            ):
                continue
            seen = self._codec_seen_tokens(
                req,
                vocab_size=vocab_size,
                device=token_ids.device,
            )
            # sample_func selects from this exact codec vocabulary. Keeping the
            # update on-device avoids a synchronization in overlap scheduling.
            seen.scatter_(0, token_ids[index : index + 1], True)

    def sample(
        self,
        forward_batch: Any,
        sample_func: Callable,
        logits_output: Any,
    ):
        rows = []
        for req in forward_batch.reqs:
            raw = self._request_extra(req)
            semantic_seed, subtalker_seed = self._request_sampling_seeds(req)
            rows.append(
                SimpleNamespace(
                    data=SimpleNamespace(
                        semantic_sampling_seed=semantic_seed,
                        subtalker_dosample=bool(raw.get("subtalker_dosample", True)),
                        subtalker_temperature=float(
                            raw.get("subtalker_temperature", 0.9)
                        ),
                        subtalker_top_p=float(raw.get("subtalker_top_p", 1.0)),
                        subtalker_top_k=int(raw.get("subtalker_top_k", 50)),
                        subtalker_sampling_seed=subtalker_seed,
                    )
                )
            )
        self.prepare_decode_buffers(rows)
        forward_batch.sampling_info.sampling_seed = (
            self._semantic_sampling_seed_tensor[: len(rows)]
        )
        semantic_logits = logits_output.next_token_logits
        reqs = list(forward_batch.reqs)
        if not forward_batch.forward_mode.is_decode():
            for req in reqs:
                self._start_codec_repetition_state(req)
        self._apply_codec_repetition_penalty(semantic_logits, reqs)
        self._suppress_reserved_codec_tokens(semantic_logits)
        sampled = sample_func(logits_output, forward_batch)
        sampled = sampled[0] if isinstance(sampled, tuple) else sampled
        self._record_sampled_codec_tokens(
            sampled,
            reqs,
            vocab_size=int(semantic_logits.shape[1]),
        )
        positions = (
            forward_batch.positions
            if forward_batch.forward_mode.is_decode()
            else forward_batch.seq_lens - 1
        )
        codes, feedback = self.code_predictor_forward(
            sampled, logits_output.hidden_states, semantic_positions=positions
        )
        codes = codes.reshape(sampled.shape[0], -1).to(torch.int64)
        feedback_hash_ids = hash_audio_code_rows(sampled, codes)
        feedback = feedback.reshape(sampled.shape[0], -1)
        if forward_batch.forward_mode.is_decode():
            cached_steps = getattr(self, "_request_cache_generation_steps", {})
            generation_steps = []
            for req in forward_batch.reqs:
                step = cached_steps.pop(id(req), None)
                if step is None:
                    raise RuntimeError(
                        "Qwen3-TTS decode requires generation_step from RequestCache"
                    )
                generation_steps.append(int(step))
        else:
            generation_steps = [0] * len(forward_batch.reqs)
        feedback_rows = [
            self._request_text_feedback(req, step)
            for req, step in zip(forward_batch.reqs, generation_steps)
        ]
        feedback = combine_decode_feedback_embeddings(
            feedback,
            [row[0] for row in feedback_rows],
            [row[2] for row in feedback_rows],
            [row[1] for row in feedback_rows],
        )
        eos = sampled == int(self.config.codec_eos_token_id)
        for is_eos, req, step in zip(
            eos.reshape(-1).detach().cpu().tolist(), reqs, generation_steps, strict=True
        ):
            max_new_tokens = getattr(
                getattr(req, "sampling_params", None), "max_new_tokens", None
            )
            if is_eos or (
                max_new_tokens is not None and int(step) + 1 >= int(max_new_tokens)
            ):
                self._finalize_codec_repetition_state(req)
        codes = mask_finished_audio_codes(codes, eos)
        return sampled, {
            SEQUENCE_INPUT_IDS_KEY: sampled.reshape(-1, 1).to(torch.int32),
            SEQUENCE_INPUT_HASH_IDS_KEY: feedback_hash_ids,
            "audio_codes": codes,
            SEQUENCE_INPUT_EMBS_KEY: feedback,
        }


EntryClass = [Qwen3TTSTalker]
