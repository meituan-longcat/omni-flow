"""Native SGLang model hooks for Fish Speech S2-Pro."""

from __future__ import annotations

import json
from typing import Any, Callable

import torch

from omni_flow.compute_flow.llm.modeling_base import MultimodalEmbeddingOverlayMixin
from omni_flow.compute_flow.llm.tts.conditioning import TTS_CONDITION_TOKEN_ID
from omni_flow.compute_flow.llm.tts.modeling import (
    hash_audio_code_rows,
    mask_finished_audio_codes,
    resolve_decode_feedback_embeddings,
)
from omni_flow.examples.fish_speech_s2_pro.request import (
    normalize_fish_speech_request,
)
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_EMBS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
    HISTORY_INPUT_IDS_KEY,
)

from omni_flow.examples.fish_speech_s2_pro.runtime import bootstrap as _bootstrap
from omni_flow.examples.fish_speech_s2_pro.runtime.sglang_model import (
    S2ProSGLangTextModel as _BaseFishModel,
)
from omni_flow.examples.fish_speech_s2_pro.runtime.tokenizer import (
    Reference,
    S2ProTokenizerAdapter,
)

_FISH_CONTROL_SPECS = {
    "fish_temperature": (1, torch.float32),
    "fish_top_p": (1, torch.float32),
    "fish_top_k": (1, torch.int64),
    "fish_repetition_penalty": (1, torch.float32),
    "fish_ras_temperature": (1, torch.float32),
    "fish_ras_top_p": (1, torch.float32),
    "fish_seed": (1, torch.int64),
    "fish_prev_tokens": (16, torch.int64),
    "fish_prev_token_count": (1, torch.int64),
    "fish_step_count": (1, torch.int64),
}


class S2ProSGLangTextModel(MultimodalEmbeddingOverlayMixin, _BaseFishModel):
    """Expose Fish dual-AR through native SGLang model extension hooks."""

    multimodal_pad_token_ids = (TTS_CONDITION_TOKEN_ID,)
    _tts_adapter: Any = None

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The fast dual-AR decoder must exist before SGLang captures decode
        # CUDA graphs; lazy request-time bootstrap would capture the wrong path.
        self._ensure_tts_runtime()

    def _ensure_tts_runtime(self) -> Any:
        if self._tts_adapter is not None:
            return self._tts_adapter
        from sglang.srt.server_args import get_global_server_args
        server_args = get_global_server_args()
        checkpoint = server_args.model_path
        decoder, num_codebooks, codebook_size, tokenizer = (
            _bootstrap.load_audio_decoder(
                checkpoint, device=str(next(self.parameters()).device)
            )
        )
        self._tts_adapter = S2ProTokenizerAdapter(tokenizer)
        _bootstrap.bootstrap_text_model_for_decode(
            text_model=self,
            audio_decoder=decoder,
            semantic_begin_id=self._tts_adapter.semantic_begin_id,
            semantic_end_id=self._tts_adapter.semantic_end_id,
            im_end_token_id=self._tts_adapter.eos_token_ids[0],
            max_batch_size=server_args.max_running_requests,
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            ras_window=16,
        )
        self._control_row_indices = torch.arange(
            server_args.max_running_requests,
            device=self._sampling_temperature.device,
            dtype=torch.long,
        )
        return self._tts_adapter

    def embedding_lookup(self, input_ids_list, device, kwargs):
        requests = list(kwargs.get("requests") or [])
        if len(requests) != len(input_ids_list):
            raise ValueError("Fish TTS embedding metadata does not match batch")
        adapter = self._ensure_tts_runtime()
        outputs = []
        for index, raw in enumerate(requests):
            request = normalize_fish_speech_request(raw)
            references = []
            for ref in request.references:
                source = ref.audio if isinstance(ref.audio, dict) else {}
                vq_codes = source.get("vq_codes")
                if vq_codes is None:
                    raise ValueError(
                        "Fish native SGLang path requires references encoded by "
                        "the audio_encoder (missing vq_codes)"
                    )
                references.append(
                    Reference(
                        audio_bytes=b"",
                        text=ref.text or "",
                        vq_codes=torch.as_tensor(vq_codes),
                    )
                )
            prompt = adapter.build_prompt(
                text=request.text,
                references=references or None,
                num_codebooks=10,
            )
            ids = list(prompt["input_ids"])
            ids_tensor = torch.tensor(ids, dtype=torch.long, device=device)
            embeddings = self.get_embed_tokens()(ids_tensor)
            mask = torch.as_tensor(
                prompt["vq_mask_tokens"], dtype=torch.bool, device=device
            ).reshape(-1)
            conditioning = torch.zeros_like(embeddings)
            parts = [
                torch.as_tensor(part, device=device).T
                for part in (prompt["vq_parts"] or [])
            ]
            if parts and bool(mask.any()):
                vq_codes = torch.cat(parts, dim=0)
                vq_embeds = self._audio_decoder.embed_text_dim(
                    embeddings.unsqueeze(0), vq_codes, mask.unsqueeze(0)
                )
                conditioning[mask.nonzero(as_tuple=True)[0]] = vq_embeds.to(
                    conditioning.dtype
                )
                for position in mask.nonzero(as_tuple=True)[0].tolist():
                    ids[position] = TTS_CONDITION_TOKEN_ID
            input_ids_list[index][:] = ids
            outputs.append(conditioning)
        return outputs

    @staticmethod
    def _request_extra(req: Any) -> dict[str, Any]:
        value = getattr(req, "input_extra_infos", {}) or {}
        if isinstance(value, str):
            value = json.loads(value)
        raw = value.get("tts_request", {})
        return json.loads(raw) if isinstance(raw, str) else dict(raw)

    def _init_model_forward_input_buffers(self):
        return {
            **super()._init_model_forward_input_buffers(),
            **_FISH_CONTROL_SPECS,
        }

    def _request_cache_input_defaults(self):
        return {
            "fish_temperature": 0.8,
            "fish_top_p": 0.8,
            "fish_top_k": 30,
            "fish_repetition_penalty": 1.1,
            "fish_ras_temperature": 1.0,
            "fish_ras_top_p": 0.9,
            "fish_seed": -1,
            "fish_prev_tokens": 0,
            "fish_prev_token_count": 0,
            "fish_step_count": 0,
        }

    def _fill_control_buffers(
        self, buffers: dict[str, torch.Tensor], req: Any,
        buffer_offset: int, length: int, generated_count: int | None = None,
    ) -> dict[str, bool]:
        raw = self._request_extra(req)
        region = slice(buffer_offset, buffer_offset + length)
        scalar_values = {
            "fish_temperature": float(raw.get("temperature", 0.8)),
            "fish_top_p": float(raw.get("top_p", 0.8)),
            "fish_top_k": int(raw.get("top_k", 30)),
            "fish_repetition_penalty": float(
                raw.get("repetition_penalty", 1.1)
            ),
            "fish_ras_temperature": float(raw.get("ras_temperature", 1.0)),
            "fish_ras_top_p": float(raw.get("ras_top_p", 0.9)),
            "fish_seed": (
                -1 if raw.get("seed") is None else int(raw["seed"])
            ),
        }
        for name, value in scalar_values.items():
            buffers[name][region].fill_(value)

        history = list(getattr(req, "output_ids", []) or [])
        has_pending = (
            generated_count is not None and len(history) < generated_count
        )
        if has_pending and len(history) + 1 != generated_count:
            raise RuntimeError(
                "Fish TTS overlap history must lag by exactly one token: "
                f"committed={len(history)} expected={generated_count}"
            )

        count = min(
            len(history) + (1 if has_pending else 0), self._rep_history_len
        )
        previous = buffers["fish_prev_tokens"][region]
        previous.zero_()
        history_count = count - (1 if has_pending else 0)
        if history_count:
            tail = torch.as_tensor(
                history[-history_count:], device=previous.device, dtype=torch.long
            )
            previous[:, :history_count].copy_(tail.unsqueeze(0))
        if has_pending:
            pending = buffers[HISTORY_INPUT_IDS_KEY][region].reshape(length, -1)
            previous[:, history_count].copy_(pending[:, 0])
        buffers["fish_prev_token_count"][region].fill_(count)
        buffers["fish_step_count"][region].fill_(
            len(history) if generated_count is None else generated_count
        )

        return {name: True for name in _FISH_CONTROL_SPECS}

    def fill_input_buffer_prefill(
        self, *, buffers, req, history_offset, buffer_offset, length
    ):
        del history_offset
        return self._fill_control_buffers(buffers, req, buffer_offset, length)

    def fill_input_buffer_decode(
        self, *, buffers, req, decode_offset, generation_step,
        history_offset, buffer_offset, length
    ):
        del decode_offset, history_offset
        return self._fill_control_buffers(
            buffers,
            req,
            buffer_offset,
            length,
            generated_count=int(generation_step),
        )

    def capture_one_decode(self, forward_batch, model_runner) -> None:
        del model_runner
        buffers = forward_batch.request_cache_input
        defaults = {
            "fish_temperature": 0.8,
            "fish_top_p": 0.8,
            "fish_top_k": 30,
            "fish_repetition_penalty": 1.1,
            "fish_ras_temperature": 1.0,
            "fish_ras_top_p": 0.9,
            "fish_seed": -1,
            "fish_prev_token_count": 0,
            "fish_step_count": 0,
        }
        for name, value in defaults.items():
            buffers[name].fill_(value)
        buffers["fish_prev_tokens"].zero_()
        buffers[HISTORY_INPUT_IDS_KEY].zero_()
        buffers[HISTORY_INPUT_EMBS_KEY].zero_()
        # Fish's latency-sensitive path is batch one. Capturing every outer
        # SGLang bucket would retain one complete Fast-AR graph per batch size.
        if int(getattr(forward_batch, "batch_size", 0) or 0) == 1:
            self.capture_depth_transformer(1)

    def _load_control_buffers(self, forward_batch: Any) -> None:
        controls = getattr(forward_batch, "request_cache_input", None) or {}
        if not all(name in controls for name in _FISH_CONTROL_SPECS):
            raise RuntimeError("Fish TTS request control buffers are unavailable")
        batch_size = int(forward_batch.batch_size)
        if forward_batch.forward_mode.is_extend():
            rows = torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1
        else:
            rows = self._control_row_indices[:batch_size]

        def selected(name):
            return controls[name].index_select(0, rows)

        self._sampling_temperature[:batch_size].copy_(
            selected("fish_temperature").view(-1)
        )
        self._sampling_top_p[:batch_size].copy_(
            selected("fish_top_p").view(-1)
        )
        self._sampling_top_k[:batch_size].copy_(
            selected("fish_top_k").view(-1)
        )
        self._sampling_rep_penalty[:batch_size].copy_(
            selected("fish_repetition_penalty").view(-1)
        )
        self._ras_temperature[:batch_size].copy_(
            selected("fish_ras_temperature").view(-1)
        )
        self._ras_top_p[:batch_size].copy_(
            selected("fish_ras_top_p").view(-1)
        )
        self._sampling_seeds[:batch_size].copy_(
            selected("fish_seed").view(-1)
        )
        self._prev_tokens[:batch_size].copy_(selected("fish_prev_tokens"))
        self._prev_token_count[:batch_size].copy_(
            selected("fish_prev_token_count").view(-1)
        )
        self._step_count[:batch_size].copy_(
            selected("fish_step_count").view(-1)
        )
        self._vq_mask[:batch_size].zero_()

    def forward(
        self, input_ids, positions, forward_batch, input_embeds=None
    ):
        self._load_control_buffers(forward_batch)
        if forward_batch.forward_mode.is_extend():
            safe_ids = torch.where(
                input_ids == TTS_CONDITION_TOKEN_ID,
                torch.zeros_like(input_ids),
                input_ids,
            )
            native = self.get_embed_tokens()(safe_ids)
            cached = (
                getattr(forward_batch, "request_cache_input", {}) or {}
            ).get(HISTORY_INPUT_EMBS_KEY)
            if cached is None:
                input_embeds = native
            else:
                input_embeds = self.merge_request_cache_embeddings(
                    native, forward_batch
                )
        elif forward_batch.forward_mode.is_decode():
            input_embeds = resolve_decode_feedback_embeddings(
                input_ids,
                forward_batch,
                hidden_size=int(self.hidden_size),
                input_embeds=input_embeds,
            )
        return super().forward(
            input_ids, positions, forward_batch, input_embeds=input_embeds
        )

    def sample(
        self,
        forward_batch: Any,
        sample_func: Callable,
        logits_output: Any,
    ):
        del sample_func, logits_output
        batch_size = forward_batch.batch_size
        semantic = self._output_semantic_ids[:batch_size].clone()
        codes = self._output_codes[:batch_size].clone().to(torch.int64)
        base = self.get_embed_tokens()(semantic)
        offset_codes = codes[:, 1:] + self._vq_codebook_offsets.unsqueeze(0)
        vq_embed = self._vq_codebook_embeddings(offset_codes).sum(dim=1)
        feedback = (base + vq_embed.to(base.dtype)) * self._vq_scale
        feedback_hash_ids = hash_audio_code_rows(semantic, codes)
        eos = semantic == int(self._im_end_token_id)
        codes = mask_finished_audio_codes(codes, eos)
        return semantic, {
            HISTORY_INPUT_IDS_KEY: semantic.reshape(-1, 1).to(torch.int32),
            HISTORY_INPUT_HASH_IDS_KEY: feedback_hash_ids,
            "audio_codes": codes,
            HISTORY_INPUT_EMBS_KEY: feedback,
        }


EntryClass = [S2ProSGLangTextModel]
