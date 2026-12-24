"""Native SGLang MiniCPM-o 4.5 Talker with Omni Flow RequestCache."""

from __future__ import annotations

import json
from typing import Any, Callable, Iterable, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers import LlamaConfig

from omni_flow.compute_flow.llm.modeling_base import (
    MultimodalEmbeddingOverlayMixin,
)
from omni_flow.compute_flow.llm.tts.conditioning import TTS_CONDITION_TOKEN_ID
from omni_flow.compute_flow.llm.tts.modeling import resolve_decode_feedback_embeddings
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_EMBS_KEY,
    SEQUENCE_INPUT_HASH_IDS_KEY,
)
from omni_flow.examples.minicpmo_4_5.role_impl.layout import (
    MINICPM_TALKER_INPUT_BOUNDARY,
    MINICPM_TALKER_INPUT_FEEDBACK,
    MINICPM_TALKER_INPUT_MODE_KEY,
    MINICPM_TALKER_INPUT_SEMANTIC,
    MINICPM_TALKER_TEXT_TOKEN_IDS_KEY,
    MINICPM_TALKER_THINKER_HIDDEN_KEY,
)
from omni_flow.examples.minicpmo_4_5.role_impl.official import official_component
from omni_flow.examples.minicpmo_4_5.role_impl.sampling import (
    CODEC_EOS_ID,
    REPETITION_WINDOW,
    apply_repetition_penalty,
    apply_top_k_top_p,
)
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.llama import LlamaForCausalLM
from sglang.srt.runtime_context import get_model
from sglang.srt.layers.utils.common import add_prefix


MINICPM_TTS_BACKBONE_VOCAB_SIZE = 32000


class MiniCPMO45SglangTalker(MultimodalEmbeddingOverlayMixin, LlamaForCausalLM):
    """Run the official MiniCPM TTS condition through SGLang paged KV."""

    multimodal_pad_token_ids = (TTS_CONDITION_TOKEN_ID,)

    def get_input_token_domain(self):
        """Codec IDs and the typed conditioning marker are distinct inputs.

        Text IDs and semantic states arrive through RequestCache companion
        fields; they do not enlarge the scheduler's codec input namespace.
        """
        from omni_flow.compute_flow.llm.input_tokens import InputTokenDomain
        return InputTokenDomain(((0, int(self.config.vocab_size)),
                                 (TTS_CONDITION_TOKEN_ID, TTS_CONDITION_TOKEN_ID + 1)))

    def __init__(
        self,
        config: Any,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        self.root_config = config
        tts = getattr(config, "tts_config", None)
        if tts is None:
            raise ValueError("MiniCPM-o checkpoint is missing tts_config")
        if int(tts.num_vq) != 1:
            raise ValueError("MiniCPM-o 4.5 Talker requires exactly one codebook")
        llama = LlamaConfig(
            vocab_size=int(tts.num_audio_tokens),
            hidden_size=int(tts.hidden_size),
            intermediate_size=int(tts.intermediate_size),
            num_hidden_layers=int(tts.num_hidden_layers),
            num_attention_heads=int(tts.num_attention_heads),
            num_key_value_heads=int(tts.num_key_value_heads),
            hidden_act=str(tts.hidden_act),
            max_position_embeddings=int(tts.max_position_embeddings),
            rms_norm_eps=float(getattr(tts, "rms_norm_eps", 1e-6)),
            tie_word_embeddings=False,
        )
        super().__init__(llama, quant_config=quant_config, prefix=prefix)
        # The official TTS checkpoint deliberately has two vocabularies: its
        # Llama backbone keeps a 32k (unused here) token embedding, while the
        # codec LM head emits num_audio_tokens=6562. LlamaForCausalLM normally
        # gives both modules one vocabulary size, so restore the checkpoint's
        # independent backbone embedding without changing the codec head.
        self.model.embed_tokens = VocabParallelEmbedding(
            MINICPM_TTS_BACKBONE_VOCAB_SIZE,
            int(tts.hidden_size),
            quant_config=quant_config,
            prefix=add_prefix("model.embed_tokens", prefix),
        )
        self.tts_config = tts
        self.emb_text = nn.Embedding(int(tts.num_text_tokens), int(tts.hidden_size))
        projector_class = official_component(
            get_model().model_path, "MultiModalProjector"
        )
        self.projector_semantic = projector_class(
            int(tts.llm_dim), int(tts.hidden_size)
        )
        self.emb_code = nn.Embedding(int(tts.num_audio_tokens), int(tts.hidden_size))
        self.text_eos_id = int(tts.text_eos_token_id)
        self.audio_bos_id = int(tts.audio_bos_token_id)
        self.codec_eos_id = int(tts.num_audio_tokens) - 1
        if self.codec_eos_id != CODEC_EOS_ID:
            raise ValueError(
                f"unexpected MiniCPM codec EOS {self.codec_eos_id}; "
                f"expected {CODEC_EOS_ID}"
            )

    @staticmethod
    def _request_options(req: Any) -> dict[str, Any]:
        value = getattr(req, "input_extra_infos", {}) or {}
        if isinstance(value, list):
            value = value[0] if value else {}
        if isinstance(value, str):
            value = json.loads(value)
        options = (
            value.get("tts_sampling_params", {}) if isinstance(value, dict) else {}
        )
        if isinstance(options, str):
            options = json.loads(options)
        result = dict(options or {})
        if isinstance(value, dict):
            result["_prior_audio_tokens"] = list(
                value.get("tts_prior_audio_tokens") or []
            )
        return result

    def _init_model_forward_input_buffers(self):
        return {
            MINICPM_TALKER_TEXT_TOKEN_IDS_KEY: (1, torch.int32),
            MINICPM_TALKER_THINKER_HIDDEN_KEY: (
                int(self.tts_config.llm_dim),
                torch.bfloat16,
            ),
            MINICPM_TALKER_INPUT_MODE_KEY: (1, torch.int32),
        }

    @staticmethod
    def _request_cache_input_defaults():
        return {MINICPM_TALKER_INPUT_MODE_KEY: MINICPM_TALKER_INPUT_FEEDBACK}

    def _history_input_embeddings(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        """Project typed prompt rows inside the scheduled prefill forward."""

        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        base = inputs.get(SEQUENCE_INPUT_EMBS_KEY, input_embeds)
        if base is None:
            raise RuntimeError("MiniCPM Talker prefill requires input_embs")
        expected = (input_ids.numel(), int(self.tts_config.hidden_size))
        if tuple(base.shape) != expected:
            raise RuntimeError(
                "MiniCPM Talker history embedding shape mismatch: "
                f"{tuple(base.shape)} != {expected}"
            )
        modes = inputs.get(MINICPM_TALKER_INPUT_MODE_KEY)
        text_ids = inputs.get(MINICPM_TALKER_TEXT_TOKEN_IDS_KEY)
        thinker_hidden = inputs.get(MINICPM_TALKER_THINKER_HIDDEN_KEY)
        if any(value is None for value in (modes, text_ids, thinker_hidden)):
            raise RuntimeError("MiniCPM Talker typed history is incomplete")
        modes = modes.reshape(-1).to(torch.int64)
        text_ids = text_ids.reshape(-1).to(torch.long)
        if not (
            modes.numel() == text_ids.numel() == input_ids.numel()
            and tuple(thinker_hidden.shape)
            == (input_ids.numel(), int(self.tts_config.llm_dim))
        ):
            raise RuntimeError("MiniCPM Talker typed history rows differ")
        valid = (
            (modes == MINICPM_TALKER_INPUT_FEEDBACK)
            | (modes == MINICPM_TALKER_INPUT_SEMANTIC)
            | (modes == MINICPM_TALKER_INPUT_BOUNDARY)
        )
        if not bool(valid.all()):
            raise RuntimeError("MiniCPM Talker history contains invalid input mode")

        projected = base.clone()
        semantic_mask = modes == MINICPM_TALKER_INPUT_SEMANTIC
        boundary_mask = modes == MINICPM_TALKER_INPUT_BOUNDARY
        prompt_mask = semantic_mask | boundary_mask
        prompt_ids = text_ids[prompt_mask]
        if prompt_ids.numel() and not bool(
            ((prompt_ids >= 0) & (prompt_ids < self.emb_text.num_embeddings)).all()
        ):
            raise RuntimeError("MiniCPM Talker history contains invalid text token")
        if bool(prompt_mask.any()):
            projected[prompt_mask] = self.emb_text(prompt_ids)
        if bool(semantic_mask.any()):
            raw_hidden = thinker_hidden[semantic_mask].to(
                device=projected.device,
                dtype=self.emb_text.weight.dtype,
            )
            semantic = self.projector_semantic(raw_hidden)
            if bool(getattr(self.tts_config, "normalize_projected_hidden", True)):
                semantic = F.normalize(semantic, p=2, dim=-1)
            projected[semantic_mask] += semantic.to(projected.dtype)
        return projected

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        **_: Any,
    ):
        if forward_batch.forward_mode.is_extend():
            input_embeds = self._history_input_embeddings(
                input_ids, forward_batch, input_embeds
            )
        elif forward_batch.forward_mode.is_decode():
            input_embeds = resolve_decode_feedback_embeddings(
                input_ids,
                forward_batch,
                hidden_size=int(self.tts_config.hidden_size),
                input_embeds=input_embeds,
            )
        safe_ids = torch.zeros_like(input_ids)
        hidden = self.model(safe_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(safe_ids, hidden, self.lm_head, forward_batch)

    def fill_input_buffer_decode(
        self, *, buffers, req, decode_offset, generation_step=None,
        history_offset, buffer_offset, length
    ):
        if generation_step is None:
            raise RuntimeError(
                "MiniCPM Talker decode requires an authoritative generation_step"
            )
        steps = getattr(self, "_request_cache_generation_steps", None)
        if steps is None:
            steps = {}
            self._request_cache_generation_steps = steps
        steps[id(req)] = int(generation_step)
        del buffers, decode_offset, history_offset
        del buffer_offset, length
        return {}

    def capture_one_decode(self, forward_batch, model_runner) -> None:
        del model_runner
        forward_batch.request_cache_input[SEQUENCE_INPUT_EMBS_KEY].zero_()
        steps = getattr(self, "_request_cache_generation_steps", None)
        if steps is None:
            steps = {}
            self._request_cache_generation_steps = steps
        for req in getattr(forward_batch, "reqs", ()) or ():
            steps[id(req)] = 0

    def _sampling_history(
        self,
        forward_batch: ForwardBatch,
        row: int,
        req: Any,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        """Return every codec token already consumed by this decode step.

        Under SGLang overlap scheduling ``req.output_ids`` can be one scheduler
        turn behind the GPU forward.  RequestCache's absolute generation step
        tells us how many codec tokens are authoritative, while the current
        decode ``input_ids`` row supplies the one token not yet reflected in
        the scheduler-owned list.  In non-overlap mode the list is already
        complete and the input token must not be appended twice.
        """
        if not forward_batch.forward_mode.is_decode():
            return torch.empty(0, device=device, dtype=torch.long)

        steps = getattr(self, "_request_cache_generation_steps", {})
        generation_step = steps.pop(id(req), None)
        if generation_step is None:
            raise RuntimeError(
                "MiniCPM Talker decode is missing generation_step from RequestCache"
            )
        generation_step = int(generation_step)
        scheduler_history = list(getattr(req, "output_ids", ()) or ())
        scheduler_count = len(scheduler_history)
        if scheduler_count not in (generation_step, generation_step - 1):
            raise RuntimeError(
                "MiniCPM Talker scheduler history is inconsistent with the "
                f"decode step: history={scheduler_count} step={generation_step}"
            )

        history = torch.as_tensor(
            scheduler_history, device=device, dtype=torch.long
        )
        if scheduler_count == generation_step - 1:
            current_ids = forward_batch.input_ids.reshape(-1)
            if int(current_ids.numel()) != len(forward_batch.reqs):
                raise RuntimeError(
                    "MiniCPM Talker decode input rows do not match requests"
                )
            history = torch.cat(
                (history, current_ids[row : row + 1].to(device=device, dtype=torch.long))
            )
        return history

    def sample(
        self,
        forward_batch: ForwardBatch,
        sample_func: Callable,
        logits_output: Any,
    ):
        logits = logits_output.next_token_logits.float().clone()
        for row, req in enumerate(forward_batch.reqs):
            options = self._request_options(req)
            temperature = float(options.get("temperature", 0.8))
            if temperature <= 0:
                raise ValueError("MiniCPM Talker temperature must be > 0")
            history = self._sampling_history(
                forward_batch,
                row,
                req,
                device=logits.device,
            )
            prior = torch.as_tensor(
                options.get("_prior_audio_tokens") or [],
                device=logits.device,
                dtype=torch.long,
            ).reshape(-1)
            if prior.numel():
                history = torch.cat((prior, history))
            current = logits[row : row + 1] / temperature
            # The native non-streaming generator treats the first codec step
            # as audio-BOS: temperature and min-length masking apply, while
            # repetition/top-p/top-k begin only after a codec token exists.
            if history.numel():
                current = apply_repetition_penalty(
                    current,
                    history,
                    penalty=float(options.get("repetition_penalty", 1.05)),
                    window_size=int(options.get("win_size", REPETITION_WINDOW)),
                )
                current = apply_top_k_top_p(
                    current,
                    top_k=int(options.get("top_k", 25)),
                    top_p=float(options.get("top_p", 0.85)),
                )
            logits[row : row + 1] = current
        logits_output.next_token_logits = logits
        sampled = sample_func(logits_output, forward_batch)
        sampled = sampled[0] if isinstance(sampled, tuple) else sampled
        # ``sampled`` is normally int64, so ``Tensor.to(torch.int64)`` may
        # return the original storage.  Audio EOS masking must never mutate
        # SGLang's authoritative next-token tensor (or its FutureMap value).
        codes = sampled.reshape(-1, 1).to(torch.int64).clone()
        feedback_hash_ids = sampled.reshape(-1, 1).to(torch.int32).clone()
        feedback = self.emb_code(sampled).reshape(sampled.shape[0], -1)
        codes[sampled == self.codec_eos_id] = -1
        return sampled, {
            "audio_codes": codes,
            SEQUENCE_INPUT_EMBS_KEY: feedback,
            SEQUENCE_INPUT_HASH_IDS_KEY: feedback_hash_ids,
        }

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        backbone = []
        direct = {
            "emb_text.weight": self.emb_text.weight,
            "projector_semantic.linear1.weight": self.projector_semantic.linear1.weight,
            "projector_semantic.linear1.bias": self.projector_semantic.linear1.bias,
            "projector_semantic.linear2.weight": self.projector_semantic.linear2.weight,
            "projector_semantic.linear2.bias": self.projector_semantic.linear2.bias,
            "emb_code.0.weight": self.emb_code.weight,
        }
        loaded = set()
        head_g = head_v = None
        for name, tensor in weights:
            if not name.startswith("tts."):
                continue
            name = name[len("tts.") :]
            if name.startswith("model."):
                if (
                    name == "model.embed_tokens.weight"
                    and int(tensor.shape[0]) != MINICPM_TTS_BACKBONE_VOCAB_SIZE
                ):
                    raise ValueError(
                        "unexpected MiniCPM TTS backbone vocabulary: "
                        f"{int(tensor.shape[0])}"
                    )
                backbone.append((name, tensor))
            elif name in direct:
                direct[name].data.copy_(tensor.to(dtype=direct[name].dtype))
                loaded.add(name)
            elif name == "head_code.0.parametrizations.weight.original0":
                head_g = tensor
            elif name == "head_code.0.parametrizations.weight.original1":
                head_v = tensor
        super().load_weights(backbone)
        missing = sorted(set(direct) - loaded)
        if missing:
            raise ValueError(f"MiniCPM Talker checkpoint is missing weights: {missing}")
        if head_g is None or head_v is None:
            raise ValueError(
                "MiniCPM Talker checkpoint is missing weight-normalized head"
            )
        materialized = torch._weight_norm(head_v, head_g, dim=0)
        # ParallelLMHead pads 6562 codec rows to its shard alignment. Its
        # loader copies the real rows and zero-fills the padded tail.
        self.lm_head.weight.weight_loader(
            self.lm_head.weight,
            materialized.to(dtype=self.lm_head.weight.dtype),
        )


EntryClass = [MiniCPMO45SglangTalker]

__all__ = ["EntryClass", "MiniCPMO45SglangTalker"]
