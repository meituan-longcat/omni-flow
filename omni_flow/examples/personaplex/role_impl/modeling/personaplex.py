"""Local SGLang PersonaPlex temporal + depformer model package.

This module uses SGLang's native Llama paged-attention layers for the temporal
transformer and keeps Moshi's short, per-frame depformer eager.  It implements
the RequestCache sample seam used by the finite OmniFlow frame graph.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any

import torch
from transformers import LlamaConfig, PretrainedConfig

from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.llama import LlamaForCausalLM

from omni_flow.compute_flow.llm.tts.modeling import hash_audio_code_rows
from omni_flow.compute_flow.decoder import (
    DepthTransformerBucket,
    DepthTransformerGraphRunner,
)
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_EMBS_KEY,
    SEQUENCE_INPUT_HASH_IDS_KEY,
)
from omni_flow.examples.personaplex.role_impl.conditioning import (
    has_voice_assets,
    optional_voice_embeddings,
    prefill_token_ids,
)
from omni_flow.examples.personaplex.role_impl.policy import (
    AUDIO_INITIAL_TOKEN,
    SILENCE_TOKENS,
    SINE_TOKENS,
    TEXT_INITIAL_TOKEN,
)
from omni_flow.examples.personaplex.role_impl.protocol import (
    AUDIO_CODES_KEY,
    CODEBOOKS,
    MODEL_CODES_KEY,
    USER_CODES_KEY,
)

from .configuration_personaplex import PersonaPlexConfig
from .depformer import PersonaPlexDepformer
from .embeddings import PersonaPlexInputEmbeddings

def _temporal_config(config: PretrainedConfig) -> LlamaConfig:
    """Coerce the empty upstream config plus OmniFlow overrides to Llama."""
    source = getattr(config, "temporal_config", config)
    get = lambda name, default: getattr(source, name, default)
    result = LlamaConfig(
        vocab_size=int(get("vocab_size", 32000)),
        hidden_size=int(get("hidden_size", 4096)),
        intermediate_size=int(get("intermediate_size", 11264)),
        num_hidden_layers=int(get("num_hidden_layers", 32)),
        num_attention_heads=int(get("num_attention_heads", 32)),
        num_key_value_heads=int(get("num_key_value_heads", 32)),
        max_position_embeddings=int(get("max_position_embeddings", 3000)),
        rms_norm_eps=float(get("rms_norm_eps", 1e-8)),
        rope_theta=float(get("rope_theta", 10000.0)),
        hidden_act="silu",
        attention_bias=False,
        tie_word_embeddings=False,
        head_dim=int(get("head_dim", 128)),
    )
    result.rope_is_neox_style = False
    result.sliding_window = int(get("sliding_window", 3000))
    result._name_or_path = getattr(config, "_name_or_path", "")
    return result


def _extra(req: Any) -> dict[str, Any]:
    value = getattr(req, "input_extra_infos", {}) or {}
    if isinstance(value, str):
        value = json.loads(value)
    return dict(value) if isinstance(value, dict) else {}


class OmniPersonaPlexForCausalLM(LlamaForCausalLM):
    """PersonaPlex model registered as a local SGLang external package."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        temporal = _temporal_config(config)
        super().__init__(temporal, quant_config=quant_config, prefix=prefix)
        self.root_config = PersonaPlexConfig(
            temporal_config=temporal.to_dict(),
            architectures=["OmniPersonaPlexForCausalLM"],
        )
        self.input_embeddings = PersonaPlexInputEmbeddings(self.root_config)
        self.depformer = PersonaPlexDepformer(
            self.root_config.depformer_config,
            temporal_hidden_size=temporal.hidden_size,
            text_card=self.root_config.text_vocab_size,
        )
        self.enable_depformer_cuda_graph = bool(
            getattr(config, "enable_depformer_cuda_graph", False)
        )
        self.depformer_graph_runner = DepthTransformerGraphRunner(
            torch.device("cuda"),
            enabled=self.enable_depformer_cuda_graph,
            warmup_steps=int(
                getattr(config, "depformer_cuda_graph_warmup_steps", 5)
            ),
        )
        self.model_path = str(getattr(config, "_name_or_path", "") or "")
        self._sliding_window_size = int(getattr(config, "sliding_window", 3000)) - 1
        for layer in self.model.layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn.attn.sliding_window_size = self._sliding_window_size

    def get_attention_sliding_window_size(self) -> int:
        return self._sliding_window_size

    def _build_prefill_conditioning_embeddings(
        self, aux: dict[str, Any], *, expected_len: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Compute voice + persona prefill embeddings directly on GPU."""
        model_path = str(aux.get("model_path") or self.model_path)
        voice = str(aux.get("voice") or "NATF2.pt")
        if not has_voice_assets(model_path):
            initial = torch.full(
                (1, 1 + self.root_config.num_audio_codebooks, 1),
                AUDIO_INITIAL_TOKEN,
                dtype=torch.long,
                device=device,
            )
            initial[:, 0] = TEXT_INITIAL_TOKEN
            result = self.input_embeddings(initial).squeeze(0).to(dtype=dtype)
            if result.shape[0] != expected_len:
                raise ValueError(
                    f"Moshiko initial reservation mismatch: {result.shape[0]} != {expected_len}"
                )
            return result
        loaded_voice = optional_voice_embeddings(model_path, voice)
        voice_rows = (
            torch.empty((0, self.config.hidden_size), device=device, dtype=dtype)
            if loaded_voice is None
            else loaded_voice.to(device=device, dtype=dtype)
        )
        text_ids = prefill_token_ids(aux["prompt_token_ids"])
        if text_ids:
            stack = torch.empty(
                (1, 1 + self.root_config.num_audio_codebooks, len(text_ids)),
                dtype=torch.long,
                device=device,
            )
            stack[:, 0] = torch.tensor(text_ids, device=device)
            stack[:, 1 : 1 + CODEBOOKS] = torch.tensor(
                SILENCE_TOKENS, device=device
            ).view(1, CODEBOOKS, 1)
            stack[:, 1 + CODEBOOKS :] = torch.tensor(
                SINE_TOKENS, device=device
            ).view(1, CODEBOOKS, 1)
            token_rows = self.input_embeddings(stack).squeeze(0).to(dtype=dtype)
            live_stack = torch.empty(
                (1, 1 + self.root_config.num_audio_codebooks, 1),
                dtype=torch.long,
                device=device,
            )
            live_stack[:, 0] = 3
            live_stack[:, 1 : 1 + CODEBOOKS] = torch.tensor(
                SILENCE_TOKENS, device=device
            ).view(1, CODEBOOKS, 1)
            live_stack[:, 1 + CODEBOOKS :] = torch.tensor(
                SINE_TOKENS, device=device
            ).view(1, CODEBOOKS, 1)
            live_row = self.input_embeddings(live_stack).squeeze(0).to(dtype=dtype)
            result = torch.cat((voice_rows, token_rows, live_row), dim=0)
        else:
            result = voice_rows
        if result.shape[0] != expected_len:
            raise ValueError(
                f"PersonaPlex prefill reservation mismatch: {result.shape[0]} != {expected_len}"
            )
        return result

    def fill_input_buffer_prefill(
        self, *, buffers, req, history_offset, buffer_offset, length
    ):
        """Compute PersonaPlex prefill conditioning directly into GPU RequestCache buffers."""
        aux = _extra(req).get("personaplex_prefill")
        embs_buffer = buffers.get(SEQUENCE_INPUT_EMBS_KEY)
        if not aux or embs_buffer is None:
            return {}
        total_len = len(getattr(req, "origin_input_ids", None) or ()) or int(history_offset) + int(length)
        cache_attr = "_omni_personaplex_prefill_embs"
        full_embs = getattr(req, cache_attr, None)
        if full_embs is None:
            full_embs = self._build_prefill_conditioning_embeddings(
                aux,
                expected_len=total_len,
                device=embs_buffer.device,
                dtype=embs_buffer.dtype,
            )
            setattr(req, cache_attr, full_embs)
        start = int(history_offset)
        end = start + int(length)
        region = slice(int(buffer_offset), int(buffer_offset) + int(length))
        embs_buffer[region].copy_(full_embs[start:end])
        return {SEQUENCE_INPUT_EMBS_KEY: True}

    def fill_input_buffer_decode(
        self,
        *,
        buffers,
        req,
        decode_offset,
        generation_step=None,
        history_offset,
        buffer_offset,
        length,
    ):
        """Keep temporal feedback restored by RequestCache for decode rows."""
        del buffers, req, decode_offset, generation_step, history_offset
        del buffer_offset, length
        return {}

    def capture_one_decode(self, forward_batch, model_runner) -> None:
        """Initialize RequestCache inputs and capture the Depformer bucket."""
        del model_runner
        for value in (
            getattr(forward_batch, "request_cache_input", {}) or {}
        ).values():
            if isinstance(value, torch.Tensor):
                value.zero_()
        if not self.enable_depformer_cuda_graph or not torch.cuda.is_available():
            return
        batch_size = int(getattr(forward_batch, "batch_size", 0) or 0)
        # Sample uses the real batch size, including partially filled C8
        # batches. Capture every configured bucket through the shared runner.
        if batch_size <= 0:
            return
        parameter = next(self.depformer.parameters())
        temporal_hidden = int(self.config.hidden_size)
        inputs = {
            "text_token": torch.zeros(
                batch_size, dtype=torch.long, device=parameter.device
            ),
            "hidden": torch.zeros(
                batch_size,
                1,
                temporal_hidden,
                dtype=parameter.dtype,
                device=parameter.device,
            ),
        }

        def depformer_forward(values):
            return self.depformer(values["text_token"], values["hidden"])

        self.depformer_graph_runner.capture(
            DepthTransformerBucket("personaplex", "audio", batch_size),
            inputs,
            depformer_forward,
        )

    def _resolve_input_embeds(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        cached = getattr(forward_batch, "request_cache_input", {}) or {}
        # Prompt rows have negative code sentinels and retain continuous
        # embeddings. All live/replayed audio rows carry complete aligned IDs.
        model_codes = cached[MODEL_CODES_KEY]
        user_codes = cached[USER_CODES_KEY]
        is_audio = model_codes[:, 0] >= 0
        text_ids = torch.where(is_audio, input_ids.reshape(-1), 0)
        stack = torch.cat((text_ids[:, None], model_codes.clamp_min(0),
                           user_codes.clamp_min(0)), dim=1).unsqueeze(-1)
        reconstructed = self.input_embeddings(stack).squeeze(1)
        prompt_embeds = cached[SEQUENCE_INPUT_EMBS_KEY]
        return torch.where(is_audio[:, None], reconstructed, prompt_embeds)

    def prepare_prefill_graph_body_inputs(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        capture: bool = False,
    ):
        del positions, capture
        forward_batch.capture_hidden_mode = CaptureHiddenMode.LAST
        return {
            "input_embeds": self._resolve_input_embeds(input_ids, forward_batch),
        }

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ):
        del kwargs
        if input_embeds is None:
            input_embeds = self._resolve_input_embeds(input_ids, forward_batch)
        forward_batch.capture_hidden_mode = CaptureHiddenMode.LAST
        return super().forward(
            input_ids, positions, forward_batch, input_embeds=input_embeds
        )


    @staticmethod
    def _code_rows(forward_batch: ForwardBatch, device: torch.device):
        current = [
            _extra(req).get("moshi_current_user_codes", SILENCE_TOKENS)
            for req in forward_batch.reqs
        ]
        return torch.tensor(current, dtype=torch.long, device=device)

    @torch.no_grad()
    def sample(
        self,
        forward_batch: ForwardBatch,
        sample_func: Callable,
        logits_output: Any,
    ):
        sampled = sample_func(logits_output, forward_batch)
        sampled = sampled[0] if isinstance(sampled, tuple) else sampled
        sampled = sampled.reshape(-1)
        hidden = logits_output.hidden_states
        if hidden is None:
            raise RuntimeError("PersonaPlex requires CaptureHiddenMode.LAST")
        hidden = hidden.reshape(sampled.shape[0], 1, -1)
        current = self._code_rows(
            forward_batch, sampled.device
        )
        # Native samplers can return int32 (greedy may return int64). Graph
        # capture uses int64 indices; keep its signature stable without changing
        # the token dtype returned to SGLang.
        depformer_inputs = {"text_token": sampled.to(torch.long), "hidden": hidden}

        def depformer_forward(values):
            return self.depformer(values["text_token"], values["hidden"])

        raw_agent = self.depformer_graph_runner.run(
            DepthTransformerBucket("personaplex", "audio", sampled.shape[0]),
            depformer_inputs,
            depformer_forward,
        ).to(torch.int64)
        # Keep raw sampled codes until the next user frame completes the
        # delayed input row. Its hash is replaced with the aligned input hash
        # before that position can be used as a KV prefix.
        frame_codes = torch.cat((raw_agent, current), dim=1)
        feedback_hash_ids = hash_audio_code_rows(sampled, frame_codes)
        return sampled, {
            USER_CODES_KEY: current.to(torch.int64),
            MODEL_CODES_KEY: raw_agent,
            AUDIO_CODES_KEY: raw_agent,
            SEQUENCE_INPUT_HASH_IDS_KEY: feedback_hash_ids,
        }

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        params = dict(self.named_parameters())
        loaded: set[str] = set()

        def put(name: str, tensor: torch.Tensor, shard: Any = None) -> None:
            param = params.get(name)
            if param is None:
                return
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard is None:
                loader(param, tensor)
            else:
                loader(param, tensor, shard)
            loaded.add(name)

        hidden = self.config.hidden_size
        intermediate = self.config.intermediate_size
        for name, tensor in weights:
            if name == "text_linear.weight":
                put("lm_head.weight", tensor)
            elif name == "out_norm.alpha":
                put("model.norm.weight", tensor.reshape(-1))
            elif name == "text_emb.weight":
                put("input_embeddings.text_emb.weight", tensor)
            elif name.startswith("emb.") and name.endswith(".weight"):
                index = int(name.split(".")[1])
                put(f"input_embeddings.audio_emb.{index}.weight", tensor)
            elif name.startswith("transformer.layers."):
                parts = name.split(".")
                layer = int(parts[2])
                base = f"model.layers.{layer}"
                suffix = ".".join(parts[3:])
                if suffix == "self_attn.in_proj_weight":
                    q, k, v = tensor.split(hidden, dim=0)
                    put(f"{base}.self_attn.qkv_proj.weight", q, "q")
                    put(f"{base}.self_attn.qkv_proj.weight", k, "k")
                    put(f"{base}.self_attn.qkv_proj.weight", v, "v")
                elif suffix == "self_attn.out_proj.weight":
                    put(f"{base}.self_attn.o_proj.weight", tensor)
                elif suffix == "gating.linear_in.weight":
                    gate, up = tensor.split(intermediate, dim=0)
                    put(f"{base}.mlp.gate_up_proj.weight", gate, 0)
                    put(f"{base}.mlp.gate_up_proj.weight", up, 1)
                elif suffix == "gating.linear_out.weight":
                    put(f"{base}.mlp.down_proj.weight", tensor)
                elif suffix == "norm1.alpha":
                    put(f"{base}.input_layernorm.weight", tensor.reshape(-1))
                elif suffix == "norm2.alpha":
                    put(f"{base}.post_attention_layernorm.weight", tensor.reshape(-1))
            elif name.startswith("depformer_in.") and name.endswith(".weight"):
                index = int(name.split(".")[1])
                for target in {index, index + 8}:
                    if target < self.depformer.dep_q:
                        put(f"depformer.depformer_in.{target}.weight", tensor)
            elif name.startswith("linears.") and name.endswith(".weight"):
                index = int(name.split(".")[1])
                for target in {index, index + 8}:
                    if target < self.depformer.dep_q:
                        put(f"depformer.linears.{target}.weight", tensor)
            elif name == "depformer_text_emb.weight":
                put("depformer.depformer_text_emb.weight", tensor)
            elif name.startswith("depformer_emb.") and name.endswith(".weight"):
                index = int(name.split(".")[1])
                for target in {index, index + 8}:
                    if target < self.depformer.dep_q - 1:
                        put(f"depformer.depformer_emb.{target}.weight", tensor)
            elif name.startswith("depformer.layers."):
                parts = name.split(".")
                layer = int(parts[2])
                suffix = ".".join(parts[3:])
                base = f"depformer.layers.{layer}"
                if suffix == "self_attn.in_proj_weight":
                    steps = tensor.shape[0] // (3 * self.depformer.config.hidden_size)
                    expanded = tensor if steps >= self.depformer.dep_q else torch.cat((tensor, tensor), dim=0)
                    put(f"{base}.in_proj_weight", expanded[: params[f"{base}.in_proj_weight"].shape[0]])
                elif suffix == "self_attn.out_proj.weight":
                    steps = tensor.shape[0] // self.depformer.config.hidden_size
                    expanded = tensor if steps >= self.depformer.dep_q else torch.cat((tensor, tensor), dim=0)
                    put(f"{base}.out_proj_weight", expanded[: params[f"{base}.out_proj_weight"].shape[0]])
                elif suffix == "norm1.alpha":
                    put(f"{base}.norm1_alpha", tensor.reshape(1, 1, -1))
                elif suffix == "norm2.alpha":
                    put(f"{base}.norm2_alpha", tensor.reshape(1, 1, -1))
                elif suffix.startswith("gating.") and suffix.endswith(".weight"):
                    fields = suffix.split(".")
                    step, which = int(fields[1]), fields[2]
                    target_name = "gating_in" if which == "linear_in" else "gating_out"
                    target = params[f"{base}.{target_name}"]
                    target.data[step].copy_(tensor.to(target.dtype))
                    if step < 8 and step + 8 < target.shape[0]:
                        target.data[step + 8].copy_(tensor.to(target.dtype))
                    loaded.add(f"{base}.{target_name}")
        return loaded


EntryClass = [OmniPersonaPlexForCausalLM]

__all__ = ["EntryClass", "OmniPersonaPlexForCausalLM"]
