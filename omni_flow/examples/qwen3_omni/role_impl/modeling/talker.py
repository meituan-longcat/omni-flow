"""SGLang-native Qwen3-Omni Talker with Omni Flow RequestCache."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.models.auto.configuration_auto import AutoConfig

from omni_flow.compute_flow.decoder import (
    DepthTransformerBucket,
    DepthTransformerGraphRunner,
)
from omni_flow.compute_flow.llm.tts.modeling import (
    combine_decode_feedback_embeddings,
    hash_audio_code_rows,
    resolve_decode_feedback_embeddings,
)
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_EMBS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
)
from omni_flow.examples.qwen3_omni.role_impl.layout import (
    TALKER_CODEC_TOKEN_IDS_KEY,
    TALKER_INPUT_FEEDBACK,
    TALKER_INPUT_HIDDEN,
    TALKER_INPUT_MODE_KEY,
    TALKER_INPUT_TEXT,
    TALKER_INPUT_TEXT_CODEC,
    TALKER_MROPE_DECODE_BASE_KEY,
    TALKER_MROPE_POSITIONS_KEY,
    TALKER_THINKER_HIDDEN_KEY,
    TALKER_THINKER_TOKEN_IDS_KEY,
)
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
from sglang.srt.models.qwen3_moe import (
    Qwen3MoeAttention,
    Qwen3MoeForCausalLM,
    Qwen3MoeMLP,
    Qwen3MoeSparseMoeBlock,
)
from sglang.srt.server_args import get_global_server_args
from sglang.srt.utils import add_prefix


@dataclass
class _LiveTextFeedbackState:
    generation_id: str
    token_ids: list[int] = field(default_factory=list)
    cursor: int = 0
    final: bool = False
    eos_emitted: bool = False


class _ResizeMLP(nn.Module):
    """Checkpoint-compatible Thinker-to-Talker projection."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(
            int(config.thinker_hidden_size),
            int(config.text_config.intermediate_size),
            bias=True,
        )
        self.linear_fc2 = nn.Linear(
            int(config.text_config.intermediate_size),
            int(config.text_config.hidden_size),
            bias=True,
        )
        self.act_fn = ACT2FN[str(config.text_config.hidden_act)]

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(self.act_fn(self.linear_fc1(value)))


class _ThinkerEmbeddingRows:
    """Load only requested Thinker token rows instead of duplicating its table."""

    def __init__(self, model_path: str) -> None:
        root = Path(model_path)
        with (root / "model.safetensors.index.json").open(encoding="utf-8") as stream:
            import json as _json

            weight_map = _json.load(stream)["weight_map"]
        self.name = "thinker.model.embed_tokens.weight"
        if self.name not in weight_map:
            raise KeyError(f"checkpoint has no {self.name!r}")
        self.path = root / weight_map[self.name]
        self.cache: dict[int, torch.Tensor] = {}

    def get(self, token_ids: torch.Tensor) -> torch.Tensor:
        from safetensors import safe_open

        ids = token_ids.detach().to("cpu", torch.long).reshape(-1)
        missing = sorted({int(value) for value in ids.tolist()} - self.cache.keys())
        if missing:
            with safe_open(self.path, framework="pt", device="cpu") as stream:
                rows = stream.get_slice(self.name)
                for token_id in missing:
                    # Keep the checkpoint lookup identical to the official
                    # Qwen3-Omni prefill helper.  ``-1`` is SGLang's transient
                    # future-token sentinel and safetensors supports it via
                    # ordinary row indexing; spelling the lookup as the slice
                    # ``[-1:0][0]`` instead creates an empty tensor and aborts
                    # the whole scheduler process.
                    try:
                        self.cache[token_id] = rows[token_id].clone()
                    except IndexError as exc:
                        raise IndexError(
                            "Qwen3-Omni Talker received an invalid Thinker "
                            f"embedding row {token_id}"
                        ) from exc
        return torch.stack([self.cache[int(value)] for value in ids.tolist()], dim=0)


class _ContiguousMropeAttention(Qwen3MoeAttention):
    """Keep mRoPE Q/K/V compatible with OmniFlow's paged KV writer.

    CUDA-graph capture selects SGLang's in-place QK norm.  With mRoPE that
    leaves Q/K (and the sibling V split) as strided views of the packed QKV
    projection.  OmniFlow's external KV writer stores flattened rows, so make
    the three views explicit contiguous tensors before attention.
    """

    def apply_qk_norm_rope(self, qkv, positions, forward_batch):
        q, k, v = super().apply_qk_norm_rope(qkv, positions, forward_batch)
        return q.contiguous(), k.contiguous(), v.contiguous()


class _TalkerSparseMoeBlock(Qwen3MoeSparseMoeBlock):
    """Qwen3 routed experts plus the Talker's checkpointed shared expert.

    The generic Qwen3-MoE SGLang block intentionally has no shared expert,
    while every Qwen3-Omni Talker layer adds a gated 768-wide shared MLP.  We
    retain the optimized routed-expert implementation and restore only this
    missing branch, using the same parameter names understood by the existing
    Qwen3 weight loader.
    """

    def __init__(self, layer_id: int, config: Any, prefix: str) -> None:
        super().__init__(layer_id=layer_id, config=config, prefix=prefix)
        shared_size = int(getattr(config, "shared_expert_intermediate_size", 0))
        if shared_size <= 0:
            raise ValueError("Qwen3-Omni Talker requires a shared expert")
        self.shared_expert = Qwen3MoeMLP(
            hidden_size=int(config.hidden_size),
            intermediate_size=shared_size,
            hidden_act=str(config.hidden_act),
            reduce_results=False,
            prefix=add_prefix("shared_expert", prefix),
        )
        self.shared_expert_gate = nn.Linear(
            int(config.hidden_size), 1, bias=False
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: Any = None,
        should_allreduce_fusion: bool = False,
        use_reduce_scatter: bool = False,
    ) -> torch.Tensor:
        # Compute the shared branch first from the pristine normalized layer
        # input.  Fused routed-expert kernels are allowed to reuse/mutate their
        # input storage; evaluating the shared MLP afterwards can therefore
        # feed it routed-expert scratch values instead of the common input.
        shared = self.shared_expert(hidden_states)
        shared = torch.sigmoid(self.shared_expert_gate(hidden_states)) * shared
        routed = super().forward(
            hidden_states,
            forward_batch,
            should_allreduce_fusion,
            use_reduce_scatter,
        )
        return routed + shared


class OmniQwen3OmniTalkerForCausalLM(Qwen3MoeForCausalLM):
    """Pure-text Qwen3-MoE Talker using SGLang's paged main-model KV."""

    def __init__(self, config: Any, *args, **kwargs) -> None:
        # ``config`` is the role-local pure Talker text config used by SGLang
        # for attention/KV geometry.  Load the composite config separately for
        # fixed bridge token IDs and the auxiliary projection/predictor shapes.
        root_config = AutoConfig.from_pretrained(
            get_global_server_args().model_path, trust_remote_code=True
        )
        talker = root_config.talker_config
        text_config = talker.text_config
        # Transformers calls this Qwen3-Omni layout ``interleaved`` while
        # SGLang's MRotaryEmbedding factory consumes ``mrope_interleaved``.
        # This model constructs itself from the composite checkpoint config,
        # so map the spelling on that actual config before attention layers
        # are created.  Otherwise the Talker emits legal but unintelligible
        # RVQ codes which Code2Wav faithfully decodes as noise.
        rope_scaling = dict(getattr(text_config, "rope_scaling", None) or {})
        if "mrope_interleaved" not in rope_scaling:
            rope_scaling["mrope_interleaved"] = bool(
                rope_scaling.get("interleaved", False)
            )
        text_config.rope_scaling = rope_scaling
        expected_geometry = (
            int(config.hidden_size),
            int(config.num_attention_heads),
            int(config.num_key_value_heads),
            int(config.head_dim),
        )
        native_geometry = (
            int(text_config.hidden_size),
            int(text_config.num_attention_heads),
            int(text_config.num_key_value_heads),
            int(text_config.head_dim),
        )
        if expected_geometry != native_geometry:
            raise ValueError(
                "Talker runtime/native attention geometry mismatch: "
                f"{expected_geometry} != {native_geometry}"
            )
        super().__init__(text_config, *args, **kwargs)
        for layer_index, layer in enumerate(self.model.layers):
            layer.mlp = _TalkerSparseMoeBlock(
                layer_id=layer_index,
                config=text_config,
                prefix=f"model.layers.{layer_index}.mlp",
            )
            layer.self_attn.__class__ = _ContiguousMropeAttention
        self.root_config = root_config
        self.talker_config = talker
        self.config = text_config
        self.text_projection = _ResizeMLP(talker)
        self.hidden_projection = _ResizeMLP(talker)

        # The 15 residual codebooks form a short, request-local micro-decoder.
        # Only the main semantic Talker owns cross-turn paged KV.
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration,
        )

        self.code_predictor = (
            Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration(
                talker.code_predictor_config
            )
        )
        self.num_codebooks = int(talker.num_code_groups)
        self.codec_eos_token_id = int(talker.codec_eos_token_id)
        self._thinker_embeddings = _ThinkerEmbeddingRows(
            get_global_server_args().model_path
        )
        self._tts_special_cache: tuple[torch.Tensor, ...] | None = None
        self._depth_graph_runner: DepthTransformerGraphRunner | None = None
        self._predictor_graph_enabled: bool | None = None

    def load_weights(self, weights) -> None:
        direct = {
            **{
                f"text_projection.{name}": parameter
                for name, parameter in self.text_projection.named_parameters()
            },
            **{
                f"hidden_projection.{name}": parameter
                for name, parameter in self.hidden_projection.named_parameters()
            },
            **{
                f"code_predictor.{name}": parameter
                for name, parameter in self.code_predictor.named_parameters()
            },
        }
        loaded_direct: set[str] = set()

        def main_weights():
            for checkpoint_name, value in weights:
                if not checkpoint_name.startswith("talker."):
                    continue
                name = checkpoint_name[len("talker.") :]
                target = direct.get(name)
                if target is not None:
                    if tuple(target.shape) != tuple(value.shape):
                        raise ValueError(
                            f"Talker weight shape mismatch for {checkpoint_name}: "
                            f"{tuple(value.shape)} != {tuple(target.shape)}"
                        )
                    target.data.copy_(value.to(device=target.device, dtype=target.dtype))
                    loaded_direct.add(name)
                    continue
                if name == "model.codec_embedding.weight":
                    name = "model.embed_tokens.weight"
                elif name == "codec_head.weight":
                    name = "lm_head.weight"
                yield name, value

        super().load_weights(main_weights())
        missing = sorted(set(direct) - loaded_direct)
        if missing:
            raise ValueError(f"Qwen3-Omni Talker checkpoint is missing weights: {missing}")

    def _init_model_forward_input_buffers(self):
        return {
            TALKER_MROPE_POSITIONS_KEY: (3, torch.int64),
            TALKER_THINKER_TOKEN_IDS_KEY: (1, torch.int32),
            TALKER_THINKER_HIDDEN_KEY: (
                int(self.talker_config.thinker_hidden_size),
                torch.bfloat16,
            ),
            TALKER_CODEC_TOKEN_IDS_KEY: (1, torch.int32),
            TALKER_INPUT_MODE_KEY: (
                1,
                torch.int32,
                TALKER_INPUT_FEEDBACK,
            ),
        }

    @staticmethod
    def _request_extra(req: Any) -> dict[str, Any]:
        value = getattr(req, "input_extra_infos", {}) or {}
        if isinstance(value, list):
            value = value[0] if value else {}
        if isinstance(value, str):
            value = json.loads(value)
        return dict(value or {})

    @staticmethod
    def _omni_info(req: Any) -> dict[str, Any]:
        value = OmniQwen3OmniTalkerForCausalLM._request_extra(req).get(
            "omni_flow", {}
        )
        return dict(value) if isinstance(value, dict) else {}

    def _thinker_rows(self, ids: torch.Tensor) -> torch.Tensor:
        target = self.model.embed_tokens.weight
        return self._thinker_embeddings.get(ids).to(
            device=target.device, dtype=target.dtype
        )

    def _tts_special_embeddings(self) -> tuple[torch.Tensor, ...]:
        if self._tts_special_cache is None:
            ids = torch.tensor(
                [
                    int(self.root_config.tts_bos_token_id),
                    int(self.root_config.tts_eos_token_id),
                    int(self.root_config.tts_pad_token_id),
                ],
                dtype=torch.long,
            )
            projected = self.text_projection(self._thinker_rows(ids))
            self._tts_special_cache = tuple(value.detach() for value in projected.unbind(0))
        return self._tts_special_cache

    def _live_text_feedback_state(
        self, req: Any
    ) -> _LiveTextFeedbackState | None:
        cache_name = "_omni_qwen3_omni_live_text_feedback"
        cached = getattr(req, cache_name, None)
        if cached is not None:
            return cached
        extra = self._request_extra(req)
        if not bool(extra.get("incremental_text_enabled", False)):
            return None
        token_ids = [
            int(value) for value in (extra.get("trailing_text_ids") or [])
        ]
        im_end = int(self.root_config.im_end_token_id)
        state = _LiveTextFeedbackState(
            generation_id=str(extra.get("generation_id") or req.rid),
            token_ids=[value for value in token_ids if value != im_end],
            final=bool(extra.get("incremental_text_final", False)),
        )
        setattr(req, cache_name, state)
        return state

    def _live_codec_eos_allowed(self, req: Any) -> bool:
        state = self._live_text_feedback_state(req)
        return state is None or state.eos_emitted

    def _request_text_feedback(
        self, req: Any, generation_step: int
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        live = self._live_text_feedback_state(req)
        if live is not None:
            _, eos, pad = self._tts_special_embeddings()
            # Treat the mRoPE-derived generation step as authoritative. This
            # also makes a replay at the same cache-stable position idempotent
            # instead of consuming another Thinker row.
            step = max(0, int(generation_step))
            live.cursor = max(live.cursor, step + 1)
            if step < len(live.token_ids):
                token_id = live.token_ids[step]
                token = torch.tensor([token_id], dtype=torch.long)
                row = self.text_projection(self._thinker_rows(token))
            elif live.final and step == len(live.token_ids):
                live.eos_emitted = True
                token_id = int(self.root_config.tts_eos_token_id)
                row = eos.reshape(1, -1)
            elif live.final and step > len(live.token_ids):
                token_id = int(self.root_config.tts_pad_token_id)
                row = pad.reshape(1, -1)
            else:
                raise RuntimeError(
                    "Talker decode ran without an available Thinker text row"
                )
            return row.detach(), pad.detach(), 0, token_id

        cache_name = "_omni_qwen3_omni_text_feedback"
        cached = getattr(req, cache_name, None)
        if cached is None:
            raw = self._request_extra(req).get("trailing_text_ids") or []
            ids = torch.tensor(raw, dtype=torch.long)
            trailing = self.text_projection(self._thinker_rows(ids))
            pad = self._tts_special_embeddings()[2]
            cached = (trailing.detach(), pad.detach(), ids.tolist())
            setattr(req, cache_name, cached)
        trailing, pad, token_ids = cached
        step = int(generation_step)
        token_id = (
            int(token_ids[step])
            if step < len(token_ids)
            else int(self.root_config.tts_pad_token_id)
        )
        return trailing, pad, step, token_id

    def _feedback_generation_steps(
        self, forward_batch: Any, next_positions: torch.Tensor
    ) -> list[int]:
        """Derive text/codec alignment from cache-stable absolute positions.

        ``req.output_ids`` is scheduler-owned and its update point differs
        between normal, overlap and resumed-prefix paths.  The Talker mRoPE
        row written for the next sampled token is authoritative in all three
        paths: decode-base itself is step zero and every following position is
        one subsequent trailing-text row.
        """
        steps: list[int] = []
        for req, position in zip(forward_batch.reqs, next_positions):
            base = self._omni_info(req).get(TALKER_MROPE_DECODE_BASE_KEY)
            if not isinstance(base, (list, tuple)) or len(base) != 3:
                raise RuntimeError("Qwen3-Omni Talker feedback requires decode base")
            delta = position.to(torch.int64) - torch.tensor(
                base, dtype=torch.int64, device=position.device
            )
            if not bool(torch.all(delta == delta[0])) or int(delta[0]) < 0:
                raise RuntimeError(
                    f"Qwen3-Omni Talker feedback position mismatch: {delta.tolist()}"
                )
            steps.append(int(delta[0]))
        return steps

    def fill_input_buffer_decode(
        self, *, buffers, req, decode_offset, generation_step=None,
        history_offset, buffer_offset, length
    ):
        del decode_offset, generation_step
        info = self._omni_info(req)
        prefill_len = int(info.get("prefill_len", 0) or 0)
        base = info.get(TALKER_MROPE_DECODE_BASE_KEY)
        if not isinstance(base, (list, tuple)) or len(base) != 3:
            raise RuntimeError("Qwen3-Omni Talker decode requires a 3-axis base")
        generated_offset = int(history_offset) - prefill_len
        if generated_offset < 0:
            raise RuntimeError("Qwen3-Omni Talker decode precedes its prefill")
        destination = buffers[TALKER_MROPE_POSITIONS_KEY]
        base_tensor = torch.tensor(base, dtype=torch.int64, device=destination.device)
        steps = torch.arange(
            generated_offset,
            generated_offset + int(length),
            dtype=torch.int64,
            device=destination.device,
        ).view(-1, 1)
        destination[buffer_offset : buffer_offset + length].copy_(
            base_tensor.view(1, 3) + steps
        )
        # Do not clear history_input_embs: generated Talker rows contain the
        # summed 16-codebook feedback required for KV-eviction recompute.
        return {}

    def capture_one_decode(self, forward_batch, model_runner) -> None:
        del model_runner
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        for value in inputs.values():
            if isinstance(value, torch.Tensor):
                value.zero_()
        mode = inputs.get(TALKER_INPUT_MODE_KEY)
        if isinstance(mode, torch.Tensor):
            mode.fill_(TALKER_INPUT_FEEDBACK)

    def _positions_for_sample(
        self, forward_batch, positions: torch.Tensor
    ) -> torch.Tensor:
        """Build next positions from monotonic state owned by each request.

        In a MIXED batch the flattened typed-input layout contains new prefill
        spans and live decode rows. Neither its token offsets nor batch-level
        ``seq_lens_cpu`` are guaranteed to share request order with ``reqs``.
        Seed once from the request's own completed output and then advance a
        private counter at every sample. Talker overlap scheduling is disabled,
        so that seed is authoritative; subsequent steps do not depend on when
        the scheduler appends to ``req.output_ids``.
        """

        reqs = list(forward_batch.reqs)
        rows = []
        counter_name = "_omni_qwen3_omni_next_generation_step"
        for req in reqs:
            info = self._omni_info(req)
            base = info.get(TALKER_MROPE_DECODE_BASE_KEY)
            if not isinstance(base, (list, tuple)) or len(base) != 3:
                raise RuntimeError(
                    "Qwen3-Omni Talker sample requires a 3-axis decode base"
                )
            # SGLang still invokes the model's custom sample() for an
            # intermediate chunked-prefill forward, then deliberately drops
            # that sample (Req.is_chunked is decremented by the scheduler and
            # RequestCache skips writeback).  Keep those speculative callback
            # values at step zero and, crucially, do not advance the Talker
            # counter.  The final prefill chunk then owns the first real codec
            # sample exactly as an unchunked request does.
            if int(getattr(req, "is_chunked", 0) or 0) > 0:
                generation_step = 0
            else:
                generation_step = getattr(req, counter_name, None)
                if generation_step is None:
                    generation_step = len(getattr(req, "output_ids", ()) or ())
                generation_step = int(generation_step)
                setattr(req, counter_name, generation_step + 1)
            rows.append([int(value) + generation_step for value in base])
        return torch.tensor(rows, dtype=torch.int64, device=positions.device)

    def _history_input_embeddings(
        self,
        input_ids: torch.Tensor,
        forward_batch: Any,
        input_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        """Project typed prompt conditions and reuse sampled feedback rows."""

        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        is_decode = forward_batch.forward_mode.is_decode()
        if is_decode:
            base = resolve_decode_feedback_embeddings(
                input_ids,
                forward_batch,
                hidden_size=int(self.config.hidden_size),
                input_embeds=input_embeds,
            )
        else:
            base = inputs.get(HISTORY_INPUT_EMBS_KEY, input_embeds)
            if base is None:
                raise RuntimeError(
                    "Qwen3-Omni Talker prefill requires history_input_embs"
                )
        expected = (input_ids.numel(), int(self.config.hidden_size))
        if tuple(base.shape) != expected:
            raise RuntimeError(
                "Qwen3-Omni Talker history embedding shape mismatch: "
                f"{tuple(base.shape)} != {expected}"
            )
        # Decode rows are sampled feedback by construction. This early return
        # keeps CUDA Graph capture tensor-only and avoids host synchronization
        # from inspecting typed prompt modes that decode never consumes.
        if is_decode:
            return base
        mode = inputs.get(TALKER_INPUT_MODE_KEY)
        thinker_ids = inputs.get(TALKER_THINKER_TOKEN_IDS_KEY)
        thinker_hidden = inputs.get(TALKER_THINKER_HIDDEN_KEY)
        codec_ids = inputs.get(TALKER_CODEC_TOKEN_IDS_KEY)
        if any(
            value is None
            for value in (mode, thinker_ids, thinker_hidden, codec_ids)
        ):
            raise RuntimeError("Qwen3-Omni Talker typed history is incomplete")
        mode = mode.reshape(-1).to(torch.int64)
        thinker_ids = thinker_ids.reshape(-1).to(torch.long)
        codec_ids = codec_ids.reshape(-1).to(torch.long)
        if not (
            mode.numel()
            == thinker_ids.numel()
            == codec_ids.numel()
            == input_ids.numel()
            == thinker_hidden.shape[0]
        ):
            raise RuntimeError("Qwen3-Omni Talker typed history rows differ")
        valid = (
            (mode == TALKER_INPUT_TEXT)
            | (mode == TALKER_INPUT_HIDDEN)
            | (mode == TALKER_INPUT_TEXT_CODEC)
            | (mode == TALKER_INPUT_FEEDBACK)
        )
        if not bool(valid.all()):
            raise RuntimeError("Qwen3-Omni Talker history contains invalid input mode")

        projected = base.clone()
        text_mask = (mode == TALKER_INPUT_TEXT) | (
            mode == TALKER_INPUT_TEXT_CODEC
        )
        if bool(text_mask.any()):
            projected[text_mask] = self.text_projection(
                self._thinker_rows(thinker_ids[text_mask])
            )
        hidden_mask = mode == TALKER_INPUT_HIDDEN
        if bool(hidden_mask.any()):
            raw_hidden = thinker_hidden[hidden_mask].to(
                device=projected.device,
                dtype=projected.dtype,
            )
            projected[hidden_mask] = self.hidden_projection(raw_hidden)
        codec_mask = mode == TALKER_INPUT_TEXT_CODEC
        if bool(codec_mask.any()):
            projected[codec_mask] += self.model.embed_tokens(
                codec_ids[codec_mask]
            )
        return projected

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        input_embeds: torch.Tensor | None = None,
        **_: Any,
    ):
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        packed = inputs.get(TALKER_MROPE_POSITIONS_KEY)
        if packed is None or packed.ndim != 2 or packed.shape[1] != 3:
            raise RuntimeError("Qwen3-Omni Talker is missing packed mRoPE")
        positions = packed.transpose(0, 1).contiguous()
        input_embeds = self._history_input_embeddings(
            input_ids, forward_batch, input_embeds
        )
        safe_ids = input_ids.clamp(min=0, max=int(self.config.vocab_size) - 1)
        hidden = self.model(
            safe_ids,
            positions,
            forward_batch,
            input_embeds,
        )
        # The residual-code predictor consumes one state per active request,
        # not every row of an extended prompt.  Request-level hidden-state
        # capture enables the execution path; narrow the model output to the
        # final row of each sequence before LogitsProcessor packages it.
        forward_batch.capture_hidden_mode = CaptureHiddenMode.LAST
        return self.logits_processor(
            safe_ids, hidden, self.lm_head, forward_batch
        )

    def sample(self, forward_batch, sample_func: Callable, logits_output: Any):
        logits = logits_output.next_token_logits.float().clone()
        invalid_start = max(int(self.config.vocab_size) - 1024, 0)
        eos_logits = logits[:, self.codec_eos_token_id].clone()
        logits[:, invalid_start:] = -torch.inf
        logits[:, self.codec_eos_token_id] = eos_logits
        for row_index, req in enumerate(forward_batch.reqs):
            if not self._live_codec_eos_allowed(req):
                # A live Talker must not terminate while Thinker can still
                # append text, nor before every queued row and the explicit
                # TTS EOS conditioning row have entered autoregressive KV.
                logits[row_index, self.codec_eos_token_id] = -torch.inf
        logits_output.next_token_logits = logits
        sampled = sample_func(logits_output, forward_batch)
        sampled = sampled[0] if isinstance(sampled, tuple) else sampled

        first_embed = self.model.embed_tokens(sampled).unsqueeze(1)
        talker_hidden = logits_output.hidden_states
        if talker_hidden is None:
            raise RuntimeError("Qwen3-Omni Talker requires last hidden-state capture")
        if talker_hidden.ndim == 2:
            talker_hidden = talker_hidden.unsqueeze(1)
        residual, feedback = self._code_predictor_forward_graphed(
            sampled.unsqueeze(1), talker_hidden[:, -1:]
        )
        packed = (
            getattr(forward_batch, "request_cache_input", {}) or {}
        )[TALKER_MROPE_POSITIONS_KEY]
        next_positions = self._positions_for_sample(forward_batch, packed)
        generation_steps = self._feedback_generation_steps(
            forward_batch, next_positions
        )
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
        codes = torch.cat((sampled.unsqueeze(1), residual), dim=1).to(torch.int64)
        feedback_hash_ids = hash_audio_code_rows(sampled, codes)
        feedback_text_ids = torch.tensor(
            [row[3] for row in feedback_rows],
            dtype=torch.int32,
            device=sampled.device,
        ).reshape(-1, 1)
        feedback_modes = torch.full(
            (sampled.shape[0], 1),
            TALKER_INPUT_FEEDBACK,
            dtype=torch.int32,
            device=sampled.device,
        )
        codes[sampled == self.codec_eos_token_id] = -1
        return sampled, {
            "audio_codes": codes,
            HISTORY_INPUT_EMBS_KEY: feedback,
            HISTORY_INPUT_HASH_IDS_KEY: feedback_hash_ids,
            TALKER_MROPE_POSITIONS_KEY: next_positions,
            TALKER_THINKER_TOKEN_IDS_KEY: feedback_text_ids,
            TALKER_INPUT_MODE_KEY: feedback_modes,
        }

    @staticmethod
    def _sample_predictor_logits(
        logits: torch.Tensor,
        *,
        top_k: int = 50,
        top_p: float = 0.8,
    ) -> torch.Tensor:
        """Tensor-only equivalent of the predictor's fixed HF sampling policy."""

        scores = logits.float()
        width = min(int(top_k), int(scores.shape[-1]))
        if 0 < width < scores.shape[-1]:
            cutoff = torch.topk(scores, width, dim=-1).values[..., -1, None]
            scores = scores.masked_fill(scores < cutoff, -torch.inf)
        sorted_scores, sorted_indices = torch.sort(scores, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_scores, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative - sorted_probs >= float(top_p)
        remove[..., 0] = False
        sorted_scores = sorted_scores.masked_fill(remove, -torch.inf)
        sampled_rank = torch.multinomial(
            torch.softmax(sorted_scores, dim=-1), num_samples=1
        )
        return sorted_indices.gather(-1, sampled_rank).squeeze(-1).to(torch.long)

    def _code_predictor_forward_incremental(
        self,
        first_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate every residual codebook with a fixed tensor-only loop."""

        if first_codes.ndim == 1:
            first_codes = first_codes.unsqueeze(1)
        if talker_hidden.ndim == 2:
            talker_hidden = talker_hidden.unsqueeze(1)
        first_embed = self.model.embed_tokens(first_codes)
        feedback = first_embed[:, 0].clone()
        outputs = self.code_predictor(
            inputs_embeds=torch.cat((talker_hidden[:, -1:], first_embed), dim=1),
            use_cache=True,
            generation_steps=0,
            return_dict=True,
        )
        residual_rows = []
        embeddings = self.code_predictor.get_input_embeddings()
        for step in range(self.num_codebooks - 1):
            next_code = self._sample_predictor_logits(outputs.logits[:, -1, :])
            residual_rows.append(next_code)
            next_embed = embeddings[step](next_code.unsqueeze(1))
            feedback = feedback + next_embed[:, 0].to(feedback.dtype)
            if step + 1 < self.num_codebooks - 1:
                outputs = self.code_predictor(
                    input_ids=next_code.unsqueeze(1),
                    past_key_values=outputs.past_key_values,
                    use_cache=True,
                    generation_steps=step + 1,
                    return_dict=True,
                )
        return torch.stack(residual_rows, dim=1), feedback

    def _resolve_predictor_graph_enabled(self) -> bool:
        server_args = get_global_server_args()
        return (
            not bool(server_args.disable_cuda_graph)
            and bool(server_args.disable_overlap_schedule)
            and int(server_args.tp_size) == 1
        )

    def _code_predictor_forward_graphed(
        self,
        first_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._predictor_graph_enabled is None:
            self._predictor_graph_enabled = self._resolve_predictor_graph_enabled()
        batch_size = int(first_codes.shape[0])
        if (
            not self._predictor_graph_enabled
            or batch_size <= 0
            or not first_codes.is_cuda
            or not talker_hidden.is_cuda
            or torch.cuda.is_current_stream_capturing()
        ):
            return self._code_predictor_forward_incremental(
                first_codes, talker_hidden
            )
        server_args = get_global_server_args()
        graph_batches = tuple(int(value) for value in server_args.cuda_graph_bs)
        if batch_size not in graph_batches:
            return self._code_predictor_forward_incremental(
                first_codes, talker_hidden
            )
        if self._depth_graph_runner is None:
            self._depth_graph_runner = DepthTransformerGraphRunner(
                first_codes.device, enabled=True, warmup_steps=2
            )
        bucket = DepthTransformerBucket(
            "qwen3_omni",
            "audio",
            batch_size,
            variant=(self.num_codebooks, 50, 0.8),
        )
        inputs = {"first_codes": first_codes, "talker_hidden": talker_hidden}

        def predictor_forward(values):
            return self._code_predictor_forward_incremental(
                values["first_codes"], values["talker_hidden"]
            )

        if not self._depth_graph_runner.is_captured(bucket):
            if not self._depth_graph_runner.capture(
                bucket, inputs, predictor_forward
            ):
                return predictor_forward(inputs)
        return self._depth_graph_runner.run(bucket, inputs, predictor_forward)


EntryClass = [OmniQwen3OmniTalkerForCausalLM]

__all__ = ["EntryClass", "OmniQwen3OmniTalkerForCausalLM"]
