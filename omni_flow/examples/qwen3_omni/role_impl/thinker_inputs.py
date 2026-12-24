"""Engine-neutral Thinker tensor inputs and sampling feedback semantics."""
from __future__ import annotations
import os
from typing import Any, Callable
import torch
from omni_flow.compute_flow.llm.modeling_base import MultimodalEmbeddingOverlayMixin, MULTIMODAL_FILL_MASK_KEY
from omni_flow.compute_flow.llm.positions import write_batch_decode_position_rows_, write_position_rows_
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY, SEQUENCE_INPUT_HASH_IDS_KEY
from omni_flow.examples.qwen3_omni.role_impl.layout import DEEPSTACK_EMBEDS_KEY, deepstack_layer_keys
from omni_flow.examples.qwen3_omni.role_impl.layout import MROPE_DECODE_BASE_KEY, MROPE_POSITIONS_KEY


class ThinkerRequestInputs(MultimodalEmbeddingOverlayMixin):
    def _init_model_forward_input_buffers(self):
        specs = {MULTIMODAL_FILL_MASK_KEY: (1, torch.bool)}
        for name in deepstack_layer_keys(self.num_deepstack_embeddings):
            specs[name] = (int(self.config.hidden_size), self.model.embed_tokens.weight.dtype)
        specs[MROPE_POSITIONS_KEY] = (3, torch.int64)
        return specs

    @staticmethod
    def _request_omni_flow_info(req) -> dict[str, Any]:
        raw = getattr(req, "input_extra_infos", None)
        if isinstance(raw, list):
            raw = raw[0] if raw else None
        if not isinstance(raw, dict):
            return {}
        value = raw.get("omni_flow")
        return value if isinstance(value, dict) else {}

    def fill_input_buffer_decode_batch(self, *, buffers, reqs, seq_lens):
        """Vectorized batch mRoPE fill for decode steps via shared pinned H2D helper."""
        if os.environ.get("OMNI_FLOW_THINKER_BATCH_DECODE_FILL", "1").strip().lower() in (
            "0", "false", "no", "off"
        ):
            return False
        pos_buf = buffers.get(MROPE_POSITIONS_KEY)
        return write_batch_decode_position_rows_(
            self,
            pos_buf,
            reqs,
            seq_lens,
            base_key=MROPE_DECODE_BASE_KEY,
            axes=3,
        )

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
        del decode_offset, generation_step
        info = self._request_omni_flow_info(req)
        prefill_len = int(info.get("prefill_len", 0) or 0)
        raw_base = info.get(MROPE_DECODE_BASE_KEY)
        if isinstance(raw_base, torch.Tensor):
            raw_base = raw_base.reshape(-1).tolist()
        if not isinstance(raw_base, (list, tuple)) or len(raw_base) != 3:
            raise RuntimeError("Qwen3-Omni decode requires a three-axis mRoPE base")
        generated_offset = int(history_offset) - prefill_len
        if generated_offset < 0:
            raise RuntimeError("Qwen3-Omni decode history precedes the prefill")
        write_position_rows_(
            buffers[MROPE_POSITIONS_KEY], raw_base, start=generated_offset,
            row_offset=buffer_offset, length=length,
        )
        if os.environ.get("OMNI_FLOW_THINKER_BATCH_DECODE_FILL", "1").strip().lower() in (
            "0", "false", "no", "off"
        ):
            for key in (SEQUENCE_INPUT_EMBS_KEY, *deepstack_layer_keys(self.num_deepstack_embeddings)):
                value = buffers.get(key)
                if isinstance(value, torch.Tensor):
                    value[buffer_offset : buffer_offset + length].zero_()
        return {}

    def capture_one_decode(self, forward_batch, model_runner) -> None:
        del model_runner
        for value in (
            getattr(forward_batch, "request_cache_input", {}) or {}
        ).values():
            if isinstance(value, torch.Tensor):
                value.zero_()

    @staticmethod
    def _positions_for_sample(forward_batch, positions: torch.Tensor) -> torch.Tensor:
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise RuntimeError(
                f"expected packed [tokens,3] Qwen3-Omni mRoPE, got {positions.shape}"
            )
        lengths = getattr(forward_batch, "input_lengths", ())
        if lengths:
            ends = torch.tensor(lengths, dtype=torch.long, device=positions.device).cumsum(0) - 1
            selected = getattr(forward_batch, "sample_request_indices", tuple(range(len(lengths))))
            ends = ends.index_select(0, torch.tensor(selected, dtype=torch.long, device=positions.device))
            return positions.index_select(0, ends) + 1
        if forward_batch.forward_mode.is_decode():
            batch_size = int(forward_batch.batch_size)
            if positions.shape[0] < batch_size:
                raise RuntimeError("Qwen3-Omni decode mRoPE is shorter than the batch")
            return positions[:batch_size] + 1
        starts = forward_batch.extend_start_loc.to(positions.device, torch.long)
        lengths = forward_batch.extend_seq_lens.to(positions.device, torch.long)
        return positions.index_select(0, starts + lengths - 1) + 1

    def _validate_forward_inputs(self, input_ids, inputs) -> None:
        token_count = int(input_ids.shape[0])
        expected = {
            SEQUENCE_INPUT_EMBS_KEY: (token_count, int(self.config.hidden_size)),
            MULTIMODAL_FILL_MASK_KEY: (token_count, 1),
            MROPE_POSITIONS_KEY: (token_count, 3),
        }
        for name in deepstack_layer_keys(self.num_deepstack_embeddings):
            expected[name] = (token_count, int(self.config.hidden_size))
        for key, shape in expected.items():
            value = inputs.get(key)
            if value is not None and tuple(value.shape) != shape:
                raise RuntimeError(
                    f"Qwen3-Omni request field {key!r} has shape "
                    f"{tuple(value.shape)}, expected {shape}"
                )

    def _needs_sample_history_embs(self, forward_batch) -> bool:
        skip_raw = os.environ.get("OMNI_FLOW_SKIP_EPHEMERAL_SAMPLE_EMBS")
        if skip_raw is None:
            skip_raw = os.environ.get("OMNI_FLOW_THINKER_SKIP_EPHEMERAL_SAMPLE_EMBS", "1")
        if skip_raw.strip().lower() in ("0", "false", "no", "off"):
            return True
        reqs = getattr(forward_batch, "reqs", None)
        if not reqs:
            return True
        saw_req = False
        for req in reqs:
            if req is None:
                continue
            saw_req = True
            info = self._request_omni_flow_info(req)
            if not info:
                return True
            out_tensors = info.get("output_tensors")
            if isinstance(out_tensors, dict) and SEQUENCE_INPUT_EMBS_KEY not in out_tensors:
                continue
            if info.get("sequence_has_history", False) or info.get("session_hold", False):
                return True
        return not saw_req

    def sample(self, forward_batch, sample_func: Callable, text_logits_output):
        sampled = sample_func(text_logits_output, forward_batch)
        output_ids = sampled[0] if isinstance(sampled, tuple) else sampled
        need_embs = self._needs_sample_history_embs(forward_batch)
        outputs = {
            SEQUENCE_INPUT_HASH_IDS_KEY: output_ids.to(torch.int32).reshape(-1, 1),
        }
        if need_embs:
            outputs[SEQUENCE_INPUT_EMBS_KEY] = self.model.embed_tokens(output_ids)
            for name in deepstack_layer_keys(self.num_deepstack_embeddings):
                outputs[name] = torch.zeros_like(outputs[SEQUENCE_INPUT_EMBS_KEY])
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        packed = inputs.get(MROPE_POSITIONS_KEY)
        if packed is None:
            raise RuntimeError("Qwen3-Omni sample is missing packed mRoPE positions")
        next_mrope = self._positions_for_sample(forward_batch, packed)
        if next_mrope.shape[0] != output_ids.shape[0]:
            raise RuntimeError(
                "Qwen3-Omni sampled-token/mRoPE batch mismatch: "
                f"{output_ids.shape[0]} != {next_mrope.shape[0]}"
            )
        outputs[MROPE_POSITIONS_KEY] = next_mrope
        return output_ids, outputs
