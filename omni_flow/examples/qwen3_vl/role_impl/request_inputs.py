"""Qwen3-VL tensor input and sampling semantics shared by engine leaves."""
from __future__ import annotations
from typing import Callable
import torch
from omni_flow.compute_flow.llm.modeling_base import MultimodalEmbeddingOverlayMixin, MULTIMODAL_FILL_MASK_KEY
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY, SEQUENCE_INPUT_HASH_IDS_KEY
from omni_flow.examples.qwen3_vl.role_impl.config import DEEPSTACK_EMBEDS_KEY
from omni_flow.utils import logging

MROPE_POSITIONS_KEY = "qwen3_vl_mrope_positions"
MROPE_DECODE_BASE_KEY = "qwen3_vl_mrope_decode_base"
logger = logging.getLogger(__name__)

class Qwen3VLRequestInputs(MultimodalEmbeddingOverlayMixin):
    def _init_model_forward_input_buffers(self):
        specs = super()._init_model_forward_input_buffers()
        if self.num_deepstack_embeddings:
            specs[DEEPSTACK_EMBEDS_KEY] = (
                self.config.hidden_size * self.num_deepstack_embeddings,
                self.model.embed_tokens.weight.dtype,
            )
        specs[MROPE_POSITIONS_KEY] = (3, torch.int64)
        return specs

    @staticmethod
    def _unpack_mrope_positions(packed_mrope: torch.Tensor) -> torch.Tensor:
        positions = packed_mrope.transpose(0, 1).contiguous()
        if positions.ndim == 2 and positions.stride(1) != 1:
            positions = positions.clone(memory_format=torch.contiguous_format)
        return positions

    def prepare_forward_batch(self, forward_batch) -> None:
        inputs = getattr(forward_batch, "request_cache_input", None) or {}
        packed_mrope = inputs.get(MROPE_POSITIONS_KEY)
        if packed_mrope is not None:
            forward_batch.mrope_positions = self._unpack_mrope_positions(packed_mrope)


    @staticmethod
    def _request_omni_flow_info(req) -> dict:
        raw = getattr(req, "input_extra_infos", None)
        if isinstance(raw, list):
            raw = raw[0] if raw else None
        if not isinstance(raw, dict):
            return {}
        value = raw.get("omni_flow")
        return value if isinstance(value, dict) else {}


    def fill_input_buffer_decode(
        self,
        *,
        buffers,
        req,
        decode_offset: int,
        generation_step: int | None = None,
        history_offset: int,
        buffer_offset: int,
        length: int,
    ):
        """Rebuild generated-token mRoPE from absolute request history.

        Prefill consumes packed Qwen 3-D positions in chunk-aligned slices.
        Generated text then advances all three axes from the final prompt row.
        Rebuilding here keeps overlap, non-overlap and CUDA Graph replay on the
        same deterministic contract instead of chaining asynchronous sample
        outputs as decode inputs.
        """

        del generation_step
        info = self._request_omni_flow_info(req)
        prefill_len = int(info.get("prefill_len", 0) or 0)
        destination = buffers.get(MROPE_POSITIONS_KEY)
        if not isinstance(destination, torch.Tensor):
            raise RuntimeError(
                "Qwen3-VL decode requires a qwen3_vl_mrope_positions buffer"
            )
        raw_base = info.get(MROPE_DECODE_BASE_KEY)
        if isinstance(raw_base, torch.Tensor):
            raw_base = raw_base.view(-1).tolist()
        if not isinstance(raw_base, (list, tuple)) or len(raw_base) != 3:
            raise RuntimeError(
                "Qwen3-VL decode requires qwen3_vl_mrope_decode_base metadata"
            )
        generated_offset = int(history_offset) - prefill_len
        if generated_offset < 0:
            raise RuntimeError(
                "Qwen3-VL decode history precedes prefill boundary: "
                f"history_offset={history_offset} prefill_len={prefill_len}"
            )
        # The three-axis base is immutable for a request. Recreating a CPU
        # tensor and synchronously copying it to CUDA on *every token* stalls
        # the scheduler behind earlier GPU work. Keep the 24-byte device value
        # on the scheduler-owned Req, not in serialized input_extra_infos.
        base_key = (tuple(int(value) for value in raw_base), destination.device)
        cached_base = getattr(req, "_omni_qwen3_vl_device_mrope_base", None)
        if cached_base is None or cached_base[0] != base_key:
            decode_base = torch.tensor(
                base_key[0], dtype=torch.int64, device=destination.device
            )
            req._omni_qwen3_vl_device_mrope_base = (base_key, decode_base)
        else:
            decode_base = cached_base[1]
        if length == 1:
            # Ordinary decode: one add writes the final row directly, avoiding
            # an arange allocation, temporary result and subsequent copy.
            torch.add(decode_base, generated_offset, out=destination[buffer_offset])
        else:
            rebuilt = self._decode_mrope_positions(
                decode_base,
                generated_offset=generated_offset,
                length=length,
                device=destination.device,
            )
            destination[buffer_offset : buffer_offset + length].copy_(rebuilt)
        cached = buffers.get(SEQUENCE_INPUT_EMBS_KEY)
        if isinstance(cached, torch.Tensor):
            cached[buffer_offset : buffer_offset + length].zero_()

        # Deepstack features belong to visual prompt tokens only. Overlap
        # scheduling can observe output-cache storage before the asynchronous
        # previous-token write completes, so never propagate that storage into
        # generated-token inputs; decode rows are authoritatively zero.
        deepstack = buffers.get(DEEPSTACK_EMBEDS_KEY)
        if isinstance(deepstack, torch.Tensor):
            deepstack[buffer_offset : buffer_offset + length].zero_()

        return {}


    @staticmethod
    def _decode_mrope_positions(
        decode_base: torch.Tensor,
        *,
        generated_offset: int,
        length: int,
        device: torch.device,
    ) -> torch.Tensor:
        if decode_base.numel() != 3:
            raise RuntimeError(
                "expected Qwen3-VL decode base with three axes, got "
                f"{tuple(decode_base.shape)}"
            )
        if generated_offset < 0 or length <= 0:
            raise RuntimeError(
                "invalid Qwen3-VL decode position range: "
                f"generated_offset={generated_offset} length={length}"
            )
        base = decode_base.reshape(3).to(device=device, dtype=torch.int64)
        steps = torch.arange(
            generated_offset,
            generated_offset + length,
            dtype=torch.int64,
            device=device,
        ).view(-1, 1)
        return base.view(1, 3) + steps


    def capture_one_decode(self, forward_batch: ForwardBatch, model_runner) -> None:
        """Put safe values in RequestCache graph-capture buffers.

        Replay overwrites these slices with real request data. During capture
        there is no request to copy from, so leaving packed mRoPE positions
        uninitialized can index rotary tables out of bounds and surface later
        as an asynchronous KV-cache illegal access.
        """

        del model_runner
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        initialized = []
        for key in (
            SEQUENCE_INPUT_EMBS_KEY,
            DEEPSTACK_EMBEDS_KEY,
        ):
            value = inputs.get(key)
            if value is not None:
                value.zero_()
                initialized.append(key)

        packed_mrope = inputs.get(MROPE_POSITIONS_KEY)
        if packed_mrope is not None:
            if packed_mrope.ndim != 2 or packed_mrope.shape[1] != 3:
                raise RuntimeError(
                    "CUDA graph Qwen3-VL mRoPE buffer must be [tokens,3], "
                    f"got {tuple(packed_mrope.shape)}"
                )
            packed_mrope.zero_()
            initialized.append(MROPE_POSITIONS_KEY)

        logger.info(
            "[Qwen3VL.cuda_graph_capture_init] batch_size=%s tokens=%d "
            "initialized=%s mrope_policy=zeros deepstack_policy=zeros "
            "fill_mask_policy=request_cache",
            getattr(forward_batch, "batch_size", None),
            int(next(iter(inputs.values())).shape[0]) if inputs else 0,
            initialized,
        )


    def _validate_forward_inputs(
        self, input_ids: torch.Tensor, inputs: dict
    ) -> None:
        """Fail before a CUDA kernel if a special field has the wrong layout."""

        tokens = int(input_ids.shape[0])
        expected = {
            SEQUENCE_INPUT_EMBS_KEY: (tokens, int(self.config.hidden_size)),
            MULTIMODAL_FILL_MASK_KEY: (tokens, 1),
            MROPE_POSITIONS_KEY: (tokens, 3),
        }
        if self.num_deepstack_embeddings:
            expected[DEEPSTACK_EMBEDS_KEY] = (
                tokens,
                int(self.config.hidden_size) * self.num_deepstack_embeddings,
            )
        for key, shape in expected.items():
            value = inputs.get(key)
            if value is not None and tuple(value.shape) != shape:
                raise RuntimeError(
                    f"Qwen3-VL request field {key!r} has shape "
                    f"{tuple(value.shape)}, expected {shape}"
                )


    @staticmethod
    def _positions_for_sample(forward_batch: ForwardBatch, positions: torch.Tensor):
        """Select each request's final input position and advance one step."""

        if positions.ndim != 2 or positions.shape[1] != 3:
            raise RuntimeError(f"expected packed [tokens,3] mRoPE, got {positions.shape}")
        lengths = getattr(forward_batch, "input_lengths", ())
        if lengths:
            ends = torch.tensor(lengths, dtype=torch.long, device=positions.device).cumsum(0) - 1
            selected = getattr(forward_batch, "sample_request_indices", tuple(range(len(lengths))))
            ends = ends.index_select(0, torch.tensor(selected, dtype=torch.long, device=positions.device))
            return positions.index_select(0, ends) + 1
        if forward_batch.forward_mode.is_decode():
            # CUDA Graph replay pads request-cache inputs to the captured batch
            # size, while sampling only returns rows for the real batch. Never
            # publish padded positions into the per-request output buffers.
            batch_size = int(forward_batch.batch_size)
            if positions.shape[0] < batch_size:
                raise RuntimeError(
                    "Qwen3-VL decode mRoPE rows are shorter than the real batch: "
                    f"{positions.shape[0]} < {batch_size}"
                )
            return positions[:batch_size] + 1
        starts = forward_batch.extend_start_loc.to(device=positions.device, dtype=torch.long)
        lengths = forward_batch.extend_seq_lens.to(device=positions.device, dtype=torch.long)
        last = starts + lengths - 1
        return positions.index_select(0, last) + 1


    @staticmethod
    def _mrope_input_for_sample(forward_batch: ForwardBatch) -> torch.Tensor:
        """Return the mRoPE rows consumed by the current forward pass.

        sample() runs outside the captured CUDA Graph and receives the
        request's live ForwardBatch. State assigned as a side effect of
        Python forward() is therefore not available during graph replay.
        RequestCache input buffers are populated before both eager execution
        and replay, so they are the authoritative source here.
        """

        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        packed = inputs.get(MROPE_POSITIONS_KEY)
        if packed is None:
            raise RuntimeError(
                "Qwen3-VL sample is missing qwen3_vl_mrope_positions in "
                "forward_batch.request_cache_input; decode cannot advance "
                "mRoPE safely"
            )
        if packed.ndim != 2 or packed.shape[1] != 3:
            raise RuntimeError(
                "Qwen3-VL sample expected packed [tokens,3] mRoPE, got "
                f"{tuple(packed.shape)}"
            )
        return packed


    def sample(
        self, forward_batch: ForwardBatch, sample_func: Callable,
        text_logits_output: LogitsProcessorOutput,
    ):
        sampled = sample_func(text_logits_output, forward_batch)
        output_ids = sampled[0] if isinstance(sampled, tuple) else sampled
        outputs = {
            SEQUENCE_INPUT_EMBS_KEY: self.model.embed_tokens(output_ids),
            SEQUENCE_INPUT_HASH_IDS_KEY: output_ids.to(torch.int32).reshape(-1, 1),
        }
        packed = self._mrope_input_for_sample(forward_batch)
        next_mrope = self._positions_for_sample(forward_batch, packed)
        if next_mrope.shape[0] != output_ids.shape[0]:
            raise RuntimeError(
                "Qwen3-VL sampled-token/mRoPE batch mismatch: "
                f"tokens={output_ids.shape[0]} mrope={next_mrope.shape[0]}"
            )
        outputs[MROPE_POSITIONS_KEY] = next_mrope
        return output_ids, outputs
