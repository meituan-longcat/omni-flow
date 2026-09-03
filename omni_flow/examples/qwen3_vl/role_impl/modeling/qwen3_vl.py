"""SGLang text-only Qwen3-VL model consuming externally encoded vision tokens."""

from __future__ import annotations

from typing import Callable, Iterable, Tuple

import torch
import torch.nn as nn

from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.pooler import Pooler, PoolingType
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
from sglang.srt.models.qwen3_vl import Qwen3LLMModel, Qwen3VLForConditionalGeneration
from sglang.srt.server_args import get_global_server_args
from sglang.srt.utils import add_prefix

from omni_flow.compute_flow.llm.modeling_base import (
    MULTIMODAL_FILL_MASK_KEY,
    MultimodalEmbeddingOverlayMixin,
)
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_EMBS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
)
from omni_flow.utils import logging
from omni_flow.examples.qwen3_vl.role_impl.config import promote_text_config_fields
from omni_flow.examples.qwen3_vl.role_impl.vision_encoder import (
    DEEPSTACK_EMBEDS_KEY,
)

MROPE_POSITIONS_KEY = "qwen3_vl_mrope_positions"
MROPE_DECODE_BASE_KEY = "qwen3_vl_mrope_decode_base"
logger = logging.getLogger(__name__)


class OmniQwen3VLSplitForConditionalGeneration(
    MultimodalEmbeddingOverlayMixin, Qwen3VLForConditionalGeneration
):
    """Qwen3 text decoder with vision/deepstack supplied by another Role.

    This intentionally does not construct ``Qwen3VLMoeVisionModel``. The
    inherited weight loader skips visual tensors under ``language_only`` and
    maps the checkpoint's ``model.language_model.*`` namespace onto this text
    decoder.
    """

    def __init__(
        self, config, quant_config: QuantizationConfig | None = None, prefix: str = ""
    ) -> None:
        nn.Module.__init__(self)
        config = promote_text_config_fields(config)
        self.pp_group = __import__(
            "sglang.srt.distributed", fromlist=["get_pp_group"]
        ).get_pp_group()
        self.quant_config = quant_config
        self.config = config
        self.config.language_only = True
        self.config.encoder_only = False
        self.model = Qwen3LLMModel(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("model.language_model", prefix),
        )
        if self.pp_group.is_last_rank:
            if self.pp_group.world_size == 1 and config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    use_attn_tp_group=get_global_server_args().enable_dp_lm_head,
                    prefix=add_prefix("lm_head", prefix),
                )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config)
        self.pooler = Pooler(pooling_type=PoolingType.LAST, normalize=True)
        self.deepstack_visual_indexes = config.vision_config.deepstack_visual_indexes
        self.num_deepstack_embeddings = len(self.deepstack_visual_indexes or [])
        self.multimodal_pad_token_ids = tuple(
            int(value)
            for value in (config.image_token_id, config.video_token_id)
            if value is not None
        )
        self._omni_model_config = config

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
        decode_base = torch.tensor(raw_base, dtype=torch.int64)
        generated_offset = int(history_offset) - prefill_len
        if generated_offset < 0:
            raise RuntimeError(
                "Qwen3-VL decode history precedes prefill boundary: "
                f"history_offset={history_offset} prefill_len={prefill_len}"
            )
        rebuilt = self._decode_mrope_positions(
            decode_base,
            generated_offset=generated_offset,
            length=length,
            device=destination.device,
        )
        destination[buffer_offset : buffer_offset + length].copy_(rebuilt)
        cached = buffers.get(HISTORY_INPUT_EMBS_KEY)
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
            HISTORY_INPUT_EMBS_KEY,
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
            HISTORY_INPUT_EMBS_KEY: (tokens, int(self.config.hidden_size)),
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
    def _capture_mode_for_forward(
        requested: CaptureHiddenMode | None,
    ) -> CaptureHiddenMode:
        """Keep the request's strongest capture contract, with LAST as floor."""

        return max(requested or CaptureHiddenMode.NULL, CaptureHiddenMode.LAST)

    @staticmethod
    def _positions_for_sample(forward_batch: ForwardBatch, positions: torch.Tensor):
        """Select each request's final input position and advance one step."""

        if positions.ndim != 2 or positions.shape[1] != 3:
            raise RuntimeError(f"expected packed [tokens,3] mRoPE, got {positions.shape}")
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

    @torch.no_grad()
    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor,
        forward_batch: ForwardBatch, get_embedding: bool = False,
        pp_proxy_tensors=None,
    ):
        inputs = getattr(forward_batch, "request_cache_input", {}) or {}
        self._validate_forward_inputs(input_ids, inputs)
        cached = inputs.get(HISTORY_INPUT_EMBS_KEY)
        deepstack = inputs.get(DEEPSTACK_EMBEDS_KEY)
        packed_mrope = inputs.get(MROPE_POSITIONS_KEY)
        if packed_mrope is not None:
            positions = packed_mrope.transpose(0, 1).contiguous()
        elif getattr(forward_batch, "mrope_positions", None) is not None:
            positions = forward_batch.mrope_positions

        safe_ids = input_ids.clamp(min=0, max=self.config.vocab_size - 1)
        input_embeds = None
        if cached is not None:
            fill_mask = inputs.get(MULTIMODAL_FILL_MASK_KEY)
            if fill_mask is None:
                input_embeds = cached
            else:
                native = self.model.embed_tokens(safe_ids)
                input_embeds = self.merge_request_cache_embeddings(native, forward_batch)
        # Request-cache decode needs at least the final row, but callers such
        # as OmniFlow's compact bridge can explicitly request FULL prefill
        # states.  Do not downgrade that stronger per-request contract to
        # LAST: overlap output processing otherwise receives one row for an
        # entire prompt and cannot reconstruct the missing token states.
        forward_batch.capture_hidden_mode = self._capture_mode_for_forward(
            forward_batch.capture_hidden_mode
        )
        hidden_states = self.model(
            safe_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
            input_deepstack_embeds=deepstack,
        )
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        if not self.pp_group.is_last_rank:
            return hidden_states
        if get_embedding:
            return self.pooler(hidden_states, forward_batch)
        return self.logits_processor(safe_ids, hidden_states, self.lm_head, forward_batch)

    def embedding_lookup(self, input_ids_list, device, kwargs):
        del kwargs
        ids = [token for row in input_ids_list for token in row]
        return self.model.embed_tokens(torch.tensor(ids, dtype=torch.long, device=device))

    def sample(
        self, forward_batch: ForwardBatch, sample_func: Callable,
        text_logits_output: LogitsProcessorOutput,
    ):
        sampled = sample_func(text_logits_output, forward_batch)
        output_ids = sampled[0] if isinstance(sampled, tuple) else sampled
        outputs = {
            HISTORY_INPUT_EMBS_KEY: self.model.embed_tokens(output_ids),
            HISTORY_INPUT_HASH_IDS_KEY: output_ids,
        }
        packed = self._mrope_input_for_sample(forward_batch)
        next_mrope = self._positions_for_sample(forward_batch, packed)
        if next_mrope.shape[0] != output_ids.shape[0]:
            raise RuntimeError(
                "Qwen3-VL sampled-token/mRoPE batch mismatch: "
                f"tokens={output_ids.shape[0]} mrope={next_mrope.shape[0]}"
            )
        outputs[MROPE_POSITIONS_KEY] = next_mrope
        if self.num_deepstack_embeddings:
            outputs[DEEPSTACK_EMBEDS_KEY] = torch.zeros(
                output_ids.shape[0],
                self.config.hidden_size * self.num_deepstack_embeddings,
                dtype=self.model.embed_tokens.weight.dtype,
                device=output_ids.device,
            )
        return output_ids, outputs


EntryClass = [OmniQwen3VLSplitForConditionalGeneration]
