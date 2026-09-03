"""MiniCPM-o Talker role backed by Omni Flow's native SGLang cache path."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping

import torch

from omni_flow.compute_flow.llm.tts.backend import TtsSglangBackend
from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.compute_flow.llm.tts.conditioning import TTS_CONDITION_TOKEN_ID
from omni_flow.compute_flow.llm.tts.streaming import CodecFrameChunker
from omni_flow.control_flow.support.async_iterator import close_async_iterator
from omni_flow.examples.minicpmo_4_5.role_impl.layout import (
    MINICPM_TALKER_INPUT_BOUNDARY,
    MINICPM_TALKER_INPUT_MODE_KEY,
    MINICPM_TALKER_INPUT_SEMANTIC,
    MINICPM_TALKER_TEXT_TOKEN_IDS_KEY,
    MINICPM_TALKER_THINKER_HIDDEN_KEY,
)
from omni_flow.examples.minicpmo_4_5.role_impl.official import (
    ensure_official_remote_code_compat,
)
from omni_flow.examples.minicpmo_4_5.role_impl.sampling import (
    CODEC_EOS_ID,
    apply_repetition_penalty,
    apply_top_k_top_p,
    max_audio_tokens,
)


ensure_official_remote_code_compat()


def _scalar(value: Any, *, name: str) -> Any:
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be scalar")
        value = value.item()
    return value


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    return dict(value or {})


def _condition_hash(
    token_ids: torch.Tensor, hidden: torch.Tensor, *, is_final: bool
) -> int:
    digest = hashlib.blake2b(digest_size=8)
    digest.update(token_ids.contiguous().view(torch.uint8).numpy().tobytes())
    digest.update(hidden.contiguous().view(torch.uint8).numpy().tobytes())
    digest.update(bytes((int(bool(is_final)),)))
    return int.from_bytes(digest.digest(), "little") & 0x7FFFFFFFFFFFFFFF


@dataclass
class _BridgeState:
    next_sequence_no: int = 0
    request_id: str | None = None
    history_len: int | None = None
    output_sequence_no: int = 0
    generated_model_frames: int = 0
    generated_codec_frames: int = 0
    chunker: CodecFrameChunker | None = None
    repetition_history: list[int] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    cancelled: bool = False


logger = logging.getLogger(__name__)


class MiniCPMO45TalkerRole(TtsSglangBackend):
    """Build official MiniCPM conditions and stream codec rows from SGLang."""

    model_family = "minicpmo_4_5"
    audio_code_width = 1
    stream_audio_codes = True

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        self._bridge_states: dict[str, _BridgeState] = {}
        self._generation_by_request: dict[str, str] = {}
        self._cancelled_generation_ids: dict[str, None] = {}
        params = config["backend_params"]
        raw_segment_budget = params.pop("streaming_segment_max_new_tokens", 500)
        if isinstance(raw_segment_budget, bool):
            raise ValueError("streaming_segment_max_new_tokens must be positive")
        self._streaming_segment_max_new_tokens = int(raw_segment_budget)
        if self._streaming_segment_max_new_tokens < 1:
            raise ValueError("streaming_segment_max_new_tokens must be positive")
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        tts_config = self._sglang_model_config.hf_config.tts_config
        self.thinker_hidden_size = int(tts_config.llm_dim)
        self.talker_hidden_size = int(tts_config.hidden_size)
        self.talker_text_vocab_size = int(tts_config.num_text_tokens)
        self.talker_text_eos_id = int(tts_config.text_eos_token_id)
        self.talker_audio_bos_id = int(tts_config.audio_bos_token_id)
        # This is the Talker's position window, not the Thinker's 40960-token
        # context. It bounds conditioning + retained Talker history + codec AR.
        self.talker_max_position_embeddings = int(
            tts_config.max_position_embeddings
        )

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        # Keep the complete shared TTS contract: token-id history hashing,
        # autoregressive embedding feedback and the fixed-width codec output.
        # Reimplementing only ``audio_codes`` here previously made the first
        # two properties depend on generic backend defaults / graph bindings.
        super()._configure_request_cache_config(
            request_cache_config,
            model_hidden_size=model_hidden_size,
            model_dtype=model_dtype,
        )

    async def prepare_conditioning(self, batch, batch_rid):
        """Build typed prompt rows; model.forward owns the GPU projection."""

        del batch_rid
        dispatch_ids = list(batch)
        if not dispatch_ids:
            return {}
        metas = []
        token_rows = []
        hidden_rows = []
        contexts = []
        generation_ids = []
        final_flags = []
        hashes = []
        for dispatch_id in dispatch_ids:
            meta, wrapped = batch[dispatch_id]
            values = self.memory_manager.get_real_tensor(wrapped)
            is_final = bool(
                _scalar(values.get("bridge_is_final"), name="bridge_is_final")
            )
            sequence_no = int(
                _scalar(values.get("bridge_sequence_no"), name="bridge_sequence_no")
            )
            if sequence_no < 0:
                raise ValueError("MiniCPM Talker bridge_sequence_no must be non-negative")
            tokens = (
                torch.as_tensor(values.get("tts_token_ids"), dtype=torch.long)
                .reshape(-1)
                .cpu()
                .contiguous()
            )
            invalid = tokens[
                (tokens < 0) | (tokens >= int(self.talker_text_vocab_size))
            ]
            if invalid.numel():
                raise ValueError(
                    "MiniCPM Talker received text token outside emb_text: "
                    f"values={invalid.unique().tolist()} "
                    f"valid=[0,{self.talker_text_vocab_size})"
                )
            hidden = torch.as_tensor(
                values.get("tts_hidden_states"), dtype=torch.float32
            )
            hidden = (
                (
                    hidden.reshape(tokens.numel(), -1)
                    if tokens.numel()
                    else hidden.reshape(0, self.thinker_hidden_size)
                )
                .cpu()
                .contiguous()
            )
            metas.append(meta)
            token_rows.append(tokens)
            hidden_rows.append(hidden)
            contexts.append(_mapping(values.get("tts_context")))
            generation_ids.append(
                str(
                    _scalar(
                        values.get("bridge_generation_id"),
                        name="bridge_generation_id",
                    )
                )
            )
            final_flags.append(is_final)
            hashes.append(_condition_hash(tokens, hidden, is_final=is_final))

        outputs = {}
        for index, dispatch_id in enumerate(dispatch_ids):
            boundary_ids = (
                [self.talker_text_eos_id, self.talker_audio_bos_id]
                if final_flags[index]
                else [self.talker_audio_bos_id]
            )
            boundary_rows = len(boundary_ids)
            text_ids = torch.cat(
                (
                    token_rows[index].to(torch.int32),
                    torch.tensor(boundary_ids, dtype=torch.int32),
                )
            )
            thinker_hidden = torch.cat(
                (
                    hidden_rows[index].to(torch.bfloat16),
                    torch.zeros(
                        boundary_rows,
                        self.thinker_hidden_size,
                        dtype=torch.bfloat16,
                    ),
                ),
                dim=0,
            )
            input_mode = torch.tensor(
                [MINICPM_TALKER_INPUT_SEMANTIC] * int(token_rows[index].numel())
                + [MINICPM_TALKER_INPUT_BOUNDARY] * boundary_rows,
                dtype=torch.int32,
            )
            condition_len = int(text_ids.numel())
            placeholder = torch.zeros(
                condition_len, self.talker_hidden_size, dtype=torch.bfloat16
            )
            meta = metas[index]

            def shared(name: str, value: torch.Tensor) -> torch.Tensor:
                output = self.memory_manager.create_output(
                    name,
                    req_id=str(meta.gc_id),
                    session_id=str(meta.session_id),
                    shape=tuple(value.shape),
                    dtype=value.dtype,
                    device="cpu",
                )
                output.copy_(value)
                return output

            placeholder = shared("minicpm_condition_emb", placeholder)
            text_ids = shared("minicpm_condition_text_ids", text_ids)
            thinker_hidden = shared(
                "minicpm_condition_thinker_hidden", thinker_hidden
            )
            input_mode = shared("minicpm_condition_input_mode", input_mode)
            context = contexts[index]
            native_sampling = {
                "temperature": 0.8,
                "top_p": 0.85,
                "top_k": 25,
                "repetition_penalty": 1.05,
                "win_size": 16,
                "min_new_tokens": 50,
            }
            native_sampling.update(_mapping(context.get("tts_sampling_params")))
            seed = native_sampling.pop("seed", 42)
            maximum = max_audio_tokens(
                condition_len,
                max_position_embeddings=self.talker_max_position_embeddings,
                history_tokens=int(context.get("talker_request_step", 0)),
            )
            # Official TTSStreamingGenerator.generate_with_buffer applies the
            # same 500-step ceiling to every text chunk, including the last.
            maximum = min(
                maximum,
                int(self._streaming_segment_max_new_tokens),
            )
            scheduler_sampling = {
                "max_new_tokens": maximum,
                # Model.sample applies MiniCPM's native filtering.  Keep the
                # generic sampler neutral while retaining its per-request RNG.
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "repetition_penalty": 1.0,
                "sampling_seed": int(seed),
                "stop_token_ids": [CODEC_EOS_ID],
            }
            extra = {
                "generation_id": generation_ids[index],
                "reference_audio": context.get("reference_audio"),
                "thinker_step": int(context["thinker_step"]),
                "tts_sampling_params": native_sampling,
                "tts_prior_audio_tokens": list(
                    context.get("tts_prior_audio_tokens") or []
                ),
                "codec_chunk_frames": int(
                    context.get("codec_chunk_frames", self.codec_chunk_frames)
                ),
            }
            outputs[dispatch_id] = self.memory_manager.wrap_output_for_return(
                {
                    "talker_full_text_ids": [TTS_CONDITION_TOKEN_ID]
                    * condition_len,
                    "talker_modality_emb": placeholder,
                    "talker_modality_offset": 0,
                    "talker_modality_source_length": condition_len,
                    "talker_pad_token_id": TTS_CONDITION_TOKEN_ID,
                    "talker_hash_id": hashes[index],
                    "talker_modality_count": 1,
                    # Reset request-local Talker history while still allowing
                    # the global content-addressed KV pool to match the prefix.
                    "talker_request_step": int(
                        context.get("talker_request_step", 0)
                    ),
                    "talker_max_new_tokens": maximum,
                    "talker_sampling_params": json.dumps(scheduler_sampling),
                    "talker_input_extra_infos": json.dumps(extra, ensure_ascii=False),
                    MINICPM_TALKER_TEXT_TOKEN_IDS_KEY: text_ids,
                    MINICPM_TALKER_THINKER_HIDDEN_KEY: thinker_hidden,
                    MINICPM_TALKER_INPUT_MODE_KEY: input_mode,
                }
            )
        return outputs

    def _build_join_aux_inputs(
        self,
        *,
        input_params: Dict[str, Any],
        final_ids,
        final_ranges,
        join_segments=(),
        req_id: str,
        session_id: str,
    ) -> Dict[str, torch.Tensor]:
        """Persist MiniCPM prompt conditions as sequence-aligned typed rows."""

        del final_ranges, join_segments
        specs = {
            MINICPM_TALKER_TEXT_TOKEN_IDS_KEY: (torch.int32, (-1,)),
            MINICPM_TALKER_THINKER_HIDDEN_KEY: (
                torch.bfloat16,
                (-1, self.thinker_hidden_size),
            ),
            MINICPM_TALKER_INPUT_MODE_KEY: (torch.int32, (-1,)),
        }
        result = {}
        for name, (dtype, shape) in specs.items():
            value = torch.as_tensor(input_params[name], dtype=dtype).reshape(
                len(final_ids), *shape[1:]
            )
            shared = self.memory_manager.create_output(
                name,
                req_id=req_id,
                session_id=session_id,
                shape=tuple(value.shape),
                dtype=dtype,
                device="cpu",
            )
            shared.copy_(value)
            result[name] = shared
        return result

    async def _condition_and_join(self, meta, values, state: _BridgeState):
        """Project one bridge chunk and reuse the common history join path."""

        bridge_values = dict(values)
        context = _mapping(bridge_values.get("tts_context"))
        if state.history_len is not None:
            context["talker_request_step"] = int(state.history_len)
        context["tts_prior_audio_tokens"] = list(state.repetition_history)
        bridge_values["tts_context"] = json.dumps(context, ensure_ascii=False)
        wrapped_bridge = self.memory_manager.wrap_output_for_return(bridge_values)
        outputs = await self.prepare_conditioning(
            {meta.gc_id: (meta, wrapped_bridge)},
            f"minicpmo_bridge::{meta.gc_id}::{state.next_sequence_no}",
        )
        conditioned = outputs[meta.gc_id]
        join_name_map = {
            "talker_full_text_ids": "full_text_ids",
            "talker_modality_emb": "modality_emb",
            "talker_modality_offset": "modality_offset",
            "talker_modality_source_length": "modality_source_length",
            "talker_pad_token_id": "pad_token_id",
            "talker_hash_id": "hash_id",
            "talker_modality_count": "modality_count",
            "talker_request_step": "request_step",
            "talker_max_new_tokens": "max_new_tokens",
            "talker_sampling_params": "sampling_params",
            "talker_input_extra_infos": "input_extra_infos",
        }
        join_inputs = {
            join_name_map.get(name, name): value
            for name, value in conditioned.items()
        }
        joined_frames = list(self.join_input(meta, join_inputs))
        if len(joined_frames) != 1:
            raise RuntimeError(
                "MiniCPM Talker join_input must produce exactly one frame"
            )
        joined = self.memory_manager.get_real_tensor(joined_frames[0])
        controls = self.memory_manager.get_real_tensor(
            {
                "sampling_params": join_inputs["sampling_params"],
                "input_extra_infos": join_inputs["input_extra_infos"],
            }
        )
        # The condition rows are now owned by Talker's history_info.  Carrying
        # the join activation's temporary tensors into SGLang is both
        # redundant and unsafe once a neighbouring session recycles that
        # activation.  The standard backend reconstructs model inputs from
        # history using the two join-authored boundaries below.
        return self.memory_manager.wrap_output_for_return(
            {
                "prefill_len": joined["prefill_len"],
                "kv_prefix_len": joined["kv_prefix_len"],
                "max_new_tokens": joined["max_new_tokens"],
                "sampling_params": controls["sampling_params"],
                "input_extra_infos": controls["input_extra_infos"],
            }
        )

    async def _generate_segment(
        self,
        meta,
        state: _BridgeState,
        params,
        *,
        global_final: bool,
    ):
        """Generate one official text chunk and keep decoder framing global."""

        input_values = self.memory_manager.get_real_tensor(params)
        if state.chunker is None:
            state.chunker = CodecFrameChunker(
                self._request_codec_chunk_frames(input_values),
                self._request_initial_chunk_frames(input_values),
            )
        if state.history_len is None:
            state.history_len = int(
                _scalar(input_values.get("prefill_len"), name="prefill_len")
            )
        segment_rows = 0
        iterator = SglangBackend.generate(self, meta, params)
        try:
            async for raw_frame in iterator:
                output = self.memory_manager.get_real_tensor(raw_frame)
                codes = output.get("audio_codes")
                if codes is None:
                    continue
                codes = torch.as_tensor(codes, dtype=torch.long).cpu()
                if codes.ndim == 1:
                    codes = codes.unsqueeze(0)
                valid_codes = codes[(codes >= 0).all(dim=-1)]
                valid_rows = int(valid_codes.shape[0])
                segment_rows += valid_rows
                # Codec EOS is only a control result in the official
                # generator. It is neither fed back nor retained in the KV
                # prefix used by the next text chunk.
                state.history_len += valid_rows
                state.generated_model_frames += valid_rows
                if valid_rows:
                    state.repetition_history.extend(
                        int(value) for value in valid_codes.reshape(-1).tolist()
                    )
                    del state.repetition_history[:-16]
                for chunk in state.chunker.push(valid_codes, final=False):
                    state.generated_codec_frames += int(chunk.codes.shape[0])
                    yield self._codec_frame(
                        chunk.codes,
                        meta,
                        sequence_no=state.output_sequence_no,
                        is_final=False,
                        input_values=input_values,
                        generated_frame_count=segment_rows,
                    )
                    state.output_sequence_no += 1
        finally:
            await close_async_iterator(iterator)

        if global_final:
            final_chunks = state.chunker.push(final=True)
            if not final_chunks and state.output_sequence_no == 0:
                raise RuntimeError("MiniCPM Talker generation produced no audio codes")
            for chunk in final_chunks:
                state.generated_codec_frames += int(chunk.codes.shape[0])
                yield self._codec_frame(
                    chunk.codes,
                    meta,
                    sequence_no=state.output_sequence_no,
                    is_final=chunk.is_final,
                    input_values=input_values,
                    generated_frame_count=segment_rows,
                )
                state.output_sequence_no += 1
        logger.info(
            "[minicpmo.talker.segment] session=%s request=%s final=%s "
            "rows=%s history_len=%s codec_frames=%s pending=%s",
            meta.session_id,
            meta.gc_id,
            global_final,
            segment_rows,
            state.history_len,
            state.generated_codec_frames,
            state.chunker.pending_frames,
        )

    async def generate(self, meta, input_params):
        """Consume one bounded Thinker chunk through the standard interface."""

        values = self.memory_manager.get_real_tensor(input_params)
        generation_id = str(
            _scalar(
                values.get("bridge_generation_id"),
                name="bridge_generation_id",
            )
        )
        sequence_no = int(
            _scalar(values.get("bridge_sequence_no"), name="bridge_sequence_no")
        )
        state = self._bridge_states.get(generation_id)
        if state is None:
            if sequence_no != 0:
                raise ValueError("first MiniCPM Talker bridge frame must be sequence 0")
            state = _BridgeState()
            self._bridge_states[generation_id] = state
        # Thinker can publish a later bridge frame while the previous Talker
        # activation is still decoding. The official generator consumes those
        # frames strictly in order through one persistent KV stream.
        async with state.lock:
            if state.cancelled or generation_id in self._cancelled_generation_ids:
                return
            if sequence_no != state.next_sequence_no:
                raise ValueError(
                    f"MiniCPM Talker bridge sequence gap for {generation_id}: "
                    f"expected {state.next_sequence_no}, got {sequence_no}"
                )
            state.next_sequence_no += 1
            request_id = str(meta.gc_id)
            if state.request_id is None:
                state.request_id = request_id
                self._generation_by_request[request_id] = generation_id
            elif state.request_id != request_id:
                raise RuntimeError(
                    f"MiniCPM Talker generation {generation_id!r} changed request id"
                )
            global_final = bool(
                _scalar(values.get("bridge_is_final"), name="bridge_is_final")
            )
            try:
                joined = await self._condition_and_join(meta, values, state)
                state.history_len = int(
                    _scalar(
                        self.memory_manager.get_real_tensor(joined).get("prefill_len"),
                        name="prefill_len",
                    )
                )
                async for output in self._generate_segment(
                    meta, state, joined, global_final=global_final
                ):
                    yield output
            finally:
                if global_final and self._bridge_states.get(generation_id) is state:
                    self._bridge_states.pop(generation_id, None)
                if (
                    global_final
                    and self._generation_by_request.get(request_id) == generation_id
                ):
                    self._generation_by_request.pop(request_id, None)

    def cancel_generate(self, session_id: str, gc_id: str) -> None:
        request_id = str(gc_id)
        generation_id = self._generation_by_request.pop(request_id, None)
        if generation_id is not None:
            self._cancelled_generation_ids[generation_id] = None
            while len(self._cancelled_generation_ids) > 4096:
                self._cancelled_generation_ids.pop(
                    next(iter(self._cancelled_generation_ids)), None
                )
            state = self._bridge_states.pop(generation_id, None)
            if state is not None:
                state.cancelled = True
        super().cancel_generate(session_id, request_id)

    async def _invoke_active_interface_hook(
        self,
        request,
        interface: str,
        *,
        cancel_id: str,
        reason: str,
    ) -> tuple[str, ...]:
        cancelled = await super()._invoke_active_interface_hook(
            request,
            interface,
            cancel_id=cancel_id,
            reason=reason,
        )
        if cancelled or interface != "generate":
            return cancelled
        request_id = str(request.gc_id)
        if request_id not in self._generation_by_request:
            return ()
        self.cancel_generate(request.session_id, request_id)
        return (request_id,)

    @staticmethod
    def _extra(values: Mapping[str, Any]) -> dict[str, Any]:
        return _mapping(values.get("input_extra_infos"))

    def _request_codec_chunk_frames(self, values: Mapping[str, Any]) -> int:
        frames = int(
            self._extra(values).get("codec_chunk_frames", self.codec_chunk_frames)
        )
        if frames <= 0:
            raise ValueError("MiniCPM codec_chunk_frames must be > 0")
        return frames

    def codec_generation_id(self, values: Mapping[str, Any], meta: Any) -> str:
        return str(self._extra(values).get("generation_id") or meta.gc_id)

    def codec_decoder_context(
        self, values: Mapping[str, Any], meta: Any
    ) -> Dict[str, Any]:
        del meta
        return {"reference_audio": self._extra(values).get("reference_audio")}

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
        del meta, sequence_no, is_final, frame_count
        extra = self._extra(values)
        prefill_len = int(_scalar(values.get("prefill_len"), name="prefill_len"))
        return {
            "generation_id": str(extra.get("generation_id") or ""),
            "thinker_step": int(extra["thinker_step"]),
            # One valid MiniCPM codec row is one Talker AR token. Semantic EOS
            # is filtered before chunking, so this boundary points at the last
            # audible token and intentionally excludes EOS.
            "talker_step": prefill_len + int(generated_frame_count),
        }


__all__ = [
    "MiniCPMO45TalkerRole",
    "apply_repetition_penalty",
    "apply_top_k_top_p",
    "max_audio_tokens",
]
