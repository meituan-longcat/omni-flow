"""Request protocol and Thinker-to-Talker bridge for MiniCPM-o 4.5."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Mapping

import torch

from omni_flow.compute_flow.llm.sglang_backend import (
    SglangBackend,
    register_request_cache_param,
)
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.control_flow.support.async_iterator import close_async_iterator
from omni_flow.examples.minicpmo_4_5.role_impl.modeling.thinker import (
    THINKER_HIDDEN_STATES_KEY,
)
from omni_flow.examples.minicpmo_4_5.role_impl.official import (
    ensure_official_remote_code_compat,
)
from omni_flow.examples.minicpmo_4_5.role_impl.request import (
    build_prompt_layout,
    content_hash,
    normalize_chat_request,
)


ensure_official_remote_code_compat()
os.environ.setdefault(
    "SGLANG_EXTERNAL_MODEL_PACKAGE",
    "omni_flow.examples.minicpmo_4_5.role_impl.modeling",
)


def _request_object(params: Mapping[str, Any]) -> dict[str, Any]:
    value = params.get("input_request", params)
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise TypeError("input_request must be a JSON object")
    return normalize_chat_request(value)


def _request_step(request: Mapping[str, Any]) -> int:
    value = request.get("step")
    return -1 if value is None else int(value)


def _talker_request_step(request: Mapping[str, Any]) -> int:
    value = request.get("talker_step")
    return 0 if value is None else int(value)


def _last_step(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        value = value.reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        if not value:
            raise RuntimeError("Thinker bridge frame contains an empty step")
        value = value[-1]
    if value is None:
        raise RuntimeError("Thinker terminal bridge requires a step")
    return int(value)


def _aligned_tts_condition(
    token_ids: torch.Tensor,
    hidden_states: torch.Tensor,
    terminators: set[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pair each generated token with the hidden state after feeding it.

    At decode step ``t`` the model hidden state predicts the newly sampled
    token, so the state returned beside token ``t`` still belongs to the
    preceding input.  The stop-token forward supplies the state for the last
    audible text token.  MiniCPM's native chunk generator performs this same
    one-position carry across chunk boundaries.
    """

    token_ids = torch.as_tensor(token_ids, dtype=torch.long).reshape(-1)
    if hidden_states.ndim != 2:
        hidden_states = hidden_states.reshape(hidden_states.shape[0], -1)
    stop_index = next(
        (
            index
            for index, value in enumerate(token_ids.tolist())
            if int(value) in terminators
        ),
        None,
    )
    # Without a sampled terminator (for example max-token termination), the
    # final sampled token has not been fed back through the Thinker and has no
    # correctly aligned hidden state. Exclude that one token explicitly.
    text_count = (
        int(stop_index)
        if stop_index is not None
        else max(0, min(token_ids.shape[0], hidden_states.shape[0]) - 1)
    )
    if hidden_states.shape[0] < text_count + 1:
        raise RuntimeError(
            "Thinker did not return the stop-step hidden state required for "
            f"MiniCPM TTS alignment: text_tokens={text_count} "
            f"hidden_states={hidden_states.shape[0]}"
        )
    return (
        token_ids[:text_count].contiguous(),
        hidden_states[1 : text_count + 1].contiguous(),
    )


class MiniCPMO45ThinkerRole(SglangBackend):
    """External-tower Thinker with explicit history/KV and speech handoff."""

    _MODALITY_TOKEN_KEYS = {"image": (), "video": (), "audio": ()}

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        backend_params = config["backend_params"]
        self._talker_bridge_streaming_enabled = bool(
            backend_params.pop("talker_bridge_streaming_enabled", True)
        )
        raw_chunk_tokens = backend_params.pop("talker_bridge_chunk_tokens", 10)
        if isinstance(raw_chunk_tokens, bool):
            raise ValueError("talker_bridge_chunk_tokens must be a positive integer")
        try:
            self._talker_bridge_chunk_tokens = int(raw_chunk_tokens)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "talker_bridge_chunk_tokens must be a positive integer"
            ) from exc
        if self._talker_bridge_chunk_tokens < 1:
            raise ValueError("talker_bridge_chunk_tokens must be a positive integer")
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        register_request_cache_param(
            request_cache_config,
            THINKER_HIDDEN_STATES_KEY,
            model_dtype,
            model_hidden_size,
        )
        outputs = request_cache_config.setdefault("request_cache_output_names", [])
        server_outputs = request_cache_config.setdefault(
            "request_cache_server_output_names", []
        )
        for names in (outputs, server_outputs):
            if THINKER_HIDDEN_STATES_KEY not in names:
                names.append(THINKER_HIDDEN_STATES_KEY)

    def parse_request(self, meta: RequestMeta, input_params: Dict[str, Any]):
        del meta
        params = self.memory_manager.get_real_tensor(input_params)
        request = _request_object(params)
        layout = build_prompt_layout(
            self._get_tokenizer(),
            request["messages"],
            audio_enabled=bool(request["input_extra_infos"]["audio_enabled"]),
            history_continuation=bool(
                request["input_extra_infos"].get("history_continuation", False)
            ),
        )
        counts = {"image": 0, "video": 0, "audio": 0}
        for item, offset in zip(layout.media, layout.offsets):
            counts[item.modality] += 1
            frame = {
                "request_step": _request_step(request),
                "pad_token_id": int(
                    getattr(self._get_tokenizer(), "unk_token_id", 128244) or 128244
                ),
                "hash_id": content_hash(item.payload, modality=item.modality),
                item.modality: item.payload,
                "modality_offset": int(offset),
                "modality_source_length": 1,
            }
            yield self.memory_manager.wrap_output_for_return(frame)

        sampling = dict(request["sampling_params"])
        # Keep the sampled stop token in SGLang's token stream. Its forward
        # hidden state is required to condition the final audible text token;
        # skip_special_tokens still keeps it out of output_text.
        sampling["no_stop_trim"] = True
        sampling["skip_special_tokens"] = True
        max_new_tokens = int(sampling.get("max_new_tokens", 2048))
        extra = dict(request["input_extra_infos"])
        extra["talker_request_step"] = _talker_request_step(request)
        # The system turn carries the reference inline only once. Preserve the
        # Entry-provided stable path on later turns so resetting Talker KV does
        # not change the Token2Wav voice anchor.
        extra["reference_audio"] = (
            layout.reference_audio or extra.get("reference_audio")
        )
        extra["prompt_token_count"] = len(layout.input_ids)
        tokenizer = self._get_tokenizer()
        end_ids = {151704, 151645}
        convert = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(convert):
            for token in ("<|tts_eos|>", "<|im_end|>"):
                value = convert(token)
                if (
                    isinstance(value, int)
                    and value >= 0
                    and value != tokenizer.unk_token_id
                ):
                    end_ids.add(value)
        if getattr(tokenizer, "eos_token_id", None) is not None:
            end_ids.add(int(tokenizer.eos_token_id))
        extra["tts_end_token_ids"] = sorted(end_ids)
        yield self.memory_manager.wrap_output_for_return(
            {
                "request_step": _request_step(request),
                "full_text_ids": list(layout.input_ids),
                "modality_count": len(layout.media),
                "image_count": counts["image"],
                "video_count": counts["video"],
                "visual_count": counts["image"] + counts["video"],
                "audio_count": counts["audio"],
                "max_new_tokens": max_new_tokens,
                "sampling_params": json.dumps(sampling, ensure_ascii=False),
                "input_extra_infos": json.dumps(extra, ensure_ascii=False),
            }
        )

    async def generate(self, meta: RequestMeta, input_params: Dict[str, Any]):
        params = self.memory_manager.get_real_tensor(input_params)
        raw_extra = params.get("input_extra_infos", "{}")
        extra = (
            json.loads(raw_extra)
            if isinstance(raw_extra, str)
            else dict(raw_extra or {})
        )
        audio_enabled = bool(extra.get("audio_enabled", False))
        token_parts: list[torch.Tensor] = []
        hidden_parts: list[torch.Tensor] = []
        emitted_tts_tokens = 0
        bridge_sequence_no = 0
        generation_id = str(extra.get("generation_id") or meta.gc_id)
        bridge_streaming = bool(
            extra.get(
                "talker_bridge_streaming_enabled",
                self._talker_bridge_streaming_enabled,
            )
        )
        raw_chunk_tokens = extra.get(
            "talker_bridge_chunk_tokens", self._talker_bridge_chunk_tokens
        )
        if isinstance(raw_chunk_tokens, bool) or int(raw_chunk_tokens) < 1:
            raise ValueError("talker_bridge_chunk_tokens must be a positive integer")
        bridge_chunk_tokens = int(raw_chunk_tokens)

        def bridge_output(
            token_ids: torch.Tensor,
            hidden_states: torch.Tensor,
            *,
            thinker_step: int,
            is_final: bool,
        ) -> dict[str, Any]:
            nonlocal bridge_sequence_no
            token_ids = token_ids.cpu().contiguous()
            hidden_states = hidden_states.cpu().contiguous()
            shared_token_ids = self.memory_manager.create_output(
                "tts_token_ids",
                req_id=meta.gc_id,
                session_id=meta.session_id,
                shape=tuple(token_ids.shape),
                dtype=token_ids.dtype,
                device="cpu",
            )
            shared_token_ids.copy_(token_ids)
            shared_hidden_states = self.memory_manager.create_output(
                "tts_hidden_states",
                req_id=meta.gc_id,
                session_id=meta.session_id,
                shape=tuple(hidden_states.shape),
                dtype=hidden_states.dtype,
                device="cpu",
            )
            shared_hidden_states.copy_(hidden_states)
            output = {
                "tts_token_ids": shared_token_ids,
                "tts_hidden_states": shared_hidden_states,
                "tts_context": json.dumps(
                    {
                        "reference_audio": extra.get("reference_audio"),
                        "codec_chunk_frames": int(
                            extra.get("codec_chunk_frames", 25)
                        ),
                        "tts_sampling_params": dict(
                            extra.get("tts_sampling_params") or {}
                        ),
                        "thinker_step": int(thinker_step),
                        "talker_request_step": int(
                            extra.get("talker_request_step", 0)
                        ),
                    },
                    ensure_ascii=False,
                ),
                "bridge_sequence_no": bridge_sequence_no,
                "bridge_is_final": bool(is_final),
                "bridge_generation_id": generation_id,
            }
            bridge_sequence_no += 1
            return output

        base_iterator = super().generate(meta, input_params)
        try:
            async for wrapped in base_iterator:
                frame = self.memory_manager.get_real_tensor(wrapped)
                finished = bool(frame.pop("finish", False))
                ids = frame.get("output_tokens")
                hidden = frame.get(THINKER_HIDDEN_STATES_KEY)
                if ids is not None:
                    ids_tensor = (
                        torch.as_tensor(ids, dtype=torch.long).reshape(-1).cpu()
                    )
                    if ids_tensor.numel():
                        token_parts.append(ids_tensor)
                if isinstance(hidden, torch.Tensor) and hidden.numel():
                    hidden_parts.append(
                        hidden.detach().reshape(hidden.shape[0], -1).cpu()
                    )

                if not audio_enabled:
                    yield self.memory_manager.wrap_output_for_return(frame)
                    continue

                token_ids = (
                    torch.cat(token_parts)
                    if token_parts
                    else torch.empty(0, dtype=torch.long)
                )
                hidden_states = (
                    torch.cat(hidden_parts, dim=0)
                    if hidden_parts
                    else torch.empty(
                        (0, int(self.model_config.get("hidden_size", 0))),
                        dtype=torch.float32,
                    )
                )
                terminators = {
                    int(value) for value in extra.get("tts_end_token_ids", [])
                }
                aligned_ids, aligned_hidden = _aligned_tts_condition(
                    token_ids,
                    hidden_states,
                    terminators,
                )
                available = int(aligned_ids.numel()) - emitted_tts_tokens
                bridge_frames: list[dict[str, Any]] = []
                if bridge_streaming:
                    while available >= bridge_chunk_tokens:
                        begin = emitted_tts_tokens
                        end = begin + bridge_chunk_tokens
                        emitted_tts_tokens = end
                        available -= bridge_chunk_tokens
                        bridge_frames.append(
                            bridge_output(
                                aligned_ids[begin:end],
                                aligned_hidden[begin:end],
                                thinker_step=_last_step(frame.get("step")),
                                is_final=finished and available == 0,
                            )
                        )
                if finished:
                    if available:
                        begin = emitted_tts_tokens
                        emitted_tts_tokens += available
                        bridge_frames.append(
                            bridge_output(
                                aligned_ids[begin:emitted_tts_tokens],
                                aligned_hidden[begin:emitted_tts_tokens],
                                thinker_step=_last_step(frame.get("step")),
                                is_final=True,
                            )
                        )
                    elif not bridge_frames or not bridge_frames[-1]["bridge_is_final"]:
                        # Close a stream ending exactly on a chunk boundary.
                        bridge_frames.append(
                            bridge_output(
                                aligned_ids[:0],
                                aligned_hidden[:0],
                                thinker_step=_last_step(frame.get("step")),
                                is_final=True,
                            )
                        )

                if bridge_frames:
                    text_frame = {
                        key: frame[key]
                        for key in ("output_text", "output_tokens", "step")
                        if key in frame
                    }
                    for index, bridge_frame in enumerate(bridge_frames):
                        output = dict(text_frame) if index == 0 else {}
                        output.update(bridge_frame)
                        yield self.memory_manager.wrap_output_for_return(output)
                else:
                    yield self.memory_manager.wrap_output_for_return(frame)
        finally:
            await close_async_iterator(base_iterator)


__all__ = ["MiniCPMO45ThinkerRole", "_aligned_tts_condition"]
