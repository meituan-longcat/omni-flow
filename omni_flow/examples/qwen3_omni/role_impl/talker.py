"""Qwen3-Omni Talker on the shared TTS/SGLang paged-KV backend."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping

import torch

from omni_flow.compute_flow.llm.tts.backend import TtsSglangBackend
from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.compute_flow.llm.tts.streaming import CodecFrameChunker
from omni_flow.control_flow.support.async_iterator import close_async_iterator
from omni_flow.examples.qwen3_omni.role_impl.bridge import (
    normalize_bridge_frame,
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
from sglang.srt.models.registry import ModelRegistry


_MODEL_PACKAGE = "omni_flow.examples.qwen3_omni.role_impl.modeling"
_MODEL_ARCH = "OmniQwen3OmniTalkerForCausalLM"
if _MODEL_ARCH not in ModelRegistry.get_supported_archs():
    ModelRegistry.register(_MODEL_PACKAGE, overwrite=True)


@dataclass
class _BridgeAccumulator:
    prompt_ids: torch.Tensor
    prompt_hidden_states: torch.Tensor
    prompt_mrope_positions: torch.Tensor
    token_parts: list[torch.Tensor] = field(default_factory=list)
    next_sequence_no: int = 0
    max_new_tokens: int = 4096
    sampling: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    request_id: str | None = None
    started: bool = False
    final_received: bool = False
    text_token_count: int = 0
    history_len: int = 0
    generated_model_frames: int = 0
    generated_codec_frames: int = 0
    output_sequence_no: int = 0
    next_mrope_base: list[int] | None = None
    chunker: CodecFrameChunker | None = None


logger = logging.getLogger(__name__)


class Qwen3OmniTalkerRole(TtsSglangBackend):
    """Project Thinker bridge rows and generate codec frames with paged KV."""

    model_family = "qwen3_omni"
    audio_code_width = 16
    stream_audio_codes = True

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        self._accumulators: dict[str, _BridgeAccumulator] = {}
        self._generation_by_request: dict[str, str] = {}
        params = config["backend_params"]
        authored_layout = {
            str(item).split(",", 1)[0]: str(item)
            for item in dict(params.get("request_cache_config") or {}).get(
                "request_cache_name_dtype_dim", ()
            )
        }
        hidden_declaration = authored_layout.get(TALKER_THINKER_HIDDEN_KEY, "")
        hidden_parts = hidden_declaration.split(",")
        if len(hidden_parts) != 3 or not hidden_parts[2].isdigit():
            raise ValueError(
                "Qwen3-Omni Talker request_cache_config must explicitly "
                f"declare {TALKER_THINKER_HIDDEN_KEY},bfloat16,<hidden_size>"
            )
        self._thinker_hidden_size = int(hidden_parts[2])
        self._incremental_text_enabled = bool(
            params.pop("incremental_text_enabled", True)
        )
        raw_start_tokens = params.pop("incremental_text_start_tokens", 8)
        if isinstance(raw_start_tokens, bool):
            raise ValueError("incremental_text_start_tokens must be an integer >= 2")
        try:
            self._incremental_text_start_tokens = int(raw_start_tokens)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "incremental_text_start_tokens must be an integer >= 2"
            ) from exc
        if self._incremental_text_start_tokens < 2:
            # The first Thinker text row is part of Talker prefill. At least
            # one following row must be queued for prefill's sampled codec
            # token to build valid decode feedback before scheduler pausing.
            raise ValueError("incremental_text_start_tokens must be an integer >= 2")
        params.setdefault(
            "decrypted_config_file",
            str(Path(__file__).with_name("talker_text_config.json")),
        )
        model_path = params["model_path"]
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        # SGLang intentionally sees the pure Talker text config above so its
        # KV geometry is 2 heads x 128.  Role-level prompt constants still
        # come from the original composite checkpoint config.
        # Import lazily: roles are resolved concurrently by the launcher and
        # a module-level Transformers import can observe another thread's
        # partially initialized lazy-module registry.
        from transformers.models.auto.configuration_auto import AutoConfig

        root = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        self.root_config = root
        self.talker_config = root.talker_config
        self.thinker_config = root.thinker_config
        if self._thinker_hidden_size != int(self.talker_config.thinker_hidden_size):
            raise ValueError(
                "Talker typed Thinker-hidden width does not match checkpoint: "
                f"{self._thinker_hidden_size} != "
                f"{int(self.talker_config.thinker_hidden_size)}"
            )

    def _validate_server_args(self) -> None:
        super()._validate_server_args()
        if int(self.server_args.tp_size) != 1:
            raise ValueError(
                "Qwen3-Omni Talker currently requires tensor_parallel_size=1 "
                "because its residual-code predictor is request-local"
            )

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        # The checkpoint root describes the 2048-wide Thinker, while this
        # SGLang engine runs the 1024-wide nested Talker text model.  The
        # generic config probe therefore sees the wrong width unless we use
        # the Talker override that was passed to ServerArgs.
        override_args = self.server_args.json_model_override_args or {}
        if isinstance(override_args, str):
            override_args = json.loads(override_args)
        model_hidden_size = int(
            dict(override_args).get("hidden_size", model_hidden_size)
        )
        super()._configure_request_cache_config(
            request_cache_config,
            model_hidden_size=model_hidden_size,
            model_dtype=model_dtype,
        )
        authored = getattr(
            self, "_authored_tts_request_cache_config", request_cache_config
        )
        layout = {
            str(item).split(",", 1)[0]: str(item)
            for item in authored.get(
                "request_cache_name_dtype_dim", ()
            )
        }
        expected_layouts = {
            TALKER_MROPE_POSITIONS_KEY: (
                f"{TALKER_MROPE_POSITIONS_KEY},int64,3"
            ),
            TALKER_THINKER_TOKEN_IDS_KEY: (
                f"{TALKER_THINKER_TOKEN_IDS_KEY},int32,1"
            ),
            TALKER_THINKER_HIDDEN_KEY: (
                f"{TALKER_THINKER_HIDDEN_KEY},bfloat16,"
                f"{self._thinker_hidden_size}"
            ),
            TALKER_CODEC_TOKEN_IDS_KEY: (
                f"{TALKER_CODEC_TOKEN_IDS_KEY},int32,1"
            ),
            TALKER_INPUT_MODE_KEY: f"{TALKER_INPUT_MODE_KEY},int32,1",
        }
        for name, expected_layout in expected_layouts.items():
            if layout.get(name) != expected_layout:
                raise ValueError(
                    "Qwen3-Omni Talker request_cache_config must explicitly put "
                    f"{expected_layout!r} in request_cache_name_dtype_dim"
                )
            if name not in authored.get("request_cache_input_names", ()):
                raise ValueError(
                    "Qwen3-Omni Talker request_cache_config must explicitly put "
                    f"{name!r} in request_cache_input_names"
                )
        if TALKER_MROPE_POSITIONS_KEY not in authored.get(
            "request_cache_output_names", ()
        ):
            raise ValueError(
                "Qwen3-Omni Talker request_cache_config must explicitly put "
                f"{TALKER_MROPE_POSITIONS_KEY!r} in request_cache_output_names"
            )
        # Raw prompt conditions are persisted inputs. Generated rows obtain
        # deterministic defaults and keep their combined feedback embedding;
        # they do not transport 2048-wide zero tensors back from the GPU.
        raw_condition_fields = {
            TALKER_THINKER_HIDDEN_KEY,
            TALKER_CODEC_TOKEN_IDS_KEY,
        }
        request_cache_config["request_cache_output_names"] = [
            name
            for name in request_cache_config["request_cache_output_names"]
            if name not in raw_condition_fields
        ]
        request_cache_config.setdefault("request_cache_input_defaults", {})[
            TALKER_INPUT_MODE_KEY
        ] = TALKER_INPUT_FEEDBACK

    def _register_extra_request_cache_params(
        self,
        request_cache_config,
        add_param,
        *,
        dtype,
        hidden_size: int,
        emit_recompute_frame: bool,
    ) -> None:
        del dtype, hidden_size, emit_recompute_frame
        add_param(TALKER_MROPE_POSITIONS_KEY, "int64", 3)
        add_param(TALKER_THINKER_TOKEN_IDS_KEY, "int32", 1)
        add_param(
            TALKER_THINKER_HIDDEN_KEY,
            "bfloat16",
            self._thinker_hidden_size,
        )
        add_param(TALKER_CODEC_TOKEN_IDS_KEY, "int32", 1)
        add_param(TALKER_INPUT_MODE_KEY, "int32", 1)

    @staticmethod
    def _cpu_tensor(value: Any, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        # MemoryManager returns a narrow contiguous view backed by a much
        # larger session pool.  ``contiguous()`` is a no-op for that view, so
        # sending it through SGLang IPC serializes the complete backing
        # storage (1 GiB for the C=32 Thinker bridge) for every request.
        # Always clone here: the bridge owns a compact storage whose byte size
        # matches its logical tensor and whose values remain unchanged.
        return (
            torch.as_tensor(value, dtype=dtype)
            .detach()
            .to(device="cpu")
            .clone(memory_format=torch.contiguous_format)
        )

    def _accumulate(self, frame: dict[str, Any]) -> _BridgeAccumulator:
        generation_id = frame["bridge_generation_id"]
        state = getattr(self, "_accumulators", {}).get(generation_id)
        sequence_no = frame["bridge_sequence_no"]
        if state is None:
            if sequence_no != 0:
                raise ValueError("first Talker bridge frame must have sequence_no=0")
            state = _BridgeAccumulator(
                prompt_ids=self._cpu_tensor(
                    frame["talker_prompt_ids"], dtype=torch.long
                ).reshape(-1),
                prompt_hidden_states=self._cpu_tensor(
                    frame["talker_prompt_hidden_states"]
                ),
                prompt_mrope_positions=self._cpu_tensor(
                    frame["talker_prompt_mrope_positions"], dtype=torch.long
                ).reshape(-1, 3),
            )
            self._accumulators[generation_id] = state
        if sequence_no != state.next_sequence_no:
            raise ValueError(
                f"Talker bridge sequence gap for {generation_id}: "
                f"expected {state.next_sequence_no}, got {sequence_no}"
            )
        state.next_sequence_no += 1
        state.max_new_tokens = int(frame["talker_max_new_tokens"])
        state.sampling = dict(frame["talker_sampling_params"])
        state.extra = dict(frame["talker_input_extra_infos"])
        if frame["bridge_row_count"]:
            token_part = self._cpu_tensor(
                frame["talker_input_ids"], dtype=torch.long
            ).reshape(-1)
            # Only the launch window is needed to construct the fixed Talker
            # prefix. Later deltas are consumed by their own short generation
            # activation and are persisted through history_info/KV.
            if not state.started:
                state.token_parts.append(token_part)
            thinker_eos = int(self.root_config.im_end_token_id)
            state.text_token_count += sum(
                int(value) != thinker_eos for value in token_part.tolist()
            )
        state.final_received = bool(frame["bridge_is_final"])
        return state

    def _segments(self, ids: torch.Tensor) -> list[tuple[int, int, int]]:
        im_start = int(self.root_config.im_start_token_id)
        starts = torch.nonzero(ids == im_start).reshape(-1).tolist()
        result = []
        for index, start in enumerate(starts):
            end = starts[index + 1] if index + 1 < len(starts) else int(ids.numel())
            if start + 1 >= end:
                raise ValueError("chat segment has no role token")
            result.append((int(start), int(end), int(ids[start + 1])))
        return result

    def _speaker_id(self, speaker: str) -> int:
        speakers = {
            str(name).lower(): int(token)
            for name, token in dict(self.talker_config.speaker_id or {}).items()
        }
        key = str(speaker).lower()
        if key not in speakers:
            raise ValueError(
                f"unknown Qwen3-Omni speaker {speaker!r}; "
                f"available={sorted(speakers)}"
            )
        return speakers[key]

    def _prompt_layout(
        self,
        state: _BridgeAccumulator,
        all_ids: torch.Tensor,
        *,
        include_tts_eos: bool,
    ) -> tuple[dict[str, torch.Tensor], list[int]]:
        user_role = int(self.root_config.user_token_id)
        system_role = int(self.root_config.system_token_id)
        assistant_role = int(self.root_config.assistant_token_id)
        thinker = self.thinker_config
        multimodal_ids = {
            int(thinker.audio_token_id),
            int(thinker.image_token_id),
            int(thinker.video_token_id),
        }
        cursor = 0
        position_parts: list[torch.Tensor] = []
        thinker_id_parts: list[torch.Tensor] = []
        thinker_hidden_parts: list[torch.Tensor] = []
        codec_id_parts: list[torch.Tensor] = []
        mode_parts: list[torch.Tensor] = []
        trailing_text_ids: list[int] | None = None
        prompt_len = int(state.prompt_ids.numel())
        # Chat-template boundaries only belong to the fixed prompt.  A
        # generated Thinker token may itself equal ``im_start``; parsing the
        # combined prompt/output stream would then mistake assistant content
        # for a new role segment and hide the real current assistant span.
        for start, end, role in self._segments(state.prompt_ids):
            if role == system_role:
                continue
            if role == user_role:
                if end > state.prompt_ids.numel():
                    raise ValueError("Talker user segment extends beyond prompt history")
                raw = state.prompt_mrope_positions[start:end]
                placed = raw - raw[:1] + cursor
                cursor = int(placed.max().item()) + 1
                position_parts.append(placed)
                segment_ids = all_ids[start:end].to(torch.int32)
                hidden_mask = torch.zeros(segment_ids.shape, dtype=torch.bool)
                for token_id in multimodal_ids:
                    hidden_mask |= segment_ids == token_id
                hidden = torch.zeros(
                    (end - start, self._thinker_hidden_size),
                    dtype=state.prompt_hidden_states.dtype,
                )
                if hidden_mask.any():
                    hidden[hidden_mask] = state.prompt_hidden_states[
                        start:end
                    ][hidden_mask]
                thinker_id_parts.append(segment_ids)
                thinker_hidden_parts.append(hidden)
                codec_id_parts.append(
                    torch.zeros(end - start, dtype=torch.int32)
                )
                mode_parts.append(
                    torch.where(
                        hidden_mask,
                        torch.tensor(TALKER_INPUT_HIDDEN, dtype=torch.int32),
                        torch.tensor(TALKER_INPUT_TEXT, dtype=torch.int32),
                    )
                )
                continue
            if role != assistant_role or end != prompt_len:
                continue
            end = int(all_ids.numel())
            # Three assistant header rows + four pads + BOS + first text row.
            rows = 9
            positions = torch.arange(cursor, cursor + rows, dtype=torch.long)
            position_parts.append(positions.view(-1, 1).expand(-1, 3))
            assistant_ids = all_ids[start:end]
            if assistant_ids.numel() < 4:
                raise ValueError("assistant segment is shorter than four tokens")
            thinker_id_parts.append(
                torch.tensor(
                    [
                        *[int(value) for value in assistant_ids[:3]],
                        *([int(self.root_config.tts_pad_token_id)] * 4),
                        int(self.root_config.tts_bos_token_id),
                        int(assistant_ids[3]),
                    ],
                    dtype=torch.int32,
                )
            )
            thinker_hidden_parts.append(
                torch.zeros(
                    (rows, self._thinker_hidden_size),
                    dtype=state.prompt_hidden_states.dtype,
                )
            )
            codec_id_parts.append(
                torch.tensor(
                    [
                        0,
                        0,
                        0,
                        int(self.talker_config.codec_nothink_id),
                        int(self.talker_config.codec_think_bos_id),
                        int(self.talker_config.codec_think_eos_id),
                        self._speaker_id(
                            str(state.extra.get("speaker") or "Ethan")
                        ),
                        int(self.talker_config.codec_pad_id),
                        int(self.talker_config.codec_bos_id),
                    ],
                    dtype=torch.int32,
                )
            )
            mode_parts.append(
                torch.tensor(
                    [TALKER_INPUT_TEXT] * 3
                    + [TALKER_INPUT_TEXT_CODEC] * 6,
                    dtype=torch.int32,
                )
            )
            trailing_text_ids = [
                int(value) for value in all_ids[start + 4 : end].tolist()
            ]
            if include_tts_eos:
                trailing_text_ids.append(int(self.root_config.tts_eos_token_id))
        if trailing_text_ids is None or not position_parts:
            raise RuntimeError("Talker input has no current assistant segment")
        return {
            TALKER_MROPE_POSITIONS_KEY: torch.cat(position_parts, dim=0),
            TALKER_THINKER_TOKEN_IDS_KEY: torch.cat(thinker_id_parts, dim=0),
            TALKER_THINKER_HIDDEN_KEY: torch.cat(thinker_hidden_parts, dim=0),
            TALKER_CODEC_TOKEN_IDS_KEY: torch.cat(codec_id_parts, dim=0),
            TALKER_INPUT_MODE_KEY: torch.cat(mode_parts, dim=0),
        }, trailing_text_ids

    @staticmethod
    def _row_hashes(layout: Mapping[str, torch.Tensor]) -> list[int]:
        positions = layout[TALKER_MROPE_POSITIONS_KEY].to(
            "cpu", torch.int64
        ).contiguous()
        thinker_ids = layout[TALKER_THINKER_TOKEN_IDS_KEY].to(
            "cpu", torch.int32
        ).reshape(-1)
        hidden = layout[TALKER_THINKER_HIDDEN_KEY].to("cpu").contiguous()
        codec_ids = layout[TALKER_CODEC_TOKEN_IDS_KEY].to(
            "cpu", torch.int32
        ).reshape(-1)
        modes = layout[TALKER_INPUT_MODE_KEY].to(
            "cpu", torch.int32
        ).reshape(-1)
        result = []
        for index, position in enumerate(positions):
            digest = hashlib.blake2b(digest_size=4)
            digest.update(position.numpy().tobytes())
            digest.update(thinker_ids[index : index + 1].numpy().tobytes())
            digest.update(codec_ids[index : index + 1].numpy().tobytes())
            digest.update(modes[index : index + 1].numpy().tobytes())
            if int(modes[index]) == TALKER_INPUT_HIDDEN:
                # NumPy has no native bfloat16 scalar type. Hash the exact
                # persisted bit pattern instead of widening and changing its
                # content identity.
                digest.update(hidden[index].view(torch.int16).numpy().tobytes())
            result.append(int.from_bytes(digest.digest(), "little") & 0x7FFFFFFF)
        return result

    def _prepare_join_inputs(
        self,
        meta,
        state: _BridgeAccumulator,
        generation_id: str,
        *,
        generated_ids: torch.Tensor,
        initial_final: bool,
    ):
        del meta
        if not generated_ids.numel():
            raise RuntimeError("Talker cannot generate without Thinker output tokens")
        # Hugging Face's Talker bridge is built from the inputs that were
        # actually forwarded through Thinker.  The terminal Thinker EOS is
        # sampled but never becomes a decode input, so it must not be added to
        # trailing_text_hidden.  TTS has its own projected EOS row below.
        thinker_eos = int(self.root_config.im_end_token_id)
        while generated_ids.numel() and int(generated_ids[-1]) == thinker_eos:
            generated_ids = generated_ids[:-1]
        if not generated_ids.numel():
            raise RuntimeError("Thinker output contains no Talker text token")
        all_ids = torch.cat((state.prompt_ids, generated_ids), dim=0)
        layout, trailing_text_ids = self._prompt_layout(
            state,
            all_ids,
            include_tts_eos=not self._incremental_text_enabled,
        )
        row_count = int(layout[TALKER_MROPE_POSITIONS_KEY].shape[0])
        sampling = dict(state.sampling)
        seed = sampling.pop("seed", None)
        if seed is not None:
            sampling["sampling_seed"] = int(seed)
        sampling.setdefault("temperature", 0.9)
        sampling.setdefault("top_p", 1.0)
        sampling.setdefault("top_k", 50)
        sampling.setdefault("repetition_penalty", 1.05)
        sampling["max_new_tokens"] = int(state.max_new_tokens)
        sampling["stop_token_ids"] = [int(self.talker_config.codec_eos_token_id)]
        extra = {
            **state.extra,
            "generation_id": generation_id,
            "trailing_text_ids": trailing_text_ids,
        }
        if self._incremental_text_enabled:
            extra.update(
                {
                    "incremental_text_enabled": True,
                    "incremental_text_final": bool(initial_final),
                }
            )
        # Every logical prompt row is overlaid by ``modality_emb``, but the
        # original IDs still reach SGLang's sampling processors.  An
        # out-of-vocabulary sentinel therefore makes repetition-penalty
        # scatter/gather index outside the 3072-wide Talker logits (and on
        # some scheduling paths silently poisons sampling before the CUDA
        # assert surfaces).  Use the model's in-vocabulary codec PAD as the
        # logical row; RequestCache hashes the actual embedding separately.
        logical_pad_id = int(self.talker_config.codec_pad_id)
        logical_ids = torch.full(
            (row_count,), logical_pad_id, dtype=torch.int64
        )
        row_hashes = torch.tensor(
            self._row_hashes(layout), dtype=torch.int64
        )
        # Reuse common join_input for history rollback, aligned hashing and
        # atomic typed-history append. The dense zeros only reserve the
        # existing 1024-wide history_input_embs field; model.forward replaces
        # them from the raw typed conditions below.
        placeholder_embs = torch.zeros(
            row_count,
            int(self.talker_config.text_config.hidden_size),
            dtype=state.prompt_hidden_states.dtype,
        )
        return {
            "full_text_ids": [logical_pad_id] * row_count,
            "modality_emb": placeholder_embs,
            # Preserve the dense bridge as one sequence-aligned segment.
            # Expanding it into thousands of one-row modality segments holds
            # the GIL long enough for service-discovery heartbeats to go stale
            # under C=32.  PreprocessMixin accepts per-row ID/hash tensors for
            # one packed embedding and produces the identical joined sequence.
            "modality_offset": [0],
            "modality_source_length": [row_count],
            "pad_token_id": logical_ids,
            "hash_id": row_hashes,
            "modality_count": 1,
            # The bridge already carries the complete logical Talker prefix.
            # Reset history to it, then let global paged KV content-match the
            # stable user prefix across turns.
            "request_step": 0,
            "max_new_tokens": int(state.max_new_tokens),
            "sampling_params": json.dumps(sampling),
            "input_extra_infos": json.dumps(extra, ensure_ascii=False),
            **layout,
        }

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
        del final_ranges, join_segments
        specs = {
            TALKER_MROPE_POSITIONS_KEY: (torch.int64, (-1, 3)),
            TALKER_THINKER_TOKEN_IDS_KEY: (torch.int32, (-1,)),
            TALKER_THINKER_HIDDEN_KEY: (
                torch.bfloat16,
                (-1, self._thinker_hidden_size),
            ),
            TALKER_CODEC_TOKEN_IDS_KEY: (torch.int32, (-1,)),
            TALKER_INPUT_MODE_KEY: (torch.int32, (-1,)),
        }
        result = {}
        for name, (dtype, shape) in specs.items():
            value = torch.as_tensor(input_params[name], dtype=dtype).reshape(
                len(final_ids), *shape[1:]
            )
            if int(value.shape[0]) != len(final_ids):
                raise ValueError(
                    f"Talker {name}/input length mismatch: "
                    f"{value.shape[0]} != {len(final_ids)}"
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

    def _wrap_local_join_inputs(
        self, meta, input_params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Encode an in-role join call with the normal graph-edge contract.

        ``wrap_output_for_return`` deliberately serializes tensors outside the
        shared pools as Python values. That is suitable for small vectors but
        would erase the rank of the packed Talker bridge. Materialize local
        tensors in request-scoped temporary storage before wrapping them, just
        as an upstream graph role would do.
        """

        wrapped: Dict[str, Any] = {}
        for name, value in input_params.items():
            if isinstance(value, torch.Tensor):
                shared = self.memory_manager.create_output(
                    f"talker_join_{name}",
                    req_id=str(meta.gc_id),
                    session_id=str(meta.session_id),
                    shape=tuple(value.shape),
                    dtype=value.dtype,
                    device="cpu",
                )
                shared.copy_(value.to(device="cpu", dtype=value.dtype))
                wrapped.update(
                    self.memory_manager.wrap_output_for_return({name: shared})
                )
            else:
                wrapped.update(
                    self.memory_manager.wrap_output_for_return({name: value})
                )
        return wrapped

    def _build_request_cache_request_metadata(
        self, *, input_params, direct_inputs, prefill_len: int
    ) -> Dict[str, Any]:
        positions = direct_inputs.get(TALKER_MROPE_POSITIONS_KEY)
        if isinstance(positions, torch.Tensor):
            if tuple(positions.shape) != (int(prefill_len), 3):
                raise RuntimeError(
                    "Qwen3-Omni Talker prefill has mismatched packed mRoPE"
                )
            base = [int(value) for value in (positions[-1].long() + 1).tolist()]
        else:
            base = input_params.get(TALKER_MROPE_DECODE_BASE_KEY)
            if not isinstance(base, (list, tuple)) or len(base) != 3:
                raise RuntimeError(
                    "Qwen3-Omni Talker continuation is missing its mRoPE base"
                )
        return {
            TALKER_MROPE_DECODE_BASE_KEY: [int(value) for value in base]
        }

    def _engine_generate_extra_kwargs(self, *, input_params, plan):
        """Capture the last Talker state consumed by the code predictor.

        ``enable_return_hidden_states`` enables the SGLang execution path, but
        capture remains request-scoped.  The residual-code predictor needs the
        final Talker state on every prefill/decode step, so all Talker requests
        opt in here rather than changing the shared text/TTS backend default.
        """

        del input_params, plan
        return {"return_hidden_states": True}

    def _sampling_json(
        self, state: _BridgeAccumulator, max_new_tokens: int
    ) -> str:
        sampling = dict(state.sampling)
        seed = sampling.pop("seed", None)
        if seed is not None:
            sampling["sampling_seed"] = int(seed)
        sampling.setdefault("temperature", 0.9)
        sampling.setdefault("top_p", 1.0)
        sampling.setdefault("top_k", 50)
        sampling.setdefault("repetition_penalty", 1.05)
        sampling["max_new_tokens"] = int(max_new_tokens)
        sampling["stop_token_ids"] = [int(self.talker_config.codec_eos_token_id)]
        return json.dumps(sampling)

    @staticmethod
    def _segment_generation_budget(
        state: _BridgeAccumulator,
        *,
        new_text_tokens: int,
        initial: bool,
        final: bool,
    ) -> int:
        """Bound a live segment, but fully drain the terminal codec tail.

        Non-terminal activations may only consume the Thinker rows currently
        available at their H=K+1 seam. Once the final text frame arrives the
        model can safely consume TTS EOS followed by PAD feedback until its
        own codec EOS; limiting that activation to ``len(token_ids)`` cuts the
        waveform off shortly after its first phrase.
        """

        remaining = max(1, int(state.max_new_tokens) - state.generated_model_frames)
        if final:
            return remaining
        if initial:
            return max(1, int(new_text_tokens) - 1)
        return max(1, int(new_text_tokens))

    def _segment_extra(
        self,
        state: _BridgeAccumulator,
        generation_id: str,
        token_ids: list[int],
        *,
        is_final: bool,
    ) -> dict[str, Any]:
        thinker_eos = int(self.root_config.im_end_token_id)
        return {
            **state.extra,
            "generation_id": generation_id,
            "trailing_text_ids": [
                int(value) for value in token_ids if int(value) != thinker_eos
            ],
            "incremental_text_enabled": True,
            "incremental_text_final": bool(is_final),
        }

    async def _generate_segment(
        self,
        meta,
        state: _BridgeAccumulator,
        params: dict[str, Any],
        *,
        global_final: bool,
    ):
        """Run one bounded Talker decode and publish only global audio chunks."""

        input_values = self.memory_manager.get_real_tensor(params)
        if state.chunker is None:
            extra = self._extra(input_values)
            state.chunker = CodecFrameChunker(
                max(1, int(extra.get("codec_chunk_frames", self.codec_chunk_frames))),
                self.initial_codec_chunk_frames,
            )
        iterator = SglangBackend.generate(self, meta, params)
        segment_raw_rows = 0
        segment_valid_rows = 0
        segment_output_chunks = 0
        try:
            async for raw_frame in iterator:
                values = self.memory_manager.get_real_tensor(raw_frame)
                codes = values.get("audio_codes")
                if codes is None:
                    continue
                codes = torch.as_tensor(codes, dtype=torch.long).cpu()
                if codes.ndim == 1:
                    codes = codes.unsqueeze(0)
                raw_rows = int(codes.shape[0])
                segment_raw_rows += raw_rows
                state.history_len += raw_rows
                state.generated_model_frames += raw_rows
                if state.next_mrope_base is None:
                    raise RuntimeError("Talker segment has no mRoPE continuation base")
                state.next_mrope_base = [
                    int(value) + raw_rows for value in state.next_mrope_base
                ]
                valid_codes = codes[(codes >= 0).all(dim=-1)]
                segment_valid_rows += int(valid_codes.shape[0])
                for chunk in state.chunker.push(valid_codes, final=False):
                    segment_output_chunks += 1
                    state.generated_codec_frames += int(chunk.codes.shape[0])
                    yield self._codec_frame(
                        chunk.codes,
                        meta,
                        sequence_no=state.output_sequence_no,
                        is_final=False,
                        input_values=input_values,
                        generated_frame_count=state.generated_codec_frames,
                    )
                    state.output_sequence_no += 1
        finally:
            await close_async_iterator(iterator)

        if global_final:
            final_chunks = state.chunker.push(final=True)
            if not final_chunks and state.output_sequence_no == 0:
                raise RuntimeError("Talker generation finished without audio codes")
            for chunk in final_chunks:
                segment_output_chunks += 1
                state.generated_codec_frames += int(chunk.codes.shape[0])
                yield self._codec_frame(
                    chunk.codes,
                    meta,
                    sequence_no=state.output_sequence_no,
                    is_final=chunk.is_final,
                    input_values=input_values,
                    generated_frame_count=state.generated_codec_frames,
                )
                state.output_sequence_no += 1
        # Keep successful no-output continuations at debug level, but expose
        # every audio-producing/final boundary.  This is one compact record
        # per emitted codec chunk group and lets Entry/WebSocket truncation be
        # distinguished from Talker starvation without enabling noisy SGLang
        # request logging.
        log_segment = (
            logger.info
            if segment_output_chunks or global_final
            else logger.debug
        )
        log_segment(
            "[talker.segment.done] session=%s request=%s final=%s "
            "prefill_len=%s budget=%s raw_rows=%s valid_rows=%s "
            "chunks=%s history_len=%s model_frames=%s codec_frames=%s pending=%s",
            meta.session_id,
            meta.gc_id,
            global_final,
            input_values.get("prefill_len"),
            input_values.get("max_new_tokens"),
            segment_raw_rows,
            segment_valid_rows,
            segment_output_chunks,
            state.history_len,
            state.generated_model_frames,
            state.generated_codec_frames,
            state.chunker.pending_frames,
        )

    async def generate(self, meta, input_params):
        """Adapt one Thinker bridge chunk to the common SGLang generate path."""

        values = self.memory_manager.get_real_tensor(input_params)
        frame = normalize_bridge_frame(values)
        generation_id = frame["bridge_generation_id"]
        state = self._accumulate(frame)
        request_id = str(meta.gc_id)
        if state.request_id is None:
            state.request_id = request_id
            self._generation_by_request[request_id] = generation_id
        elif state.request_id != request_id:
            raise RuntimeError(
                f"Talker generation {generation_id!r} changed request id: "
                f"{state.request_id!r} != {request_id!r}"
            )

        token_ids = (
            self._cpu_tensor(frame["talker_input_ids"], dtype=torch.long)
            .reshape(-1)
            .tolist()
            if frame["bridge_row_count"]
            else []
        )
        global_final = bool(frame["bridge_is_final"])
        try:
            if not state.started:
                if not global_final and (
                    not self._incremental_text_enabled
                    or state.text_token_count < self._incremental_text_start_tokens
                ):
                    return
                if not state.token_parts:
                    if global_final:
                        raise RuntimeError(
                            "Talker cannot start from an empty final bridge"
                        )
                    return
                generated_ids = torch.cat(state.token_parts, dim=0)
                state.started = True
                join_inputs = self._prepare_join_inputs(
                    meta,
                    state,
                    generation_id,
                    generated_ids=generated_ids,
                    initial_final=global_final,
                )
                # ``join_input`` normally consumes values delivered across a
                # graph boundary. This composite Talker path invokes the same
                # common implementation locally, so first encode the Python
                # values with the identical AllocationInfo transport contract.
                wrapped_join_inputs = self._wrap_local_join_inputs(
                    meta, join_inputs
                )
                joined_frames = list(
                    super().join_input(meta, wrapped_join_inputs)
                )
                if len(joined_frames) != 1:
                    raise RuntimeError(
                        "Talker common join must produce exactly one frame"
                    )
                real_params = self.memory_manager.get_real_tensor(joined_frames[0])
                # ``join_inputs`` was built locally and is already materialized;
                # only the wrapped graph-edge copy consumed by ``join_input``
                # requires decoding through MemoryManager.
                real_join_inputs = join_inputs
                real_params["input_extra_infos"] = real_join_inputs[
                    "input_extra_infos"
                ]
                state.history_len = int(real_params["prefill_len"])
                positions = torch.as_tensor(
                    real_join_inputs[TALKER_MROPE_POSITIONS_KEY]
                )
                state.next_mrope_base = [
                    int(value) for value in (positions[-1].long() + 1).tolist()
                ]
                # The projected prefix already contains the first Thinker
                # text row. A non-final launch leaves its last available row
                # at H=K+1; a final launch drains until model-authored codec
                # EOS instead of guessing waveform length from text length.
                budget = self._segment_generation_budget(
                    state,
                    new_text_tokens=int(generated_ids.numel()),
                    initial=True,
                    final=global_final,
                )
                # ``join_input`` has atomically persisted the full typed
                # prompt in Talker's own history_info.  Do not keep its
                # request-scoped output tensors alive across the asynchronous
                # SGLang scheduler boundary: adjacent sessions can otherwise
                # observe a recycled temporary row.  Generate restores every
                # model input from history and only needs these scalar
                # boundaries plus the compact mRoPE continuation invariant.
                params = self.memory_manager.wrap_output_for_return(
                    {
                        "prefill_len": state.history_len,
                        "kv_prefix_len": int(real_params["kv_prefix_len"]),
                        "max_new_tokens": budget,
                        "sampling_params": self._sampling_json(state, budget),
                        "input_extra_infos": real_join_inputs[
                            "input_extra_infos"
                        ],
                        TALKER_MROPE_DECODE_BASE_KEY: list(
                            state.next_mrope_base
                        ),
                    }
                )
            else:
                if not token_ids and not global_final:
                    return
                if state.next_mrope_base is None or state.history_len <= 0:
                    raise RuntimeError("Talker continuation has no committed history")
                # The first sample resolves the text row left at the prior
                # H=K+1 seam. Non-final N-row continuations remain bounded to
                # N outputs; the final continuation owns the remaining codec
                # budget and stops naturally on codec EOS.
                budget = self._segment_generation_budget(
                    state,
                    new_text_tokens=len(token_ids),
                    initial=False,
                    final=global_final,
                )
                extra = self._segment_extra(
                    state, generation_id, token_ids, is_final=global_final
                )
                params = self.memory_manager.wrap_output_for_return(
                    {
                        "prefill_len": state.history_len,
                        "kv_prefix_len": max(0, state.history_len - 1),
                        "max_new_tokens": budget,
                        "sampling_params": self._sampling_json(state, budget),
                        "input_extra_infos": json.dumps(extra, ensure_ascii=False),
                        TALKER_MROPE_DECODE_BASE_KEY: list(state.next_mrope_base),
                    }
                )
            async for output in self._generate_segment(
                meta, state, params, global_final=global_final
            ):
                yield output
        finally:
            if global_final and self._accumulators.get(generation_id) is state:
                self._accumulators.pop(generation_id, None)
            if global_final and self._generation_by_request.get(request_id) == generation_id:
                self._generation_by_request.pop(request_id, None)

    def cancel_generate(self, session_id: str, gc_id: str) -> None:
        request_id = str(gc_id)
        generation_id = self._generation_by_request.pop(request_id, None)
        if generation_id is not None:
            self._accumulators.pop(generation_id, None)
        super().cancel_generate(session_id, request_id)

    async def _invoke_active_interface_hook(
        self,
        request,
        interface: str,
        *,
        cancel_id: str,
        reason: str,
    ) -> tuple[str, ...]:
        """Cancel a logical bridge stream between its bounded activations.

        RoleImpl intentionally invokes ordinary cancel hooks only while their
        forward is active.  A segmented Talker has short forward windows but
        retains generation state between them, so that state is independently
        cancellable without keeping the first activation alive.
        """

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
        logger.info(
            "[talker.segment.cancel] session=%s request=%s reason=%s",
            request.session_id,
            request_id,
            reason,
        )
        self.cancel_generate(request.session_id, request_id)
        return (request_id,)

    @staticmethod
    def _extra(values: Mapping[str, Any]) -> dict[str, Any]:
        value = values.get("input_extra_infos") or {}
        if isinstance(value, str):
            value = json.loads(value)
        return dict(value)

    def _request_codec_chunk_frames(self, values: Mapping[str, Any]) -> int:
        return max(
            1,
            int(self._extra(values).get("codec_chunk_frames", self.codec_chunk_frames)),
        )

    def codec_generation_id(self, values: Mapping[str, Any], meta: Any) -> str:
        return str(self._extra(values).get("generation_id") or meta.gc_id)

    def codec_decoder_context(
        self, values: Mapping[str, Any], meta: Any
    ) -> Dict[str, Any]:
        del meta
        extra = self._extra(values)
        return {
            "codec_left_context_frames": int(
                extra.get("codec_left_context_frames", 25)
            )
        }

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
        """Attach Talker's native text-feedback cursor to each codec chunk.

        One autoregressive Talker frame advances one position through the
        trailing Thinker text (and then uses TTS padding).  This is a stable
        model-conditioning boundary; Entry may apply a small safety lag before
        treating it as an audible-token checkpoint.
        """
        del sequence_no, is_final
        extra = self._extra(values)
        generation_id = str(
            extra.get("generation_id") or getattr(meta, "gc_id", "")
        )
        state = getattr(self, "_accumulators", {}).get(generation_id)
        trailing = extra.get("trailing_text_ids") or []
        text_token_count = (
            int(state.text_token_count) if state is not None else len(trailing)
        )
        frame_end = int(generated_frame_count)
        return {
            "alignment_kind": "qwen_talker_text_feedback_v1",
            "codec_frame_start": max(0, frame_end - int(frame_count)),
            "codec_frame_end": frame_end,
            "text_token_end": min(frame_end, text_token_count),
            "text_token_count": text_token_count,
        }


__all__ = ["Qwen3OmniTalkerRole"]
