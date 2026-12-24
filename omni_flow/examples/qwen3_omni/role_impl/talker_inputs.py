"""Engine-neutral Talker conditioning, code predictor and sampling semantics."""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.models.auto.configuration_auto import AutoConfig

import torch.nn.functional as F
from omni_flow.compute_flow.llm.tts.modeling import (
    combine_decode_feedback_embeddings,
    hash_audio_code_rows,
    mask_finished_audio_codes,
    resolve_decode_feedback_embeddings,
)
from omni_flow.compute_flow.llm.positions import write_batch_decode_position_rows_
from omni_flow.compute_flow.ops.transfer import PinnedTransferRing
from omni_flow.compute_flow.utils.device import is_current_stream_capturing
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_EMBS_KEY,
    SEQUENCE_INPUT_HASH_IDS_KEY,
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
    TALKER_THINKER_HIDDEN_RAW_KEY,
    TALKER_HIDDEN_ROW_IDX_KEY,
    TALKER_THINKER_TOKEN_IDS_KEY,
)

@dataclass
class _LiveTextFeedbackState:
    generation_id: str
    token_ids: list[int] = field(default_factory=list)
    cursor: int = 0
    final: bool = False
    eos_emitted: bool = False
    live_stream_path: str | None = None
    live_read_offset: int = 0
    live_fd: int | None = None
    step_tokens: dict[int, int] = field(default_factory=dict)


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


class TalkerRequestInputs:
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
        self._init_fast_talker_assets()

    def _init_fast_talker_assets(self) -> None:
        target = self.model.embed_tokens.weight
        if target.device.type == "cpu":
            return
        # Pre-project the entire Thinker text embedding table once into GPU HBM (~311 MB)
        # so runtime prefill & decode never touch DolphinFS safetensors or run text_projection.
        try:
            from safetensors import safe_open
            embed_loader = getattr(self, "_thinker_embeddings", None)
            if embed_loader is not None:
                with safe_open(embed_loader.path, framework="pt", device="cpu") as stream:
                    raw_weight = stream.get_tensor(embed_loader.name)
                vocab = int(raw_weight.shape[0])
                out_width = int(self.config.hidden_size)
                projected = torch.empty((vocab, out_width), dtype=target.dtype, device=target.device)
                chunk_size = 16384
                with torch.no_grad():
                    for start in range(0, vocab, chunk_size):
                        end = min(start + chunk_size, vocab)
                        chunk = raw_weight[start:end].to(device=target.device, dtype=target.dtype)
                        projected[start:end] = self.text_projection(chunk)
                self._projected_thinker_embeddings = projected
                self._tts_special_cache = None
        except Exception:
            self._projected_thinker_embeddings = None

        # Build fused static-KV FastCodePredictor and pre-capture graph buckets at startup.
        fcp_flag = os.environ.get("OMNI_FLOW_FAST_CODE_PREDICTOR", "1").strip().lower()
        try:
            from omni_flow.examples.qwen3_omni.role_impl.fast_code_predictor import FastCodePredictor
            if fcp_flag not in ("0", "false", "no", "off") and FastCodePredictor.is_supported(self.code_predictor, target):
                fcp = FastCodePredictor(
                    self.code_predictor,
                    target,
                    num_codebooks=self.num_codebooks,
                    top_k=50,
                    top_p=0.8,
                )
                buckets = tuple(self._predictor_graph_batches() or (1, 2, 4, 8, 12, 16, 24, 32))
                fcp.precapture(buckets)
                self._fast_code_predictor = fcp
        except Exception:
            self._fast_code_predictor = None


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
        value = getattr(req, "input_extra_infos", None)
        if not value:
            return {}
        if isinstance(value, list):
            value = value[0] if value else None
            if not value:
                return {}
        if isinstance(value, str):
            value = json.loads(value)
            return value if isinstance(value, dict) else {}
        return value if isinstance(value, dict) else dict(value)


    @staticmethod
    def _omni_info(req: Any) -> dict[str, Any]:
        raw = getattr(req, "input_extra_infos", None)
        if not raw:
            return {}
        if isinstance(raw, list):
            raw = raw[0] if raw else None
            if not raw:
                return {}
        if isinstance(raw, str):
            raw = json.loads(raw)
        if not isinstance(raw, dict):
            return {}
        value = raw.get("omni_flow")
        return value if isinstance(value, dict) else {}


    def _thinker_rows(self, ids: torch.Tensor) -> torch.Tensor:
        target = self.model.embed_tokens.weight
        return self._thinker_embeddings.get(ids).to(
            device=target.device, dtype=target.dtype
        )

    def _projected_thinker_rows(self, ids: torch.Tensor) -> torch.Tensor:
        table = getattr(self, "_projected_thinker_embeddings", None)
        if table is not None:
            flat = ids.reshape(-1).to(device=table.device, dtype=torch.long)
            vocab = int(table.shape[0])
            # Match Python/safetensors negative indexing (e.g. -1 -> vocab - 1).
            flat = torch.remainder(flat, vocab)
            return F.embedding(flat, table)
        return self.text_projection(self._thinker_rows(ids))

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
            projected = self._projected_thinker_rows(ids)
            self._tts_special_cache = tuple(value.detach() for value in projected.unbind(0))
        return self._tts_special_cache

    def _request_text_token_id(
        self, req: Any, generation_step: int, *, commit: bool = True
    ) -> int:
        live = self._live_text_feedback_state(req)
        step = max(0, int(generation_step))
        cached_token = live.step_tokens.get(step)
        if cached_token is not None:
            return cached_token
        if not commit:
            if live.cursor < len(live.token_ids):
                return live.token_ids[live.cursor]
            if live.final and not live.eos_emitted:
                return int(self.root_config.tts_eos_token_id)
            return int(self.root_config.tts_pad_token_id)
        if live.cursor < len(live.token_ids):
            token_id = live.token_ids[live.cursor]
            live.cursor += 1
            live.step_tokens[step] = token_id
            return token_id
        if live.final:
            if not live.eos_emitted:
                live.eos_emitted = True
                token_id = int(self.root_config.tts_eos_token_id)
            else:
                token_id = int(self.root_config.tts_pad_token_id)
            live.step_tokens[step] = token_id
            return token_id
        token_id = int(self.root_config.tts_pad_token_id)
        live.step_tokens[step] = token_id
        return token_id


    def _poll_live_text_stream(self, state: _LiveTextFeedbackState) -> None:
        if state.final or not state.live_stream_path:
            return
        fd = state.live_fd
        if fd is None:
            try:
                fd = os.open(state.live_stream_path, os.O_RDONLY)
                state.live_fd = fd
            except FileNotFoundError:
                return
        try:
            data = os.pread(fd, 65536, state.live_read_offset)
        except OSError:
            return
        n_full = (len(data) // 8) * 8
        if n_full <= 0:
            return
        state.live_read_offset += n_full
        im_end = int(self.root_config.im_end_token_id)
        count = n_full // 8
        vals = struct.unpack(f"<{count}q", data[:n_full])
        for tok in vals:
            if tok == -1:
                state.final = True
                break
            if tok != im_end and tok >= 0:
                state.token_ids.append(int(tok))
        if state.final and state.live_fd is not None:
            try:
                os.close(state.live_fd)
            except OSError:
                pass
            state.live_fd = None
            try:
                os.unlink(state.live_stream_path)
            except OSError:
                pass

    def ready_decode_rows(self, batch: Any) -> list[int]:
        """Return row indices whose next Talker decode feedback text is available."""
        reqs = getattr(batch, "reqs", ()) or ()
        ready: list[int] = []
        for idx, req in enumerate(reqs):
            if getattr(req, "to_finish", None) is not None or (
                callable(getattr(req, "finished", None)) and req.finished()
            ):
                ready.append(idx)
                continue
            live = self._live_text_feedback_state(req)
            if live.final or live.cursor < len(live.token_ids):
                ready.append(idx)
        return ready

    def _live_text_feedback_state(
        self, req: Any
    ) -> _LiveTextFeedbackState:
        cache_name = "_omni_qwen3_omni_live_text_feedback"
        cached = getattr(req, cache_name, None)
        if cached is not None:
            if not cached.final and cached.live_stream_path:
                self._poll_live_text_stream(cached)
            return cached
        inputs = self._omni_info(req)
        required = ("talker_input_ids", "bridge_is_final", "bridge_generation_id", "bridge_sequence_no")
        if any(name not in inputs for name in required):
            raise ValueError("Talker requires explicit graph text and bridge controls")
        token_ids = [int(value) for value in inputs["talker_input_ids"]]
        im_end = int(self.root_config.im_end_token_id)
        stream_path = inputs.get("talker_live_stream_path")
        if not isinstance(stream_path, str) or not stream_path:
            stream_path = None
        initial_final = bool(inputs["bridge_is_final"]) and (stream_path is None)
        state = _LiveTextFeedbackState(
            generation_id=str(inputs["bridge_generation_id"]),
            token_ids=[value for value in token_ids if value != im_end],
            final=initial_final,
            live_stream_path=stream_path,
        )
        if not state.final and state.live_stream_path:
            self._poll_live_text_stream(state)
        setattr(req, cache_name, state)
        return state


    def _live_codec_eos_allowed(self, req: Any) -> bool:
        state = self._live_text_feedback_state(req)
        return state.eos_emitted


    def _request_text_feedback(
        self, req: Any, generation_step: int, *, commit: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        _, eos, pad = self._tts_special_embeddings()
        token_id = self._request_text_token_id(
            req, generation_step, commit=commit
        )
        if token_id == int(self.root_config.tts_eos_token_id):
            row = eos.reshape(1, -1)
        elif token_id == int(self.root_config.tts_pad_token_id):
            row = pad.reshape(1, -1)
        else:
            token = torch.tensor([token_id], dtype=torch.long)
            row = self.text_projection(self._thinker_rows(token))
        return row.detach(), pad.detach(), 0, token_id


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



    @staticmethod
    def _gather_thinker_hidden(
        raw_hidden: torch.Tensor,
        row_idx: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Select Thinker hidden rows on target device via index_select (-1 -> zeros)."""
        idx = row_idx.reshape(-1).to(device=device, dtype=torch.long)
        valid = idx >= 0
        if raw_hidden.shape[0] == 0 or not bool(valid.any()):
            return torch.zeros(
                (idx.numel(), raw_hidden.shape[-1]),
                dtype=dtype,
                device=device,
            )
        raw_dev = raw_hidden.to(device=device, dtype=dtype, non_blocking=(device.type != "cpu"))
        safe_idx = idx.clamp(min=0)
        selected = torch.index_select(raw_dev, 0, safe_idx)
        return torch.where(valid.unsqueeze(1), selected, torch.zeros_like(selected))

    def fill_input_buffer_prefill(
        self,
        *,
        buffers,
        req,
        history_offset: int,
        buffer_offset: int,
        length: int,
    ):
        """Zero-copy GPU index_select from borrowed Thinker hidden_states into Talker buffer."""
        if length <= 0:
            return {}
        target = buffers.get(TALKER_THINKER_HIDDEN_KEY)
        if not isinstance(target, torch.Tensor):
            return {}
        info = self._omni_info(req)
        direct = info.get("request_cache_input_tensors") or {}
        raw_hidden = direct.get(TALKER_THINKER_HIDDEN_RAW_KEY)
        row_idx = direct.get(TALKER_HIDDEN_ROW_IDX_KEY)
        if raw_hidden is None or row_idx is None:
            return {}
        input_start = int(info.get("input_start_len", 0) or 0)
        rel_start = int(history_offset) - input_start
        rel_end = rel_start + int(length)
        if rel_start < 0 or rel_end > len(row_idx):
            return {}
        idx_slice = row_idx[rel_start:rel_end].reshape(-1)
        dst = target[buffer_offset : buffer_offset + length]
        device = dst.device
        dtype = dst.dtype
        idx_dev = idx_slice.to(device=device, dtype=torch.long, non_blocking=(device.type != "cpu"))
        valid = idx_dev >= 0
        if raw_hidden.shape[0] == 0:
            dst.zero_()
            return {TALKER_THINKER_HIDDEN_KEY: True}
        raw_info = getattr(req, "input_extra_infos", None)
        if isinstance(raw_info, list):
            raw_info = raw_info[0] if raw_info else None
        omni_dict = raw_info.get("omni_flow") if isinstance(raw_info, dict) else None
        cached_gpu = omni_dict.get("_omni_talker_hidden_raw_gpu") if isinstance(omni_dict, dict) else None
        if (
            not isinstance(cached_gpu, torch.Tensor)
            or cached_gpu.device != device
            or cached_gpu.dtype != dtype
        ):
            cached_gpu = raw_hidden.to(device=device, dtype=dtype, non_blocking=(device.type != "cpu"))
            if isinstance(omni_dict, dict):
                omni_dict["_omni_talker_hidden_raw_gpu"] = cached_gpu
        safe_idx = idx_dev.clamp(min=0)
        gathered = torch.index_select(cached_gpu, 0, safe_idx)
        dst.copy_(torch.where(valid.unsqueeze(1), gathered, torch.zeros_like(gathered)))
        return {TALKER_THINKER_HIDDEN_KEY: True}

    def fill_input_buffer_decode_batch(self, *, buffers, reqs, seq_lens):
        """Vectorized batch mRoPE fill for decode steps: 1 async H2D instead of 3xB fill_ kernels."""
        pos_buf = buffers.get(TALKER_MROPE_POSITIONS_KEY)
        return write_batch_decode_position_rows_(
            self,
            pos_buf,
            reqs,
            seq_lens,
            base_key=TALKER_MROPE_DECODE_BASE_KEY,
            axes=3,
        )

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
        from omni_flow.compute_flow.llm.positions import write_position_rows_
        write_position_rows_(
            buffers[TALKER_MROPE_POSITIONS_KEY], base, start=generated_offset,
            row_offset=buffer_offset, length=length,
        )
        # Do not clear input_embs: generated Talker rows contain the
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


    def _positions_and_steps_for_sample(
        self, forward_batch, device: torch.device
    ) -> tuple[torch.Tensor, list[int]]:
        reqs = list(forward_batch.reqs)
        rows = []
        steps: list[int] = []
        counter_name = "_omni_qwen3_omni_next_generation_step"
        for req in reqs:
            info = self._omni_info(req)
            base = info.get(TALKER_MROPE_DECODE_BASE_KEY)
            if not isinstance(base, (list, tuple)) or len(base) != 3:
                raise RuntimeError(
                    "Qwen3-Omni Talker sample requires a 3-axis decode base"
                )
            if int(getattr(req, "inflight_middle_chunks", 0) or 0) > 0:
                generation_step = 0
            else:
                generation_step = getattr(req, counter_name, None)
                if generation_step is None:
                    generation_step = len(getattr(req, "output_ids", ()) or ())
                generation_step = int(generation_step)
                setattr(req, counter_name, generation_step + 1)
            steps.append(generation_step)
            rows.append([int(value) + generation_step for value in base])
        return torch.tensor(rows, dtype=torch.int64, device=device), steps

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
            # that sample (Req.inflight_middle_chunks is decremented by the scheduler and
            # RequestCache skips writeback).  Keep those speculative callback
            # values at step zero and, crucially, do not advance the Talker
            # counter.  The final prefill chunk then owns the first real codec
            # sample exactly as an unchunked request does.
            if int(getattr(req, "inflight_middle_chunks", 0) or 0) > 0:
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
            base = inputs.get(SEQUENCE_INPUT_EMBS_KEY, input_embeds)
            if base is None:
                raise RuntimeError(
                    "Qwen3-Omni Talker prefill requires input_embs"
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
        if thinker_hidden is None:
            raw_hidden = inputs.get(TALKER_THINKER_HIDDEN_RAW_KEY)
            hidden_row_idx = inputs.get(TALKER_HIDDEN_ROW_IDX_KEY)
            if raw_hidden is not None and hidden_row_idx is not None:
                thinker_hidden = self._gather_thinker_hidden(
                    raw_hidden,
                    hidden_row_idx,
                    device=base.device,
                    dtype=base.dtype,
                )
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
        if (
            getattr(self, "_projected_thinker_embeddings", None) is not None
            and base.device.type != "cpu"
        ):
            # Tensor-only path: zero GPU->CPU syncs, 100% CUDA Graph capture safe.
            text_emb = self._projected_thinker_rows(thinker_ids).to(
                device=base.device, dtype=base.dtype
            )
            hidden_emb = self.hidden_projection(
                thinker_hidden.to(device=base.device, dtype=base.dtype)
            )
            safe_codec = codec_ids.clamp(min=0, max=int(self.config.vocab_size) - 1)
            codec_emb = self.model.embed_tokens(safe_codec).to(
                device=base.device, dtype=base.dtype
            )
            out = torch.where((mode == TALKER_INPUT_FEEDBACK).unsqueeze(1), base, text_emb)
            out = torch.where((mode == TALKER_INPUT_HIDDEN).unsqueeze(1), hidden_emb, out)
            out = torch.where(
                (mode == TALKER_INPUT_TEXT_CODEC).unsqueeze(1),
                text_emb + codec_emb,
                out,
            )
            return out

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
            projected[text_mask] = self._projected_thinker_rows(
                thinker_ids[text_mask]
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


    def sample(self, forward_batch, sample_func: Callable, logits_output: Any):
        logits = logits_output.next_token_logits.float().clone()
        invalid_start = max(int(self.config.vocab_size) - 1024, 0)
        eos_logits = logits[:, self.codec_eos_token_id].clone()
        logits[:, invalid_start:] = -torch.inf
        logits[:, self.codec_eos_token_id] = eos_logits
        reqs = forward_batch.reqs
        suppress_eos_rows = [
            row_index
            for row_index, req in enumerate(reqs)
            if not self._live_codec_eos_allowed(req)
        ]
        if suppress_eos_rows:
            if len(suppress_eos_rows) == len(reqs):
                logits[:, self.codec_eos_token_id] = -torch.inf
            elif logits.device.type != "cpu":
                # Event-fenced pinned bool mask + async H2D avoids the full stream sync
                # triggered by PyTorch advanced indexing with a Python list on an accelerator tensor.
                bs_e = len(reqs)
                eos_ring = getattr(self, "_omni_eos_mask_ring", None)
                if eos_ring is None:
                    eos_ring = PinnedTransferRing.for_device(
                        logits.device,
                        dtype=torch.bool,
                        slots=8,
                        initial_capacity=max(64, bs_e),
                    )
                    self._omni_eos_mask_ring = eos_ring
                with eos_ring.lease(bs_e) as eslot:
                    mask_cpu = eslot.buffer[:bs_e]
                    mask_cpu.zero_()
                    for row_index in suppress_eos_rows:
                        mask_cpu[row_index] = True
                    mask_gpu = eslot.to_device(mask_cpu, logits.device)
                neg_inf = getattr(self, "_omni_neg_inf_f32", None)
                if neg_inf is None or neg_inf.device != logits.device:
                    neg_inf = torch.tensor(-torch.inf, dtype=logits.dtype, device=logits.device)
                    self._omni_neg_inf_f32 = neg_inf
                logits[:, self.codec_eos_token_id] = torch.where(
                    mask_gpu, neg_inf, logits[:, self.codec_eos_token_id]
                )
            else:
                logits[suppress_eos_rows, self.codec_eos_token_id] = -torch.inf
        logits_output.next_token_logits = logits
        sampled = sample_func(logits_output, forward_batch)
        sampled = sampled[0] if isinstance(sampled, tuple) else sampled

        talker_hidden = logits_output.hidden_states
        if talker_hidden is None:
            raise RuntimeError("Qwen3-Omni Talker requires last hidden-state capture")
        if talker_hidden.ndim == 2:
            talker_hidden = talker_hidden.unsqueeze(1)
        residual, feedback = self._code_predictor_forward_graphed(
            sampled.unsqueeze(1), talker_hidden[:, -1:]
        )
        if (
            getattr(self, "_projected_thinker_embeddings", None) is not None
            and "_request_text_feedback" not in self.__dict__
            and sampled.device.type != "cpu"
        ):
            # Event-fenced pinned ring buffer for next_positions [B, 3] and feedback_text_ids [B, 1]
            # so overlapped CPU launches never overwrite an in-flight async H2D transfer.
            bs = len(reqs)
            counter_name = "_omni_qwen3_omni_next_generation_step"
            meta_ring = getattr(self, "_omni_sample_meta_ring", None)
            if meta_ring is None:
                meta_ring = PinnedTransferRing.for_device(
                    sampled.device,
                    dtype=torch.int64,
                    slots=8,
                    initial_capacity=max(32, bs) * 4,
                )
                self._omni_sample_meta_ring = meta_ring
            rows_meta = []
            for req in reqs:
                info = self._omni_info(req)
                base = info.get(TALKER_MROPE_DECODE_BASE_KEY)
                if not isinstance(base, (list, tuple)) or len(base) != 3:
                    raise RuntimeError("Qwen3-Omni Talker sample requires a 3-axis decode base")
                is_middle_chunk = int(getattr(req, "inflight_middle_chunks", 0) or 0) > 0
                if is_middle_chunk:
                    generation_step = 0
                else:
                    generation_step = getattr(req, counter_name, None)
                    if generation_step is None:
                        generation_step = len(getattr(req, "output_ids", ()) or ())
                    generation_step = int(generation_step)
                    setattr(req, counter_name, generation_step + 1)
                tid = self._request_text_token_id(
                    req, generation_step, commit=not is_middle_chunk
                )
                rows_meta.append([int(base[0]) + generation_step, int(base[1]) + generation_step, int(base[2]) + generation_step, tid])
            host_meta = torch.tensor(rows_meta, dtype=torch.int64)
            with meta_ring.lease(bs * 4) as mslot:
                view = mslot.buffer[: bs * 4].view(bs, 4)
                view.copy_(host_meta)
                meta_gpu = mslot.to_device(view, sampled.device)
            next_positions = meta_gpu[:, :3].contiguous()
            feedback_text_ids = meta_gpu[:, 3:4].to(torch.int32).contiguous()
            text_embeds = self._projected_thinker_rows(meta_gpu[:, 3]).to(
                device=feedback.device, dtype=feedback.dtype
            )
            feedback = feedback + text_embeds
        else:
            next_positions, generation_steps = self._positions_and_steps_for_sample(
                forward_batch, sampled.device
            )
            if (
                getattr(self, "_projected_thinker_embeddings", None) is not None
                and "_request_text_feedback" not in self.__dict__
            ):
                text_token_ids = [
                    self._request_text_token_id(
                        req,
                        step,
                        commit=not (int(getattr(req, "inflight_middle_chunks", 0) or 0) > 0),
                    )
                    for req, step in zip(reqs, generation_steps)
                ]
                feedback_text_ids = torch.tensor(
                    text_token_ids,
                    dtype=torch.int32,
                    device=sampled.device,
                ).reshape(-1, 1)
                text_embeds = self._projected_thinker_rows(feedback_text_ids).to(
                    device=feedback.device, dtype=feedback.dtype
                )
                feedback = feedback + text_embeds
            else:
                feedback_rows = [
                    self._request_text_feedback(req, step)
                    for req, step in zip(reqs, generation_steps)
                ]
                feedback = combine_decode_feedback_embeddings(
                    feedback,
                    [row[0] for row in feedback_rows],
                    [row[2] for row in feedback_rows],
                    [row[1] for row in feedback_rows],
                )
                feedback_text_ids = torch.tensor(
                    [row[3] for row in feedback_rows],
                    dtype=torch.int32,
                    device=sampled.device,
                ).reshape(-1, 1)
        codes = torch.cat((sampled.unsqueeze(1), residual), dim=1).to(torch.int64)
        feedback_hash_ids = hash_audio_code_rows(feedback_text_ids, codes)
        codes = mask_finished_audio_codes(codes, sampled == self.codec_eos_token_id)
        return sampled, {
            "audio_codes": codes,
            SEQUENCE_INPUT_EMBS_KEY: feedback,
            SEQUENCE_INPUT_HASH_IDS_KEY: feedback_hash_ids,
            TALKER_MROPE_POSITIONS_KEY: next_positions,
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
        feedback_parts = [first_embed[:, 0]]
        # Explicit additive masks preserve the fixed autoregressive geometry
        # without HF constructing host scalar tensors during CUDA capture.
        initial_mask = torch.full((2, 2), torch.finfo(first_embed.dtype).min,
                                  dtype=first_embed.dtype, device=first_embed.device).triu(1)
        outputs = self.code_predictor(
            inputs_embeds=torch.cat((talker_hidden[:, -1:], first_embed), dim=1),
            attention_mask=initial_mask[None, None],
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
            feedback_parts.append(next_embed[:, 0].to(first_embed.dtype))
            if step + 1 < self.num_codebooks - 1:
                outputs = self.code_predictor(
                    input_ids=next_code.unsqueeze(1),
                    past_key_values=outputs.past_key_values,
                    attention_mask=first_embed.new_zeros((1, 1, 1, step + 3)),
                    use_cache=True,
                    generation_steps=step + 1,
                    return_dict=True,
                )
        # Match the reference codebook reduction. Repeated low-precision
        # additions round after every group and can discard small components.
        # The reduction accumulates FP16/BF16 inputs in FP32, then casts once.
        feedback = torch.stack(feedback_parts, dim=1).sum(dim=1)
        return torch.stack(residual_rows, dim=1), feedback


    def _code_predictor_forward_graphed(
        self,
        first_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._predictor_graph_enabled is None:
            self._predictor_graph_enabled = self._resolve_predictor_graph_enabled()
        fcp = getattr(self, "_fast_code_predictor", None)
        if fcp is not None and first_codes.device.type != "cpu" and talker_hidden.device.type != "cpu":
            return fcp.forward(
                first_codes,
                talker_hidden,
                candidate_buckets=self._predictor_graph_batches(),
                use_graph=bool(self._predictor_graph_enabled),
            )
        batch_size = int(first_codes.shape[0])
        if (
            not self._predictor_graph_enabled
            or batch_size <= 0
            or first_codes.device.type == "cpu"
            or talker_hidden.device.type == "cpu"
            or is_current_stream_capturing(first_codes.device)
        ):
            return self._code_predictor_forward_incremental(
                first_codes, talker_hidden
            )
        from omni_flow.compute_flow.decoder import DepthTransformerBucket, DepthTransformerGraphRunner
        graph_batches = self._predictor_graph_batches()
        if batch_size not in graph_batches:
            return self._code_predictor_forward_incremental(
                first_codes, talker_hidden
            )
        if self._depth_graph_runner is None:
            self._depth_graph_runner = DepthTransformerGraphRunner(
                first_codes.device, enabled=True, warmup_steps=2
            )
        bucket = DepthTransformerBucket(
            "depth_predictor",
            "residual_codebooks",
            batch_size,
            variant=(self.num_codebooks, 50, 0.8),
        )
        inputs = {"first_codes": first_codes, "talker_hidden": talker_hidden}

        def predictor_forward(values):
            return self._code_predictor_forward_incremental(
                values["first_codes"], values["talker_hidden"]
            )

        if not self._depth_graph_runner.is_captured(bucket):
            # Warmup/capture are implementation work, not extra samples from
            # the caller's RNG stream. Preserve its state for the first replay.
            with torch.random.fork_rng(devices=[first_codes.device]):
                captured = self._depth_graph_runner.capture(
                    bucket, inputs, predictor_forward
                )
            if not captured:
                return predictor_forward(inputs)
        return self._depth_graph_runner.run(bucket, inputs, predictor_forward)
