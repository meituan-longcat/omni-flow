"""PersonaPlex Moshi adapter on OmniFlow's native ``SglangBackend``.

The public role has one ``generate`` method for both the initial prompt prefill
and every later duplex frame.  A live frame samples exactly one SGLang position.
At that position the model package writes separate ``moshi_user_codes`` and
``moshi_model_codes`` RequestCache fields plus the feedback embedding used by
the next temporal step.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any, Dict, Mapping

import torch

from omni_flow.compute_flow.llm.sglang_backend import (
    SglangBackend,
    _GenerateLease,
    register_request_cache_param,
)
from omni_flow.compute_flow.llm.tts.modeling import hash_audio_code_rows
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_EMBS_KEY,
    HISTORY_INPUT_HASH_IDS_KEY,
)
from omni_flow.control_flow import timeline as tl
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.control_flow.support.async_iterator import close_async_iterator

from .alignment import AgentDelayState, code_row
from .conditioning import load_sentencepiece, prefill_placeholder_ids
from .policy import AUDIO_INITIAL_TOKEN, SINE_TOKENS
from .protocol import (
    AUDIO_CODES_KEY,
    CODEBOOKS,
    MODEL_CODES_KEY,
    USER_CODES_KEY,
    normalize_request,
)


def _positive_config_int(value: Any, *, name: str) -> int:
    """Normalize an environment-expanded YAML scalar at the role boundary."""

    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if normalized <= 0 or (
        isinstance(value, float) and not value.is_integer()
    ):
        raise ValueError(f"{name} must be a positive integer")
    return normalized


def _json_object(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise TypeError("expected a JSON object")
    return dict(value)


class PersonaPlexMoshiRole(SglangBackend):
    """One-frame Moshi scheduling and history protocol.

    The actual temporal/depformer kernels live in the SGLang external model
    package selected by ``SGLANG_EXTERNAL_MODEL_PACKAGE``.  This class owns
    OmniFlow history/KV allocation, request parsing, session validation and
    acoustic de-delay only.
    """

    _always_dense_join_emb = True

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        # SGLang's embedding communicator supports one in-flight lookup.  Its
        # legacy deque hand-off has a wake-up window where a third coroutine
        # can overtake the queued waiter, so serialize the two PersonaPlex
        # lookup paths at their shared role boundary.
        self._embedding_lookup_lock = asyncio.Lock()
        self._agent_delay: dict[str, AgentDelayState] = {}
        self._previous_user: dict[str, torch.Tensor] = {}
        # The next live join always repairs the row produced by the immediately
        # preceding generate call.  Keep an owned CPU copy so the hot path does
        # not have to plan and read that single row back from paged history.
        self._pending_audio_rows: dict[
            str, tuple[int, int, torch.Tensor, torch.Tensor, int, torch.Tensor]
        ] = {}
        self._live_feedback_joined: dict[str, bool] = {}
        self._conditioning: dict[str, str] = {}
        self._reset_required: set[str] = set()
        self._decoder_reset_pending: set[str] = set()
        params = config["backend_params"]
        if params.get("history_info_page_count") is not None:
            params["history_info_page_count"] = _positive_config_int(
                params["history_info_page_count"],
                name="history_info_page_count",
            )
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        self._text_tokenizer = load_sentencepiece(str(self.server_args.model_path))

    async def _embedding_lookup(self, **kwargs):
        async with self._embedding_lookup_lock:
            return await self.engine.embedding_lookup(**kwargs)

    def _decode_text_tokens(self, token_ids: list[int]) -> str:
        pieces = []
        for token_id in token_ids:
            if token_id in {0, 3}:
                continue
            piece = str(self._text_tokenizer.id_to_piece(int(token_id)))
            pieces.append(piece.replace("▁", " "))
        return "".join(pieces)

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        del model_hidden_size, model_dtype
        for name in (USER_CODES_KEY, MODEL_CODES_KEY, AUDIO_CODES_KEY):
            register_request_cache_param(
                request_cache_config, name, "int64", CODEBOOKS
            )
        inputs = request_cache_config.setdefault("request_cache_input_names", [])
        outputs = request_cache_config.setdefault("request_cache_output_names", [])
        server_outputs = request_cache_config.setdefault(
            "request_cache_server_output_names", []
        )
        for name in (USER_CODES_KEY, MODEL_CODES_KEY):
            if name not in inputs:
                inputs.append(name)
            if name not in outputs:
                outputs.append(name)
        if AUDIO_CODES_KEY not in outputs:
            outputs.append(AUDIO_CODES_KEY)
        if AUDIO_CODES_KEY not in server_outputs:
            server_outputs.append(AUDIO_CODES_KEY)
        # The sampled feedback row is already materialized in the scheduler's
        # shared output block. Returning its AllocationInfo lets the unified
        # Moshi role cache it without another GPU embedding_lookup round trip.
        if HISTORY_INPUT_EMBS_KEY not in server_outputs:
            server_outputs.append(HISTORY_INPUT_EMBS_KEY)

    def _build_join_aux_inputs(
        self,
        *,
        input_params: Dict[str, Any],
        final_ids: list[int],
        final_ranges: list[tuple[int, int]],
        join_segments=(),
        req_id: str,
        session_id: str,
    ) -> Dict[str, torch.Tensor]:
        # Persona creates its auxiliary axes locally; no facet companion input.
        del input_params, final_ranges, join_segments
        # Persona/voice prompt positions predate the live audio clock.  Zero is
        # only a storage placeholder; the external model uses native text
        # embeddings on these rows; IDs only provide stable history hashes.
        result = {}
        for name in (USER_CODES_KEY, MODEL_CODES_KEY):
            tensor = self.memory_manager.create_output(
                name,
                req_id=req_id,
                session_id=session_id,
                shape=(len(final_ids), CODEBOOKS),
                dtype=torch.int64,
                device="cpu",
            )
            tensor.zero_()
            result[name] = tensor
        return result

    def parse_request(self, meta: RequestMeta, input_params: Dict[str, Any]):
        values = self.memory_manager.get_real_tensor(input_params)
        request = normalize_request(
            values.get("input_request", values), session_id=str(meta.session_id)
        )
        prompt_ids = list(request.prompt_token_ids)
        yield self.memory_manager.wrap_output_for_return(
            {
                "audio": request.audio,
                "frame_sequence_no": request.sequence_no,
                "operation": request.operation,
                "requested_prefill": request.requested_prefill,
                "prompt_token_ids": prompt_ids,
                "generation_id": request.generation_id,
                "stream_id": request.generation_id,
                "session_final": request.session_final,
                "sampling_params": json.dumps(request.sampling_params),
                "input_extra_infos": json.dumps(request.extra, ensure_ascii=False),
            }
        )

    def _history_length(self, session_id: str, *, truncate_len: int | None = None) -> int:
        _plan, matched = self._match_history_session(
            session_id,
            truncate_len=truncate_len,
        )
        return matched.total_len

    @staticmethod
    def _complete_pending_audio_rows(
        *,
        model_codes: Any,
        previous_user_codes: Any,
        current_user_codes: Any,
        pending_from_first_frame: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Finalize the one history row waiting for the next user frame.

        Moshi's delay layout samples text/model row N before user cb0(N+1)
        exists. The next graph call replaces that one component while keeping
        delayed user cb1..7 from N. The first sampled row additionally carries
        initial tokens in delayed model/user codebooks.
        """
        raw_model = code_row(model_codes, name="pending model codes")
        previous_user = code_row(
            previous_user_codes, name="pending previous user codes"
        )
        current_user = code_row(current_user_codes, name="current user codes")
        effective_model = raw_model.clone()
        aligned_user = previous_user.clone()
        if pending_from_first_frame:
            effective_model[1:] = AUDIO_INITIAL_TOKEN
            aligned_user[1:] = AUDIO_INITIAL_TOKEN
        aligned_user[0] = current_user[0]
        return raw_model, effective_model, aligned_user

    async def _finalize_pending_frame(
        self,
        meta: RequestMeta,
        *,
        history_len: int,
        sequence_no: int,
        user_codes: torch.Tensor,
    ) -> tuple[int, int]:
        """Replace history row H-1 with its now-complete live-frame input."""
        session_id = str(meta.session_id)
        pending_offset = history_len - 1
        cached = self._pending_audio_rows.get(session_id)
        if cached is not None and cached[0] + 1 == sequence_no:
            (
                _cached_sequence,
                text_token,
                cached_model,
                cached_user,
                _cached_history_len,
                cached_embedding,
            ) = cached
            model_rows = cached_model.view(1, CODEBOOKS)
            user_rows = cached_user.view(1, CODEBOOKS)
        else:
            history_plan = self.memory_manager.get_history_plan_strict(
                session_id,
                start_len=pending_offset,
                end_len=history_len,
            )
            history_plan.require_end(history_len)
            snapshot = self.memory_manager.read_history_snapshot(
                history_plan,
                (self.history_input_ids_key, MODEL_CODES_KEY, USER_CODES_KEY),
                req_id=str(meta.gc_id),
                tolist=False,
            )

            def materialize_rows(field: str) -> torch.Tensor:
                value = snapshot.field(field)
                if isinstance(value, torch.Tensor):
                    return value
                if isinstance(value, (list, tuple)) and value and all(
                    isinstance(part, torch.Tensor) for part in value
                ):
                    return torch.cat(tuple(value), dim=0)
                raise RuntimeError(
                    f"PersonaPlex pending history field {field!r} is not tensor-backed"
                )

            text_rows = materialize_rows(self.history_input_ids_key)
            model_rows = materialize_rows(MODEL_CODES_KEY)
            user_rows = materialize_rows(USER_CODES_KEY)
            if not (
                text_rows.shape[0] == model_rows.shape[0] == user_rows.shape[0] == 1
            ):
                raise RuntimeError(
                    "PersonaPlex pending history row is incomplete: "
                    f"text={text_rows.shape[0]} model={model_rows.shape[0]} "
                    f"user={user_rows.shape[0]}"
                )
            text_token = int(text_rows[0])

        raw_model, effective_model, aligned_user = (
            self._complete_pending_audio_rows(
                model_codes=model_rows[0],
                previous_user_codes=user_rows[0],
                current_user_codes=user_codes,
                pending_from_first_frame=sequence_no == 1,
            )
        )
        if cached is not None and cached[0] + 1 == sequence_no:
            embeddings = cached_embedding.view(1, -1)
            # The sampled row contains the previous frame's user cb0. The
            # model's existing legacy feedback path applies only the new cb0
            # correction on-device immediately before temporal forward.
            self._live_feedback_joined[session_id] = False
        else:
            lookup = await self._embedding_lookup(
                rid=str(meta.gc_id),
                input_ids_list=[[text_token]],
                aux_info={
                    "personaplex_live_join": {
                        "text_token": text_token,
                        "model_codes": effective_model.tolist(),
                        "user_codes": aligned_user.tolist(),
                    }
                },
            )
            lookup = self.memory_manager.get_real_tensor(lookup)
            embeddings = lookup.get("embs")
            if not isinstance(embeddings, torch.Tensor) or embeddings.shape[0] != 1:
                raise RuntimeError(
                    "PersonaPlex live embedding_lookup must return exactly one row"
                )
            self._live_feedback_joined[session_id] = True
        tl.record("pending_embedding_ready")

        audio_rows = torch.cat((effective_model, aligned_user)).view(1, -1)
        hash_ids = hash_audio_code_rows(
            torch.tensor([text_token], dtype=torch.int64), audio_rows
        )
        update = self._complete_history_tensors(
            {
                self.history_input_ids_key: torch.tensor(
                    [text_token], dtype=torch.int32
                ),
                HISTORY_INPUT_HASH_IDS_KEY: hash_ids,
                HISTORY_INPUT_EMBS_KEY: embeddings,
                USER_CODES_KEY: user_codes.view(1, CODEBOOKS).to(torch.int64),
                MODEL_CODES_KEY: raw_model.view(1, CODEBOOKS).to(torch.int64),
            },
            1,
        )

        # This is a one-row overwrite, not a logical truncate+append. The
        # paged pool's partial-overwrite path performs COW and atomically
        # republishes the containing history page while preserving total_len.
        # ``kv_prefix_len`` remains pending_offset, so generate cannot reuse
        # the stale KV row which corresponds to the replaced history tail.
        self.memory_manager.append_to_global_parameters(
            "history_info",
            session_id,
            str(meta.gc_id),
            update,
            start_idx=pending_offset,
        )
        self._pending_audio_rows.pop(session_id, None)
        tl.record("pending_tail_appended")
        return history_len, pending_offset

    async def _append_initial_prompt(
        self,
        meta: RequestMeta,
        extra: Mapping[str, Any],
        prompt_token_ids: list[int],
    ) -> tuple[int, int]:
        persona = str(
            extra.get("persona")
            or extra.get("text_prompt")
            or "You are a helpful, natural spoken-dialogue assistant."
        )
        voice = str(extra.get("voice") or extra.get("voice_prompt") or "NATF2.pt")
        model_path = str(self.server_args.model_path)
        prompt_ids = prefill_placeholder_ids(
            model_path, voice, persona, prompt_token_ids
        )
        lookup = await self._embedding_lookup(
            rid=str(meta.gc_id),
            input_ids_list=[prompt_ids],
            aux_info={
                "personaplex_prefill": {
                    "model_path": model_path,
                    "voice": voice,
                    "persona": persona,
                    "prompt_token_ids": prompt_token_ids,
                }
            },
        )
        lookup = self.memory_manager.get_real_tensor(lookup)
        embeddings = lookup.get("embs")
        if not isinstance(embeddings, torch.Tensor):
            raise RuntimeError("PersonaPlex model embedding_lookup returned no embeddings")
        fingerprint = hashlib.blake2b(
            f"{voice}\0{persona}".encode("utf-8"), digest_size=20
        ).hexdigest()
        # ``join_input`` is normally a graph boundary and therefore consumes
        # AllocationInfo/TensorMeta values.  This composite prefill invokes it
        # inside the Moshi role, so wrap the local values exactly as the role
        # transport would before asking the common preprocess implementation
        # to materialize them again.  Passing Python scalars directly makes
        # ``get_real_tensor`` mistake (for example) request_step=0 for an
        # AllocationInfo instance.
        join_inputs = self.memory_manager.wrap_output_for_return(
            {
                "full_text_ids": prompt_ids,
                "modality_count": 1,
                "modality_emb": embeddings,
                "modality_offset": 0,
                "modality_source_length": len(prompt_ids),
                "pad_token_id": prompt_ids[0],
                "hash_id": int(fingerprint[:8], 16) & 0x7FFFFFFF,
                "request_step": 0,
                "max_new_tokens": 1,
            }
        )
        joined = next(super().join_input(meta, join_inputs))
        values = self.memory_manager.get_real_tensor(joined)
        self._conditioning[str(meta.session_id)] = fingerprint
        return int(values["prefill_len"]), int(values["kv_prefix_len"])

    async def join_input(self, meta: RequestMeta, input_params: Dict[str, Any]):
        """Materialize the exact one-position input for every duplex frame.

        The first call appends conditioning plus the initial live seam. Every
        later call replaces the sampled pending tail with the now-available
        user cb0, preserving ``history_len`` while making its embedding and
        content hash authoritative before ``generate`` performs one extend.
        """
        values = self.memory_manager.get_real_tensor(input_params)
        user_codes = code_row(values["user_codes"], name="user codes")
        sequence_no = int(values.get("frame_sequence_no", 0))
        operation = str(values.get("operation", "frame"))
        requested_prefill = bool(values.get("requested_prefill", False))
        session_id = str(meta.session_id)

        try:
            if operation == "reset":
                history_len = self._history_length(session_id, truncate_len=0)
                self._agent_delay.pop(session_id, None)
                self._previous_user.pop(session_id, None)
                self._pending_audio_rows.pop(session_id, None)
                self._live_feedback_joined.pop(session_id, None)
                self._conditioning.pop(session_id, None)
                self._reset_required.discard(session_id)
            else:
                if session_id in self._reset_required:
                    raise RuntimeError(
                        "the previous frame was cancelled or failed after "
                        "stateful work; continue with operation='reset'"
                    )
                cached = self._pending_audio_rows.get(session_id)
                if cached is not None and cached[0] + 1 == sequence_no:
                    history_len = cached[4]
                else:
                    history_len = self._history_length(session_id)

            actual_prefill = history_len == 0
            if requested_prefill != actual_prefill:
                raise ValueError(
                    "requested_prefill conflicts with authoritative history: "
                    f"requested={requested_prefill} history_len={history_len}"
                )

            extra = _json_object(values.get("input_extra_infos"))
            prompt_ids = [int(item) for item in values.get("prompt_token_ids", [])]
            if actual_prefill:
                history_len, kv_prefix_len = await self._append_initial_prompt(
                    meta, extra, prompt_ids
                )
                self._live_feedback_joined[session_id] = True
                self._decoder_reset_pending.add(session_id)
            else:
                persona = str(extra.get("persona") or extra.get("text_prompt") or "")
                voice = str(extra.get("voice") or extra.get("voice_prompt") or "")
                if persona or voice:
                    requested = hashlib.blake2b(
                        f"{voice or 'NATF2.pt'}\0{persona or 'You are a helpful, natural spoken-dialogue assistant.'}".encode(
                            "utf-8"
                        ),
                        digest_size=20,
                    ).hexdigest()
                    stable = self._conditioning.get(session_id)
                    if stable is not None and stable != requested:
                        raise ValueError(
                            "voice/persona cannot change inside a live session; "
                            "reset first"
                        )
                history_len, kv_prefix_len = await self._finalize_pending_frame(
                    meta,
                    history_len=history_len,
                    sequence_no=sequence_no,
                    user_codes=user_codes,
                )

            yield self.memory_manager.wrap_output_for_return(
                {
                    "prefill_len": history_len,
                    "kv_prefix_len": kv_prefix_len,
                    "actual_prefill": actual_prefill,
                }
            )
        except BaseException:
            # join_input mutates session history before generate. Any failure
            # after entering this interface requires an explicit reset rather
            # than guessing which version of the pending row is visible.
            self._reset_required.add(session_id)
            raise

    @staticmethod
    def _last_audio_row(value: Any) -> torch.Tensor:
        codes = torch.as_tensor(value, dtype=torch.long).detach().cpu()
        if codes.ndim == 1:
            return code_row(codes, name="model audio codes")
        if codes.shape[-1] != CODEBOOKS:
            raise RuntimeError(
                f"model audio_codes must end in width {CODEBOOKS}, got {codes.shape}"
            )
        return code_row(codes.reshape(-1, CODEBOOKS)[-1], name="model audio codes")

    async def _generate_admitted(
        self,
        meta: RequestMeta,
        input_params: Dict[str, Any],
        lease: _GenerateLease,
    ):
        """Run all Moshi session state transitions under the base lease."""
        values = self.memory_manager.get_real_tensor(input_params)
        user_codes = code_row(values["user_codes"], name="user codes")
        sequence_no = int(values.get("frame_sequence_no", 0))
        generation_id = str(values.get("generation_id") or meta.session_id)
        session_final = bool(values.get("session_final", False))
        session_id = str(meta.session_id)
        history_len = int(values["prefill_len"])
        kv_prefix_len = int(values["kv_prefix_len"])
        actual_prefill = bool(values.get("actual_prefill", False))
        authoritative_len = self._history_length(session_id)
        if authoritative_len != history_len:
            raise RuntimeError(
                "PersonaPlex join/generate history boundary changed: "
                f"joined={history_len} authoritative={authoritative_len}"
            )
        if not 0 <= kv_prefix_len <= history_len:
            raise ValueError(
                "invalid PersonaPlex KV prefix boundary: "
                f"kv_prefix_len={kv_prefix_len} history_len={history_len}"
            )
        extra = _json_object(values.get("input_extra_infos"))

        sampling = _json_object(values.get("sampling_params"))
        sampling["max_new_tokens"] = 1
        # This is per-call teacher forcing, not another temporal position.  The
        # model's sample hook writes the aligned user row into RequestCache at
        # the same position as its sampled model row.
        extra.update(
            {
                "moshi_current_user_codes": user_codes.tolist(),
                "moshi_previous_user_codes": self._previous_user.get(
                    session_id, torch.tensor(SINE_TOKENS, dtype=torch.long)
                ).tolist(),
                "moshi_frame_sequence_no": sequence_no,
                "moshi_requested_prefill": actual_prefill,
                "moshi_first_live_frame": sequence_no == 0,
                "moshi_generation_id": generation_id,
                "moshi_feedback_joined": self._live_feedback_joined.pop(
                    session_id, True
                ),
            }
        )
        native_inputs = {
            "prefill_len": history_len,
            "kv_prefix_len": kv_prefix_len,
            "max_new_tokens": 1,
            "sampling_params": json.dumps(sampling),
            "input_extra_infos": json.dumps(extra, ensure_ascii=False),
        }

        text_parts: list[str] = []
        token_ids: list[int] = []
        raw_agent: torch.Tensor | None = None
        sampled_feedback: torch.Tensor | None = None
        try:
            # As with the composite join above, the base SGLang role normally
            # receives transport-wrapped graph inputs.  Preserve that contract
            # when dispatching to it locally from the unified Moshi generate
            # method.
            wrapped_native_inputs = self.memory_manager.wrap_output_for_return(
                native_inputs
            )
            base_iterator = super()._generate_admitted(
                meta, wrapped_native_inputs, lease
            )
            try:
                saw_finish = False
                async for wrapped in base_iterator:
                    frame = self.memory_manager.get_real_tensor(wrapped)
                    text = frame.get("output_text")
                    if text:
                        text_parts.append(str(text))
                    ids = frame.get("output_tokens")
                    if ids is not None:
                        token_ids.extend(
                            int(item)
                            for item in torch.as_tensor(ids).reshape(-1)
                        )
                    if frame.get(AUDIO_CODES_KEY) is not None:
                        raw_agent = self._last_audio_row(frame[AUDIO_CODES_KEY])
                    if frame.get(HISTORY_INPUT_EMBS_KEY) is not None:
                        sampled_feedback = torch.as_tensor(
                            frame[HISTORY_INPUT_EMBS_KEY]
                        )
                    if frame.get("finish"):
                        saw_finish = True
                        break
                if not saw_finish:
                    raise RuntimeError(
                        "PersonaPlex base generation ended without a finish frame"
                    )

                if raw_agent is None:
                    raise RuntimeError(
                        "PersonaPlex external model did not publish the "
                        "audio_codes server tensor"
                    )
                if not isinstance(sampled_feedback, torch.Tensor):
                    raise RuntimeError(
                        "PersonaPlex external model did not publish the "
                        "history feedback embedding"
                    )
                sampled_feedback = sampled_feedback.reshape(-1, sampled_feedback.shape[-1])
                if sampled_feedback.shape[0] != 1:
                    raise RuntimeError(
                        "PersonaPlex history feedback must contain exactly one row"
                    )
                delay = self._agent_delay.setdefault(
                    session_id, AgentDelayState()
                )
                aligned = delay.push(raw_agent)
                self._previous_user[session_id] = user_codes
                if not token_ids:
                    raise RuntimeError(
                        "PersonaPlex generation produced no text token for the pending row"
                    )
                self._pending_audio_rows[session_id] = (
                    sequence_no,
                    int(token_ids[-1]),
                    raw_agent.clone(),
                    user_codes.clone(),
                    history_len + 1,
                    sampled_feedback[0].clone(),
                )
                output: dict[str, Any] = {
                    "output_text": "".join(text_parts)
                    or self._decode_text_tokens(token_ids),
                    "output_tokens": token_ids,
                    "text_sequence_no": sequence_no,
                    "model_metadata": json.dumps(
                        {
                            "schema_version": 1,
                            "history_position": history_len,
                            "prefill": actual_prefill,
                            "warmup": aligned is None,
                            "user_codes": user_codes.tolist(),
                        },
                        separators=(",", ":"),
                    ),
                }
                if aligned is not None:
                    audio_sequence_no, aligned_codes = aligned
                    output.update(
                        {
                            # Eight scalar codec IDs are cheaper and clearer as
                            # inline control data. Passing this tiny owned CPU
                            # tensor through the shared-pool wrapper performs a
                            # pool scan and emits a warning on every 80 ms tick.
                            "audio_codes": aligned_codes.tolist(),
                            "sequence_no": audio_sequence_no,
                            "is_final": session_final,
                            "frame_count": 1,
                            "generation_id": generation_id,
                            "decoder_context": json.dumps(
                                {
                                    "sample_rate": 24000,
                                    "frame_samples": 1920,
                                    "generation_id": generation_id,
                                    "reset_stream": session_id
                                    in self._decoder_reset_pending,
                                }
                            ),
                        }
                    )
                    self._decoder_reset_pending.discard(session_id)
                elif session_final:
                    raise ValueError(
                        "cannot finalize before Moshi has a successor frame"
                    )
                if session_final:
                    self._agent_delay.pop(session_id, None)
                    self._pending_audio_rows.pop(session_id, None)
                    self._live_feedback_joined.pop(session_id, None)
                    self._reset_required.add(session_id)
                yield self.memory_manager.wrap_output_for_return(output)
            finally:
                await close_async_iterator(base_iterator)
        except GeneratorExit:
            raise
        except BaseException:
            self._reset_required.add(session_id)
            raise

    def cancel_generate(self, session_id: str, gc_id: str) -> None:
        # The graph cancellation hook can abort SGLang immediately.  Mimi encode
        # may already have advanced before this hook runs, so continuing without
        # a reset would mix two different clocks.
        self._reset_required.add(str(session_id))
        self._pending_audio_rows.pop(str(session_id), None)
        self._live_feedback_joined.pop(str(session_id), None)
        super().cancel_generate(session_id, gc_id)


__all__ = [
    "AUDIO_CODES_KEY",
    "MODEL_CODES_KEY",
    "PersonaPlexMoshiRole",
    "USER_CODES_KEY",
]
