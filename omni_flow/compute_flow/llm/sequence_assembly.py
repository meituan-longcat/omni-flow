"""Compute-side sequence assembly for unified generate.

Entry-owned ``parse_request`` emits the text template and encoder facets.
``SglangBackend.generate`` owns session admission and calls the private assembly
hook after fan-in. There are no public join_input/merge_input interfaces.

Assembly preserves real model IDs separately from content hashes, validates
modality offsets, authors aligned tensors and model-specific position metadata.
With history enabled it obtains one v2 input lease and stages the new rows;
generate prepare consumes that lease, resolves KV and reserves output space.
Without history, the same assembled rows go directly to KV-only generation.

Storage, producer fences and atomic history/KV publication belong to the native
Data Flow v2 provider. See data_flow_v2/COMPUTE_PROTOCOL.md.
"""
from omni_flow.utils.native_runtime.hook_adapters import async_implementation
from omni_flow.utils.native_runtime.calls import run, run_async, adapter_call, paired_adapter_call

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from omni_flow.control_flow.sdk.role import RequestMeta
from omni_flow.data_flow.client.protocol.sequence_schema import (
    SequenceSchemaError,
    PersistedSequenceSchema,
)
from omni_flow.data_flow.client.resources import synchronize_output_tensors_for_publication
from omni_flow.data_flow.client.protocol.sequence import PrepareRequest, PublishRequest, sequence_io
from omni_flow.data_flow.client.types import AllocationInfo
from omni_flow.utils import logging

from omni_flow.compute_flow.llm.request_preparation import RequestParsingMixin

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JoinModalitySegment:
    """One prompt-ordered modality item and its originating graph facet.

    The graph runtime keeps fields from one ``inputs_or`` facet together.  A
    segment preserves that association while the joiner reorders independently
    scheduled encoder results by their prompt offsets.  Model hooks can ask the
    common joiner for a named companion (for example Qwen deepstack rows)
    without maintaining a framework field-name registry.
    """

    source_offset: int
    source_length: int
    pad_token_id_or_ids: Any
    hash_id_or_ids: Any
    embedding: Any
    group_index: int
    item_index: int
    item_count: int
    item_embedding_lengths: Tuple[int, ...]
    group: Mapping[str, Any]


class PreprocessMixin(RequestParsingMixin):
    """Compute-side input assembly with a legacy request-parsing adapter.

    Production graphs execute parsing through Entry RequestParser. This host
    retains the engine tokenizer adapter for BOS handling and old integrations;
    fan-in, history staging, tensor placement and KV admission stay local.
    Entry exports startup assets independently and does not inherit this adapter.
    """

    async def parse_request(self, meta, input_params):
        async for frame in super().parse_request(meta, input_params):
            yield frame

    from omni_flow.compute_flow.entry.preprocess.tokenizer import initialize_preprocessing as _initialize_preprocessing
    parse_request._omni_initialize = _initialize_preprocessing

    # Host-owned placement for tensors newly produced by join_input. CPU is
    # the backward-compatible default; accelerator-backed models set this once
    # during initialization and use it throughout their forward implementation.
    compute_device = "cpu"

    # Parsing defaults (modality token keys and request schema) are inherited
    # from the Compute request preparation adapter; model-specific subclasses may override them.

    def _select_kv_clip_source(
        self, *, input_params: Dict[str, Any], truncate_len: Optional[int],
    ) -> Optional[int]:
        """Model hook for an old immutable KV page at a rollback boundary."""
        return None

    def _build_join_aux_inputs(
        self, *, input_params: Dict[str, Any], final_ids: List[int],
        final_ranges: List[Tuple[int, int]],
        join_segments: Sequence[JoinModalitySegment] = (),
        req_id: str, session_id: str,
    ) -> Dict[str, torch.Tensor]:
        """Build model-specific dense per-token join inputs.

        ``join_segments`` is already in prompt order and retains the graph
        facet that produced each primary embedding.  Use
        ``_join_segment_companions`` for an explicitly consumed auxiliary
        field; the framework never guesses token alignment from a name or
        tensor shape.
        """
        return {}

    def _finalize_join_sequence(
        self, *, input_params: Dict[str, Any], input_ids: List[int],
        hash_ids: List[int], modality_ranges: List[Tuple[int, int]],
        join_segments: Sequence[JoinModalitySegment] = (),
    ) -> Tuple[List[int], List[int]]:
        """Apply a model-specific final transform to an assembled join.

        Most models use content-addressed modality hash IDs unchanged.  A
        model may override this hook when its execution contract deliberately
        forbids prefix reuse (for example, a fully bidirectional prefill),
        without having to reimplement the generic join_input machinery.
        Implementations must preserve sequence length and modality ranges.
        """
        del input_params, modality_ranges, join_segments
        return input_ids, hash_ids


    def _get_request_model_options(self):
        return self.server_args

    def _get_request_hf_config(self):
        return self._runtime_model_config.hf_config

    def _get_tokenizer(self):
        """Return the tokenizer used by ``_messages_to_prompt_ids`` and
        modality-token-id resolution. Default: ``self.engine.tokenizer_manager.tokenizer``
        (LLM). Subclasses without a sglang engine (e.g. diffusion) should
        return None or a duck-typed shim — the mixin tolerates None.
        """
        engine = getattr(self, "engine", None)
        if engine is None:
            return None
        try:
            from omni_flow.compute_flow.entry.preprocess.tokenizer import request_tokenizer
            return request_tokenizer(self, engine.tokenizer_manager.tokenizer)
        except AttributeError:
            return None


    # ── 请求解析（OpenAI messages → prompt_ids + 多模态数据列表） ─────────────


    # ── parse_request ─────────────────────────────────────────────────────────


    # ── sequence schema 补齐与张量归一化 ────────────────────────────────────
    def _complete_history_tensors(
        self,
        values: Dict[str, Any],
        row_count: int,
    ) -> Dict[str, torch.Tensor]:
        """Validate and complete one atomic sequence-schema row group."""

        schema = getattr(self, "_history_schema", None)
        if not isinstance(schema, PersistedSequenceSchema):
            raise RuntimeError(
                "persisted sequence schema is required but was not initialized"
            )
        defaults = getattr(self, "request_cache_input_defaults", {}) or {}
        return dict(
            schema.complete_tensors(
                values,
                row_count,
                defaults=defaults,
                sparse_defaults=getattr(self, "request_cache_config", {}).get(
                    "request_cache_sparse_input_names", ()),
            )
        )

    def _assemble_offset_input_steps(
        self, *, name, rows, dtype, post_shape, ranges, values, req_id, session_id,
    ):
        """Preserve explicit encoder ranges for sparse fields; pad dense callers."""
        if len(ranges) != len(values):
            raise ValueError(f"{name} source/range count mismatch")
        segments = []
        previous = 0
        for (start, end), value in zip(ranges, values):
            if not 0 <= previous <= start <= end <= rows:
                raise ValueError(f"{name} overlapping or out-of-range segments")
            value = torch.as_tensor(value)
            if tuple(value.shape) != (end-start, *post_shape):
                raise ValueError(f"{name} token shape does not match schema")
            previous = end
            segments.append(dict(offset=start, tensor=value))
        if name in getattr(self, "request_cache_config", {}).get("request_cache_sparse_input_names", ()):
            # Dense copy_ converts to the declared dtype. Sparse descriptors
            # must carry the same actual dtype into native forward staging.
            for segment in segments:
                segment["tensor"] = segment["tensor"].to(dtype=dtype)
            return dict(rows=rows, dtype=str(dtype).removeprefix("torch."),
                        post_shape=list(post_shape), segments=segments)
        dense, = yield adapter_call(self.memory_manager, "create_outputs", [dict(
            param_name=name, req_id=req_id, session_id=session_id,
            shape=(rows, *post_shape), dtype=dtype, device=self.compute_device,
        )])
        dense.zero_()
        for segment in segments:
            start, tensor = segment["offset"], segment["tensor"]
            dense[start:start+len(tensor)].copy_(tensor)
        return dense

    def _materialize_graph_exports_steps(self, meta, values, *, req_id, session_id):
        """Honor dense graph tensor exports without changing sparse history storage.

        Segmented descriptors are an in-process input ABI. Their tensor views
        cannot be serialized as JSON by graph publication. Only fields declared
        as graph outputs require an owned, zero-filled dense transport buffer.
        """
        exports = set(meta.config_from_graph.get("sequence_output_fields", {}))
        exports.update(meta.config_from_graph.get("terminal_output_fields", {}))
        selected = {name: value for name, value in values.items()
                    if name in exports and isinstance(value, dict) and "segments" in value}
        if not selected:
            return
        outputs = yield adapter_call(self.memory_manager, "create_outputs", [
            {"param_name": name, "req_id": req_id, "session_id": session_id,
             "shape": (value["rows"], *value["post_shape"]),
             "dtype": getattr(torch, value["dtype"].removeprefix("torch.")),
             "device": str(self.compute_device)}
            for name, value in selected.items()
        ])
        if len(outputs) != len(selected) or any(value is None for value in outputs):
            raise RuntimeError("native graph export batch has incomplete coverage")
        from omni_flow.compute_flow.utils.request_inputs import input_segments
        for (name, value), target in zip(selected.items(), outputs, strict=True):
            target.zero_()
            for left, right, source in input_segments(
                    {name: value}, 0, name, 0, value["rows"], skip_omitted=True):
                target[left:right].copy_(source)
            values[name] = target
        synchronize_output_tensors_for_publication(outputs)

    def _author_history_tensor(self, *args, **kwargs):
        return run(self._author_history_tensor_steps(*args, **kwargs))

    @async_implementation(_author_history_tensor)
    async def _author_history_tensor_async(self, *args, **kwargs):
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._author_history_tensor_steps(*args, **kwargs), native, business_steps=True)

    def _author_history_tensor_steps(
        self,
        field_name: str,
        value: torch.Tensor,
        row_count: int,
        *,
        req_id: str,
        session_id: str,
        output_name: str,
    ) -> torch.Tensor:
        """Materialize one supplied history field in its storage dtype.

        Encoder and tokenizer transport dtypes are implementation details
        (for example Hunyuan VAE embeddings arrive as float16 and SGLang token
        IDs as int64).  Persisted history instead follows the frozen request
        cache schema.  Normalize only at this explicit writer boundary and use
        ``create_output`` for converted rows so the new tensor remains owned by
        MemoryManager.  ``_complete_history_tensors`` still performs the final
        strict validation and is intentionally not made coercive.
        """

        schema = getattr(self, "_history_schema", None)
        if not isinstance(schema, PersistedSequenceSchema):
            raise RuntimeError(
                "persisted sequence schema is required but was not initialized"
            )
        field = schema.field(field_name)
        if isinstance(value, dict) and "segments" in value:
            authored = dict(value, dtype=str(field.dtype).removeprefix("torch."), post_shape=list(field.post_shape), segments=[])
            for index, segment in enumerate(value["segments"]):
                tensor = segment["tensor"]
                converted = yield from self._author_history_tensor_steps(
                    field_name, tensor, len(tensor), req_id=req_id, session_id=session_id,
                    output_name=f"{output_name}_segment_{index}",
                )
                authored["segments"].append(dict(offset=segment["offset"], tensor=converted))
            return authored
        if not isinstance(value, torch.Tensor):
            raise SequenceSchemaError(
                f"history field {field.name!r} must be a tensor"
            )
        if tuple(value.shape) not in field.accepted_value_shapes(row_count):
            raise SequenceSchemaError(
                f"history field {field.name!r} shape={tuple(value.shape)}; "
                f"expected one of {field.accepted_value_shapes(row_count)}"
            )
        if value.dtype == field.dtype:
            return value

        def _integer_bounds(dtype):
            try:
                return torch.iinfo(dtype)
            except TypeError:
                return None

        source_bounds = _integer_bounds(value.dtype)
        target_bounds = _integer_bounds(field.dtype)
        if source_bounds is not None and target_bounds is not None:
            if value.numel() > 0:
                source_min = int(value.min().item())
                source_max = int(value.max().item())
                if source_min < target_bounds.min or source_max > target_bounds.max:
                    raise SequenceSchemaError(
                        f"history field {field.name!r} cannot represent source "
                        f"range [{source_min}, {source_max}] as {field.dtype}"
                    )
        elif not (
            value.dtype.is_floating_point and field.dtype.is_floating_point
        ):
            raise SequenceSchemaError(
                f"history field {field.name!r} cannot author {value.dtype} "
                f"transport rows as {field.dtype} storage rows"
            )

        authored, = yield adapter_call(self.memory_manager, "create_outputs", [dict(
            param_name=output_name, req_id=req_id, session_id=session_id,
            shape=tuple(value.shape), dtype=field.dtype, device="cpu",
        )])
        # copy_ performs the dtype conversion directly into MM-owned storage;
        # avoid a process-heap ``value.to(dtype=...)`` intermediate.
        authored.copy_(value)
        return authored

    def _build_history_session_metadata(
        self, *, session_id: str, req_id: str, prefix_len: int,
        extend_len: int, is_text: bool,
        input_params: Dict[str, Any], frame_index: int,
        assembled_input_ids: Optional[List[int]] = None,
        modality_ranges: Optional[List[Tuple[int, int]]] = None,
    ) -> Optional[Tuple[str, Any]]:
        """Return ``(namespace, value)`` committed with the history append.

        The generate assembler invokes this once for the complete sequence
        and supplies the optional
        ``assembled_input_ids`` and ``modality_ranges`` arguments. Range
        offsets are relative to ``prefix_len``. This lets a model persist
        compact attention-block metadata without modifying the request or
        replacing either common preprocessing implementation.
        """
        return None

    @staticmethod
    def _join_as_list(value):
        """Normalize one fan-in field to its per-frame value list."""
        if value is None:
            return []
        return value if isinstance(value, list) else [value]

    @staticmethod
    def _join_int_list(value):
        """Flatten transported scalar metadata into Python integers."""
        if value is None:
            return []
        if isinstance(value, torch.Tensor):
            return [int(item) for item in value.reshape(-1).tolist()]
        if isinstance(value, (list, tuple)):
            result = []
            for item in value:
                result.extend(PreprocessMixin._join_int_list(item))
            return result
        return [int(value)]

    @classmethod
    def _join_segment_companions(
        cls,
        join_segments: Sequence[JoinModalitySegment],
        *,
        field: str,
    ) -> List[Any]:
        """Resolve one explicitly requested facet companion in prompt order.

        Association comes from the graph facet that produced the primary
        embedding, never from a field-name registry or shape-only discovery.
        A facet may provide one value per item, or one packed tensor whose
        first dimension is partitioned by the already-resolved embedding row
        lengths.  Facets without ``field`` are skipped (for example audio in a
        visual-deepstack join); partial or ambiguous coverage fails closed.
        """

        resolved_groups: Dict[Tuple[int, str], List[Any]] = {}
        result: List[Any] = []
        for segment in join_segments:
            raw = segment.group.get(field)
            if raw is None:
                continue
            cache_key = (segment.group_index, field)
            values = resolved_groups.get(cache_key)
            if values is None:
                values = cls._join_as_list(raw)
                if segment.item_count == 1:
                    if len(values) != 1:
                        raise ValueError(
                            "join_input companion value/item count mismatch: "
                            f"group={segment.group_index} field={field!r} "
                            f"values={len(values)} items=1"
                        )
                elif len(values) == 1:
                    packed = values[0]
                    if (
                        isinstance(packed, torch.Tensor)
                        and packed.ndim > 0
                        and sum(segment.item_embedding_lengths)
                        == int(packed.shape[0])
                    ):
                        values = list(
                            packed.split(segment.item_embedding_lengths, dim=0)
                        )
                if len(values) != segment.item_count:
                    raise ValueError(
                        "join_input companion value/item count mismatch: "
                        f"group={segment.group_index} field={field!r} "
                        f"values={len(values)} items={segment.item_count}"
                    )
                resolved_groups[cache_key] = values
            result.append(values[segment.item_index])
        return result

    @classmethod
    def _join_aligned_token_vectors(cls, value, embeddings):
        """Return per-embedding token vectors when rows are sequence aligned."""
        if not embeddings:
            return None
        if isinstance(value, torch.Tensor):
            if len(embeddings) != 1 or value.ndim == 0:
                return None
            values = [value]
        elif isinstance(value, (list, tuple)):
            # ``wrap_output_for_return`` serializes a CPU token vector as a
            # flat scalar list.  Preserve that one-vector meaning for one
            # packed embedding instead of interpreting every token as a
            # separate modality item.  A one-element list remains the legacy
            # scalar/broadcast form because the two representations would be
            # ambiguous for a single-row embedding.
            if (
                len(embeddings) == 1
                and len(value) > 1
                and all(
                    not isinstance(item, (torch.Tensor, list, tuple))
                    for item in value
                )
            ):
                values = [value]
            else:
                if (
                    len(value) != len(embeddings)
                    or any(
                        not isinstance(item, torch.Tensor) or item.ndim == 0
                        for item in value
                    )
                ):
                    return None
                values = value
        else:
            return None
        candidates = [cls._join_int_list(item) for item in values]
        if any(
            len(items) != int(embedding.shape[0])
            for items, embedding in zip(candidates, embeddings)
        ):
            return None
        return candidates

    def _assemble_generate_input(self, meta: RequestMeta, input_params):
        """Assemble full text plus offset-aware modality facets, then stage v2 history."""
        try:
            yield from self._prepare_input_impl(meta, input_params)
        except Exception:
            logger.exception("prepare_input failed: session=%s request=%s", meta.session_id, meta.gc_id)
            raise

    @async_implementation(_assemble_generate_input)
    async def _assemble_generate_input_async(self, meta, input_params):
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        from omni_flow.utils.native_runtime.callbacks import close_async_iterator, is_async_callable
        from omni_flow.utils.native_runtime.calls import invoke_business
        import omni_flow_data_flow_v2_native as native
        # Request IO overrides must declare suspension explicitly; do not hide
        # a synchronous MM wait inside a business worker.
        custom_prepare = not is_default_hook(self._prepare_input_impl, PreprocessMixin._prepare_input_impl)
        custom_join = not is_default_hook(self._join_input_values, PreprocessMixin._join_input_values)
        if custom_prepare or custom_join:
            callback = self._prepare_input_impl if custom_prepare else self._join_input_values
            if not is_async_callable(callback):
                raise TypeError("request input preparation overrides must be async functions")
            values = input_params
            if not custom_prepare:
                from omni_flow.utils.native_runtime.calls import invoke_memory_method
                values = await invoke_memory_method(native, self.memory_manager, "get_real_tensor", (input_params,))
            iterator = await invoke_business(native, callback, (meta, values), stream=True)
            try:
                async for frame in iterator:
                    yield frame
            finally:
                await close_async_iterator(iterator, native=native)
            return
        import omni_flow_data_flow_v2_native as native
        def prepare():
            real_inputs = yield adapter_call(self.memory_manager, "get_real_tensor", input_params)
            return (yield from self._join_input_steps(meta, real_inputs))
        yield await run_async(prepare(), native, business_steps=True)

    def _prepare_input_impl(self, meta: RequestMeta, input_params: Dict[str, AllocationInfo]):
        """Build one final token sequence after all modality encoders finish.

        ``activate_by_count`` supplies one dict per active ``inputs_or`` facet.
        Keeping those dicts separate preserves the association between each
        modality embedding and its offset/length/pad/hash metadata. Scalar
        pad/hash values broadcast within a facet; vector values select a
        different value per embedding. Some sequence-aligned encoders return
        one input-ID/hash-ID vector per dense embedding instead. When both
        vectors match the embedding rows exactly, they replace the source span
        verbatim rather than being interpreted as per-item scalar metadata.

        Offsets refer to the untouched chat-template token stream. Each source
        placeholder span is replaced by ``emb.shape[0]`` pad tokens, which also
        determines the shifted final offsets of all following spans.
        """
        real_inputs = self.memory_manager.get_real_tensor(input_params)
        yield from self._join_input_values(meta, real_inputs)

    def _join_input_values(self, meta: RequestMeta, real_inputs):
        yield run(self._join_input_steps(meta, real_inputs))

    def _join_input_steps(self, meta, real_inputs):
        """Assemble materialized inputs, including model-local typed layouts.

        Internal adapters use the same assembler without allocating a temporary
        graph edge merely to encode and immediately decode their local tensors.
        """
        session_id, req_id = meta.session_id, meta.gc_id
        groups = real_inputs if isinstance(real_inputs, list) else [real_inputs]
        ip: Dict[str, Any] = {}
        for group in groups:
            for key, value in group.items():
                ip.setdefault(key, value)

        raw_ids = ip.get("full_text_ids")
        if isinstance(raw_ids, list) and len(raw_ids) == 1 and not isinstance(raw_ids[0], int):
            raw_ids = raw_ids[0]
        if isinstance(raw_ids, torch.Tensor):
            template_ids = [int(x) for x in raw_ids.view(-1).tolist()]
        else:
            template_ids = [int(x) for x in (raw_ids or [])]
        if not template_ids:
            raise ValueError("join_input requires non-empty full_text_ids")

        embedding_names = (
            "modality_emb",
            "ext_emb",
            "visual_emb",
            "image_emb",
            "audio_emb",
            "video_emb",
        )
        modality_rows: List[JoinModalitySegment] = []
        emb_values: List[Any] = []
        for group_index, group in enumerate(groups):
            emb_name = next(
                (name for name in embedding_names if group.get(name) is not None),
                None,
            )
            if emb_name is None:
                continue
            group_embs = self._join_as_list(group[emb_name])
            aligned = {
                field: self._join_int_list(group.get(field))
                for field in (
                    "modality_offset",
                    "modality_source_length",
                    "pad_token_id",
                    "hash_id",
                )
            }
            expected_count = len(aligned["modality_offset"])
            # Some transports concatenate a facet's conditioning rows while
            # retaining one offset/source-length entry per original item.
            # Recover the item boundaries only when the source lengths exactly
            # partition that tensor; graph-native grouped tensors remain
            # untouched.
            if len(group_embs) == 1 and len(group_embs) != expected_count:
                packed = group_embs[0]
                source_lengths = aligned["modality_source_length"]
                if expected_count == 0 and isinstance(packed, torch.Tensor) and packed.shape[0] == 0:
                    group_embs = []
                elif (
                    isinstance(packed, torch.Tensor)
                    and len(source_lengths) == expected_count
                    and sum(source_lengths) == int(packed.shape[0])
                ):
                    group_embs = list(packed.split(source_lengths, dim=0))
            aligned_pad_ids = self._join_aligned_token_vectors(
                group.get("pad_token_id"), group_embs
            )
            aligned_hash_ids = self._join_aligned_token_vectors(
                group.get("hash_id"), group_embs
            )
            has_aligned_tokens = (
                aligned_pad_ids is not None and aligned_hash_ids is not None
            )
            for field in (
                "modality_offset", "modality_source_length",
                "pad_token_id", "hash_id",
            ):
                if has_aligned_tokens and field in ("pad_token_id", "hash_id"):
                    continue
                values = aligned[field]
                if len(values) == 1 and len(group_embs) > 1:
                    values = values * len(group_embs)
                if len(values) != len(group_embs):
                    raise ValueError(
                        "join_input grouped modality field count mismatch: "
                        f"group={group_index} emb={len(group_embs)} "
                        f"{field}={len(values)}"
                    )
                aligned[field] = values
            item_embedding_lengths = tuple(
                int(embedding.shape[0]) for embedding in group_embs
            )
            for index, emb in enumerate(group_embs):
                modality_rows.append(
                    JoinModalitySegment(
                        source_offset=int(aligned["modality_offset"][index]),
                        source_length=int(
                            aligned["modality_source_length"][index]
                        ),
                        pad_token_id_or_ids=(
                            aligned_pad_ids[index]
                            if has_aligned_tokens
                            else int(aligned["pad_token_id"][index])
                        ),
                        hash_id_or_ids=(
                            aligned_hash_ids[index]
                            if has_aligned_tokens
                            else int(aligned["hash_id"][index])
                        ),
                        embedding=emb,
                        group_index=group_index,
                        item_index=index,
                        item_count=len(group_embs),
                        item_embedding_lengths=item_embedding_lengths,
                        group=group,
                    )
                )
                emb_values.append(emb)

        declared_count = ip.get("modality_count", len(modality_rows))
        if isinstance(declared_count, (list, tuple)):
            declared_count = sum(int(value) for value in declared_count)
        if isinstance(declared_count, torch.Tensor):
            declared_count = declared_count.sum().item()
        declared_count = int(declared_count)
        if len(modality_rows) != declared_count:
            raise ValueError(
                "join_input modality count mismatch: "
                f"declared={declared_count} assembled={len(modality_rows)}"
            )

        logger.info(
            f"[join_input.enter] session={session_id} rid={req_id} "
            f"template_len={len(template_ids)} declared_count={declared_count} "
            f"groups={len(groups)} emb_shapes={[tuple(x.shape) for x in emb_values]}"
        )

        from omni_flow_data_flow_v2_native import assemble_modality_input

        final_ids, final_hash_ids, final_ranges, order = assemble_modality_input(
            template_ids,
            [
                (item.source_offset, item.source_length, int(item.embedding.shape[0]),
                 item.pad_token_id_or_ids, item.hash_id_or_ids)
                for item in modality_rows
            ],
            declared_count,
        )
        # The native plan returns original facet indices; tensor ownership and
        # model hook metadata must follow exactly the same ordering.
        segments = [modality_rows[index] for index in order]
        ordered_emb_values = [item.embedding for item in segments]

        original_token_count = len(final_ids)
        final_ids, final_hash_ids = self._finalize_join_sequence(
            input_params=ip,
            input_ids=final_ids,
            hash_ids=final_hash_ids,
            modality_ranges=final_ranges,
            join_segments=segments,
        )
        final_ids = [int(token_id) for token_id in final_ids]
        final_hash_ids = [int(hash_id) for hash_id in final_hash_ids]
        if (
            len(final_ids) != original_token_count
            or len(final_hash_ids) != original_token_count
        ):
            raise ValueError(
                "join sequence finalizer must preserve sequence length: "
                f"before={original_token_count} input_ids={len(final_ids)} "
                f"hash_ids={len(final_hash_ids)}"
            )

        token_count = len(final_ids)
        step = ip.get("request_step")
        if isinstance(step, (list, tuple)):
            step = step[0] if step else None
        if isinstance(step, torch.Tensor):
            step = step.item()
        step = int(step) if step is not None and int(step) >= 0 else None
        base_offset = 0

        logger.info(
            f"[join_input.assembled] session={session_id} rid={req_id} "
            f"token_count={token_count} modality_ranges={final_ranges}"
        )
        hidden_size = int(ordered_emb_values[0].shape[1]) if ordered_emb_values else 0
        emb_dtype = ordered_emb_values[0].dtype if ordered_emb_values else None
        if ordered_emb_values and any(
            int(emb.shape[1]) != hidden_size for emb in ordered_emb_values
        ):
            raise ValueError("join_input modality embedding hidden sizes differ")
        if hidden_size <= 0 and bool(getattr(self, "_always_dense_join_emb", False)):
            for name, dtype, dim in getattr(self, "all_cache_info", ()):
                if name == self.input_embs_key:
                    hidden_size, emb_dtype = int(dim), dtype
                    break
        # A stateless single-modality encoder may already publish the exact
        # dense sequence consumed by the model (Llama-MoE ASR includes its
        # user/prompt/audio/assistant rows in one tensor). Reuse that shared
        # allocation instead of allocating, zeroing and copying an identical
        # joined embedding. History mode and mixed/text-bearing layouts keep
        # using the generic assembly path.
        sparse_names = getattr(self, "request_cache_config", {}).get(
            "request_cache_sparse_input_names", ()
        )
        sparse_embedding = bool(sparse_names) and self.input_embs_key in sparse_names
        reused_joined_emb = None
        if (
            hidden_size > 0
            and len(segments) == 1
            and final_ranges == [(0, token_count)]
            and tuple(ordered_emb_values[0].shape) == (token_count, hidden_size)
            and ordered_emb_values[0].device.type == "cpu"
        ):
            reused_joined_emb = ordered_emb_values[0]
        output_specs = [
            {
                "param_name": "joined_input_ids", "req_id": req_id,
                "session_id": session_id, "shape": (token_count,),
                "dtype": torch.int32, "device": "cpu",
            },
            {
                "param_name": "joined_hash_ids", "req_id": req_id,
                "session_id": session_id, "shape": (token_count,),
                "dtype": torch.int32, "device": "cpu",
            },
            {
                "param_name": "joined_modality_mask", "req_id": req_id,
                "session_id": session_id, "shape": (token_count,),
                "dtype": torch.bool, "device": "cpu",
            },
        ]
        if hidden_size > 0 and reused_joined_emb is None and not sparse_embedding:
            output_specs.append({
                "param_name": "joined_emb", "req_id": req_id,
                "session_id": session_id,
                "shape": (token_count, hidden_size), "dtype": emb_dtype,
                "device": self.compute_device,
            })
        output_tensors = yield adapter_call(self.memory_manager, "create_outputs", output_specs)
        if len(output_tensors) != len(output_specs) or any(t is None for t in output_tensors):
            raise RuntimeError("native output batch returned incomplete tensor coverage")
        ids_out, hashes_out, mask_out = output_tensors[:3]
        joined_emb = (
            reused_joined_emb
            if reused_joined_emb is not None
            else (output_tensors[3] if hidden_size > 0 and not sparse_embedding else None)
        )
        if sparse_embedding and hidden_size > 0:
            declared_dtype = next((dtype for name, dtype, _ in getattr(self, "all_cache_info", ())
                                   if name == self.input_embs_key), emb_dtype)
            joined_emb = dict(rows=token_count, dtype=str(declared_dtype).removeprefix("torch."), post_shape=[hidden_size],
                segments=[dict(offset=start, tensor=emb.to(dtype=declared_dtype))
                          for (start, end), emb in zip(final_ranges, ordered_emb_values)])
        ids_out[:] = torch.tensor(final_ids, dtype=torch.int32)
        hashes_out[:] = torch.tensor(final_hash_ids, dtype=torch.int32)
        mask_out.zero_()
        if joined_emb is not None:
            if isinstance(joined_emb, dict):
                for start, end in final_ranges:
                    mask_out[start:end] = True
            elif reused_joined_emb is not None:
                mask_out.fill_(True)
                logger.info(
                    "[join_input.reuse_embedding] session=%s rid=%s rows=%d",
                    session_id, req_id, token_count,
                )
            else:
                joined_emb.zero_()
                for (start, end), emb in zip(final_ranges, ordered_emb_values):
                    joined_emb[start:end].copy_(emb)
                    mask_out[start:end] = True
        aux_inputs = yield paired_adapter_call(self, "_build_join_aux_inputs",
            input_params=ip,
            final_ids=final_ids,
            final_ranges=final_ranges,
            join_segments=segments,
            req_id=req_id, session_id=session_id,
        )
        for key, value in aux_inputs.items():
            rows = value["rows"] if isinstance(value, dict) and "segments" in value else int(value.shape[0])
            if rows != token_count:
                raise ValueError(
                    f"join auxiliary input {key!r} has {rows} rows; "
                    f"expected {token_count}"
                )

        # Model hooks may return local compute tensors. Only auxiliary axes
        # explicitly exported across the graph need new request-owned buffers.
        exported_aux = {
            name: value for name, value in aux_inputs.items()
            if not isinstance(value, dict) and (name in meta.config_from_graph.get("sequence_output_fields", {})
                or name in meta.config_from_graph.get("terminal_output_fields", {}))
        }
        if exported_aux:
            owned_aux = yield adapter_call(self.memory_manager, "create_outputs", [
                {"param_name": name, "req_id": req_id, "session_id": session_id,
                 "shape": tuple(value.shape), "dtype": value.dtype,
                 "device": str(value.device)}
                for name, value in exported_aux.items()
            ])
            if len(owned_aux) != len(exported_aux) or any(value is None for value in owned_aux):
                raise RuntimeError("native auxiliary output batch has incomplete coverage")
            for (name, source), target in zip(exported_aux.items(), owned_aux, strict=True):
                target.copy_(source)
                aux_inputs[name] = target

        publication_tensors = list(output_tensors)
        for value in [joined_emb, *aux_inputs.values()]:
            if isinstance(value, dict) and "segments" in value:
                publication_tensors.extend(segment["tensor"] for segment in value["segments"])
            elif value is not None:
                publication_tensors.append(value)
        synchronize_output_tensors_for_publication(publication_tensors)

        kv_reuse_limit = ip.get("kv_prefix_len")
        out = {
            "joined_input_ids": ids_out,
            "joined_hash_ids": hashes_out,
            "joined_modality_mask": mask_out,
            "prefill_len": base_offset + token_count,
            "input_start_len": base_offset,
        }
        if kv_reuse_limit is not None:
            out["kv_prefix_len"] = min(
                out.get("kv_prefix_len", base_offset + token_count), kv_reuse_limit,
            )
        if joined_emb is not None:
            out["joined_emb"] = joined_emb
        out.update(aux_inputs)
        yield from self._materialize_graph_exports_steps(
            meta, out, req_id=req_id, session_id=session_id)
        raw_max_new_tokens = ip.get("max_new_tokens", 0)
        if isinstance(raw_max_new_tokens, (list, tuple)):
            raw_max_new_tokens = raw_max_new_tokens[0] if raw_max_new_tokens else 0
        if isinstance(raw_max_new_tokens, torch.Tensor):
            raw_max_new_tokens = raw_max_new_tokens.item()
        joined_max_new_tokens = int(raw_max_new_tokens or 0)
        # ``generate.inputs_or`` routes by field presence, not boolean value.
        # Keep decode and prefill-only schemas disjoint; emitting
        # only_prefill=False would still activate the prefill-only branch.
        if joined_max_new_tokens > 0:
            out["max_new_tokens"] = ip.get("max_new_tokens", joined_max_new_tokens)
            out["need_decode"] = True
        else:
            out["only_prefill"] = True
        logger.info(
            f"[join_input.output] session={session_id} rid={req_id} "
            f"prefill_len={base_offset + token_count} max_new_tokens={joined_max_new_tokens} "
            f"input_start_len={base_offset} emb_device={getattr(joined_emb, 'device', None)} "
            f"aux_devices={ {name: str(getattr(value, 'device', 'segmented')) for name, value in aux_inputs.items()} } "
            f"only_prefill={joined_max_new_tokens <= 0} keys={list(out)}"
        )
        return out
