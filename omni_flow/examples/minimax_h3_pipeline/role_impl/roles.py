# SPDX-License-Identifier: Apache-2.0
"""OmniFlow Role implementations for the MiniMax-H3 example graph."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
from queue import Full, Queue
from pathlib import Path
from time import monotonic_ns
from typing import Any, Mapping

import torch

from omni_flow.compute_flow.diffusion_v2.config import (
    CacheDitConfig,
    CompileConfig,
    OffloadConfig,
    OffloadMode,
    QuantizationConfig,
)
from omni_flow.compute_flow.diffusion_v2.program.validator import ProgramValidator
from omni_flow.compute_flow.diffusion_v2.runtime.abort import (
    AbortReason,
    RequestAbortRegistry,
    RequestAbortToken,
)
from omni_flow.compute_flow.diffusion_v2.runtime.graph_io import (
    parse_json_value as _json,
    publish_role_outputs as _publish,
    request_key_from_meta as _request_key,
    resolve_role_inputs as _values,
)
from omni_flow.control_flow.protocol.ids import RequestKey
from omni_flow.control_flow.roles.role import RoleImpl
from omni_flow.compute_flow.utils.modeling.attention import create_attention_backend

from .minimax_h3.adapter import H3_SEMANTIC_CHUNK_PROFILE, build_h3_program
from .minimax_h3.batching import H3StepBatchingDenoiser
from .minimax_h3.components import (
    H3CheckpointAudioVAE,
    H3CheckpointVideoVAE,
    H3TransformersTextEncoder,
    resolve_h3_partition,
)
from .minimax_h3.condition_cache import (
    H3CachedCondition,
    H3CachedReference,
    H3ConditionCache,
    H3ReferenceCache,
    condition_cache_keys,
)
from .minimax_h3.context_ir import (
    canonicalize_references,
    ensure_ref2va_context_ir,
)
from .minimax_h3.loading import load_managed_h3_transformer
from .minimax_h3.layout import H3ReferenceBlock
from .minimax_h3.math import H3ShapePlan
from .minimax_h3.media import (
    H3_REFERENCE_SAMPLE_RATE,
    load_keyframe_image,
    load_reference_audio,
    load_reference_image,
    load_reference_video,
    load_reference_video_for_qwen,
    validate_reference_budget,
    validate_reference_uri,
)
from .minimax_h3.pipeline import mux_h3_tensors
from .minimax_h3.runtime import (
    H3GenerateSpec,
    H3GenerationRuntime,
    H3LatentResult,
    H3NativeModelDenoiser,
)
from .minimax_h3.native import configure_h3_compile
from .minimax_h3.optimization import (
    H3CUDAGraphDenoiser,
    configure_h3_offload,
)


logger = logging.getLogger(__name__)


def _model_root(config: Mapping[str, Any]) -> Path:
    params = dict(config.get("backend_params") or {})
    value = params.get("model_path") or os.environ.get("OMNI_FLOW_MODEL_ROOT")
    if not value:
        raise ValueError("MiniMax-H3 role requires backend_params.model_path")
    return Path(str(value)).expanduser().resolve()


def _device(config: Mapping[str, Any]) -> torch.device:
    params = dict(config.get("backend_params") or {})
    value = str(params.get("device", "cuda:0" if torch.cuda.is_available() else "cpu"))
    device = torch.device(value)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return device


def _h3_admission_shape(generation: Mapping[str, Any]) -> H3ShapePlan:
    stream = generation.get("stream") or {"mode": "final"}
    if not isinstance(stream, Mapping):
        raise ValueError("generation stream must be an object")
    duration = float(generation["duration_seconds"])
    if stream.get("mode") == "chunk":
        duration /= int(stream["max_chunks"])
    return H3ShapePlan.build(duration, generation["height"], generation["width"])


def _raise_if_aborted(token: RequestAbortToken) -> None:
    if token.requested:
        raise RuntimeError("H3 request cancelled")


def _decode_on_cuda_stream(
    decoder: Any,
    latent: torch.Tensor,
    *,
    device: torch.device,
    stream: torch.cuda.Stream,
) -> tuple[torch.Tensor, torch.cuda.Event]:
    with torch.cuda.device(device), torch.cuda.stream(stream):
        output = decoder.decode(latent)
        finished = torch.cuda.Event()
        finished.record(stream)
    return output, finished


class H3RequestParserRole(RoleImpl):
    """Strict public request normalization with no model allocation."""

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs: Any) -> None:
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        params = dict((config or {}).get("backend_params") or {})
        self.max_total_tokens = int(params.get("max_total_tokens", 70_000))
        if self.max_total_tokens <= 0:
            raise ValueError("max_total_tokens must be positive")
        self.start()

    def parse_request(self, meta: Any, input_params: Mapping[str, Any]):
        values = _values(self, input_params)
        raw = values.get("input_request", values)
        request = (
            _json(raw, "input_request") if not isinstance(raw, Mapping) else dict(raw)
        )
        if not isinstance(request, dict):
            raise ValueError("H3 request must be a JSON object")
        task = str(request.get("task") or "t2va").lower()
        if task not in {"t2va", "fl2va", "ref2va"}:
            raise ValueError("task must be t2va, fl2va, or ref2va")
        prompt = request.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("H3 prompt must be non-empty")
        conditions = request.get("conditions") or []
        if not isinstance(conditions, list):
            raise ValueError("conditions must be an array")
        if any(
            not isinstance(item, dict)
            or item.get("type") not in {"image", "video", "audio"}
            or not isinstance(item.get("uri"), str)
            for item in conditions
        ):
            raise ValueError("each condition needs type=image|video|audio and a URI")
        for item in conditions:
            validate_reference_uri(str(item["uri"]), kind=str(item["type"]))
        visual = [item for item in conditions if item["type"] == "image"]
        videos = [item for item in conditions if item["type"] == "video"]
        audio = [item for item in conditions if item["type"] == "audio"]
        if task == "t2va" and conditions:
            raise ValueError("t2va does not accept conditions")
        if task == "fl2va" and not 1 <= len(visual) <= 2:
            raise ValueError("fl2va requires one or two image keyframes")
        if task == "fl2va" and (audio or videos or len(visual) != len(conditions)):
            raise ValueError("fl2va accepts image keyframes only")
        if task == "ref2va":
            if not (visual or videos):
                raise ValueError("ref2va requires at least one image or video")
            if len(visual) > 9 or len(videos) > 3 or len(audio) > 3:
                raise ValueError("ref2va exceeds per-modality reference limits")
            if len(conditions) > 12:
                raise ValueError("ref2va accepts at most 12 references")
        target = request.get("target") or {}
        if not isinstance(target, dict):
            raise ValueError("target must be an object")
        if task == "fl2va" and not {"height", "width"}.issubset(target):
            raise ValueError(
                "fl2va requires explicit target.height and target.width matching "
                "the keyframe preprocessing geometry"
            )
        duration = float(target.get("duration_seconds", 4.0))
        height = int(target.get("height", request.get("height", 768)))
        width = int(target.get("width", request.get("width", 1344)))
        steps = request.get("num_inference_steps", 50)
        seed = request.get("seed", 0)
        if (
            isinstance(steps, bool)
            or not isinstance(steps, int)
            or not 2 <= steps <= 100
        ):
            raise ValueError("num_inference_steps must be an integer in [2,100]")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        generation = {
            "duration_seconds": duration,
            "height": height,
            "width": width,
            "num_steps": steps,
            "seed": seed,
        }
        stream = request.get("stream") or {"mode": "final"}
        if not isinstance(stream, dict):
            raise ValueError("stream must be an object")
        mode = str(stream.get("mode", "final")).strip().lower()
        if mode not in {"final", "chunk"}:
            raise ValueError("H3 stream.mode must be final or chunk")
        if mode == "chunk":
            max_chunks = stream.get("max_chunks")
            profile = stream.get("semantic_chunk_profile_ref")
            if (
                isinstance(max_chunks, bool)
                or not isinstance(max_chunks, int)
                or max_chunks <= 0
            ):
                raise ValueError("chunk stream requires a positive max_chunks")
            if profile != H3_SEMANTIC_CHUNK_PROFILE:
                raise ValueError(
                    f"H3 chunk stream requires profile {H3_SEMANTIC_CHUNK_PROFILE!r}"
                )
            possible = max(1, int(duration // 4.0))
            if max_chunks > possible:
                raise ValueError(
                    "H3 semantic chunks must each cover at least four seconds"
                )
            generation["stream"] = {
                "mode": "chunk",
                "max_chunks": max_chunks,
                "semantic_chunk_profile_ref": profile,
            }
        else:
            if any(
                name in stream for name in ("max_chunks", "semantic_chunk_profile_ref")
            ):
                raise ValueError("chunk fields require stream.mode=chunk")
            generation["stream"] = {"mode": "final"}
        shape = _h3_admission_shape(generation)
        target_tokens = shape.current_tokens(text_tokens=0)
        if target_tokens > self.max_total_tokens:
            raise ValueError(
                f"H3 target rows {target_tokens} exceed "
                f"max_total_tokens={self.max_total_tokens} before conditioning"
            )
        contract = {
            "fps": 24,
            "sample_rate": 32000,
            "output_path": request.get("output_path"),
        }
        yield _publish(
            self,
            meta,
            {
                "task_route": task,
                "prompt": prompt,
                # Wrap arrays in a named object.  The generic graph transport
                # removes singleton batch dimensions, which is otherwise
                # indistinguishable from a legitimate one-reference array.
                "reference_plan": json.dumps({"items": conditions}),
                "generation_params": json.dumps(generation),
                "output_contract": json.dumps(contract),
            },
        )


def _load_images(references: Any) -> list[Any]:
    rows = (
        references
        if isinstance(references, list)
        else _json(references, "visual_references")
    )
    if not isinstance(rows, list):
        raise ValueError("visual_references must be an array")
    images = []
    for index, item in enumerate(rows):
        if not isinstance(item, dict) or not isinstance(item.get("uri"), str):
            raise ValueError(f"visual reference {index} has no URI")
        images.append(load_keyframe_image(item["uri"]))
    return images


class H3ContextRole(RoleImpl):
    """Own the shared Qwen and VAE components on one placement GPU."""

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs: Any) -> None:
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        self.device = _device(config)
        params = dict((config or {}).get("backend_params") or {})
        self.variant = str(params.get("variant", "fl2va")).lower()
        if self.variant not in {"fl2va", "ref2va"}:
            raise ValueError("context variant must be fl2va or ref2va")
        self.partition = resolve_h3_partition(_model_root(config), self.variant)
        self.encoder = H3TransformersTextEncoder(self.partition, device=self.device)
        self.video_vae = H3CheckpointVideoVAE(self.partition, device=self.device)
        self.audio_vae = H3CheckpointAudioVAE(self.partition, device=self.device)
        self.condition_cache = H3ConditionCache(
            max_entries=int(params.get("condition_cache_entries", 4)),
            max_bytes=int(params.get("condition_cache_bytes", 512 * 1024 * 1024)),
        )
        self.reference_cache = H3ReferenceCache(
            max_entries=int(params.get("reference_cache_entries", 4)),
            max_bytes=int(params.get("reference_cache_bytes", 256 * 1024 * 1024)),
        )
        self.max_total_tokens = int(params.get("max_total_tokens", 70_000))
        if self.max_total_tokens <= 0:
            raise ValueError("max_total_tokens must be positive")
        self.parallel_decode = params.get("parallel_decode", False)
        if not isinstance(self.parallel_decode, bool):
            raise ValueError("parallel_decode must be a boolean")
        self._decode_streams = (
            (
                torch.cuda.Stream(device=self.device),
                torch.cuda.Stream(device=self.device),
            )
            if self.parallel_decode and self.device.type == "cuda"
            else None
        )
        # Qwen and both VAEs share one device and no independent workspace
        # admission yet. Serialize encode/decode leaves rather than allowing
        # unrelated graph sessions to race the same component owner.
        self._component_slot = asyncio.Semaphore(1)
        self._abort_registry = RequestAbortRegistry()
        self.start()

    async def encode(self, meta: Any, input_params: Mapping[str, Any]):
        key = _request_key(meta)
        token = self._abort_registry.begin(key)
        try:
            async with self._component_slot:
                _raise_if_aborted(token)
                frame = await self._encode_one(meta, input_params, token=token)
                _raise_if_aborted(token)
        finally:
            self._abort_registry.finish(key, token)
        yield frame

    async def _encode_one(
        self,
        meta: Any,
        input_params: Mapping[str, Any],
        *,
        token: RequestAbortToken,
    ):
        prepare_started_ns = monotonic_ns()
        values = _values(self, input_params)
        task = str(values["task_route"])
        envelope = _json(values["reference_plan"], "reference_plan")
        if not isinstance(envelope, dict) or not isinstance(
            envelope.get("items"), list
        ):
            raise ValueError("reference_plan must contain an items array")
        references = envelope["items"]
        prompt = str(values["prompt"])
        if task == "ref2va" and self.variant != "ref2va":
            raise ValueError("ref2va request requires a Ref2VA deployment")
        if task != "ref2va" and self.variant != "fl2va":
            raise ValueError("t2va/fl2va request requires an FL2VA deployment")
        cache_key, media_cache_key = (
            condition_cache_keys(
                variant=self.variant,
                prompt=prompt,
                references=references,
            )
            if task == "ref2va"
            else (None, None)
        )
        cached = self.condition_cache.get(cache_key)
        if cached is not None:
            _raise_if_aborted(token)
            metadata = dict(cached.metadata)
            generation = _json(values["generation_params"], "generation_params")
            if not isinstance(generation, dict):
                raise ValueError("generation_params must be an object")
            current_tokens = _h3_admission_shape(generation).current_tokens(
                text_tokens=int(cached.text_embeddings.shape[0]),
                reference_tokens=int(
                    cached.video_rows.shape[0] + cached.audio_rows.shape[0]
                ),
            )
            if current_tokens > self.max_total_tokens:
                raise ValueError(
                    f"H3 current packed rows {current_tokens} exceed "
                    f"max_total_tokens={self.max_total_tokens} after conditioning"
                )
            metadata.update(
                current_tokens=current_tokens,
                condition_prepare_ns=monotonic_ns() - prepare_started_ns,
                condition_cache_hit=True,
                condition_cache_resident_bytes=self.condition_cache.resident_bytes,
                reference_cache_hit=False,
                reference_cache_resident_bytes=self.reference_cache.resident_bytes,
            )
            return _publish(
                self,
                meta,
                {
                    "text_embeddings": cached.text_embeddings,
                    "text_tags": cached.text_tags,
                    "video_condition_rows": cached.video_rows,
                    "audio_condition_rows": cached.audio_rows,
                    "condition_metadata": json.dumps(metadata),
                },
            )
        cached_reference = (
            self.reference_cache.get(media_cache_key) if task == "ref2va" else None
        )
        if task == "t2va":
            text = await asyncio.to_thread(self.encoder.encode, prompt, ())
            _raise_if_aborted(token)
            rows = torch.empty(0, 96)
            audio_rows = torch.empty(0, 32)
            indices: tuple[int, ...] = ()
            blocks: tuple[H3ReferenceBlock, ...] = ()
        elif task == "fl2va":
            images = await asyncio.to_thread(_load_images, references)
            _raise_if_aborted(token)
            text = await asyncio.to_thread(self.encoder.encode, prompt, images)
            _raise_if_aborted(token)
            raw_indices = [
                int(item.get("frame_index", -1 if index else 0))
                for index, item in enumerate(references)
            ]
            generation = _json(values["generation_params"], "generation_params")
            # -1 denotes the last frame and is resolved after shape planning.
            shape = H3ShapePlan.build(
                generation["duration_seconds"],
                generation["height"],
                generation["width"],
            )
            indices = tuple(
                shape.frames - 1 if value == -1 else value for value in raw_indices
            )
            condition = await asyncio.to_thread(
                self.video_vae.encode_keyframes, images, frame_indices=indices
            )
            _raise_if_aborted(token)
            rows = condition.rows
            audio_rows = torch.empty(0, 32)
            blocks = ()
        else:
            prepared: list[dict[str, Any]] = []
            for item in references:
                _raise_if_aborted(token)
                kind = str(item["type"])
                uri = str(item["uri"])
                if kind == "image":
                    image = await asyncio.to_thread(load_reference_image, uri)
                    prepared.append({"kind": kind, "image": image})
                elif kind == "audio":
                    waveform = await asyncio.to_thread(load_reference_audio, uri)
                    prepared.append(
                        {
                            "kind": kind,
                            "waveform": waveform,
                            "audio_duration": waveform.shape[-1]
                            / H3_REFERENCE_SAMPLE_RATE,
                        }
                    )
                else:
                    video_loader = (
                        load_reference_video_for_qwen
                        if cached_reference is not None
                        else load_reference_video
                    )
                    media = await asyncio.to_thread(video_loader, uri)
                    prepared.append(
                        {
                            "kind": kind,
                            "frames": media.frames,
                            "qwen_frames": media.qwen_frames,
                            "qwen_timestamps": media.qwen_timestamps,
                            "waveform": media.audio,
                            "video_duration": media.duration_seconds,
                            "audio_duration": (
                                0.0
                                if media.audio is None
                                else media.audio.shape[-1] / H3_REFERENCE_SAMPLE_RATE
                            ),
                        }
                    )
            validate_reference_budget(
                video_seconds=sum(
                    float(item.get("video_duration", 0.0)) for item in prepared
                ),
                audio_seconds=sum(
                    float(item.get("audio_duration", 0.0)) for item in prepared
                ),
            )
            prepared = list(canonicalize_references(prepared))
            context_ir = ensure_ref2va_context_ir(prompt, prepared)
            text = await asyncio.to_thread(
                self.encoder.encode_references, context_ir, prepared
            )
            _raise_if_aborted(token)
            if cached_reference is not None:
                rows = cached_reference.video_rows
                audio_rows = cached_reference.audio_rows
                blocks = tuple(
                    H3ReferenceBlock(**dict(item)) for item in cached_reference.blocks
                )
                reference_cache_hit = True
            else:
                visual_parts: list[torch.Tensor] = []
                audio_parts: list[torch.Tensor] = []
                block_list: list[H3ReferenceBlock] = []
                for item in prepared:
                    _raise_if_aborted(token)
                    kind = item["kind"]
                    if kind == "image":
                        visual_rows, block = await asyncio.to_thread(
                            self.video_vae.encode_reference_image, item["image"]
                        )
                    elif kind == "video":
                        visual_rows, block = await asyncio.to_thread(
                            self.video_vae.encode_reference_video, item["frames"]
                        )
                    else:
                        visual_rows = None
                        block = H3ReferenceBlock("audio", audio_t=1)
                    waveform = item.get("waveform")
                    if waveform is not None:
                        encoded_audio, audio_t = await asyncio.to_thread(
                            self.audio_vae.encode_reference, waveform
                        )
                        audio_parts.append(encoded_audio)
                        block = H3ReferenceBlock(
                            block.kind,
                            latent_t=block.latent_t,
                            latent_h=block.latent_h,
                            latent_w=block.latent_w,
                            audio_t=audio_t,
                        )
                    elif kind == "audio":
                        raise ValueError(
                            "standalone audio reference could not be decoded"
                        )
                    if visual_rows is not None:
                        visual_parts.append(visual_rows)
                    block_list.append(block)
                    _raise_if_aborted(token)
                rows = torch.cat(visual_parts) if visual_parts else torch.empty(0, 96)
                audio_rows = (
                    torch.cat(audio_parts) if audio_parts else torch.empty(0, 32)
                )
                blocks = tuple(block_list)
                stored_reference = H3CachedReference(
                    rows.detach().cpu().contiguous(),
                    audio_rows.detach().cpu().contiguous(),
                    tuple(
                        {
                            "kind": item.kind,
                            "latent_t": item.latent_t,
                            "latent_h": item.latent_h,
                            "latent_w": item.latent_w,
                            "audio_t": item.audio_t,
                        }
                        for item in blocks
                    ),
                )
                self.reference_cache.put(media_cache_key, stored_reference)
                reference_cache_hit = False
            indices = ()
        if task != "ref2va":
            reference_cache_hit = False
        metadata = {
            "keyframe_indices": indices,
            "blocks": [
                {
                    "kind": item.kind,
                    "latent_t": item.latent_t,
                    "latent_h": item.latent_h,
                    "latent_w": item.latent_w,
                    "audio_t": item.audio_t,
                }
                for item in blocks
            ],
            "text_rows": int(text.embeddings.shape[0]),
            "video_condition_rows": int(rows.shape[0]),
            "audio_condition_rows": int(audio_rows.shape[0]),
            "reference_count": len(references),
            "reference_cache_hit": reference_cache_hit,
            "reference_cache_resident_bytes": self.reference_cache.resident_bytes,
        }
        generation = _json(values["generation_params"], "generation_params")
        if not isinstance(generation, dict):
            raise ValueError("generation_params must be an object")
        shape = _h3_admission_shape(generation)
        current_tokens = shape.current_tokens(
            text_tokens=int(text.embeddings.shape[0]),
            reference_tokens=int(rows.shape[0] + audio_rows.shape[0]),
        )
        if current_tokens > self.max_total_tokens:
            raise ValueError(
                f"H3 current packed rows {current_tokens} exceed "
                f"max_total_tokens={self.max_total_tokens} after conditioning"
            )
        metadata["current_tokens"] = current_tokens
        if task == "ref2va":
            stored = H3CachedCondition(
                text.embeddings.detach().cpu().contiguous(),
                text.token_tags.detach().cpu().contiguous(),
                rows.detach().cpu().contiguous(),
                audio_rows.detach().cpu().contiguous(),
                dict(metadata),
            )
            self.condition_cache.put(cache_key, stored)
        metadata.update(
            condition_prepare_ns=monotonic_ns() - prepare_started_ns,
            condition_cache_hit=False,
            condition_cache_resident_bytes=self.condition_cache.resident_bytes,
            reference_cache_hit=reference_cache_hit,
            reference_cache_resident_bytes=self.reference_cache.resident_bytes,
        )
        return _publish(
            self,
            meta,
            {
                "text_embeddings": text.embeddings,
                "text_tags": text.token_tags,
                "video_condition_rows": rows,
                "audio_condition_rows": audio_rows,
                "condition_metadata": json.dumps(metadata),
            },
        )

    async def decode(self, meta: Any, input_params: Mapping[str, Any]):
        key = _request_key(meta)
        token = self._abort_registry.begin(key)
        try:
            async with self._component_slot:
                _raise_if_aborted(token)
                frame = await self._decode_one(meta, input_params, token=token)
                _raise_if_aborted(token)
        finally:
            self._abort_registry.finish(key, token)
        yield frame

    async def _decode_one(
        self,
        meta: Any,
        input_params: Mapping[str, Any],
        *,
        token: RequestAbortToken,
    ):
        decode_started_ns = monotonic_ns()
        values = _values(self, input_params)
        metadata = _json(values["generation_metadata"], "generation_metadata")
        if self.parallel_decode:
            if self._decode_streams is None:
                results = await asyncio.gather(
                    asyncio.to_thread(self.video_vae.decode, values["video_latent"]),
                    asyncio.to_thread(self.audio_vae.decode, values["audio_latent"]),
                    return_exceptions=True,
                )
                events = ()
            else:
                results = await asyncio.gather(
                    asyncio.to_thread(
                        _decode_on_cuda_stream,
                        self.video_vae,
                        values["video_latent"],
                        device=self.device,
                        stream=self._decode_streams[0],
                    ),
                    asyncio.to_thread(
                        _decode_on_cuda_stream,
                        self.audio_vae,
                        values["audio_latent"],
                        device=self.device,
                        stream=self._decode_streams[1],
                    ),
                    return_exceptions=True,
                )
                events = tuple(item[1] for item in results if isinstance(item, tuple))
            failures = tuple(
                item for item in results if isinstance(item, BaseException)
            )
            if failures:
                for event in events:
                    event.synchronize()
                raise failures[0]
            if self._decode_streams is None:
                video, audio = results
            else:
                video, audio = (item[0] for item in results)
                current = torch.cuda.current_stream(self.device)
                for event in events:
                    current.wait_event(event)
        else:
            video = await asyncio.to_thread(
                self.video_vae.decode, values["video_latent"]
            )
            _raise_if_aborted(token)
            audio = await asyncio.to_thread(
                self.audio_vae.decode, values["audio_latent"]
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        _raise_if_aborted(token)
        video = video[:, : int(metadata["frames"])]
        audio = audio[..., : int(metadata["audio_samples"])]
        metadata["decode_ns"] = monotonic_ns() - decode_started_ns
        metadata["decode_parallel"] = self.parallel_decode
        return _publish(
            self,
            meta,
            {
                "decoded_video": video,
                "decoded_audio": audio,
                "decoded_metadata": json.dumps(metadata),
                # A stream frame must carry every value required by its
                # downstream join.  The parser's one-shot output cannot be
                # joined independently with more than one diffusion yield.
                "decoded_output_contract": values["streamed_output_contract"],
            },
        )

    def _cancel_component(self, session_id: str, gc_id: str) -> None:
        key = RequestKey(str(session_id), str(gc_id))
        self._abort_registry.cancel(
            key,
            observed_ns=monotonic_ns(),
            detail="graph cancel",
        )

    def cancel_encode(self, session_id: str, gc_id: str) -> None:
        self._cancel_component(session_id, gc_id)

    def cancel_decode(self, session_id: str, gc_id: str) -> None:
        self._cancel_component(session_id, gc_id)

    def _stop_infrastructure(self) -> None:
        self._abort_registry.abort_all(
            observed_ns=monotonic_ns(), detail="context role stopping"
        )
        super()._stop_infrastructure()


class H3DiffusionRole(RoleImpl):
    """Request-local H3 denoise Role with MemoryManager-owned DiT weights."""

    def _generation_metadata(
        self,
        result: H3LatentResult,
        condition_meta: Mapping[str, Any],
        *,
        current_tokens: int,
        baseline_allocated: int,
        peak_allocated: int,
        chunk_index: int | None = None,
        chunk_count: int | None = None,
        chunk_profile: str | None = None,
    ) -> dict[str, Any]:
        distributed = self.parallel_world_size > 1
        rank_metrics = self.runtime.last_metrics if distributed else None
        layer_controller = getattr(
            getattr(getattr(self.runtime, "denoiser", None), "model", None),
            "layer_offload_controller",
            None,
        )
        metadata = {
            "frames": result.shape.frames,
            "height": result.shape.height,
            "width": result.shape.width,
            "audio_samples": result.shape.audio_samples,
            "steps": len(result.metrics),
            "step_ns": [item.elapsed_ns for item in result.metrics],
            "condition_refine_ns": result.condition_refine_ns,
            "condition_refine_reuses": result.condition_refine_reuses,
            "static_prepare_ns": result.static_prepare_ns,
            "static_prepare_reuses": result.static_prepare_reuses,
            "cache_dit_skip_steps": result.cache_dit_skip_steps,
            "cache_dit_refresh_steps": result.cache_dit_refresh_steps,
            "cache_dit_resident_bytes": result.cache_dit_resident_bytes,
            "program_id": self.program.program_id,
            "program_digest": self.program.digest,
            "condition_prepare_ns": int(condition_meta["condition_prepare_ns"]),
            "condition_cache_hit": bool(condition_meta["condition_cache_hit"]),
            "condition_cache_resident_bytes": int(
                condition_meta["condition_cache_resident_bytes"]
            ),
            "reference_cache_hit": bool(condition_meta["reference_cache_hit"]),
            "reference_cache_resident_bytes": int(
                condition_meta["reference_cache_resident_bytes"]
            ),
            "text_rows": int(condition_meta["text_rows"]),
            "video_condition_rows": int(condition_meta["video_condition_rows"]),
            "audio_condition_rows": int(condition_meta["audio_condition_rows"]),
            "reference_count": int(condition_meta["reference_count"]),
            "current_tokens": current_tokens,
            "denoise_baseline_allocated_bytes": baseline_allocated,
            "denoise_peak_allocated_bytes": peak_allocated,
            "denoise_peak_incremental_bytes": max(
                0, peak_allocated - baseline_allocated
            ),
            "tensor_parallel_size": self.tensor_parallel_size,
            "sequence_parallel_size": self.sequence_parallel_size,
            "attention_backend": self.attention_backend,
            "resolved_attention_backend": self.resolved_attention_backend,
            "compile_mode": self.compile_mode,
            "quantization_profile": self.quantization_report.profile,
            "quantized_modules": self.quantization_report.quantized_modules,
            "offload_mode": self.offload_report.mode.value,
            "offload_managed_bytes": self.offload_report.managed_bytes,
            "offload_resident_bytes": self.offload_report.resident_bytes,
            "offload_overlap_effective": self.offload_report.overlap_effective,
            "max_model_batch_rows": self.max_model_batch_rows,
            "max_batch_total_tokens": self.max_batch_total_tokens,
            "batch_wait_ms": self.batch_wait_ms,
            "step_batch_dispatched_batches_total": (
                max(rank_metrics.step_batches_by_rank, default=0)
                if distributed
                else (
                    0
                    if self._step_batcher is None
                    else self._step_batcher.dispatched_batches
                )
            ),
            "step_batch_dispatched_rows_total": (
                max(rank_metrics.step_rows_by_rank, default=0)
                if distributed
                else (
                    0
                    if self._step_batcher is None
                    else self._step_batcher.dispatched_rows
                )
            ),
            "cuda_graph_captures_total": (
                max(rank_metrics.cuda_graph_captures_by_rank, default=0)
                if distributed
                else int(getattr(self._cuda_graph_runner, "capture_count", 0))
            ),
            "cuda_graph_replays_total": (
                max(rank_metrics.cuda_graph_replays_by_rank, default=0)
                if distributed
                else int(getattr(self._cuda_graph_runner, "replay_count", 0))
            ),
            "offload_prefetches_total": (
                max(rank_metrics.offload_prefetches_by_rank, default=0)
                if distributed
                else int(getattr(layer_controller, "prefetch_count", 0))
            ),
            "offload_evictions_total": (
                max(rank_metrics.offload_evictions_by_rank, default=0)
                if distributed
                else int(getattr(layer_controller, "evict_count", 0))
            ),
            "denoise_peak_measurement": (
                "request"
                if self.max_model_batch_rows == 1
                else "role_shared_high_watermark"
            ),
        }
        if chunk_index is None:
            metadata["semantic_chunk"] = False
        else:
            metadata.update(
                semantic_chunk=True,
                semantic_chunk_index=chunk_index,
                semantic_chunk_count=chunk_count,
                semantic_chunk_profile=chunk_profile,
                semantic_chunk_final=chunk_index == (chunk_count or 0) - 1,
            )
        return metadata

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs: Any) -> None:
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        params = dict((config or {}).get("backend_params") or {})
        self.max_total_tokens = int(params.get("max_total_tokens", 70_000))
        self.max_model_batch_rows = int(params.get("max_model_batch_rows", 1))
        self.max_batch_total_tokens = int(
            params.get(
                "max_batch_total_tokens",
                self.max_total_tokens * self.max_model_batch_rows,
            )
        )
        self.batch_wait_ms = float(params.get("batch_wait_ms", 2.0))
        self.tensor_parallel_size = int(params.get("tensor_parallel_size", 1))
        self.sequence_parallel_size = int(params.get("sequence_parallel_size", 1))
        self.sequence_parallel_mode = str(
            params.get("sequence_parallel_mode", "ulysses")
        ).strip().lower()
        self.parallel_world_size = (
            self.tensor_parallel_size * self.sequence_parallel_size
        )
        self.attention_backend = (
            str(params.get("attention_backend", "sdpa")).strip().lower()
        )
        self.compile_mode = str(params.get("compile_mode", "eager")).strip().lower()
        self.compile_fallback_policy = (
            str(params.get("compile_fallback_policy", "error")).strip().lower()
        )
        if (
            self.max_total_tokens <= 0
            or self.max_model_batch_rows <= 0
            or self.max_batch_total_tokens < self.max_total_tokens
        ):
            raise ValueError("H3 token and batch-row limits are invalid")
        if not math.isfinite(self.batch_wait_ms) or self.batch_wait_ms < 0:
            raise ValueError("batch_wait_ms must be finite and non-negative")
        if self.tensor_parallel_size <= 0 or self.sequence_parallel_size <= 0:
            raise ValueError("H3 TP/SP sizes must be positive")
        from omni_flow.compute_flow.diffusion_v2.parallel.sp import normalize_sp_mode

        self.sequence_parallel_mode = normalize_sp_mode(
            self.sequence_parallel_mode
        ).value
        if self.compile_mode not in {"eager", "regional", "cuda_graph"}:
            raise ValueError("H3 compile_mode must be eager, regional or cuda_graph")
        if self.compile_fallback_policy not in {"error", "eager"}:
            raise ValueError("H3 compile_fallback_policy must be error or eager")

        raw_cache_dit = params.get("cache_dit")
        self.cache_dit = (
            None
            if raw_cache_dit in (None, False)
            else CacheDitConfig.from_mapping(raw_cache_dit)
        )
        self.compile_config = CompileConfig.from_mapping(
            {
                "mode": self.compile_mode,
                "fallback_policy": self.compile_fallback_policy,
                "max_capture_bytes": int(params.get("max_capture_bytes", 0)),
                "max_capture_buckets": int(params.get("max_capture_buckets", 8)),
                "single_flight": bool(params.get("compile_single_flight", True)),
            }
        )
        self.quantization_config = QuantizationConfig.from_mapping(
            params.get("quantization") or {}
        )
        self.offload_config = OffloadConfig.from_mapping(params.get("offload") or {})
        from omni_flow.compute_flow.utils.modeling.loader import shared_weights_enabled

        self.shared_weights = shared_weights_enabled(params.get("shared_weights"))
        if self.shared_weights and self.offload_config.mode is not OffloadMode.NONE:
            raise ValueError(
                "H3 offload requires shared_weights=false until MemoryManager "
                "exposes a residency lease"
            )
        if (
            self.offload_config.mode is not OffloadMode.NONE
            and self.compile_mode != "eager"
        ):
            raise ValueError("H3 offload currently requires compile_mode=eager")
        if (
            self.offload_config.mode is OffloadMode.MODULE
            and self.max_model_batch_rows > 1
        ):
            raise ValueError("module offload cannot hold concurrent H3 request batches")
        if (
            self.parallel_world_size > 1
            and self.compile_mode != "eager"
            and self.compile_fallback_policy == "eager"
        ):
            raise ValueError(
                "distributed H3 compile requires fallback_policy=error so ranks "
                "cannot choose different execution paths"
            )
        if self.cache_dit is not None and self.cache_dit.profile != "dbcache":
            raise ValueError("H3 device Cache-DiT currently requires profile=dbcache")
        if self.cache_dit is not None and self.cache_dit.cross_chunk_state:
            raise ValueError("H3 resets Cache-DiT at semantic chunk boundaries")

        self.device = _device(config)
        if self.sequence_parallel_size > 1:
            if self.attention_backend not in {"auto", "sdpa"}:
                raise ValueError("H3 SP requires attention_backend=sdpa or auto")
            load_attention_backend = "sdpa"
        else:
            load_attention_backend = create_attention_backend(
                self.attention_backend, device=self.device
            ).name
        self.resolved_attention_backend = load_attention_backend
        root = _model_root(config)
        self.variant = str(params.get("variant", "fl2va")).lower()
        if self.variant not in {"fl2va", "ref2va"}:
            raise ValueError("diffusion variant must be fl2va or ref2va")
        self.program = ProgramValidator().validate(
            build_h3_program(self.variant),
            require_terminal=False,
            allow_system_ops=False,
        )
        component = root / (
            "transformer_ref" if self.variant == "ref2va" else "transformer"
        )
        if not component.is_dir():
            raise ValueError(f"H3 native DiT component is missing: {component}")

        self._step_batcher: H3StepBatchingDenoiser | None = None
        self._cuda_graph_runner = None
        if self.parallel_world_size == 1:
            model = load_managed_h3_transformer(
                component,
                device=self.device,
                memory_manager=self.memory_manager,
                shared_weights=self.shared_weights,
                quantization_config=self.quantization_config,
                attention_backend=load_attention_backend,
            )
            self.quantization_report = model._omni_flow_quantization_report
            model = configure_h3_compile(
                model,
                mode=("regional" if self.compile_mode == "regional" else "eager"),
                fallback_policy=self.compile_fallback_policy,
            )
            self.resolved_attention_backend = model.resolved_attention_backend
            self.offload_report = configure_h3_offload(
                model, self.offload_config, device=self.device
            )
            denoiser: Any = H3NativeModelDenoiser(model)
            if self.compile_mode == "cuda_graph":
                denoiser = H3CUDAGraphDenoiser(denoiser, self.compile_config)
                self._cuda_graph_runner = denoiser.runner
            if self.max_model_batch_rows > 1:
                self._step_batcher = H3StepBatchingDenoiser(
                    denoiser,
                    max_batch_rows=self.max_model_batch_rows,
                    max_batch_total_tokens=self.max_batch_total_tokens,
                    batch_wait_ms=self.batch_wait_ms,
                )
                denoiser = self._step_batcher
            self.runtime = H3GenerationRuntime(
                denoiser, device=self.device, cache_dit=self.cache_dit
            )
        else:
            if self.device.type != "cuda":
                raise ValueError("H3 distributed deployment requires CUDA")
            if torch.cuda.device_count() < self.parallel_world_size:
                raise ValueError("visible CUDA devices are fewer than H3 parallel size")
            from .minimax_h3.tp_runtime import H3DistributedRuntime

            self.runtime = H3DistributedRuntime(
                component,
                tensor_parallel_size=self.tensor_parallel_size,
                sequence_parallel_size=self.sequence_parallel_size,
                shared_weights=self.shared_weights,
                device_kind="cuda",
                startup_timeout_seconds=float(
                    params.get("tp_startup_timeout_seconds", 1800)
                ),
                request_timeout_seconds=float(
                    params.get("tp_request_timeout_seconds", 1800)
                ),
                attention_backend=load_attention_backend,
                sequence_parallel=self.sequence_parallel_size > 1,
                sequence_parallel_mode=self.sequence_parallel_mode,
                cache_dit=self.cache_dit,
                compile_mode=self.compile_mode,
                compile_fallback_policy=self.compile_fallback_policy,
                compile_config=self.compile_config,
                quantization_config=self.quantization_config,
                offload_config=self.offload_config,
                max_batch_rows=self.max_model_batch_rows,
                max_batch_total_tokens=self.max_batch_total_tokens,
                batch_wait_ms=self.batch_wait_ms,
            )
            self.resolved_attention_backend = self.runtime.resolved_attention_backend
            self.quantization_report = self.runtime.quantization_report
            self.offload_report = self.runtime.offload_report
        self._forward_slots = asyncio.Semaphore(self.max_model_batch_rows)
        self._abort_registry = RequestAbortRegistry()
        self.start()

    async def generate(self, meta: Any, input_params: Mapping[str, Any]):
        values = _values(self, input_params)
        generation = _json(values["generation_params"], "generation_params")
        condition_meta = _json(values["condition_metadata"], "condition_metadata")
        if not isinstance(generation, dict) or not isinstance(condition_meta, dict):
            raise ValueError("H3 generation and condition metadata must be objects")
        from .minimax_h3.runtime import (
            H3ReferenceCondition,
            H3TextCondition,
            H3VisualCondition,
        )

        text = H3TextCondition(values["text_embeddings"], values["text_tags"].long())
        task = str(values["task_route"])
        visual = (
            H3VisualCondition(
                values["video_condition_rows"],
                tuple(condition_meta["keyframe_indices"]),
            )
            if task == "fl2va"
            else None
        )
        reference = None
        if task == "ref2va":
            reference = H3ReferenceCondition(
                tuple(H3ReferenceBlock(**item) for item in condition_meta["blocks"]),
                values["video_condition_rows"],
                values["audio_condition_rows"],
            )
        if (task == "ref2va") != (self.variant == "ref2va"):
            raise ValueError("request task does not match the deployed H3 variant")
        spec = H3GenerateSpec(
            task,
            float(generation["duration_seconds"]),
            int(generation["height"]),
            int(generation["width"]),
            int(generation["num_steps"]),
            int(generation["seed"]),
            f"{meta.session_id}:{meta.gc_id}",
        )
        stream = generation.get("stream") or {"mode": "final"}
        if not isinstance(stream, dict):
            raise ValueError("generation stream must be an object")
        planned_shape = _h3_admission_shape(generation)
        current_tokens = planned_shape.current_tokens(
            text_tokens=int(text.embeddings.shape[0]),
            reference_tokens=(
                int(visual.rows.shape[0])
                if visual is not None
                else (
                    0
                    if reference is None
                    else int(
                        reference.visual_rows.shape[0] + reference.audio_rows.shape[0]
                    )
                )
            ),
        )
        if current_tokens > self.max_total_tokens:
            raise ValueError(
                f"H3 current packed rows {current_tokens} exceed "
                f"max_total_tokens={self.max_total_tokens}"
            )
        if int(condition_meta.get("current_tokens", current_tokens)) != current_tokens:
            raise ValueError("H3 condition token accounting changed across transport")

        key = _request_key(meta)
        token = self._abort_registry.begin(key)
        try:
            async with self._forward_slots:
                baseline_allocated = 0
                if self.parallel_world_size == 1 and self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                    baseline_allocated = torch.cuda.memory_allocated(self.device)
                    if self.max_model_batch_rows == 1:
                        torch.cuda.reset_peak_memory_stats(self.device)
                if stream.get("mode") == "chunk":
                    async for frame in self._generate_chunk_frames(
                        meta,
                        spec,
                        text,
                        visual,
                        reference,
                        condition_meta,
                        current_tokens,
                        baseline_allocated,
                        stream,
                        token,
                        values["output_contract"],
                    ):
                        yield frame
                    return
                result = await asyncio.to_thread(
                    self.runtime.generate_latents,
                    spec,
                    text,
                    visual=visual,
                    reference=reference,
                    abort_token=token,
                )
                baseline_allocated, peak_allocated = self._memory_metrics(
                    baseline_allocated
                )
        finally:
            self._abort_registry.finish(key, token)
        metadata = self._generation_metadata(
            result,
            condition_meta,
            current_tokens=current_tokens,
            baseline_allocated=baseline_allocated,
            peak_allocated=peak_allocated,
        )
        yield _publish(
            self,
            meta,
            {
                "video_latent": result.video_latent,
                "audio_latent": result.audio_latent,
                "generation_metadata": json.dumps(metadata),
                "streamed_output_contract": values["output_contract"],
            },
        )

    def _memory_metrics(self, baseline: int) -> tuple[int, int]:
        if self.parallel_world_size == 1:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                return baseline, torch.cuda.max_memory_allocated(self.device)
            return baseline, 0
        return (
            self.runtime.last_metrics.baseline_allocated_bytes,
            self.runtime.last_metrics.peak_allocated_bytes,
        )

    async def _generate_chunk_frames(
        self,
        meta: Any,
        spec: H3GenerateSpec,
        text: Any,
        visual: Any,
        reference: Any,
        condition_meta: Mapping[str, Any],
        current_tokens: int,
        baseline_allocated: int,
        stream: Mapping[str, Any],
        token: RequestAbortToken,
        output_contract: Any,
    ):
        chunk_count = int(stream["max_chunks"])
        chunk_profile = str(stream["semantic_chunk_profile_ref"])
        events: Queue[object] = Queue(maxsize=1)
        finished = object()

        def enqueue(value: object) -> None:
            while not token.requested:
                try:
                    events.put(value, timeout=0.1)
                    if isinstance(value, tuple):
                        logger.info(
                            "H3 semantic chunk %s committed and queued",
                            value[0],
                        )
                    return
                except Full:
                    continue
            raise RuntimeError("H3 semantic chunk stream cancelled")

        def run_chunks() -> Any:
            try:
                return self.runtime.generate_semantic_chunks(
                    spec,
                    text,
                    max_chunks=chunk_count,
                    visual=visual,
                    reference=reference,
                    abort_token=token,
                    on_chunk=lambda index, value: enqueue((index, value)),
                )
            finally:
                while True:
                    try:
                        events.put(finished, timeout=0.1)
                        break
                    except Full:
                        if token.requested:
                            break

        worker = asyncio.create_task(asyncio.to_thread(run_chunks))
        try:
            while True:
                event = await asyncio.to_thread(events.get)
                if event is finished:
                    break
                chunk_index, result = event
                logger.info("H3 semantic chunk %s preparing graph frame", chunk_index)
                baseline, peak = self._memory_metrics(baseline_allocated)
                metadata = self._generation_metadata(
                    result,
                    condition_meta,
                    current_tokens=current_tokens,
                    baseline_allocated=baseline,
                    peak_allocated=peak,
                    chunk_index=int(chunk_index),
                    chunk_count=chunk_count,
                    chunk_profile=chunk_profile,
                )
                # The FL2VA checkpoint can condition the next chunk on the
                # final clean video plane, but it has no audio-prefix input.
                # Ref2VA can carry both modalities through its typed reference
                # block. Expose that difference instead of implying joint A/V
                # causal continuity for every H3 stream.
                metadata["semantic_chunk_causal_modalities"] = (
                    ["video", "audio"]
                    if self.variant == "ref2va"
                    else ["video"]
                )
                yield _publish(
                    self,
                    meta,
                    {
                        "video_latent": result.video_latent,
                        "audio_latent": result.audio_latent,
                        "generation_metadata": json.dumps(metadata),
                        "streamed_output_contract": output_contract,
                    },
                )
                logger.info("H3 semantic chunk %s graph frame dispatched", chunk_index)
            await worker
            logger.info("H3 semantic chunk generator exhausted after %s chunks", chunk_count)
        except BaseException:
            token.request_abort(
                AbortReason.INTERNAL,
                observed_ns=monotonic_ns(),
                detail="semantic chunk graph stream closed",
            )
            raise

    def cancel_generate(self, session_id: str, gc_id: str) -> None:
        key = RequestKey(str(session_id), str(gc_id))
        self._abort_registry.cancel(
            key,
            observed_ns=monotonic_ns(),
            detail="graph cancel",
        )

    def _stop_infrastructure(self) -> None:
        self._abort_registry.abort_all(
            observed_ns=monotonic_ns(), detail="diffusion role stopping"
        )
        if self._step_batcher is not None:
            self._step_batcher.close()
        close = getattr(self.runtime, "close", None)
        if close is not None:
            close()
        super()._stop_infrastructure()


class H3MuxRole(RoleImpl):
    def __init__(self, name: str, graph_path: str, config: dict, **kwargs: Any) -> None:
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        params = dict((config or {}).get("backend_params") or {})
        self.output_dir = (
            Path(params.get("output_dir") or "output").expanduser().resolve()
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._abort_registry = RequestAbortRegistry()
        self.start()

    async def mux(self, meta: Any, input_params: Mapping[str, Any]):
        key = _request_key(meta)
        token = self._abort_registry.begin(key)
        try:
            _raise_if_aborted(token)
            values = _values(self, input_params)
            metadata = _json(values["decoded_metadata"], "decoded_metadata")
            contract = _json(
                values["decoded_output_contract"], "decoded_output_contract"
            )
            output = Path(
                contract.get("output_path") or self.output_dir / f"{meta.gc_id}.mp4"
            ).expanduser()
            if metadata.get("semantic_chunk"):
                index = int(metadata["semantic_chunk_index"])
                output = output.with_name(
                    f"{output.stem}.chunk-{index:04d}{output.suffix or '.mp4'}"
                )
            mux_started_ns = monotonic_ns()
            path = await asyncio.to_thread(
                mux_h3_tensors,
                values["decoded_video"],
                values["decoded_audio"],
                str(output),
                fps=int(contract.get("fps", 24)),
                sample_rate=int(contract.get("sample_rate", 32_000)),
                abort_token=token,
            )
            _raise_if_aborted(token)
        finally:
            self._abort_registry.finish(key, token)
        metadata["mux_ns"] = monotonic_ns() - mux_started_ns
        yield _publish(
            self,
            meta,
            {
                "response": json.dumps(
                    {
                        "status": (
                            "completed"
                            if not metadata.get("semantic_chunk")
                            or metadata.get("semantic_chunk_final")
                            else "chunk"
                        ),
                        "path": str(path),
                        **metadata,
                    }
                )
            },
        )

    def cancel_mux(self, session_id: str, gc_id: str) -> None:
        key = RequestKey(str(session_id), str(gc_id))
        self._abort_registry.cancel(
            key,
            observed_ns=monotonic_ns(),
            detail="graph cancel",
        )

    def _stop_infrastructure(self) -> None:
        self._abort_registry.abort_all(
            observed_ns=monotonic_ns(), detail="mux role stopping"
        )
        super()._stop_infrastructure()


__all__ = (
    "H3ContextRole",
    "H3DiffusionRole",
    "H3MuxRole",
    "H3RequestParserRole",
)
