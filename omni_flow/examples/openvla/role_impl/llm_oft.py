"""OpenVLA-OFT feature extraction on Compute Flow's SGLang backend."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from omni_flow.compute_flow.llm.modeling_base import MULTIMODAL_FILL_MASK_KEY
from omni_flow.compute_flow.llm.sglang_backend import (
    SglangBackend,
    register_request_cache_param,
)
from omni_flow.compute_flow.llm.vla.contracts import VLARequest
from omni_flow.compute_flow.utils.gen_page_ids import HISTORY_INPUT_EMBS_KEY
from omni_flow.compute_flow.utils.modeling import LlamaSentencePieceTokenizer
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.examples.openvla.checkpoint_oft import load_openvla_oft_checkpoint

from .sglang_model_oft import (
    ATTENTION_BLOCK_IDS_KEY,
    PROPRIO_MASK_KEY,
    PROPRIO_ROWS_KEY,
    ZERO_TOKEN_MASK_KEY,
)


ACTION_DIM = 7
CHUNK_SIZE = 8
ACTION_FEATURE_TOKENS = ACTION_DIM * CHUNK_SIZE
PROPRIO_DIM = 8
ACTION_TOKEN_MASK_KEY = "openvla_action_token_mask"


def _one(value: Any) -> Any:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


class OpenVLAOFTLlmBackend(SglangBackend):
    """Run one bidirectional VLM forward and publish 56 OFT feature rows."""

    flatten_inputs = True

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs) -> None:
        local_config = copy.deepcopy(config or {})
        params = local_config.setdefault("backend_params", {})
        model_path = str(
            params.get("model_path") or os.environ.get("OMNI_FLOW_MODEL_ROOT") or ""
        )
        self.checkpoint = load_openvla_oft_checkpoint(model_path)
        os.environ["OMNI_FLOW_OPENVLA_OFT_PROPRIO_PROJECTOR"] = str(
            self.checkpoint.proprio_projector_path
        )
        self._assets_path = Path(
            params.pop("assets_path", None)
            or os.environ.get("OMNI_FLOW_OPENVLA_ASSETS")
            or ""
        ).expanduser().resolve()
        if not (self._assets_path / "tokenizer.model").is_file():
            raise FileNotFoundError(
                f"OpenVLA tokenizer.model is missing: {self._assets_path}"
            )
        super().__init__(name=name, graph_path=graph_path, config=local_config, **kwargs)
        self.tokenizer = LlamaSentencePieceTokenizer(
            self._assets_path / "tokenizer.model", pad_token_id=32000
        )

    def _validate_server_args(self) -> None:
        if int(getattr(self.server_args, "tp_size", 1) or 1) != 1:
            raise ValueError("OpenVLA-OFT SGLang model currently supports tp_size=1")
        if not bool(getattr(self.server_args, "enable_return_hidden_states", False)):
            raise ValueError("OpenVLA-OFT requires enable_return_hidden_states=true")
        if not bool(getattr(self.server_args, "disable_radix_cache", False)):
            raise ValueError(
                "OpenVLA-OFT must disable native radix reuse because image/proprio "
                "content is overlaid onto identical placeholder token IDs"
            )

    def _configure_request_cache_config(
        self,
        request_cache_config: dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        for name, dtype, dim in (
            (HISTORY_INPUT_EMBS_KEY, model_dtype, model_hidden_size),
            (MULTIMODAL_FILL_MASK_KEY, "bool", 1),
            (ZERO_TOKEN_MASK_KEY, "bool", 1),
            (PROPRIO_ROWS_KEY, "float32", PROPRIO_DIM),
            (PROPRIO_MASK_KEY, "bool", 1),
            (ATTENTION_BLOCK_IDS_KEY, "int64", 1),
        ):
            register_request_cache_param(request_cache_config, name, dtype, dim)
            inputs = request_cache_config.setdefault("request_cache_input_names", [])
            if name not in inputs:
                inputs.append(name)

    def _real(self, value: Any) -> Any:
        try:
            return self.memory_manager.get_real_tensor(
                value, flatten=self.flatten_inputs
            )
        except TypeError:
            return self.memory_manager.get_real_tensor(value)

    def _share(
        self,
        meta: RequestMeta,
        values: Mapping[str, Any],
        *,
        scope: str,
    ):
        frame = {}
        for key, item in values.items():
            if not torch.is_tensor(item):
                frame[key] = item
                continue
            tensor = item.detach().contiguous()
            device = self.compute_device if tensor.dtype.is_floating_point else "cpu"
            shared = self.memory_manager.create_output(
                f"openvla_oft.{scope}.{key}",
                req_id=meta.gc_id,
                session_id=meta.session_id,
                shape=tuple(tensor.shape),
                dtype=tensor.dtype,
                device=device,
            )
            shared.copy_(tensor.to(device=shared.device))
            frame[key] = shared
        return self.memory_manager.wrap_output_for_return(frame)

    @staticmethod
    def _hash(value: Any) -> int:
        raw = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
        return int.from_bytes(hashlib.sha256(raw.encode()).digest()[:8], "big") & 0x7FFFFFFF

    @staticmethod
    def _camera_order(images: Mapping[str, Any]) -> list[str]:
        primary = [name for name in ("full_image", "image", "camera1") if name in images]
        wrists = sorted(name for name in images if "wrist" in name.lower())
        remainder = sorted(name for name in images if name not in set(primary + wrists))
        return primary[:1] + wrists + remainder

    def _decode_context(self, unnorm_key: str | None):
        selected_key, stats = self.checkpoint.select_stats(unnorm_key)
        action = stats.get("action")
        if not isinstance(action, Mapping):
            raise ValueError(f"OFT statistics {selected_key!r} do not contain action")
        context = {
            "action_dim": ACTION_DIM,
            "chunk_size": CHUNK_SIZE,
            "normalization_mode": "quantiles",
            "action_stats": {
                name: list(action[name])
                for name in ("q01", "q99", "mask")
                if name in action
            },
            "unnorm_key": selected_key,
        }
        return json.dumps(context, separators=(",", ":")), stats

    @staticmethod
    def _normalize_proprio(state, stats: Mapping[str, Any]) -> torch.Tensor:
        proprio = stats.get("proprio")
        if not isinstance(proprio, Mapping):
            raise ValueError("OFT dataset statistics do not contain proprio")
        low = torch.tensor(proprio["q01"], dtype=torch.float32)
        high = torch.tensor(proprio["q99"], dtype=torch.float32)
        value = torch.tensor(state, dtype=torch.float32)
        if value.numel() != PROPRIO_DIM:
            raise ValueError(f"OpenVLA-OFT proprio must have {PROPRIO_DIM} values")
        return (2.0 * (value - low) / (high - low + 1e-8) - 1.0).clamp_(-1, 1)

    def parse_request(self, meta: RequestMeta, input_params: dict[str, Any]):
        params = self._real(input_params)
        request = VLARequest.from_graph_value(
            params.get("input_request", params), expected_model="openvla-oft"
        )
        camera_order = self._camera_order(request.images)
        if len(camera_order) != 2:
            raise ValueError(
                "LIBERO OpenVLA-OFT requires exactly two images "
                f"(primary + wrist), got {camera_order}"
            )
        prompt = (
            "In: What action should the robot take to "
            f"{request.task.lower()}?\nOut:"
        )
        prompt_ids = self.tokenizer(
            prompt, return_tensors="pt", padding=False
        )["input_ids"].reshape(-1)
        if int(prompt_ids[-1]) != 29871:
            prompt_ids = torch.cat(
                (prompt_ids, torch.tensor([29871], dtype=prompt_ids.dtype))
            )
        action_placeholders = torch.full(
            (ACTION_FEATURE_TOKENS,), 1, dtype=prompt_ids.dtype
        )
        input_ids = torch.cat(
            (prompt_ids, action_placeholders, torch.tensor([2], dtype=prompt_ids.dtype))
        )
        action_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        action_mask[
            len(prompt_ids) : len(prompt_ids) + ACTION_FEATURE_TOKENS
        ] = True
        pad_id = int(self.tokenizer.pad_token_id)
        input_ids = torch.cat(
            (input_ids[:1], torch.full((3,), pad_id, dtype=input_ids.dtype), input_ids[1:])
        )
        action_mask = torch.cat(
            (action_mask[:1], torch.zeros(3, dtype=torch.bool), action_mask[1:])
        )
        decode_context, stats = self._decode_context(request.unnorm_key)
        normalized_proprio = self._normalize_proprio(request.state, stats)
        for index, camera_name in enumerate(camera_order):
            image = request.images[camera_name]
            yield self._share(
                meta,
                {
                    "vit_image": image,
                    "modality_offset": index + 1,
                    "modality_source_length": 1,
                    "modality_count": len(camera_order),
                    "hash_id": self._hash({"camera": camera_name, "image": image}),
                    "pad_token_id": pad_id,
                },
                scope=f"parse_image_{index}",
            )
        yield self._share(
            meta,
            {
                "full_text_ids": input_ids.to(dtype=torch.int32),
                "action_token_mask": action_mask,
                "modality_count": len(camera_order),
                "request_step": -1,
                # One sample terminates immediately after the single prefill
                # forward and makes SGLang return the complete prompt states.
                "max_new_tokens": 1,
                "sampling_params": json.dumps(
                    {"temperature": 0.0, "max_new_tokens": 1},
                    separators=(",", ":"),
                ),
                "vit_count": len(camera_order),
                "normalized_proprio": normalized_proprio,
                "proprio_hash_id": self._hash(list(request.state)),
                "decode_context": decode_context,
            },
            scope="parse_control",
        )

    @staticmethod
    def _expand_join_mask(source, final_ranges, join_segments, *, fill: bool):
        values = torch.as_tensor(_one(source), dtype=torch.bool).reshape(-1).tolist()
        out: list[bool] = []
        cursor = 0
        for segment, (start, end) in zip(join_segments, final_ranges):
            out.extend(values[cursor : segment.source_offset])
            out.extend([fill] * (end - start))
            cursor = segment.source_offset + segment.source_length
        out.extend(values[cursor:])
        return out

    @staticmethod
    def _proprio_index(final_ranges) -> int:
        if len(final_ranges) != 2:
            raise ValueError("OpenVLA-OFT join requires exactly two image ranges")
        return int(final_ranges[-1][1])

    def _finalize_join_sequence(
        self, *, input_params, input_ids, hash_ids, modality_ranges, join_segments,
    ):
        del input_params, hash_ids, modality_ranges, join_segments
        # OFT deliberately disables native radix reuse: the full sequence must
        # be recomputed because its attention is bidirectional and modality
        # content is overlaid onto placeholder IDs.  Therefore there is no
        # external KV namespace to content-address here; keep the generic
        # backend's history-free invariant (hash IDs == model token IDs).
        return input_ids, list(input_ids)

    def _build_join_aux_inputs(
        self, *, input_params, final_ids, final_ranges, join_segments=(),
        req_id: str, session_id: str,
    ):
        token_count = len(final_ids)

        def publish(name, values, dtype):
            output = self.memory_manager.create_output(
                name, req_id=req_id, session_id=session_id,
                shape=tuple(values.shape), dtype=dtype, device="cpu",
            )
            output.copy_(values.to(dtype=dtype))
            return output

        placeholder_values = self._expand_join_mask(
            input_params["action_token_mask"], final_ranges, join_segments, fill=False
        )
        zero_mask = torch.tensor(placeholder_values, dtype=torch.bool)
        positions = zero_mask.nonzero(as_tuple=False).reshape(-1)
        if positions.numel() == 0:
            raise ValueError("OpenVLA-OFT prompt contains no action placeholders")
        action_start = int(positions[0]) - 1
        selection = torch.zeros(token_count, dtype=torch.bool)
        selection[action_start : action_start + ACTION_FEATURE_TOKENS] = True
        if int(selection.sum()) != ACTION_FEATURE_TOKENS:
            raise ValueError("OpenVLA-OFT action feature window exceeds joined sequence")

        proprio = torch.as_tensor(
            _one(input_params["normalized_proprio"]), dtype=torch.float32
        ).reshape(-1)
        rows = torch.zeros((token_count, PROPRIO_DIM), dtype=torch.float32)
        proprio_mask = torch.zeros(token_count, dtype=torch.bool)
        index = self._proprio_index(final_ranges)
        rows[index] = proprio
        proprio_mask[index] = True
        attention_blocks = torch.zeros(token_count, dtype=torch.int64)
        return {
            ZERO_TOKEN_MASK_KEY: publish(ZERO_TOKEN_MASK_KEY, zero_mask, torch.bool),
            ACTION_TOKEN_MASK_KEY: publish(
                ACTION_TOKEN_MASK_KEY, selection, torch.bool
            ),
            PROPRIO_ROWS_KEY: publish(PROPRIO_ROWS_KEY, rows, torch.float32),
            PROPRIO_MASK_KEY: publish(PROPRIO_MASK_KEY, proprio_mask, torch.bool),
            ATTENTION_BLOCK_IDS_KEY: publish(
                ATTENTION_BLOCK_IDS_KEY, attention_blocks, torch.int64
            ),
        }

    def _engine_generate_extra_kwargs(self, *, input_params, plan):
        del input_params, plan
        return {"return_hidden_states": True}

    def _augment_generation_frame(
        self, frame, *, engine_output, input_params, plan, rid, session_id,
    ):
        del plan
        if not frame.get("finish"):
            return frame
        raw_states = (engine_output.get("meta_info") or {}).get("hidden_states")
        if not raw_states:
            raise RuntimeError("OpenVLA-OFT did not receive prompt hidden states")
        parts = []
        for value in raw_states:
            part = torch.as_tensor(value)
            if part.ndim == 1:
                part = part.unsqueeze(0)
            if part.ndim != 2:
                raise RuntimeError(
                    f"unexpected OpenVLA-OFT hidden-state shape {tuple(part.shape)}"
                )
            parts.append(part)
        hidden = torch.cat(parts, dim=0).to(torch.bfloat16).cpu().contiguous()
        selection = torch.as_tensor(
            input_params[ACTION_TOKEN_MASK_KEY], dtype=torch.bool
        ).reshape(-1)
        prompt_len = int(selection.numel())
        if hidden.shape[0] < prompt_len:
            raise RuntimeError(
                "OpenVLA-OFT hidden states do not cover the complete prompt: "
                f"{hidden.shape[0]} < {prompt_len}"
            )
        features = hidden[:prompt_len][selection]
        if tuple(features.shape) != (ACTION_FEATURE_TOKENS, 4096):
            raise RuntimeError(
                f"invalid OpenVLA-OFT feature shape {tuple(features.shape)}"
            )
        shared = self.memory_manager.create_output(
            "openvla_oft.action_features",
            req_id=rid,
            session_id=session_id,
            shape=(1, ACTION_FEATURE_TOKENS, 4096),
            dtype=features.dtype,
            device="cpu",
        )
        shared[0].copy_(features)
        frame.update(
            {
                "hidden_states": shared,
                "decode_context": str(_one(input_params["decode_context"])),
                "generation_metadata": json.dumps(
                    {"generator": "sglang-openvla-oft-l1", "llm_forwards": 1},
                    separators=(",", ":"),
                ),
            }
        )
        return frame


__all__ = ["OpenVLAOFTLlmBackend"]
