"""Vanilla OpenVLA on Compute Flow's native SGLang backend."""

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
from omni_flow.compute_flow.llm.vla.checkpoint import load_json_object
from omni_flow.compute_flow.llm.vla.contracts import VLARequest
from omni_flow.compute_flow.utils.gen_page_ids import HISTORY_INPUT_EMBS_KEY
from omni_flow.compute_flow.utils.modeling import LlamaSentencePieceTokenizer
from omni_flow.control_flow.roles.role import RequestMeta


def _one(value: Any) -> Any:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


class OpenVLALlmBackend(SglangBackend):
    """Join vision rows and run the seven-token action decode in SGLang."""

    flatten_inputs = True

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs) -> None:
        local_config = copy.deepcopy(config or {})
        params = local_config.setdefault("backend_params", {})
        self._assets_path = Path(
            params.pop("assets_path", None)
            or os.environ.get("OMNI_FLOW_OPENVLA_ASSETS")
            or params.get("model_path")
            or os.environ.get("OMNI_FLOW_MODEL_ROOT")
            or ""
        ).expanduser().resolve()
        if not (self._assets_path / "tokenizer.model").is_file():
            raise FileNotFoundError(
                f"OpenVLA tokenizer.model is missing: {self._assets_path}"
            )
        super().__init__(name=name, graph_path=graph_path, config=local_config, **kwargs)
        model_root = Path(self.server_args.model_path).expanduser().resolve()
        self.checkpoint_config = load_json_object(model_root / "config.json")
        self.tokenizer = LlamaSentencePieceTokenizer(
            self._assets_path / "tokenizer.model",
            pad_token_id=int(self.checkpoint_config.get("pad_token_id", 32000)),
        )

    def _validate_server_args(self) -> None:
        if int(getattr(self.server_args, "tp_size", 1) or 1) != 1:
            raise ValueError("OpenVLA SGLang model currently supports tp_size=1")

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
                f"openvla.{scope}.{key}",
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

    def _decode_context(self, unnorm_key: str | None) -> str:
        stats = self.checkpoint_config.get("norm_stats") or {}
        if unnorm_key is None:
            if len(stats) != 1:
                raise ValueError(
                    "OpenVLA unnorm_key is required; available keys: "
                    + ", ".join(sorted(stats))
                )
            unnorm_key = next(iter(stats))
        if unnorm_key not in stats:
            raise ValueError(f"unknown OpenVLA unnorm_key {unnorm_key!r}")
        action = stats[unnorm_key]["action"]
        text_config = self.checkpoint_config.get("text_config") or {}
        return json.dumps(
            {
                "action_dim": len(action["q01"]),
                "vocab_size": int(text_config.get("vocab_size", 32064))
                - int(self.checkpoint_config.get("pad_to_multiple_of", 64)),
                "n_action_bins": int(self.checkpoint_config["n_action_bins"]),
                "action_stats": {
                    key: list(action[key])
                    for key in ("q01", "q99", "mask")
                    if key in action
                },
                "unnorm_key": unnorm_key,
            },
            separators=(",", ":"),
        )

    def parse_request(self, meta: RequestMeta, input_params: dict[str, Any]):
        params = self._real(input_params)
        request = VLARequest.from_graph_value(
            params.get("input_request", params), expected_model="openvla"
        )
        if len(request.images) != 1:
            raise ValueError(
                f"vanilla OpenVLA requires exactly one image, got {list(request.images)}"
            )
        image_name, image = next(iter(request.images.items()))
        prompt = (
            "In: What action should the robot take to "
            f"{request.task.lower()}?\nOut:"
        )
        ids = self.tokenizer(prompt, return_tensors="pt", padding=False)[
            "input_ids"
        ].reshape(-1)
        # The reference processor's prompt ends in the SentencePiece whitespace
        # token. Preserve it explicitly if an alternate tokenizer asset omits it.
        if int(ids[-1]) != 29871:
            ids = torch.cat((ids, torch.tensor([29871], dtype=ids.dtype)))
        pad_id = int(self.tokenizer.pad_token_id)
        ids = torch.cat(
            (ids[:1], torch.tensor([pad_id], dtype=ids.dtype), ids[1:])
        )
        context = self._decode_context(request.unnorm_key)
        action_dim = int(json.loads(context)["action_dim"])
        yield self._share(
            meta,
            {
                "vit_image": image,
                "modality_offset": 1,
                "modality_source_length": 1,
                "modality_count": 1,
                "hash_id": self._hash({"camera": image_name, "image": image}),
                "pad_token_id": pad_id,
            },
            scope="parse_image",
        )
        yield self._share(
            meta,
            {
                "full_text_ids": ids.to(dtype=torch.int32),
                "modality_count": 1,
                "request_step": -1,
                "max_new_tokens": action_dim,
                "vit_count": 1,
                "sampling_params": json.dumps(
                    {
                        "temperature": 0.0,
                        "max_new_tokens": action_dim,
                        "skip_special_tokens": False,
                    },
                    separators=(",", ":"),
                ),
                "decode_context": context,
            },
            scope="parse_control",
        )

    async def generate(self, meta: RequestMeta, input_params: dict[str, Any]):
        params = self._real(input_params)
        if isinstance(params, list):
            params = {key: value for group in params for key, value in group.items()}
        generated: list[int] = []
        async for frame in super().generate(meta, input_params):
            real = self._real(frame)
            if isinstance(real, list):
                real = {key: value for group in real for key, value in group.items()}
            if real.get("full_output_tokens") is not None:
                generated = [int(value) for value in real["full_output_tokens"]]
            elif real.get("output_tokens") is not None:
                generated.extend(int(value) for value in real["output_tokens"])
        expected = int(_one(params["max_new_tokens"]))
        if len(generated) != expected:
            raise RuntimeError(
                f"OpenVLA generated {len(generated)} action tokens; expected {expected}"
            )
        context = str(_one(params["decode_context"]))
        yield self._share(
            meta,
            {
                "token_ids": torch.tensor(generated, dtype=torch.int64),
                "decode_context": context,
                "generation_metadata": json.dumps(
                    {
                        "generator": "sglang-greedy",
                        "autoregressive_tokens": expected,
                    },
                    separators=(",", ":"),
                ),
            },
            scope="generate",
        )


__all__ = ["OpenVLALlmBackend"]
