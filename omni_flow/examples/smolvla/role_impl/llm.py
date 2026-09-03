"""SmolVLA prefix role implemented by Compute Flow's SGLang backend."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Mapping
from typing import Any

import torch

from omni_flow.compute_flow.llm.modeling_base import MULTIMODAL_FILL_MASK_KEY
from omni_flow.compute_flow.llm.sglang_backend import (
    SglangBackend,
    register_request_cache_param,
)
from omni_flow.compute_flow.llm.vla.contracts import VLARequest
from omni_flow.compute_flow.utils.gen_page_ids import HISTORY_INPUT_EMBS_KEY
from omni_flow.compute_flow.utils.modeling import GPT2BPETokenizer
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.data_flow.memory_manager_client import (
    create_output_tensors,
    synchronize_output_tensors_for_publication,
)
from omni_flow.examples.smolvla.checkpoint import load_smolvla_checkpoint

from .sglang_model import (
    ATTENTION_BLOCK_IDS_KEY,
    PREFIX_PAD_MASK_KEY,
    STATE_MASK_KEY,
    STATE_ROWS_KEY,
)


def _one(value: Any) -> Any:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _snapshot_diffusion_handoff(
    params: Mapping[str, Any],
    *,
    prefix_hash_ids: tuple[int, ...],
) -> dict[str, Any]:
    """Detach the KV-ready graph frame from temporary input storage."""

    valid = tuple(
        bool(value)
        for value in torch.as_tensor(
            _one(params[PREFIX_PAD_MASK_KEY]), dtype=torch.bool
        ).reshape(-1).tolist()
    )
    return {
        "kv_prefix_len": int(_one(params["prefill_len"])),
        "prefix_hash_ids": json.dumps(prefix_hash_ids),
        "prefix_valid_mask": json.dumps(valid),
        "decode_context": str(_one(params["decode_context"])),
        "action_seed": int(_one(params["action_seed"])),
        "diffusion_params": str(_one(params["diffusion_params"])),
    }


class SmolVLALlmBackend(SglangBackend):
    """Join multimodal observations, then publish native paged prefix KV."""

    flatten_inputs = True

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs) -> None:
        local_config = copy.deepcopy(config or {})
        params = local_config.setdefault("backend_params", {})
        self._assets_path = str(
            params.pop("vlm_model_path", None)
            or os.environ.get("OMNI_FLOW_SMOLVLM_ROOT")
            or ""
        )
        if not self._assets_path:
            raise ValueError("SmolVLA requires vlm_model_path/OMNI_FLOW_SMOLVLM_ROOT")
        super().__init__(name=name, graph_path=graph_path, config=local_config, **kwargs)
        self._canonical_prefix_hashes: dict[tuple[str, str], tuple[int, ...]] = {}
        self.checkpoint = load_smolvla_checkpoint(self.server_args.model_path)
        self.tokenizer = GPT2BPETokenizer(self._assets_path, pad_token_id=2)

    def _validate_server_args(self) -> None:
        tp_size = int(getattr(self.server_args, "tp_size", 1) or 1)
        if tp_size not in {1, 2}:
            raise ValueError("SmolVLA SGLang model supports tp_size=1 or tp_size=2")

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
            (STATE_ROWS_KEY, "float32", 32),
            (STATE_MASK_KEY, "bool", 1),
            (ATTENTION_BLOCK_IDS_KEY, "int64", 1),
            (PREFIX_PAD_MASK_KEY, "bool", 1),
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
    ) -> dict[str, Any]:
        frame = {}
        tensor_items = []
        for key, item in values.items():
            if not torch.is_tensor(item):
                frame[key] = item
                continue
            tensor = item.detach().contiguous()
            device = self.compute_device if tensor.dtype.is_floating_point else "cpu"
            tensor_items.append((key, tensor, device))
        specs = [
            {
                "param_name": f"smolvla.{scope}.{key}",
                "req_id": meta.gc_id,
                "session_id": meta.session_id,
                "shape": tuple(tensor.shape),
                "dtype": tensor.dtype,
                "device": device,
            }
            for key, tensor, device in tensor_items
        ]
        shared_tensors = create_output_tensors(
            self.memory_manager, specs
        )
        for (key, tensor, _device), shared in zip(
            tensor_items, shared_tensors, strict=True
        ):
            shared.copy_(tensor.to(device=shared.device))
            frame[key] = shared
        synchronize_output_tensors_for_publication(shared_tensors)
        return self.memory_manager.wrap_output_for_return(frame)

    @staticmethod
    def _hash(value: Any) -> int:
        raw = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
        return int.from_bytes(hashlib.sha256(raw.encode()).digest()[:8], "big") & 0x7FFFFFFF

    def parse_request(self, meta: RequestMeta, input_params: dict[str, Any]):
        params = self._real(input_params)
        request = VLARequest.from_graph_value(
            params.get("input_request", params), expected_model="smolvla"
        )
        encoded = self.tokenizer(
            request.task.rstrip("\n") + "\n",
            padding="max_length",
            max_length=int(self.checkpoint.config["tokenizer_max_length"]),
            truncation=True,
            return_tensors="pt",
        )
        ids = encoded["input_ids"].reshape(-1)
        mask = encoded["attention_mask"].reshape(-1).to(dtype=torch.bool)

        camera_order = [
            name for name in self.checkpoint.camera_names if name in request.images
        ]
        camera_order.extend(sorted(set(request.images) - set(camera_order)))
        if not camera_order:
            raise ValueError("SmolVLA request contains no camera image")
        for index, camera_name in enumerate(camera_order):
            yield self._share(
                meta,
                {
                    "vit_image": request.images[camera_name],
                    "modality_offset": index,
                    "modality_source_length": 1,
                    "hash_id": self._hash(
                        {
                            "camera": camera_name,
                            "request": request.request_id or meta.gc_id,
                        }
                    ),
                    "pad_token_id": 2,
                },
                scope=f"parse_image_{index}",
            )

        seed = request.seed
        if seed is None:
            seed = self._hash(f"{meta.session_id}:{meta.gc_id}")
        diffusion = dict(request.inference)
        diffusion.setdefault("num_steps", int(self.checkpoint.config["num_steps"]))
        stats_key, stats = self.checkpoint.select_action_stats(request.unnorm_key)
        decode_context = json.dumps(
            {
                "action_dim": self.checkpoint.action_dim,
                "adapt_to_pi_aloha": bool(
                    self.checkpoint.config.get("adapt_to_pi_aloha", False)
                ),
                "normalization_mode": "mean_std",
                "action_stats": {"mean": list(stats["mean"]), "std": list(stats["std"])},
                "unnorm_key": stats_key,
            },
            separators=(",", ":"),
        )
        yield self._share(
            meta,
            {
                # Generic join_input owns the final layout.  One source token
                # is reserved per camera and one trailing token is reserved
                # for the continuous state row projected inside the model.
                "full_text_ids": torch.cat(
                    (
                        torch.full(
                            (len(camera_order),), 2, dtype=torch.int32
                        ),
                        ids.to(dtype=torch.int32),
                        torch.tensor([2], dtype=torch.int32),
                    )
                ),
                "modality_count": len(camera_order),
                "normalized_state": torch.tensor(request.state, dtype=torch.float32),
                "language_attention_mask": mask,
                "state_hash_id": self._hash(list(request.state)),
                "action_seed": int(seed),
                "diffusion_params": json.dumps(diffusion, separators=(",", ":")),
                "decode_context": decode_context,
            },
            scope="parse_control",
        )

    def _finalize_join_sequence(
        self,
        *,
        input_params: dict[str, Any],
        input_ids: list[int],
        hash_ids: list[int],
        modality_ranges,
        join_segments,
    ) -> tuple[list[int], list[int]]:
        """Give the trailing state placeholder a content-derived cache key."""

        del modality_ranges, join_segments
        if not input_ids or int(input_ids[-1]) != 2:
            raise ValueError("SmolVLA join requires a trailing state placeholder")
        hash_ids = list(hash_ids)
        hash_ids[-1] = int(_one(input_params["state_hash_id"])) & 0x7FFFFFFF
        return input_ids, hash_ids

    def _build_join_aux_inputs(
        self,
        *,
        input_params: dict[str, Any],
        final_ids: list[int],
        final_ranges,
        join_segments=(),
        req_id: str,
        session_id: str,
    ) -> dict[str, torch.Tensor]:
        """Add the state row consumed by the SGLang model forward hook."""

        del join_segments
        token_count = len(final_ids)
        state = torch.as_tensor(
            _one(input_params["normalized_state"]), dtype=torch.float32
        ).reshape(-1)
        if state.numel() > 32:
            state = state[:32]
        specs = [
            {
                "param_name": STATE_ROWS_KEY, "req_id": req_id,
                "session_id": session_id, "shape": (token_count, 32),
                "dtype": torch.float32, "device": "cpu",
            },
            {
                "param_name": STATE_MASK_KEY, "req_id": req_id,
                "session_id": session_id, "shape": (token_count,),
                "dtype": torch.bool, "device": "cpu",
            },
            {
                "param_name": ATTENTION_BLOCK_IDS_KEY, "req_id": req_id,
                "session_id": session_id, "shape": (token_count,),
                "dtype": torch.int64, "device": "cpu",
            },
            {
                "param_name": PREFIX_PAD_MASK_KEY, "req_id": req_id,
                "session_id": session_id, "shape": (token_count,),
                "dtype": torch.bool, "device": "cpu",
            },
        ]
        tensors = create_output_tensors(self.memory_manager, specs)
        rows, mask, attention_blocks, prefix_pad_mask = tensors
        rows.zero_()
        rows[-1, : state.numel()].copy_(state)
        mask.zero_()
        mask[-1] = True
        # Prefix-LM attention: every image/language row is block 0 (full
        # attention within the block); the final state row is causal-only.
        attention_blocks.fill_(0)
        attention_blocks[-1] = -1
        language_mask = torch.as_tensor(
            _one(input_params["language_attention_mask"]), dtype=torch.bool
        ).reshape(-1)
        image_end = max((int(item[1]) for item in final_ranges), default=0)
        if image_end + int(language_mask.numel()) != token_count - 1:
            raise ValueError(
                "SmolVLA joined prefix layout mismatch: "
                f"images_end={image_end}, language={language_mask.numel()}, "
                f"tokens={token_count}"
            )
        prefix_pad_mask.fill_(True)
        prefix_pad_mask[image_end : image_end + language_mask.numel()].copy_(
            language_mask
        )
        synchronize_output_tensors_for_publication(tensors)
        return {
            STATE_ROWS_KEY: rows,
            STATE_MASK_KEY: mask,
            ATTENTION_BLOCK_IDS_KEY: attention_blocks,
            PREFIX_PAD_MASK_KEY: prefix_pad_mask,
        }

    def _adjust_matched_prefix_len(
        self, *, meta, input_params, history_hash_ids, prefix_len, prefill_len
    ) -> int:
        """Recompute the observation prefix on every control tick.

        The prefix is the source of the action expert's globally shared KV,
        rather than conversational history.  Reusing a content-addressed
        radix hit would let a stale worker/pool satisfy the entire prefill and
        leave no real prefix forward for the current action request.
        """

        del input_params, prefix_len
        hashes = tuple(int(value) for value in history_hash_ids)
        if len(hashes) != int(prefill_len):
            raise ValueError(
                "SmolVLA canonical prefix hash length mismatch: "
                f"{len(hashes)} != {prefill_len}"
            )
        self._canonical_prefix_hashes[(meta.session_id, meta.gc_id)] = hashes
        return 0

    async def generate(self, meta: RequestMeta, input_params: dict[str, Any]):
        params = self._real(input_params)
        if isinstance(params, list):
            params = {key: value for group in params for key, value in group.items()}

        # ``super().generate`` owns the graph input leases through the SGLang
        # forward and releases them during its finalizer.  The temporary input
        # buffers may therefore be recycled before this wrapper resumes.  The
        # Non-hash handoff fields must therefore be copied before entering the
        # async generator.  Content hashes come from the canonical hash-plan
        # hook below, which is the exact identity used for KV publication.
        handoff = _snapshot_diffusion_handoff(params, prefix_hash_ids=())
        request_key = (meta.session_id, meta.gc_id)
        try:
            async for _ in super().generate(meta, input_params):
                # The shared backend may emit a cached-prefill diagnostic ACK.
                # The VLA graph exposes exactly one model-neutral completion frame.
                pass
            canonical_hashes = self._canonical_prefix_hashes.pop(request_key, None)
            if canonical_hashes is None:
                raise RuntimeError(
                    "SmolVLA generate completed without a canonical KV hash plan"
                )
            handoff["prefix_hash_ids"] = json.dumps(canonical_hashes)
        finally:
            self._canonical_prefix_hashes.pop(request_key, None)
        yield self.memory_manager.wrap_output_for_return(handoff)


__all__ = ["SmolVLALlmBackend"]
