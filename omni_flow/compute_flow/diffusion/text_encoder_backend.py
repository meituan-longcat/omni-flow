# SPDX-License-Identifier: Apache-2.0
"""TextEncoder role: encode prompt -> publish prompt_embeds via RequestCache.

This role only owns ``encode_prompt``. Request parsing + step protocol +
multi-round bookkeeping all live in ``DiffusionSglangBackend.parse_request``
+ ``prefix_matching`` (reused via ``PreprocessMixin``), matching the LLM
``llm.parse_request → llm.prefix_matching → llm.generate`` topology.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any, Dict, List

from omni_flow.compute_flow.diffusion import _common
from omni_flow.control_flow.roles.role import RequestMeta, RoleImpl

logger = logging.getLogger(__name__)


class TextEncoderBackend(RoleImpl):
    """RoleImpl that runs ``TextEncodingStage.forward`` directly and
    publishes per-encoder prompt embeds to RequestCache.

    Hardcoded I/O contract:
        - required modules: text_encoder*, tokenizer* (FLUX uses 2 of each)
        - inputs from RequestCache: none
        - outputs to RequestCache:
            * ``prompt_embeds_clip``  ← Req.prompt_embeds[0]
            * ``prompt_embeds_t5``    ← Req.prompt_embeds[1]
            * ``pooled_embeds_clip``  ← Req.pooled_embeds[0]
    """

    _ENCODER_NAMES = ("text_encoder", "text_encoder_2", "text_encoder_3")
    _TOKENIZER_NAMES = ("tokenizer", "tokenizer_2", "tokenizer_3")

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        for noisy in (
            "omni_flow.data_flow.memory_manager_client",
            "omni_flow.data_flow.global_params_memory_pool.meta_manager",
            "omni_flow.utils.zmq_server",
        ):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        backend_params = dict(config.get("backend_params", {}))
        dp_size = backend_params.get("dp_size", 1)
        backend_params.pop("role_io", None)

        # Gather any listed required modules from yaml; fall back to the
        # default FLUX-style two-encoder set if none specified.
        role_io_block = config.get("backend_params", {}).get("role_io") or {}
        wanted = list(role_io_block.get("required_modules") or [])
        if not wanted:
            wanted = ["text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2"]
        self._required_modules = wanted

        diff_kwargs, _srt_kwargs, omni_flow_kwargs = _common.split_backend_params(backend_params)
        self.server_args = _common.build_diff_server_args(diff_kwargs)
        for k, v in omni_flow_kwargs.items():
            setattr(self.server_args, k, v)

        super().__init__(
            name, graph_path, config,
            dp_size=dp_size, only_master_serve=False, **kwargs,
        )

        self._engine_lock = threading.Lock()
        self._pipeline = None
        self._text_encoding_stage = None

        try:
            self._ensure_pipeline()
        except Exception as e:
            logger.error(
                "[%s] eager init failed: %s", type(self).__name__, e,
                exc_info=True,
            )
            raise
        self.start()

    def _ensure_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        with self._engine_lock:
            if self._pipeline is not None:
                return self._pipeline
            _common.maybe_init_distributed(self.server_args, type(self).__name__)
            _common.set_global_server_args(self.server_args)
            modules = _common.load_required_modules(
                self.server_args, self._required_modules, type(self).__name__,
            )
            self._pipeline = _common.PipelineShim(modules, self.server_args)
            _common.finalize_pipeline_config(self.server_args)
            self._text_encoding_stage = self._build_stage(modules)
            logger.info(
                "[TextEncoderBackend] role pipeline ready (modules=%s)",
                sorted(modules.keys()),
            )
        return self._pipeline

    def _build_stage(self, modules: Dict[str, Any]):
        from sglang.multimodal_gen.runtime.pipelines_core.stages import (
            TextEncodingStage,
        )
        encoders: List = []
        tokenizers: List = []
        for name in self._ENCODER_NAMES:
            if name in modules:
                encoders.append(modules[name])
        for name in self._TOKENIZER_NAMES:
            if name in modules:
                tokenizers.append(modules[name])
        if not encoders or not tokenizers:
            raise ValueError(
                "TextEncoderBackend requires at least one text_encoder + "
                f"matching tokenizer; got encoders={len(encoders)} "
                f"tokenizers={len(tokenizers)}"
            )
        return TextEncodingStage(text_encoders=encoders, tokenizers=tokenizers)

    # ── public role entry: encode_prompt ───────────────────────────────

    @staticmethod
    def _gather_outputs(req) -> Dict[str, Any]:
        """Pull (CLIP, T5) prompt embeds + pooled CLIP off ``req``.

        TextEncodingStage writes ``Req.prompt_embeds`` as a list[Tensor]
        in encoder order; here we name them per encoder so downstream
        consumers can reassemble deterministically.
        """
        import torch
        out: Dict[str, Any] = {}
        prompt_embeds = getattr(req, "prompt_embeds", None)
        if isinstance(prompt_embeds, list):
            if len(prompt_embeds) > 0 and isinstance(prompt_embeds[0], torch.Tensor):
                out["prompt_embeds_clip"] = prompt_embeds[0]
            if len(prompt_embeds) > 1 and isinstance(prompt_embeds[1], torch.Tensor):
                out["prompt_embeds_t5"] = prompt_embeds[1]
        pooled = getattr(req, "pooled_embeds", None)
        if isinstance(pooled, list) and len(pooled) > 0 and isinstance(pooled[0], torch.Tensor):
            out["pooled_embeds_clip"] = pooled[0]
        return out

    async def encode_prompt(self, meta: RequestMeta, input_params: Dict[str, Any]):
        session_id = meta.session_id
        rid = meta.rid
        input_params = self.memory_manager.get_real_tensor(input_params)
        prompt = input_params.get("prompt") or ""

        self._ensure_pipeline()
        from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
            Req,
        )

        req = Req(prompt=prompt)
        req = self._text_encoding_stage.forward(req, self.server_args)

        # publish_outputs allocates the cross-role buffers via
        # self.memory_manager.create_output, so the matching
        # wrap_output_for_return below sees the data_ptrs in the same
        # client's local_mem_pool_dict view.
        shared_outputs, shapes = _common.publish_outputs(
            self.memory_manager,
            session_id=session_id, rid=rid,
            outputs=self._gather_outputs(req),
        )
        if shared_outputs:
            shapes_str = ",".join(
                f"{k}={tuple(s)}" for k, s in shapes.items()
            )
            logger.info(
                "[TextEncoderBackend] publish rid=%s %s", rid, shapes_str,
            )

        # Pass the JSON blobs through unchanged so diffusion.generate can
        # parse height/width from input_extra_infos and seed/num_inference_steps
        # from sampling_params. No more re-emitting them as separate scalar
        # edges (height_out / width_out / steps_out / seed_out / sampling_out).
        ret = self.memory_manager.wrap_output_for_return({
            "prompt_handle": json.dumps({
                "session_id": session_id, "rid": rid,
                "upstream_keys": list(shared_outputs.keys()),
                "upstream_shapes": shapes,
            }),
            **shared_outputs,
        })
        yield ret

    def stop(self) -> None:
        self._pipeline = None
        self._text_encoding_stage = None
        super().stop()
