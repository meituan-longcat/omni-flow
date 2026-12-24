# SPDX-License-Identifier: Apache-2.0
"""Hunyuan startup bindings; native services own per-request LLM policy.

Request formatting remains in the Entry parser. Model computation stays in SGLang.
"""
from __future__ import annotations

from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm_request import HunyuanImage3LlmBackendRequestHooks


from omni_flow.compute_flow.llm.llm_backend import SglangBackend
from omni_flow.compute_flow.llm.request_schema import native_dtype_name

import json
import os

class HunyuanImage3LlmBackend(HunyuanImage3LlmBackendRequestHooks, SglangBackend):
    """Joint-image policy on the shared Rust generate and resource services."""

    _COMPOSITE_MODALITIES = {"cond_joint_image"}

    def _post_engine_init(self):
        self._is_hunyuan_image3 = True
        self._hyi3_tokenizer = None
        self._hyi3_image_processor = None
        self._hyi3_model_path = str(self.server_args.model_path)
        self._joint_sep_token_id = None
        # The current auto_llm graph emits tokens to Entry's existing auto_dit
        # parser. Ratio termination is request-specific, never instance-wide.
        self._hyi3_ratio_tokens = dict(self._trigger_token_map)
        self._trigger_token_map = {}

    def _native_hunyuan_services(self):
        if not hasattr(self, "_hyi3_native_services"):
            from omni_hunyuan_generate_native import services
            dtype = next(dtype for name, dtype, _ in self.all_cache_info
                         if name == self.input_embs_key)
            self._hyi3_native_services = services(json.dumps(dict(
                image_token=int(self.model_config.get("image_token_id", 128006)),
                separator=self._fixed_joint_sep_id(), dtype=native_dtype_name(dtype),
                triggers=self._hyi3_ratio_tokens,
                reuse_prefix=os.environ.get("OMNI_FLOW_HUNYUAN3_STRICT_NO_KV_REUSE") != "1",
            )), self.memory_manager._resources.export_output_service())
        return self._hyi3_native_services

    def _native_prompt_hook(self):
        return dict(
            controls=["_hyi3_joint_layout", "modality_ranges"],
            prompt_tail_fields=[], output_fields=[], input_context=["joined_ranges"],
            metadata_fields=["prefill_atomic_ranges"],
            history_metadata_fields=["hunyuan_image3", "atomic_groups"],
            history_only=False, prefix_limit=True,
        ), self._native_hunyuan_services()[0]

    def _native_business_hook(self):
        return self._native_hunyuan_services()[1]
