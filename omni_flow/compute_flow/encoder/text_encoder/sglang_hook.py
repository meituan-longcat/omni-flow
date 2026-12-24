"""SGLang multimodal-generation text encoder implementation."""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Sequence

import torch

from omni_flow.compute_flow.utils import sglang_multimodal as _common

from .base import TextEncoderBatch, TextEncoderHook, TextEncoderResult
from .registry import register_text_encoder_hook

logger = logging.getLogger(__name__)


@register_text_encoder_hook("sglang", "diffusers")
class SglangTextEncoderHook(TextEncoderHook):
    """Diffusers-layout tokenizers/encoders driven by TextEncodingStage."""

    model_family = "sglang"
    _ENCODER_NAMES = ("text_encoder", "text_encoder_2", "text_encoder_3")
    _TOKENIZER_NAMES = ("tokenizer", "tokenizer_2", "tokenizer_3")

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        backend_params = dict(self.config)
        role_io = dict(backend_params.pop("role_io", {}) or {})
        for name in (
            "enable_cuda_graph",
            "cuda_graph_warmup_steps",
            "cuda_graph_max_entries",
            "cuda_graph_verify_replay",
            "cuda_graph_verify_atol",
            "cuda_graph_verify_rtol",
            "spatial_output_name",
        ):
            backend_params.pop(name, None)
        backend_params["model_path"] = self.model_path
        backend_params.setdefault(
            "dtype",
            {
                torch.bfloat16: "bfloat16",
                torch.float16: "float16",
                torch.float32: "float32",
            }.get(self.dtype, str(self.dtype).replace("torch.", "")),
        )

        wanted = list(role_io.get("required_modules") or [])
        if not wanted:
            wanted = [
                "text_encoder",
                "text_encoder_2",
                "tokenizer",
                "tokenizer_2",
            ]
        self.required_modules = wanted

        diff_kwargs, _srt_kwargs, omni_kwargs = _common.split_backend_params(
            backend_params
        )
        self.server_args = _common.build_diff_server_args(diff_kwargs)
        for name, value in omni_kwargs.items():
            setattr(self.server_args, name, value)

        _common.maybe_init_distributed(self.server_args, type(self).__name__)
        _common.set_global_server_args(self.server_args)
        modules = _common.load_required_modules(
            self.server_args, self.required_modules, type(self).__name__
        )
        self.pipeline = _common.PipelineShim(modules, self.server_args)
        _common.finalize_pipeline_config(self.server_args)
        self.stage = self._build_stage(modules)
        self.prompt_output_names = list(
            self.config.get(
                "prompt_output_names",
                ("prompt_embeds_clip", "prompt_embeds_t5", "prompt_embeds_3"),
            )
        )
        self.pooled_output_names = list(
            self.config.get(
                "pooled_output_names",
                ("pooled_embeds_clip", "pooled_embeds_2", "pooled_embeds_3"),
            )
        )
        logger.info(
            "[SglangTextEncoderHook] pipeline ready modules=%s device=%s",
            sorted(modules),
            self.device,
        )

    def _build_stage(self, modules: Dict[str, Any]):
        from sglang.multimodal_gen.runtime.pipelines_core.stages import (
            TextEncodingStage,
        )

        encoders = [modules[name] for name in self._ENCODER_NAMES if name in modules]
        tokenizers = [
            modules[name] for name in self._TOKENIZER_NAMES if name in modules
        ]
        if not encoders or len(encoders) != len(tokenizers):
            raise ValueError(
                "SglangTextEncoderHook requires matching tokenizer/text_encoder "
                f"modules; encoders={len(encoders)} tokenizers={len(tokenizers)}"
            )
        return TextEncodingStage(text_encoders=encoders, tokenizers=tokenizers)

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> str:
        del options
        if payload is None:
            return ""
        if not isinstance(payload, str):
            raise TypeError(f"text encoder prompt must be str, got {type(payload)!r}")
        return payload

    def collate(self, prepared: Sequence[str]) -> TextEncoderBatch:
        prompts = list(prepared)
        if not prompts:
            raise ValueError("text encoder cannot collate an empty batch")
        return TextEncoderBatch(
            prompts=prompts,
            lengths=torch.tensor([len(prompt) for prompt in prompts], dtype=torch.long),
        )

    def forward(self, batch: TextEncoderBatch) -> Dict[str, torch.Tensor]:
        from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

        request = Req(prompt=batch.prompts)
        request = self.stage.forward(request, self.server_args)
        outputs: Dict[str, torch.Tensor] = {}
        prompt_embeds = getattr(request, "prompt_embeds", None)
        if not isinstance(prompt_embeds, (list, tuple)):
            prompt_embeds = ()
        for name, value in zip(self.prompt_output_names, prompt_embeds):
            if isinstance(value, torch.Tensor):
                outputs[name] = value
        pooled_embeds = getattr(request, "pooled_embeds", None)
        if not isinstance(pooled_embeds, (list, tuple)):
            pooled_embeds = ()
        for name, value in zip(self.pooled_output_names, pooled_embeds):
            if isinstance(value, torch.Tensor):
                outputs[name] = value
        if not outputs:
            raise RuntimeError("TextEncodingStage produced no tensor outputs")
        return outputs

    def split(
        self, output: Dict[str, torch.Tensor], batch: TextEncoderBatch
    ) -> list[TextEncoderResult]:
        for name, value in output.items():
            if value.ndim < 1 or int(value.shape[0]) != batch.size:
                raise ValueError(
                    f"text output {name!r} must have batch={batch.size}, "
                    f"got {tuple(value.shape)}"
                )
        return [
            TextEncoderResult(
                tensors={name: value[index : index + 1] for name, value in output.items()},
                metadata={"prompt_length": int(batch.lengths[index])},
            )
            for index in range(batch.size)
        ]

    def close(self) -> None:
        self.stage = None
        self.pipeline = None


__all__ = ["SglangTextEncoderHook"]
