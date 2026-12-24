"""Independent aligner audio tower plus a resident SGLang Qwen3 runtime."""

from __future__ import annotations

from omni_flow.compute_flow.utils.resource_program import resource_program
from omni_flow.utils.native_runtime.calls import adapter_call
from omni_flow.utils.native_runtime.hook_adapters import async_implementation
from omni_flow.utils.native_runtime.gates import KeyedGate

import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch


def checkpoint_config(model_path):
    root = Path(model_path)
    if not (root / "config.json").is_file():
        raise ValueError("forced_aligner.model_path must be a local checkpoint directory")
    raw = json.loads((root / "config.json").read_text())
    thinker = raw.get("thinker_config", {})
    if "forced_aligner" not in str(thinker.get("model_type", "")):
        raise ValueError("forced_aligner.model_path must point to Qwen3-ForcedAligner, not ASR")
    return raw


def runtime_params(model_path, raw, device, dtype, overrides=None):
    """Constrain execution to one serial causal extend, using private KV slots."""
    params = dict(overrides or {})
    if params.get("attention_backend", "triton") != "triton":
        raise ValueError("forced_aligner currently requires SGLang triton attention")
    if int(params.get("chunked_prefill_size", 4096)) <= 0:
        raise ValueError("forced_aligner chunked_prefill_size must be positive to preserve causal attention")
    if int(params.get("tensor_parallel_size", 1)) != 1 or int(params.get("tp_size", 1)) != 1:
        raise ValueError("forced_aligner currently supports tensor_parallel_size=1")
    for key in ("nnodes", "dp_size", "pp_size", "pipeline_parallel_size"):
        if int(params.get(key, 1)) != 1:
            raise ValueError(f"forced_aligner requires {key}=1")
    for key in ("prefill_attention_backend", "decode_attention_backend"):
        if params.get(key) not in (None, "triton"):
            raise ValueError(f"forced_aligner requires {key}=triton")
    text = raw["thinker_config"]["text_config"]
    params.setdefault("attention_backend", "triton")
    params.setdefault("chunked_prefill_size", 4096)
    context_limit = int(text.get("max_position_embeddings", 8192))
    params.setdefault("context_length", context_limit)
    if not 0 < int(params["context_length"]) <= context_limit:
        raise ValueError(f"forced_aligner context_length must be within checkpoint limit {context_limit}")
    params.setdefault("mem_fraction_static", 0.15)
    params.update(
        model_path=str(model_path), dtype=str(dtype).removeprefix("torch."),
        base_gpu_id=device.index or 0, tensor_parallel_size=1,
        max_running_requests=1, page_size=1,
        # Activate the external-forward scheduler hook; its init_buffer is a
        # no-op. The model still bypasses generation request-cache methods.
        enable_request_cache=1, enable_omni_kv_cache=0,
        disable_cuda_graph=True, disable_piecewise_cuda_graph=True,
        disable_overlap_schedule=True, skip_tokenizer_init=True,
    )
    patches = dict(params.get("json_model_override_args") or {})
    patches.update(
        omni_architectures=["Qwen3ForcedAlignerForClassification"],
        hidden_size=int(text["hidden_size"]),
    )
    params["json_model_override_args"] = patches
    return params


class Qwen3AlignerRuntime:
    def __init__(self, model_path, *, device, dtype, attention_backend="sdpa", sglang_params=None):
        raw = checkpoint_config(model_path)
        self.config = SimpleNamespace(**{
            **raw, "thinker_config": SimpleNamespace(**raw["thinker_config"]),
        })
        self.device = torch.device(device)
        self.dtype = dtype
        if self.device.type != "cuda":
            raise ValueError("the SGLang forced aligner requires a CUDA device")
        # Select the external-forward transport before importing SRT registries.
        from omni_flow.compute_flow.llm.backends.sglang.external_forward import SglangExternalForwardRuntime
        from .modeling import configuration_qwen3_asr  # noqa: F401
        from sglang.srt.models.registry import ModelRegistry
        from transformers import AutoFeatureExtractor, AutoTokenizer
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
        from omni_flow.compute_flow.utils.modeling import TensorParallelContext
        from .modeling.audio_encoder import Qwen3ASRAudioEncoder
        from .audio_encoder import _load_audio_tower_weights

        package = "omni_flow.examples.qwen3_asr.role_impl.modeling"
        os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = package
        ModelRegistry.register(package, overwrite=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)
        self.audio_tower = Qwen3ASRAudioEncoder(
            Qwen3OmniMoeAudioEncoderConfig(**raw["thinker_config"]["audio_config"]),
            context=TensorParallelContext(), attention_backend=attention_backend,
            device=self.device, dtype=dtype,
        )
        _load_audio_tower_weights(self.audio_tower, model_path)
        params = runtime_params(model_path, raw, self.device, dtype, sglang_params)
        self.max_tokens = min(int(params.get("max_total_tokens") or params["context_length"]), int(params["context_length"]))
        self.runtime = SglangExternalForwardRuntime(backend_params=params)
        self.runtime.load_model()
        actual_capacity = self.runtime.model_config.get("max_total_num_tokens")
        if actual_capacity is not None:
            self.max_tokens = min(self.max_tokens, int(actual_capacity))
        # KV addresses [0, n) are reused only after the synchronous call ends.
        import omni_flow_data_flow_v2_native as native
        self._gate = KeyedGate(native)

    def predict(self, prompt, waveform, expected_slots, *, resource_context):
        with self._gate.scope("forward"):
            return self._predict(prompt, waveform, expected_slots, resource_context=resource_context)

    @async_implementation(predict)
    async def predict_async(self, prompt, waveform, expected_slots, *, resource_context):
        async with self._gate.scope_async("forward"):
            return await self._predict_async(prompt, waveform, expected_slots, resource_context=resource_context)

    @resource_program
    @torch.inference_mode()
    def _predict(self, prompt, waveform, expected_slots, *, resource_context):
        from .audio_encoder import qwen3_asr_num_audio_tokens

        features = self.feature_extractor(
            waveform, sampling_rate=16000, return_attention_mask=True,
            return_tensors="pt", padding="longest", truncation=False,
        )
        mask = features["attention_mask"][0].bool()
        n_audio = qwen3_asr_num_audio_tokens(int(mask.sum()))
        expanded = prompt.replace("<|audio_pad|>", "<|audio_pad|>" * n_audio)
        ids = self.tokenizer(expanded, add_special_tokens=False)["input_ids"]
        n = len(ids)
        if n > self.max_tokens:
            raise ValueError(f"alignment needs {n} tokens, exceeds configured capacity {self.max_tokens}")
        if ids.count(int(self.config.timestamp_token_id)) != expected_slots:
            raise ValueError("processor did not produce two timestamp slots per unit")
        packed = features["input_features"][0, :, mask].to(device=self.device, dtype=self.dtype)
        audio = self.audio_tower(
            packed, feature_lens=torch.tensor([int(mask.sum())], device=self.device),
        ).last_hidden_state
        if audio.shape[0] != n_audio:
            raise ValueError("aligner audio token length mismatch")
        input_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
        slot_ids = torch.arange(n, dtype=torch.int32, device=self.device)
        audio = audio.contiguous()
        # Declare the actual packed layout before submitting compute. Native
        # workspaces align each tensor to 256 bytes and own the request grants.
        input_bytes = sum((value.numel() * value.element_size() + 255) // 256 * 256
                          for value in (input_ids, slot_ids, audio))
        workspace = yield adapter_call(self.runtime, "prepare_workspace",
            resource_context, input_bytes, expected_slots * 8, [])
        try:
            result = yield adapter_call(self.runtime, "forward",
                input_ids=input_ids, seq_lens=[n], extend_prefix_lens=[0],
                extend_seq_lens=[n], slot_ids=slot_ids, req_pool_indices=[0],
                output_shape=[expected_slots, 1], output_dtype=torch.int64,
                extras={"alignment_audio_embeds": audio}, prepared_workspace=workspace, native_kv_retained=True,
            )
            # Materialize the small result before its original workspace retires.
            return result.flatten().cpu().clone()
        finally:
            yield adapter_call(self.runtime, "release_workspace", workspace)

    _predict_async = _predict.asynchronous

    def close(self):
        self.runtime.unload()
