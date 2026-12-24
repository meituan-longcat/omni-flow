"""Standalone MiniMax-H3 base and Solar Stage2 EMA loading.

The Stage2 directory is treated strictly as a weight artifact. This module
does not import or execute the SolarWM repository.
"""

from pathlib import Path
from types import SimpleNamespace
import json

import torch
from torch import nn
from torch.nn import functional as F


class _LoRALinear(nn.Module):
    """Inference-only LoRA wrapper with no PEFT dependency."""

    def __init__(self, base, a, b):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("Solar Stage2 LoRA targets must be linear layers")
        if tuple(a.shape) != (384, base.in_features) or tuple(b.shape) != (base.out_features, 384):
            raise ValueError("Solar Stage2 LoRA tensor shape differs from its base layer")
        self.base = base
        self.lora_A = nn.Parameter(a.to(base.weight.device, torch.bfloat16), requires_grad=False)
        self.lora_B = nn.Parameter(b.to(base.weight.device, torch.bfloat16), requires_grad=False)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, value):
        result = self.base(value)
        update = F.linear(F.linear(value.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return result + update.to(result.dtype)


def _load_stage2_lora(model, checkpoint, *, expected_step, weight_source):
    root = Path(checkpoint).expanduser().resolve()
    complete = json.loads((root / "COMPLETE.json").read_text())
    manifest = json.loads((root / "checkpoint-manifest.json").read_text())
    if complete.get("step") != expected_step or manifest.get("step") != expected_step:
        raise ValueError(f"Solar Stage2 checkpoint is not step {expected_step}")
    contract = manifest.get("contract", {})
    if any(contract.get(key) != value for key, value in {
        "family": "minimax_h3", "stage": "stage2",
        "parameterization": "peft-lora-r384-alpha384",
    }.items()):
        raise ValueError("Solar Stage2 checkpoint contract differs")
    if weight_source != "ema":
        raise ValueError("the released optimizer-free Stage2 package contains EMA only")
    payload = torch.load(root / "ema.pt", map_location="cpu", mmap=True, weights_only=True)
    if payload.get("schema") != "solarwm.minimax-h3-ema.v1":
        raise ValueError("unsupported Solar Stage2 EMA schema")
    pairs = {}
    prefix = "base_model.model."
    for key, value in payload["shadow"].items():
        suffix = ".lora_A.weight" if key.endswith(".lora_A.weight") else (
            ".lora_B.weight" if key.endswith(".lora_B.weight") else None)
        if not key.startswith(prefix) or suffix is None:
            raise ValueError(f"unexpected Solar Stage2 tensor: {key}")
        name = key[len(prefix):-len(suffix)]
        pairs.setdefault(name, {})[suffix[6]] = value
    if len(pairs) != 312 or any(set(pair) != {"A", "B"} for pair in pairs.values()):
        raise ValueError("Solar Stage2 EMA must contain 312 complete LoRA pairs")
    for name, pair in pairs.items():
        owner_name, _, leaf = name.rpartition(".")
        owner = model.get_submodule(owner_name) if owner_name else model
        setattr(owner, leaf, _LoRALinear(getattr(owner, leaf), pair["A"], pair["B"]))
    return f"stage2:ema:step={expected_step}:lora=312"


def _load_transformer(path, device, attention_backend):
    from diffusers import MiniMaxH3Transformer3DModel
    model, info = MiniMaxH3Transformer3DModel.from_pretrained(
        str(path), subfolder="transformer", torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, local_files_only=True, output_loading_info=True,
    )
    problems = {key: info.get(key) for key in
                ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
                if info.get(key)}
    if problems:
        raise RuntimeError(f"MiniMax-H3 base did not strict-load: {problems}")
    model.set_attention_backend(attention_backend)
    return model.to(device).eval().requires_grad_(False)


def load_diffusion(params):
    from .sampler import install_stage2_attention
    device = torch.device(params.get("device", "cuda:0"))
    if device.type != "cuda":
        raise ValueError("Solar H3 diffusion requires CUDA")
    model = _load_transformer(params["model_path"], device,
                              params.get("attention_backend", "flash"))
    weights_id = _load_stage2_lora(
        model, params["stage2_path"], expected_step=int(params.get("expected_step", 1200)),
        weight_source=params.get("weight_source", "ema"),
    )
    install_stage2_attention(model)
    from safetensors.torch import load_file
    silence = load_file(params["silence_path"], device="cpu").get("silence_158f")
    if silence is None or tuple(silence.shape) != (2, 32, 263):
        raise ValueError("silence artifact must contain silence_158f [2,32,263]")
    silence = silence.to(device).float().unsqueeze(0).permute(0, 1, 3, 2).reshape(1, -1, 32).contiguous()
    return SimpleNamespace(model=model, silence=silence, device=device, weights_id=weights_id)


def _load_conditioners(path, device, *, qwen):
    from diffusers import AutoencoderKLMiniMaxH3
    root = Path(path)
    dtype = torch.bfloat16 if qwen else torch.float32
    result = SimpleNamespace()
    result.video_vae = AutoencoderKLMiniMaxH3.from_pretrained(
        str(root), subfolder="vae", torch_dtype=dtype, local_files_only=True,
    ).eval().requires_grad_(False).to(device)
    if qwen:
        from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
        result.text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            str(root), subfolder="text_encoder", torch_dtype=torch.bfloat16,
            local_files_only=True,
        ).eval().requires_grad_(False).to(device)
        result.tokenizer = Qwen2TokenizerFast.from_pretrained(str(root / "tokenizer"), local_files_only=True)
        result.processor = Qwen3VLProcessor.from_pretrained(str(root / "processor"), local_files_only=True)
    return result


def load_encoder(params):
    device = torch.device(params.get("device", "cuda:0"))
    return _load_conditioners(params["model_path"], device, qwen=True), device


def load_decoder(params):
    device = torch.device(params.get("device", "cuda:0"))
    vae = _load_conditioners(params["model_path"], device, qwen=False).video_vae
    vae.set_attention_backend("native")
    return vae, device
