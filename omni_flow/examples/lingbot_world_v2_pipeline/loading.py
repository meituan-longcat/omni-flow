"""Strict local checkpoint loading; no dependency on the reference checkout."""

from pathlib import Path
from types import SimpleNamespace
import json
import torch

from .modeling import T5EncoderModel, WanModelFast


def validate_checkpoint(model_path):
    root = Path(model_path).expanduser().resolve()
    required = [root / "config.json", root / "Wan2.1_VAE.pth",
                root / "models_t5_umt5-xxl-enc-bf16.pth",
                root / "google" / "umt5-xxl" / "tokenizer.json",
                root / "transformers" / "diffusion_pytorch_model.safetensors.index.json"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"incomplete LingBot checkpoint: {missing}")
    config = json.loads((root / "config.json").read_text())
    expected = {"model_type": "i2v", "in_dim": 36, "out_dim": 16, "dim": 5120,
                "ffn_dim": 13824, "num_heads": 40, "num_layers": 40, "text_len": 512}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("checkpoint is not LingBot World V2 14B causal-fast")
    index = json.loads(required[-1].read_text())
    if index.get("metadata", {}).get("total_size") != 74177331456 or len(index.get("weight_map", {})) != 1421:
        raise ValueError("LingBot transformer shard index is incomplete or unexpected")
    for shard in set(index["weight_map"].values()):
        if not (root / "transformers" / shard).is_file():
            raise FileNotFoundError(f"missing LingBot transformer shard: {shard}")
    return root


def load_vae(model_path, device):
    from diffusers import AutoencoderKLWan
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
    root = validate_checkpoint(model_path)
    state = torch.load(root / "Wan2.1_VAE.pth", map_location="cpu", weights_only=True, mmap=True)
    state = convert_wan_vae_to_diffusers(state)
    with torch.device("meta"):
        vae = AutoencoderKLWan(base_dim=96, decoder_base_dim=96, z_dim=16,
                               dim_mult=[1, 2, 4, 4], num_res_blocks=2,
                               attn_scales=[], temperal_downsample=[False, True, True],
                               patch_size=None, scale_factor_temporal=4,
                               scale_factor_spatial=8)
    vae.load_state_dict(state, assign=True, strict=True)
    return vae.eval().requires_grad_(False).to(device=device, dtype=torch.float32)


def load_encoder(params):
    device = torch.device(params.get("device", "cuda:0"))
    root = validate_checkpoint(params["model_path"])
    text = T5EncoderModel(text_len=512, dtype=torch.bfloat16, device=device,
                          checkpoint_path=root / "models_t5_umt5-xxl-enc-bf16.pth",
                          tokenizer_path=root / "google" / "umt5-xxl")
    return SimpleNamespace(text_encoder=text, vae=load_vae(root, device)), device


def load_decoder(params):
    device = torch.device(params.get("device", "cuda:0"))
    return load_vae(params["model_path"], device), device


def load_diffusion(params):
    device = torch.device(params.get("device", "cuda:0"))
    root = validate_checkpoint(params["model_path"])
    model, info = WanModelFast.from_pretrained(
        str(root), subfolder="transformers", torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, local_files_only=True, output_loading_info=True,
        local_attn_size=int(params.get("local_attn_size", 18)),
        sink_size=int(params.get("sink_size", 6)))
    problems = {name: info.get(name) for name in
                ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(name)}
    if problems:
        raise RuntimeError(f"LingBot causal-fast did not strict-load: {problems}")
    model = model.eval().requires_grad_(False).to(device)
    return SimpleNamespace(model=model, device=device,
                           local_attn_size=int(params.get("local_attn_size", 18)),
                           sink_size=int(params.get("sink_size", 6)),
                           weights_id="lingbot-world-v2-14b-causal-fast")

