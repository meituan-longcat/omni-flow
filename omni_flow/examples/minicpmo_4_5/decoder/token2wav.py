"""Managed model definition for MiniCPM-o's StepAudio2 Token2Wav decoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from omni_flow.compute_flow.utils.modeling import (
    load_module_from_torch_checkpoint,
)


class MiniCPMToken2WavModules(nn.Module):
    """The trainable flow and HiFT branches owned by the audio decoder."""

    def __init__(self, model_path: str) -> None:
        super().__init__()
        from hyperpyyaml import load_hyperpyyaml
        from stepaudio2.flashcosyvoice.modules.hifigan import HiFTGenerator
        from stepaudio2.token2wav import _setup_cosyvoice2_alias

        _setup_cosyvoice2_alias()
        with (Path(model_path) / "flow.yaml").open(encoding="utf-8") as stream:
            self.flow = load_hyperpyyaml(stream)["flow"]
        self.hift = HiFTGenerator()


def load_token2wav_weights(model: MiniCPMToken2WavModules, model_path: str) -> None:
    root = Path(model_path)
    load_module_from_torch_checkpoint(
        model.flow,
        root / "flow.pt",
        strict=True,
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    load_module_from_torch_checkpoint(
        model.hift,
        root / "hift.pt",
        strict=True,
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )


def prepare_token2wav_modules(
    model: MiniCPMToken2WavModules,
    *,
    device: torch.device,
    use_float16: bool,
) -> None:
    if use_float16:
        model.flow.half()
    model.to(device).eval().requires_grad_(False)


def wrap_token2wav_runtime(
    model: MiniCPMToken2WavModules,
    model_path: str,
    *,
    device: torch.device,
    use_float16: bool,
    n_timesteps: int,
):
    """Attach managed modules to the third-party state/cache facade."""

    import onnxruntime
    import s3tokenizer
    from stepaudio2 import Token2wav

    root = Path(model_path)
    runtime = Token2wav.__new__(Token2wav)
    runtime.float16 = bool(use_float16)
    runtime.n_timesteps = int(n_timesteps)
    runtime.audio_tokenizer = s3tokenizer.load_model(
        str(root / "speech_tokenizer_v2_25hz.onnx")
    ).to(device).eval()
    option = onnxruntime.SessionOptions()
    option.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    option.intra_op_num_threads = 1
    runtime.spk_model = onnxruntime.InferenceSession(
        str(root / "campplus.onnx"),
        sess_options=option,
        providers=["CPUExecutionProvider"],
    )
    runtime.flow = model.flow
    runtime.hift = model.hift
    runtime.cache = None
    runtime.stream_cache = None
    runtime.mel_cache_len = 8
    runtime.source_cache_len = runtime.mel_cache_len * 480
    runtime.speech_window = torch.from_numpy(
        np.hamming(2 * runtime.source_cache_len)
    ).to(device)
    runtime.hift_cache_dict = {}
    return runtime


__all__ = [
    "MiniCPMToken2WavModules",
    "load_token2wav_weights",
    "prepare_token2wav_modules",
    "wrap_token2wav_runtime",
]
