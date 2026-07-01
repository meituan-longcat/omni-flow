"""音频编码辅助函数 —— 从 audio_role.py 中抽取的纯编码逻辑。

提供:
- preprocess_audio_from_path: audio_path → (audios_cat, encoder_lengths, bridge_lengths)
- compute_audio_emb: 跑音频塔产 audio_embs (未与 text embedding 融合)

这两个函数是无状态的，依赖调用方传入 audio_processor / audio_tokenizer /
audio_embed_layers / device 等对象。
"""

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn


def preprocess_audio_from_path(
    audio_path: str,
    audio_processor,
    hf_config,
) -> Tuple[torch.Tensor, List[int], List[int]]:
    """从本地文件路径读音频并提取特征。

    逻辑搬自 OmniMMProcessor._get_audio (processor_omni.py:656)，
    简化掉训练相关分支。

    Args:
        audio_path: 本地音频文件路径。
        audio_processor: OmniAudioProcessor 实例。
        hf_config: AutoConfig 配置对象（需包含 audio_config）。

    Returns:
        audios_cat: shape [num_segments, T, mel_bins] 的 Tensor
        encoder_lengths: list[int]
        bridge_lengths: list[int]
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"[preprocess_audio_from_path] audio file not found: {audio_path}")

    ap = audio_processor
    waveforms = ap.load_audio_waveform(audio_path, None, None, True)
    waveforms = ap.split_with_overlap(waveforms)

    audios_list, encoder_lengths, bridge_lengths = [], [], []
    for waveform in waveforms:
        audio, input_length = ap.extract_fbank_features(waveform)
        audio = ap.data_augment(audio, input_length, training=False)
        enc_len, bri_len = ap.inference_output_length(hf_config.audio_config, input_length)
        if bri_len <= 0:
            continue
        audios_list.append(audio)
        encoder_lengths.append(enc_len)
        bridge_lengths.append(bri_len)

    if not audios_list:
        raise ValueError(f"[preprocess_audio_from_path] no valid audio segment in {audio_path}")

    if isinstance(audios_list[0], np.ndarray):
        audios_cat = torch.tensor(np.stack(audios_list))
    else:
        audios_cat = torch.stack([
            a if isinstance(a, torch.Tensor) else torch.tensor(a) for a in audios_list
        ])
    return audios_cat, encoder_lengths, bridge_lengths


def compute_audio_emb(
    audio_pixels: torch.Tensor,
    audio_encoder_length,
    audio_bridge_length,
    audio_tokenizer: nn.Module,
    audio_embed_layers: nn.ModuleList,
    device: torch.device,
) -> torch.Tensor:
    """跑音频塔产 audio_embs (未与 text embedding 融合)。

    等价于 modeling_longcat_oe.LongcatModel.get_audio_embed 中的前半段：
        for i, layer in enumerate(audio_embed_layers):
            if i == 0: audio_embs = layer(audios_tokens[..., i])
            else:      audio_embs += layer(audios_tokens[..., i])

    Args:
        audio_pixels: [num_segments, T, mel_bins] Tensor（来自 preprocess_audio_from_path）
        audio_encoder_length: int Tensor [num_segments]
        audio_bridge_length: int Tensor [num_segments]
        audio_tokenizer: LongcatAudioTokenizer 实例
        audio_embed_layers: nn.ModuleList of nn.Embedding
        device: 目标设备

    Returns:
        audio_embs: [total_bridge_len, hidden_size] 的连续 Tensor
    """
    audios = audio_pixels.to(device)
    encoder_length = (
        audio_encoder_length.to(device) if audio_encoder_length is not None else None
    )
    bridge_length = (
        audio_bridge_length.to(device) if audio_bridge_length is not None else None
    )

    audios_tokens = audio_tokenizer.forward(
        audios, encoder_length=encoder_length, bridge_length=bridge_length,
    ).to(device)

    audio_embs = None
    for i, audio_emb_layer in enumerate(audio_embed_layers):
        cur = audio_emb_layer(audios_tokens[..., i])
        audio_embs = cur if i == 0 else audio_embs + cur
    return audio_embs.contiguous()
