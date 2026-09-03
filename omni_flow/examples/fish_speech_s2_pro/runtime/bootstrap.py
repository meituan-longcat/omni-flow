"""Fish Speech S2-Pro loaders owned by the OmniFlow example."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import torch

logger = logging.getLogger(__name__)


def _rematerialize_audio_decoder_buffers(audio_decoder, device: str) -> None:
    from .fish_speech.models.text2semantic.utils import precompute_freqs_cis

    config = audio_decoder.config
    audio_decoder.codebook_offsets = (
        torch.arange(config.num_codebooks, device=device) * config.vocab_size
    )
    audio_decoder.freqs_cis = precompute_freqs_cis(
        config.num_codebooks, config.head_dim, config.rope_base
    ).to(device)


def load_audio_decoder(checkpoint_dir: str, *, device: str):
    from transformers import PreTrainedTokenizerFast

    from .fish_speech.models.text2semantic.audio_decoder import FishQwen3AudioDecoder
    from .fish_speech.models.text2semantic.configuration import FishQwen3OmniConfig

    logger.info("Loading Fish audio decoder from %s", checkpoint_dir)
    started = time.perf_counter()
    config = FishQwen3OmniConfig.from_pretrained(checkpoint_dir)
    decoder_config = config.audio_decoder_config
    if decoder_config is None:
        raise RuntimeError("Fish checkpoint config does not define an audio decoder")
    with torch.device("meta"):
        decoder = FishQwen3AudioDecoder(decoder_config)
    from omni_flow.compute_flow.utils.modeling import load_module_from_safetensors

    report = load_module_from_safetensors(
        decoder,
        checkpoint_dir,
        prefix="audio_decoder.",
        strict=True,
        assign=True,
    )
    if report.missing_keys or report.unexpected_keys:
        raise RuntimeError(f"Fish audio decoder weight mismatch: {report}")
    _rematerialize_audio_decoder_buffers(decoder, device)
    decoder = decoder.to(device=device, dtype=torch.bfloat16).eval()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(checkpoint_dir)
    logger.info("Fish audio decoder loaded in %.2fs", time.perf_counter() - started)
    return (
        decoder,
        int(decoder_config.num_codebooks),
        int(decoder_config.vocab_size),
        tokenizer,
    )


def load_codec(checkpoint_dir: str, device: str):
    """Compatibility entry point for callers outside a managed model hook."""

    from omni_flow.compute_flow.utils.modeling import load_model
    from omni_flow.examples.fish_speech_s2_pro.role_impl.codec import (
        build_fish_codec,
        fish_codec_weight_root,
        load_fish_codec_weights,
        prepare_fish_codec,
    )

    return load_model(
        build_model=lambda: build_fish_codec(decoder_only=False),
        load_weights=lambda model: load_fish_codec_weights(
            model, checkpoint_dir, decoder_only=False
        ),
        postprocess=lambda model: prepare_fish_codec(model, device),
        weight_root=fish_codec_weight_root(checkpoint_dir),
        target_device=device,
        shared_weights=False,
    )


def bootstrap_text_model_for_decode(
    *,
    text_model: Any,
    audio_decoder: torch.nn.Module,
    semantic_begin_id: int,
    semantic_end_id: int,
    im_end_token_id: int,
    max_batch_size: int,
    num_codebooks: int,
    codebook_size: int,
    ras_window: int = 16,
) -> None:
    audio_decoder.setup_caches(max_batch_size=max_batch_size, dtype=torch.bfloat16)
    text_model.setup_vq_decode(
        audio_decoder,
        num_codebooks=num_codebooks,
        codebook_size=codebook_size,
        semantic_begin_id=semantic_begin_id,
        semantic_end_id=semantic_end_id,
        im_end_token_id=im_end_token_id,
        max_batch_size=max_batch_size,
        rep_history_len=ras_window,
    )


def truncate_rope_to_bf16(model: torch.nn.Module) -> None:
    with torch.no_grad():
        for module in model.modules():
            cache = getattr(module, "cos_sin_cache", None)
            if cache is not None:
                cache.copy_(cache.to(torch.bfloat16).to(cache.dtype))
