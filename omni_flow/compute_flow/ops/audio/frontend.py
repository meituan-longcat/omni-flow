# SPDX-License-Identifier: Apache-2.0
"""Shared GPU acoustic frontend: batched resampling, Log-Mel extraction, PCM16 quantization."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

from omni_flow.compute_flow.ops.transfer import PinnedTransferRing

logger = logging.getLogger(__name__)


def quantize_pcm16(waveform: torch.Tensor) -> torch.Tensor:
    """Quantize float waveform to int16 matching `(np.clip(x, -1, 1) * float32(32767.0)).astype('<i2')`."""
    src = waveform.detach()
    if src.dtype == torch.int16:
        return src
    if src.dtype != torch.float32:
        src = src.to(dtype=torch.float32)
    return src.clamp(-1.0, 1.0).mul(32767.0).to(dtype=torch.int16)


def resample_waveforms_batched(
    waveforms: Sequence[torch.Tensor],
    sample_rates: Sequence[int],
    *,
    target_sample_rate: int,
    device: torch.device | str,
    staging_ring: PinnedTransferRing | None = None,
) -> list[torch.Tensor]:
    """Batch-resample waveforms grouped by source sample rate using Kaiser-windowed sinc."""
    target_device = torch.device(device)
    result: list[torch.Tensor | None] = [None] * len(waveforms)
    groups: dict[int, list[int]] = {}
    for idx, (waveform, sr) in enumerate(zip(waveforms, sample_rates, strict=True)):
        sr_int = int(sr)
        if sr_int == target_sample_rate or waveform.numel() == 0:
            result[idx] = waveform
        else:
            groups.setdefault(sr_int, []).append(idx)
    if not groups:
        return [item for item in result if item is not None]

    import torchaudio.functional as ta_functional

    from omni_flow.compute_flow.utils.device import try_get_device_backend

    device_backend = try_get_device_backend(target_device)
    is_accelerator = target_device.type != "cpu"
    supports_pinned = bool(
        is_accelerator
        and device_backend is not None
        and device_backend.supports_pinned_memory()
    )

    for sr, indices in groups.items():
        wavs = [waveforms[idx].reshape(-1).to(torch.float32) for idx in indices]
        lengths = [int(wav.numel()) for wav in wavs]
        max_len = max(lengths)
        batch_size = len(wavs)
        if supports_pinned and staging_ring is not None:
            with staging_ring.lease(batch_size * max_len) as slot:
                host = slot.buffer[: batch_size * max_len].view(batch_size, max_len)
                host.zero_()
                for row_idx, (wav, wav_len) in enumerate(zip(wavs, lengths, strict=True)):
                    host[row_idx, :wav_len].copy_(wav)
                gpu_in = host.to(device=target_device, non_blocking=True)
                slot.record_stream(device=target_device)
        else:
            host = torch.zeros((batch_size, max_len), dtype=torch.float32)
            for row_idx, (wav, wav_len) in enumerate(zip(wavs, lengths, strict=True)):
                host[row_idx, :wav_len].copy_(wav)
            gpu_in = host.to(device=target_device, non_blocking=is_accelerator)
        gpu_out = ta_functional.resample(
            gpu_in,
            orig_freq=sr,
            new_freq=target_sample_rate,
            resampling_method="sinc_interp_kaiser",
            lowpass_filter_width=64,
            rolloff=0.96,
            beta=14.769656459379492,
        )
        for row_idx, (orig_idx, orig_len) in enumerate(zip(indices, lengths, strict=True)):
            expected_len = int(math.ceil(orig_len * target_sample_rate / sr))
            result[orig_idx] = gpu_out[row_idx, : min(expected_len, int(gpu_out.shape[-1]))]
    return [item for item in result if item is not None]


def _extract_single_log_mel(
    waveform: torch.Tensor,
    *,
    n_fft: int,
    hop_length: int,
    window: torch.Tensor,
    mel_filters: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    wav_gpu = waveform.to(device=device, dtype=torch.float32, non_blocking=True)
    stft = torch.stft(
        wav_gpu,
        n_fft,
        hop_length,
        window=window,
        return_complex=True,
    )
    magnitudes = stft[..., :-1].abs().square_()
    mel_spec = torch.matmul(mel_filters.T, magnitudes)
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).to(dtype=dtype)


def extract_log_mel_batched(
    waveforms: Sequence[torch.Tensor],
    *,
    n_fft: int,
    hop_length: int,
    window: torch.Tensor,
    mel_filters: torch.Tensor,
    device: torch.device | str,
    dtype: torch.dtype,
    staging_ring: PinnedTransferRing | None = None,
) -> tuple[torch.Tensor, list[int]]:
    """Batched GPU STFT + Mel projection + per-utterance dynamic-range Log-Mel."""
    if not waveforms:
        raise ValueError("extract_log_mel_batched requires at least one waveform")
    target_device = torch.device(device)
    pad = int(n_fft) // 2
    wavs_1d = [wav.reshape(-1) for wav in waveforms]
    wav_lens = [int(wav.numel()) for wav in wavs_1d]
    if len(wavs_1d) == 1 or any(length <= pad for length in wav_lens):
        mels = [
            _extract_single_log_mel(
                wav,
                n_fft=n_fft,
                hop_length=hop_length,
                window=window,
                mel_filters=mel_filters,
                device=target_device,
                dtype=dtype,
            )
            for wav in wavs_1d
        ]
        frame_lens = [int(mel.shape[-1]) for mel in mels]
        packed = mels[0].contiguous() if len(mels) == 1 else torch.cat(mels, dim=-1).contiguous()
        return packed, frame_lens

    batch_size = len(wavs_1d)
    padded_lens = [length + 2 * pad for length in wav_lens]
    max_padded = max(padded_lens)
    frame_lens = [length // hop_length for length in wav_lens]

    from omni_flow.compute_flow.utils.device import try_get_device_backend

    device_backend = try_get_device_backend(target_device)
    is_accelerator = target_device.type != "cpu"
    supports_pinned = bool(
        is_accelerator
        and device_backend is not None
        and device_backend.supports_pinned_memory()
    )

    if is_accelerator and all(wav.device.type != "cpu" for wav in wavs_1d):
        batch_wav = torch.zeros((batch_size, max_padded), dtype=torch.float32, device=target_device)
        for row_idx, (wav, p_len) in enumerate(zip(wavs_1d, padded_lens, strict=True)):
            wav_f32 = wav.to(device=target_device, dtype=torch.float32)
            wav_ref = F.pad(wav_f32.unsqueeze(0), (pad, pad), mode="reflect").squeeze(0)
            batch_wav[row_idx, :p_len].copy_(wav_ref)
    else:
        if supports_pinned and staging_ring is not None:
            with staging_ring.lease(batch_size * max_padded) as slot:
                host_batch = slot.buffer[: batch_size * max_padded].view(batch_size, max_padded)
                host_batch.zero_()
                for row_idx, (wav, length) in enumerate(zip(wavs_1d, wav_lens, strict=True)):
                    wav_cpu = wav.to(device="cpu", dtype=torch.float32)
                    host_batch[row_idx, :pad].copy_(wav_cpu[1 : pad + 1].flip(0))
                    host_batch[row_idx, pad : pad + length].copy_(wav_cpu)
                    host_batch[row_idx, pad + length : pad + length + pad].copy_(
                        wav_cpu[length - pad - 1 : length - 1].flip(0)
                    )
                batch_wav = (
                    host_batch.to(device=target_device, non_blocking=True)
                    if is_accelerator
                    else host_batch
                )
                slot.record_stream(device=target_device)
        else:
            host_batch = torch.zeros((batch_size, max_padded), dtype=torch.float32)
            for row_idx, (wav, length) in enumerate(zip(wavs_1d, wav_lens, strict=True)):
                wav_cpu = wav.to(device="cpu", dtype=torch.float32)
                host_batch[row_idx, :pad].copy_(wav_cpu[1 : pad + 1].flip(0))
                host_batch[row_idx, pad : pad + length].copy_(wav_cpu)
                host_batch[row_idx, pad + length : pad + length + pad].copy_(
                    wav_cpu[length - pad - 1 : length - 1].flip(0)
                )
            batch_wav = (
                host_batch.to(device=target_device, non_blocking=True)
                if is_accelerator
                else host_batch
            )

    stft = torch.stft(
        batch_wav,
        n_fft,
        hop_length,
        window=window,
        center=False,
        return_complex=True,
    )
    max_frames = max(frame_lens)
    magnitudes = stft[..., :max_frames].abs().square_()
    mel_spec = torch.matmul(mel_filters.T, magnitudes)
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()

    if all(fl == max_frames for fl in frame_lens):
        per_item_max = log_spec.amax(dim=(1, 2), keepdim=True)
        log_spec = torch.maximum(log_spec, per_item_max - 8.0)
        norm = ((log_spec + 4.0) / 4.0).to(dtype=dtype)
        return norm.permute(1, 0, 2).reshape(norm.shape[1], -1).contiguous(), frame_lens

    parts = []
    for row_idx, fl in enumerate(frame_lens):
        valid = log_spec[row_idx, :, :fl]
        valid = torch.maximum(valid, valid.max() - 8.0)
        parts.append(((valid + 4.0) / 4.0).to(dtype=dtype))
    return torch.cat(parts, dim=-1).contiguous(), frame_lens


class DeviceAudioMelFrontend:
    """Hardware-agnostic batched audio resample + Log-Mel frontend with automatic CPU fallback.

    Probes device STFT capability once at startup via ``DeviceBackend`` so model
    hooks never branch on accelerator type or manage pinned staging rings.
    """

    def __init__(
        self,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
        sample_rate: int,
        n_fft: int | None,
        hop_length: int | None,
        mel_filters: Any,
        enable_device_mel: bool = True,
        enable_device_resample: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self.sample_rate = int(sample_rate)
        self.enabled = False
        self.resample_enabled = False
        self._n_fft = 0
        self._hop_length = 0
        self._mel_filters: torch.Tensor | None = None
        self._window: torch.Tensor | None = None
        self._mel_ring: PinnedTransferRing | None = None
        self._resample_ring: PinnedTransferRing | None = None

        if (
            not enable_device_mel
            or self.device.type == "cpu"
            or n_fft is None
            or hop_length is None
            or mel_filters is None
        ):
            return

        from omni_flow.compute_flow.utils.device import get_device_backend

        backend = get_device_backend(self.device)
        try:
            n_fft_int = int(n_fft)
            hop_int = int(hop_length)
            mel_tensor = torch.as_tensor(mel_filters, dtype=torch.float32, device=self.device)
            window_tensor = torch.hann_window(n_fft_int, dtype=torch.float32, device=self.device)
            with backend.device_context(self.device), torch.inference_mode():
                probe_1d = torch.zeros(self.sample_rate, dtype=torch.float32, device=self.device)
                _ = torch.stft(
                    probe_1d,
                    n_fft_int,
                    hop_int,
                    window=window_tensor,
                    return_complex=True,
                )
                probe_2d = torch.zeros(
                    (2, self.sample_rate + n_fft_int),
                    dtype=torch.float32,
                    device=self.device,
                )
                _ = torch.stft(
                    probe_2d,
                    n_fft_int,
                    hop_int,
                    window=window_tensor,
                    center=False,
                    return_complex=True,
                )
                backend.synchronize(self.device)
        except Exception as exc:
            logger.warning(
                "Device STFT mel frontend unsupported on %s (%s); using CPU mel frontend",
                self.device,
                exc,
            )
            return

        self._n_fft = n_fft_int
        self._hop_length = hop_int
        self._mel_filters = mel_tensor
        self._window = window_tensor
        self.enabled = True
        self.resample_enabled = bool(enable_device_resample)
        self._mel_ring = PinnedTransferRing.for_device(
            self.device, dtype=torch.float32, slots=4, initial_capacity=512 * 1024
        )
        if self.resample_enabled:
            self._resample_ring = PinnedTransferRing.for_device(
                self.device, dtype=torch.float32, slots=4, initial_capacity=512 * 1024
            )

    def extract_batched(
        self,
        waveforms: Sequence[torch.Tensor],
        sample_rates: Sequence[int],
    ) -> tuple[torch.Tensor, list[int]]:
        if not self.enabled or self._window is None or self._mel_filters is None:
            raise RuntimeError("DeviceAudioMelFrontend is not enabled")
        resampled = resample_waveforms_batched(
            waveforms,
            sample_rates,
            target_sample_rate=self.sample_rate,
            device=self.device,
            staging_ring=self._resample_ring,
        )
        return extract_log_mel_batched(
            resampled,
            n_fft=self._n_fft,
            hop_length=self._hop_length,
            window=self._window,
            mel_filters=self._mel_filters,
            device=self.device,
            dtype=self.dtype,
            staging_ring=self._mel_ring,
        )


__all__ = (
    "DeviceAudioMelFrontend",
    "extract_log_mel_batched",
    "quantize_pcm16",
    "resample_waveforms_batched",
)
