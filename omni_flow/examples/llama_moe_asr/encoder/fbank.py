"""DFSMN Fbank + CMVN + Delta + Splice 特征提取。

迁移来源: ``mllm-infer-asr/mllminfer/src/processors/llama_moe_asr/llama_moe_asr_processor.py``
（_Fbank / _Cmvn / _Delta / _Splice / DFSMNFeatureProcessor 段落）。

NPU 适配
--------
- 原代码使用 ``torch.cuda.amp.autocast(enabled=False)`` 包裹无 grad 计算。
  ``enabled=False`` 等价于关闭 autocast，在任意设备上行为一致；不再使用 CUDA
  专用接口，改为简单的 ``torch.no_grad()`` 上下文（语义保持等价）。
- ``torch.fft.rfft`` 在 ``torch_npu`` 中已支持（910b op pack 9.x），如运行环境
  缺少该算子可在外层用 CPU 计算 fbank 再 ``.to('npu')``；当前默认仍走 NPU。
- **NPU 的 ``aclnnAbs`` 不支持 ``complex64`` 输入**（报 161002 /
  ``AclNN_Parameter_Error: expected DT_FLOAT but found DT_COMPLEX64``），
  因此功率谱不能用 ``rfft(x).abs().pow(2)``，需改为 ``real^2 + imag^2`` 等价计算。
- 所有 ``register_buffer`` 与输入张量的 device 完全由调用方 ``.to(device)`` 决定，
  无硬编码 cuda。
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


MEL_SCALE_FACTOR = 1127.0
FREQ_SCALE_FACTOR = 700.0
WINDOW_SCALE_FACTOR = 1000


def _mel_scale_scalar(freq: float) -> float:
    return MEL_SCALE_FACTOR * math.log(1.0 + freq / FREQ_SCALE_FACTOR)


def _mel_scale(freq: torch.Tensor) -> torch.Tensor:
    return MEL_SCALE_FACTOR * (1.0 + freq / FREQ_SCALE_FACTOR).log()


def _generate_padding_mask(max_length, lengths):
    return lengths[:, None] <= torch.arange(max_length, device=lengths.device)[None, :]


def _convert_to_same_padding(
    feats: torch.Tensor, input_lens: torch.Tensor
) -> torch.Tensor:
    B, T, D = feats.size()
    last_idx = input_lens - 1 + torch.arange(B, device=feats.device) * T
    background = feats.reshape(B * T, D)[last_idx].unsqueeze(1).repeat(1, T, 1)
    mask = _generate_padding_mask(T, input_lens).unsqueeze(2)
    return feats * (~mask) + background * mask


class _Fbank(nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.dither = conf["dither"]
        self.frame_length = conf["frame_length"]
        self.frame_shift = conf["frame_shift"]
        self.preemphasis = conf["preemphasis"]
        self.freq = conf["freq"]
        high_freq = conf["high_freq"]
        low_freq = conf["low_freq"]
        self.num_mel_bins = conf["num_mel_bins"]

        self.window_shift = int(self.freq * self.frame_shift / WINDOW_SCALE_FACTOR)
        self.window_size = int(self.freq * self.frame_length / WINDOW_SCALE_FACTOR)
        n = self.window_size
        self.padded_window_size = 1 if n == 0 else 2 ** (n - 1).bit_length()

        window = torch.hann_window(
            self.window_size, periodic=False, dtype=torch.float32
        ).pow(0.85)
        self.register_buffer("window", window)

        num_fft_bins = self.padded_window_size // 2
        nyquist = self.freq / 2
        high_freq = high_freq + nyquist if high_freq < 0 else high_freq
        fft_bin_width = self.freq / self.padded_window_size

        mel_low = _mel_scale_scalar(low_freq)
        mel_high = _mel_scale_scalar(high_freq)
        mel_delta = (mel_high - mel_low) / (self.num_mel_bins + 1)
        bins = torch.arange(self.num_mel_bins).unsqueeze(1)
        left_mel = mel_low + bins * mel_delta
        center_mel = mel_low + (bins + 1.0) * mel_delta
        right_mel = mel_low + (bins + 2.0) * mel_delta
        mel = _mel_scale(fft_bin_width * torch.arange(num_fft_bins)).unsqueeze(0)
        up_slope = (mel - left_mel) / (center_mel - left_mel)
        down_slope = (right_mel - mel) / (right_mel - center_mel)
        mel_banks = torch.max(torch.zeros(1), torch.min(up_slope, down_slope))
        mel_banks = F.pad(mel_banks, (0, 1), mode="constant", value=0).t()
        self.register_buffer("mel_banks", mel_banks)

        eps = torch.tensor(torch.finfo(torch.float32).eps)
        self.register_buffer("eps", eps)

        self.pad_size = 0
        if "padded_num_mel_bins" in conf:
            self.pad_size = conf["padded_num_mel_bins"] - self.num_mel_bins

    def forward(self, batch_wav, input_lens):
        with torch.no_grad():
            b, wav_len = batch_wav.size()
            if wav_len < self.window_size:
                feats = torch.empty(
                    (b, 0, self.num_mel_bins),
                    dtype=batch_wav.dtype,
                    device=batch_wav.device,
                )
                return feats, torch.zeros(
                    b, dtype=input_lens.dtype, device=input_lens.device
                )

            frame_len = 1 + (wav_len - self.window_size) // self.window_shift
            batch_wav = batch_wav.contiguous()
            frames = batch_wav.as_strided(
                (b, frame_len, self.window_size),
                (wav_len, self.window_shift, 1),
            )
            if self.dither != 0.0:
                frames = (
                    frames
                    + torch.randn(
                        frames.shape, device=frames.device, dtype=frames.dtype
                    )
                    * self.dither
                )
            padded = F.pad(frames, (1, 0), mode="replicate")
            frames = (frames - self.preemphasis * padded[:, :, :-1]) * self.window
            if self.padded_window_size != self.window_size:
                frames = F.pad(
                    frames,
                    (0, self.padded_window_size - self.window_size),
                    mode="constant",
                    value=0,
                )
            # torch.fft.rfft 在 torch_npu(910b op pack 9.x+) 中已支持。
            # 注意: 不能对 rfft 的复数结果直接 .abs() —— NPU 的 aclnnAbs 不支持
            # complex64 输入, 会报 161002 / AclNN_Parameter_Error
            # (expected DT_FLOAT but found DT_COMPLEX64)。用 |z|^2 = real^2 + imag^2
            # 等价计算功率谱, 既绕过 complex abs, 又省去 sqrt, 数值更稳定
            # (与 kaldi / torchaudio power spectrum 写法一致)。
            spec_c = torch.fft.rfft(frames)
            spec = spec_c.real.pow(2) + spec_c.imag.pow(2)
            mel_energy = torch.max(torch.matmul(spec, self.mel_banks), self.eps).log()
            input_lens = (
                torch.div(
                    input_lens - self.window_size,
                    self.window_shift,
                    rounding_mode="trunc",
                )
                + 1
            )
            if self.pad_size > 0:
                mel_energy = F.pad(mel_energy, (0, self.pad_size))
            return mel_energy, input_lens


class _Cmvn(nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.skip_computation = False
        if conf.get("global_cmvn", "") == "":
            self.skip_computation = True
            return
        try:
            import kaldiio

            stats = kaldiio.load_mat(conf["global_cmvn"])
        except ImportError:
            stats = _load_kaldi_matrix(conf["global_cmvn"])
        count = stats[0][-1]
        mean = stats[0][:-1] / count
        var = stats[1][:-1] / count - mean * mean
        mean_t = torch.from_numpy(mean).float()
        eps = torch.tensor(torch.finfo(torch.float32).eps)
        scale_t = 1.0 / torch.max(eps, torch.from_numpy(var).float().sqrt())
        self.register_buffer("cmvn_mean", mean_t)
        self.register_buffer("cmvn_scale", scale_t)

    def forward(self, feats, input_lens):
        if self.skip_computation:
            return feats, input_lens
        with torch.no_grad():
            feats = (feats - self.cmvn_mean) * self.cmvn_scale
            return feats, input_lens


def _load_kaldi_matrix(path):
    """Read an uncompressed Kaldi FM/DM matrix without requiring kaldiio."""

    with open(path, "rb") as stream:
        if stream.read(2) != b"\0B":
            raise ValueError(
                "text Kaldi matrices require the optional kaldiio package"
            )
        token = bytearray()
        while True:
            value = stream.read(1)
            if not value:
                raise ValueError(f"truncated Kaldi matrix header: {path}")
            if value == b" ":
                break
            token.extend(value)
        if bytes(token) not in (b"FM", b"DM"):
            raise ValueError(
                f"unsupported Kaldi matrix token {bytes(token)!r} in {path}"
            )

        def read_int32():
            if stream.read(1) != b"\x04":
                raise ValueError(f"invalid Kaldi int32 marker in {path}")
            raw = stream.read(4)
            if len(raw) != 4:
                raise ValueError(f"truncated Kaldi matrix dimensions: {path}")
            return int.from_bytes(raw, "little", signed=True)

        rows, columns = read_int32(), read_int32()
        dtype = np.dtype("<f4" if bytes(token) == b"FM" else "<f8")
        raw = stream.read(rows * columns * dtype.itemsize)
        if len(raw) != rows * columns * dtype.itemsize:
            raise ValueError(f"truncated Kaldi matrix payload: {path}")
        return np.frombuffer(raw, dtype=dtype).reshape(rows, columns).copy()


class _Delta(nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.delta_order = conf["delta_order"]
        self.window_size = conf["window_size"]
        self.skip_computation = self.delta_order == 0
        if self.skip_computation:
            return
        denom = (
            self.window_size * (self.window_size + 1) * (2 * self.window_size + 1) / 3
        )
        base_kernel = np.arange(-self.window_size, self.window_size + 1) / denom
        scales = [np.asarray([1.0])]
        for order in range(1, self.delta_order + 1):
            scales.append(np.convolve(scales[-1], base_kernel))
        scales_t = torch.nn.utils.rnn.pad_sequence(
            [torch.from_numpy(x) for x in scales], batch_first=True
        ).float()
        self.register_buffer("scales", scales_t)

    def forward(self, feats, input_lens):
        if self.skip_computation:
            return feats, input_lens
        B, T, D = feats.size()
        if T == 0:
            return (
                torch.empty(
                    (B, T, D * (self.delta_order + 1)),
                    dtype=feats.dtype,
                    device=feats.device,
                ),
                input_lens,
            )
        with torch.no_grad():
            feats = _convert_to_same_padding(feats, input_lens).transpose(1, 2)
            partial_res = [feats]
            feats_flat = feats.reshape(1, -1, T)
            for i in range(1, self.delta_order + 1):
                scale = self.scales[i, : 2 * i * self.window_size + 1].repeat(
                    feats_flat.shape[1], 1, 1
                )
                padded = F.pad(
                    feats_flat, (self.window_size, self.window_size), mode="replicate"
                )
                delta = F.conv1d(padded, scale, groups=feats_flat.shape[1])
                partial_res.append(delta.reshape(B, D, T))
            return torch.cat(partial_res, dim=1).transpose(1, 2), input_lens


class _Splice(nn.Module):
    def __init__(self, conf):
        super().__init__()
        self.left = conf["left"]
        self.right = conf["right"]
        self.stride = conf["stride"]
        self.skip_computation = self.left == 0 and self.right == 0 and self.stride == 1

    def forward(self, feats, input_lens):
        if self.skip_computation:
            return feats, input_lens
        B, T, D = feats.size()
        if T == 0:
            m = self.left + self.right + 1
            return (
                torch.empty((B, T, D * m), dtype=feats.dtype, device=feats.device),
                input_lens,
            )
        with torch.no_grad():
            feats = _convert_to_same_padding(feats, input_lens)
            m = self.left + self.right + 1
            feats = torch.cat(
                [
                    feats[:, 0:1].repeat(1, self.left, 1),
                    feats,
                    feats[:, T - 1 :].repeat(1, self.right, 1),
                ],
                dim=1,
            ).contiguous()
            T_pad = T + self.left + self.right
            T_out = (T + self.stride - 1) // self.stride
            feats = torch.as_strided(
                feats, (B, T_out, D * m), (T_pad * D, self.stride * D, 1)
            ).contiguous()
            input_lens = torch.div(
                input_lens + self.stride - 1, self.stride, rounding_mode="trunc"
            )
            return feats, input_lens


class DFSMNFeatureProcessor(nn.Module):
    """Fbank + Delta + CMVN + Splice 特征提取(与训练管道一致)。"""

    def __init__(self, **kwargs):
        super().__init__()
        self.fbank = _Fbank(kwargs["fbank"])
        self.delta = _Delta(kwargs["delta"])
        self.cmvn = _Cmvn(kwargs["cmvn"])
        self.splice = _Splice(kwargs["splice"]) if "splice" in kwargs else None

    def forward(
        self, wavs: torch.Tensor, wav_lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            feat, lens = self.fbank(wavs * 32768, wav_lens)
            feat, lens = self.delta(feat, lens)
            feat, lens = self.cmvn(feat, lens)
            if self.splice is not None:
                feat, lens = self.splice(feat, lens)
        return feat, lens
