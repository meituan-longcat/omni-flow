"""LongcatNext Audio Decoder Role —— 音频 token → WAV 解码。

职责
----
接收 LLM 生成的 ``audio_tokens``（音频离散 token），调用音频解码器
（LongcatAudioTokenizer codebook + Cosy24kVocoder）还原为波形并保存 WAV 文件。

decode forward 单路 or-group（sink 节点）
---------------------------------------------------------
or-group 0 [mm_infos, audio_tokens]：
    最末 finish 帧触发。finish 帧同时携带 mm_infos（由 SglangBackendNext.generate 附加）
    和全量 audio_tokens（generate 内部逐帧累积后随 finish 帧一并附加）。
    解析 mm_infos 获取 gen_audio，直接用 audio_tokens 决定是否调用音频解码。
    返回 {"audio_file": ...}。forward 返回后 ActivityTracker 注销本节点，
    等两个 decoder 都完成后触发 system_finish。

普通 token 帧不再路由到本 decoder，generate 内部完成 multi_tokens 的累积。

模型组件
--------
- LongcatAudioTokenizer：音频 VQ codebook，将离散 token 反量化为 mel 特征。
  同 audio_encoder role 但此处仅用于解码方向（audio_tokenizer.decode）。
- Cosy24kVocoder：mel 特征 → 24kHz 波形的 HiFiGAN vocoder。

设备策略
--------
decoder role 使用 Ray 分配的 actor-local accelerator；配置不固定物理卡号。

与 audio_encoder role 的关系
------------------------------
audio_encoder 负责音频 → token（编码），本 role 负责 token → 音频（解码）。
encoder 加载 Whisper 编码路径，decoder 仅加载 VQ 反量化、mel decoder 和
flow-matching 路径；两边共享模型协议，但不再重复实例化无用的编码器。
"""

import json
import os
import traceback
from typing import Any, List, Mapping, Sequence

import torch

from omni_flow.compute_flow.decoder.audio_decoder import (
    OfflineAudioDecoderOutput,
    OfflineAudioDecoderRole,
)
from omni_flow.compute_flow.utils.modeling import (
    TensorParallelContext,
    load_module_from_torch_checkpoint,
)
from omni_flow.utils import logging


logger = logging.getLogger(__name__)


class LongcatNextAudioDecoderRole(OfflineAudioDecoderRole):
    """LongCat full-token audio protocol on the common offline role."""

    default_output_name = "audio_file"
    default_output_dir = ""

    def _initialize_decoder(self) -> None:
        from omni_flow.examples.longcat_next.decoder.audio_decode import (
            decode_save_concat,
        )
        from omni_flow.examples.longcat_next.decoder.audio_tokenizer import (
            LongcatAudioDecoderTokenizer,
            load_longcat_audio_decoder_weights,
        )
        from omni_flow.examples.longcat_next.decoder.cosy24k_vocoder.cosy24k_vocoder import (
            Cosy24kVocoder,
        )
        from omni_flow.examples.longcat_next.encoder.configuration_omni import (
            OmniConfig,
        )

        if not self.model_path:
            raise ValueError(
                "audio_decoder.backend_params.model_path or "
                "OMNI_FLOW_MODEL_ROOT is required"
            )
        config_path = str(
            self.backend_params.get("config_path")
            or os.path.join(self.model_path, "nmm_infer")
        )
        audio_weights_path = str(
            self.backend_params.get("audio_tokenizer_path") or self.model_path
        )
        vocoder_path = str(
            self.backend_params.get("vocoder_path")
            or os.path.join(self.model_path, "cosy24k_vocoder/hift.pt")
        )
        if not os.path.isfile(os.path.join(config_path, "config.json")):
            config_path = self.model_path

        logger.info(
            "[LongcatNextAudioDecoderRole] init device=%s dtype=%s "
            "model_path=%s config_path=%s vocoder_path=%s",
            self.device,
            self.dtype,
            self.model_path,
            config_path,
            vocoder_path,
        )
        self.hf_config = OmniConfig.from_pretrained(config_path)
        tp_context = TensorParallelContext.from_torch_distributed()

        def prepare_audio_tokenizer(model):
            model.to(device=self.device, dtype=self.dtype).eval()

        self.audio_tokenizer = self.load_managed_model(
            build_model=lambda: LongcatAudioDecoderTokenizer(
                self.hf_config,
                context=tp_context,
            ),
            load_weights=lambda model: load_longcat_audio_decoder_weights(
                model, audio_weights_path
            ),
            postprocess=prepare_audio_tokenizer,
            weight_root=f"{audio_weights_path}::longcat_audio_decoder",
            target_device=self.device,
        )
        if bool(self.backend_params.get("enable_cuda_graph", False)):
            self.audio_tokenizer.enable_cuda_graph(
                warmup_steps=int(
                    self.backend_params.get("cuda_graph_warmup_steps", 2)
                ),
                max_shapes=int(
                    self.backend_params.get("cuda_graph_max_shapes", 4)
                ),
            )

        def load_vocoder_weights(model):
            load_module_from_torch_checkpoint(
                model.hifigan_generator,
                vocoder_path,
                strict=True,
            )

        def prepare_vocoder(model):
            model.to(self.device).eval()

        self.vocoder = self.load_managed_model(
            build_model=Cosy24kVocoder,
            load_weights=load_vocoder_weights,
            postprocess=prepare_vocoder,
            weight_root=f"{vocoder_path}::longcat_hifigan",
            target_device=self.device,
        )
        self._decode_save_concat = decode_save_concat
        logger.info(
            "[LongcatNextAudioDecoderRole] initialized vocoder=%s",
            type(self.vocoder).__name__,
        )

    def _do_decode_audio(
        self,
        multi_data: torch.Tensor,
        file_name: str,
        sampling_rate: int = 24000,
        wave_concat_overlap: int = 1200,
    ) -> None:
        """Decode complete LongCat codebook rows and persist one WAV file."""

        try:
            sentinel = multi_data.new_full((1, multi_data.shape[1]), 8192)
            multi_data = torch.cat((multi_data, sentinel), dim=0)
            split_indices = (multi_data[:, 0] < 0).nonzero(as_tuple=True)[0]
            start = 0
            segments: List[torch.Tensor] = []
            for index in split_indices:
                stop = int(index)
                if start < stop:
                    segments.append(multi_data[start:stop])
                start = stop + 1
            if start < len(multi_data):
                segments.append(multi_data[start:])
            if not segments:
                raise ValueError("LongCat audio tokens contain no decodable segment")

            audio_device = next(self.audio_tokenizer.parameters()).device
            sequences = [
                segment.unsqueeze(0).to(audio_device) for segment in segments
            ]
            self._decode_save_concat(
                response_list=sequences,
                vocoder=self.vocoder,
                audio_tokenizer=self.audio_tokenizer,
                codebook_sizes=(
                    self.hf_config.audio_config.vq_config.codebook_sizes
                ),
                path=f"{file_name}.wav",
                sampling_rate=sampling_rate,
                wave_concat_overlap=wave_concat_overlap,
            )
        except Exception as exc:
            logger.error(
                "[LongcatNextAudioDecoderRole] decode failed: %s\n%s",
                exc,
                traceback.format_exc(),
            )
            raise

    def _decode_to_output(
        self, meta, input_params: Mapping[str, Any]
    ) -> OfflineAudioDecoderOutput | None:
        """Compatibility entry point for tools that decode one request."""
        raw_options = input_params.get("mm_infos")
        if isinstance(raw_options, list):
            raw_options = raw_options[0] if raw_options else "{}"
        if isinstance(raw_options, str):
            try:
                options = json.loads(raw_options)
            except (TypeError, ValueError):
                options = {}
        elif isinstance(raw_options, Mapping):
            options = raw_options
        else:
            options = {}

        tokens = input_params.get("audio_tokens")
        token_count = (
            int(tokens.shape[0])
            if tokens is not None and hasattr(tokens, "shape")
            else 0
        )
        enabled = bool(options.get("gen_audio", False))
        logger.info(
            "[audio_decoder.decode.finish] session=%s rid=%s "
            "gen_audio=%s multi_tokens_len=%d",
            meta.session_id,
            meta.gc_id,
            enabled,
            token_count,
        )
        if not enabled or tokens is None or token_count <= 0:
            return None

        base_name = (meta.gc_id or meta.session_id or "audio").split("-")[-1]
        os.makedirs(self.output_dir or ".", exist_ok=True)
        stem = os.path.abspath(os.path.join(self.output_dir, base_name))
        self._do_decode_audio(torch.as_tensor(tokens), stem)
        return OfflineAudioDecoderOutput(path=f"{stem}.wav")

    @staticmethod
    def _request_enabled(input_params: Mapping[str, Any]) -> bool:
        raw_options = input_params.get("mm_infos")
        if isinstance(raw_options, list):
            raw_options = raw_options[0] if raw_options else "{}"
        if isinstance(raw_options, str):
            try:
                raw_options = json.loads(raw_options)
            except (TypeError, ValueError):
                raw_options = {}
        return bool(
            raw_options.get("gen_audio", False)
            if isinstance(raw_options, Mapping)
            else False
        )

    @staticmethod
    def _token_segments(
        tokens: Any, codebook_sizes: Sequence[int] | None = None
    ) -> list[torch.Tensor]:
        values = torch.as_tensor(tokens, dtype=torch.long)
        if values.ndim != 2:
            raise ValueError(
                "LongCat audio_tokens must be [frames, codebooks], got "
                f"{tuple(values.shape)}"
            )
        separators = (values[:, 0] < 0).nonzero(as_tuple=True)[0].tolist()
        if codebook_sizes is not None and values.shape[1] != len(codebook_sizes):
            raise ValueError(
                "LongCat audio token codebook count does not match checkpoint: "
                f"tokens={values.shape[1]} checkpoint={len(codebook_sizes)}"
            )
        segments: list[torch.Tensor] = []
        start = 0
        for stop in separators + [int(values.shape[0])]:
            if start < stop:
                segment = values[start:stop]
                # LongCat uses codebook_size itself as the terminal symbol.
                # It is not a valid VQ index and the historical decoder
                # removed everything from the first codebook-0 terminal row.
                if codebook_sizes is not None:
                    terminals = (
                        segment[:, 0] == int(codebook_sizes[0])
                    ).nonzero(as_tuple=True)[0]
                    if terminals.numel():
                        segment = segment[: int(terminals[0])]
                if segment.numel():
                    if codebook_sizes is not None:
                        for index, size in enumerate(codebook_sizes):
                            column = segment[:, index]
                            if bool(((column < 0) | (column >= int(size))).any()):
                                raise ValueError(
                                    "LongCat audio token is outside its VQ "
                                    f"codebook: codebook={index} size={size}"
                                )
                    segments.append(segment.contiguous())
            start = stop + 1
        return segments

    @staticmethod
    def _concat_segment_waves(
        waves: Sequence[torch.Tensor], overlap: int
    ) -> torch.Tensor:
        """Preserve the reference decoder's segment publication semantics."""

        if not waves:
            raise ValueError("LongCat audio tokens contain no decodable segment")
        pieces = [waves[0]]
        for wave in waves[1:]:
            previous = pieces[-1]
            if previous.shape[1] > overlap and wave.shape[1] > overlap:
                pieces.append(
                    previous[:, -overlap:]
                    * torch.linspace(1.0, 0.0, overlap, device=previous.device)[None]
                    + wave[:, :overlap]
                    * torch.linspace(0.0, 1.0, overlap, device=wave.device)[None]
                )
            pieces.append(wave)
        return torch.cat(pieces, dim=1) if len(pieces) > 1 else pieces[0]

    def _decode_batch_to_outputs(
        self,
        metas: Sequence[Any],
        input_params: Sequence[Mapping[str, Any]],
    ) -> Sequence[OfflineAudioDecoderOutput | None]:
        """Flatten segments, run one tokenizer batch and one vocoder batch."""

        outputs: list[OfflineAudioDecoderOutput | None] = [None] * len(metas)
        all_segments: list[torch.Tensor] = []
        owners: list[int] = []
        codebook_sizes = tuple(
            int(size)
            for size in self.hf_config.audio_config.vq_config.codebook_sizes
        )
        for request_index, (meta, params) in enumerate(zip(metas, input_params)):
            tokens = params.get("audio_tokens")
            enabled = self._request_enabled(params)
            token_count = (
                int(torch.as_tensor(tokens).shape[0])
                if tokens is not None
                else 0
            )
            logger.info(
                "[audio_decoder.decode.batch] session=%s rid=%s gen_audio=%s "
                "multi_tokens_len=%d",
                meta.session_id,
                meta.gc_id,
                enabled,
                token_count,
            )
            if not enabled or tokens is None or token_count == 0:
                continue
            segments = self._token_segments(tokens, codebook_sizes)
            if not segments:
                raise ValueError("LongCat audio tokens contain no decodable segment")
            all_segments.extend(segments)
            owners.extend([request_index] * len(segments))

        if not all_segments:
            return outputs

        device = next(self.audio_tokenizer.parameters()).device
        lengths = torch.tensor(
            [segment.shape[0] for segment in all_segments],
            dtype=torch.long,
            device=device,
        )
        flattened = torch.cat(all_segments, dim=0).to(device)
        decoded = self.audio_tokenizer.decode(flattened, bridge_length=lengths)

        if isinstance(decoded, torch.Tensor):
            if decoded.shape[0] != len(all_segments):
                raise RuntimeError(
                    "LongCat tokenizer tensor output batch does not match segments"
                )
            segment_waves = [
                decoded[index : index + 1].detach().float().cpu()
                for index in range(len(all_segments))
            ]
        else:
            mel = decoded.flow_matching_mel
            mel_lengths = decoded.flow_matching_mel_lengths.to(torch.long)
            if (
                mel.ndim != 3
                or mel.shape[0] != len(all_segments)
                or mel_lengths.numel() != len(all_segments)
            ):
                raise RuntimeError(
                    "LongCat tokenizer mel output batch does not match segments"
                )
            # Flow matching returns time-major [B, T, 80]. Cosy24k expects
            # channel-first [B, 80, T].
            vocoder_input = mel.transpose(1, 2).contiguous()
            vocoder_device = next(self.vocoder.parameters()).device
            batched_wave = self.vocoder.decode(
                vocoder_input.to(device=vocoder_device, dtype=torch.float32),
                device=vocoder_device,
            )
            if batched_wave.shape[0] != len(all_segments):
                raise RuntimeError(
                    "LongCat vocoder output batch does not match segments"
                )
            max_mel_frames = int(mel.shape[1])
            if max_mel_frames <= 0:
                raise RuntimeError("LongCat tokenizer returned an empty mel batch")
            samples_per_frame = batched_wave.shape[-1] / max_mel_frames
            segment_waves = []
            for index, mel_length in enumerate(mel_lengths.tolist()):
                sample_count = round(int(mel_length) * samples_per_frame)
                segment_waves.append(
                    batched_wave[index : index + 1, :sample_count]
                    .detach()
                    .float()
                    .cpu()
                )

        per_request: list[list[torch.Tensor]] = [[] for _ in metas]
        for owner, wave in zip(owners, segment_waves):
            per_request[owner].append(wave)
        for request_index, waves in enumerate(per_request):
            if not waves:
                continue
            meta = metas[request_index]
            base_name = (meta.gc_id or meta.session_id or "audio").split("-")[-1]
            outputs[request_index] = OfflineAudioDecoderOutput(
                waveform=self._concat_segment_waves(waves, overlap=1200),
                sample_rate=24000,
                filename=f"{base_name}.wav",
            )
        return outputs
