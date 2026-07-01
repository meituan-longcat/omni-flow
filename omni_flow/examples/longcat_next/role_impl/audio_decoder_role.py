"""LongcatNext Audio Decoder Role —— 音频 token → WAV 解码。

职责
----
接收 LLM 生成的 ``multi_tokens``（音频离散 token），调用音频解码器
（LongcatAudioTokenizer codebook + Cosy24kVocoder）还原为波形并保存 WAV 文件。

decode forward 单路 or-group（sink 节点）
---------------------------------------------------------
or-group 0 [finish, step, mm_infos, all_multi_tokens]：
    最末 finish 帧触发。finish 帧同时携带 mm_infos（由 SglangBackendNext.generate 附加）
    和全量 all_multi_tokens（generate 内部逐帧累积后随 finish 帧一并附加）。
    解析 mm_infos 获取 gen_audio，直接用 all_multi_tokens 决定是否调用音频解码。
    yield {"audio_file": ...}。forward 返回后 ActivityTracker 注销本节点，
    等两个 decoder 都完成后触发 system_finish。

普通 token 帧不再路由到本 decoder，generate 内部完成 multi_tokens 的累积。

模型组件
--------
- LongcatAudioTokenizer：音频 VQ codebook，将离散 token 反量化为 mel 特征。
  同 audio_encoder role 但此处仅用于解码方向（audio_tokenizer.decode）。
- Cosy24kVocoder：mel 特征 → 24kHz 波形的 HiFiGAN vocoder。

设备策略
--------
decoder role 加载权重较重，走独占 cuda:3，通过 resource.yaml env_vars 设置
``CUDA_VISIBLE_DEVICES`` + ``RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1``，
再由 ``backend_params.device`` 精确落点。

与 audio_encoder role 的关系
------------------------------
audio_encoder 负责音频 → token（编码），本 role 负责 token → 音频（解码）。
两者都会加载 LongcatAudioTokenizer 的权重，存在冗余加载，
后续可优化成只加载解码所需的子模块（TODO）。
"""

import os
import traceback
from typing import Any, Dict, List

from omni_flow.control_flow.roles.role import RoleImpl
from omni_flow.utils import logging

# transformers / torch / decoder import 推迟到 __init__ 内部，
# 避免顶层 import 在 driver 进程的 sys.modules 里留下残留。


logger = logging.getLogger(__name__)


class LongcatNextAudioDecoderRole(RoleImpl):
    """音频 multi_tokens → WAV 解码角色。

    decode forward 单路 or-group（sink 节点）：
    - or-group 0 [finish, step, mm_infos, all_multi_tokens]：
      从 finish 帧读 mm_infos 和全量 all_multi_tokens，决定是否解码（yield done）。
      普通 token 帧不再路由到本 decoder，generate 内部完成 multi_tokens 的累积。
    """

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        global torch, AutoConfig
        global LongcatAudioTokenizer
        global Cosy24kVocoder, decode_save_concat
        global load_weights_from_safetensors_helper
        import torch  # noqa: F401
        from transformers import AutoConfig  # noqa: F401
        from omni_flow.examples.longcat_next.encoder.audio_modeling_omni import (
            LongcatAudioTokenizer,
        )
        from omni_flow.examples.longcat_next.decoder.cosy24k_vocoder.cosy24k_vocoder import (
            Cosy24kVocoder,
        )
        from omni_flow.examples.longcat_next.decoder.audio_decode import (
            decode_save_concat,
        )
        from omni_flow.utils.model_utils import load_weights_from_safetensors_helper  # noqa: F401

        backend_params = (config or {}).get("backend_params", {})
        device = backend_params.get("device", "cuda:0")
        dtype_str = backend_params.get("dtype", "bfloat16")
        dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[dtype_str]

        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

        # 等 launch_order 更小的角色（llm/vision_encoder/audio_encoder）先把 GPU
        # 显存 grab 完再 to(cuda)，否则 sglang init_torch_distributed 会因显存不平衡 abort。
        self.wait_lower_order_roles_ready()

        self.device = torch.device(device)
        self.dtype = dtype

        model_path = backend_params.get("model_path") or os.environ.get("OMNI_FLOW_MODEL_ROOT")
        assert model_path, (
            "[LongcatNextAudioDecoderRole] cannot resolve model path: "
            "set audio_decoder.backend_params.model_path or OMNI_FLOW_MODEL_ROOT env"
        )
        self.model_path = model_path
        config_path = backend_params.get("config_path") or os.path.join(model_path, "nmm_infer")
        audio_weights_path = backend_params.get("audio_tokenizer_path") or model_path
        vocoder_path = backend_params.get("vocoder_path") or os.path.join(
            model_path, "cosy24k_vocoder/hift.pt"
        )

        logger.info(
            f"[LongcatNextAudioDecoderRole] init device={device} dtype={dtype_str} "
            f"model_path={model_path} config_path={config_path} "
            f"vocoder_path={vocoder_path}"
        )

        # ── 加载 hf_config ─────────────────────────────────────────────
        self.hf_config = AutoConfig.from_pretrained(config_path, trust_remote_code=True)

        # ── LongcatAudioTokenizer：音频 codebook（解码所需） ──────────
        # 同 audio_encoder role，单独加载子模块权重，不加载整个 LongcatModel。
        self.audio_tokenizer = LongcatAudioTokenizer(self.hf_config)
        state_dicts = load_weights_from_safetensors_helper(
            audio_weights_path, ["model.audio_tokenizer."], "cpu"
        )
        self.audio_tokenizer.load_state_dict(state_dicts[0], strict=True)
        self.audio_tokenizer.to(self.device).to(self.dtype)

        # ── Cosy24kVocoder：mel → 24kHz 波形 ─────────────────────────
        # vocoder 内部用 cuda() 调用，依赖 CUDA_VISIBLE_DEVICES 把 device 映射对。
        logger.info(f"[LongcatNextAudioDecoderRole] loading vocoder from {vocoder_path}")
        self.vocoder = Cosy24kVocoder.from_pretrained(vocoder_path).to(self.device)

        # decode_save_concat 闭包引用（避免 forward 里再 import）
        self._decode_save_concat = decode_save_concat

        # generate 内部已完成 multi_tokens 的累积，all_multi_tokens 随 finish 帧传入，
        # 本 role 无需维护 session 级别的累积缓冲区。

        logger.info(
            f"[LongcatNextAudioDecoderRole] initialized: "
            f"vocoder={type(self.vocoder).__name__}"
        )

        self.start()

    # ── 音频解码内部实现 ─────────────────────────────────────────────────────

    def _do_decode_audio(
        self,
        multi_data: "torch.Tensor",
        file_name: str,
        sampling_rate: int = 24000,
        wave_concat_overlap: int = 1200,
    ) -> None:
        """音频 multi_tokens → WAV 文件（内部调用，供 decode forward 使用）。

        参数
        ----
        multi_data : torch.Tensor
            累积的所有 multi_tokens，shape [N, num_codebooks]。
            首列有负值的行为分段分隔符（函数内部追加 8192 哨兵行后按负值行分段）。
        file_name : str
            输出文件路径（不含 .wav 后缀）。
        sampling_rate : int
            输出 WAV 采样率，默认 24000 Hz。
        wave_concat_overlap : int
            相邻音频段拼接时的交叉淡入淡出样本数，默认 1200。
        """
        try:
            # 追加 8192 哨兵行，然后按首列负值行做分段
            sentinel = torch.tensor([[8192] * multi_data.shape[1]])
            multi_data = torch.cat((multi_data, sentinel), dim=0)
            split_indices = (multi_data[:, 0] < 0).nonzero(as_tuple=True)[0]
            start = 0
            segments: List[torch.Tensor] = []
            for idx in split_indices:
                if start < idx:
                    segments.append(multi_data[start:idx])
                start = idx + 1
            if start < len(multi_data):
                segments.append(multi_data[start:])

            if not segments:
                logger.warning(
                    f"[LongcatNextAudioDecoderRole] no valid audio segments after splitting"
                )
                return

            _audio_device = next(self.audio_tokenizer.parameters()).device
            processed_sequences = [
                seg.unsqueeze(0).to(_audio_device) for seg in segments
            ]

            self._decode_save_concat(
                response_list=processed_sequences,
                vocoder=self.vocoder,
                audio_tokenizer=self.audio_tokenizer,
                codebook_sizes=self.hf_config.audio_config.vq_config.codebook_sizes,
                path=f"{file_name}.wav",
                sampling_rate=sampling_rate,
                wave_concat_overlap=wave_concat_overlap,
            )
            logger.info(
                f"[LongcatNextAudioDecoderRole._do_decode_audio] "
                f"audio saved: {file_name}.wav"
            )
        except Exception as e:
            logger.error(
                f"[LongcatNextAudioDecoderRole._do_decode_audio] failed: "
                f"{e}\n{traceback.format_exc()}"
            )
            raise

    # ── decode：graph forward 入口 ──────────────────────────────────────────

    async def decode(self, meta, input_params: Dict[str, Any]):
        """graph forward：单路 or-group。

        or-group 0 [finish, step, mm_infos, all_multi_tokens]
            最末 finish 帧触发。finish 帧同时携带 mm_infos（SglangBackendNext.generate 附加）
            和全量 all_multi_tokens（generate 内部逐帧累积后随 finish 帧一并传入）。
            解析 mm_infos 获取 gen_audio，直接用 all_multi_tokens 按需解码音频。
            yield {"audio_file": ...}。
            entry 通过 finish_flags_or 订阅该字段感知解码完成。
            每次请求仅 yield 一次，避免多次触发 entry 的 finish 回调。
        """
        import json as _json

        real_params = self.memory_manager.get_real_tensor(input_params)
        session_id = meta.session_id
        rid = meta.rid

        # ── or-group 0：finish 帧，从 finish 帧读取 mm_infos 和 all_multi_tokens 并解码 ──
        # finish 帧由 SglangBackendNext.generate 附加了 mm_infos（JSON str）
        # 和 all_multi_tokens（List[List[int]]，generate 内部累积后附加）。
        # 从 finish 帧直接读取 mm_infos
        raw_mm = real_params.get("mm_infos")
        if isinstance(raw_mm, list):
            raw_mm = raw_mm[0] if raw_mm else "{}"
        try:
            mm_infos = _json.loads(raw_mm) if isinstance(raw_mm, str) else {}
        except Exception:
            mm_infos = {}
        gen_audio = bool(mm_infos.get("gen_audio", False))

        # 直接从 finish 帧读取 audio_tokens（gen_audio=True 时为全量 tensor，否则为 None）
        multi_data = real_params.get("audio_tokens")  # torch.Tensor [N, num_codebooks] or None
        mt_len = int(multi_data.shape[0]) if multi_data is not None and hasattr(multi_data, "shape") else 0

        logger.info(
            f"[audio_decoder.decode.finish] session={session_id} rid={rid} "
            f"gen_audio={gen_audio} multi_tokens_len={mt_len}"
        )

        if gen_audio and multi_data is not None and mt_len > 0:
            file_name = rid.split("-")[-1] if rid else session_id
            try:
                self._do_decode_audio(multi_data, file_name)
            except Exception as e:
                logger.error(
                    f"[audio_decoder.decode.finish] decode failed: "
                    f"{e}\n{traceback.format_exc()}"
                )
            # finish 帧：yield done 信号，每次请求只触发一次，entry 通过 finish_flags_or 感知
            yield self.memory_manager.wrap_output_for_return({"audio_file": f"{file_name}.wav"})
