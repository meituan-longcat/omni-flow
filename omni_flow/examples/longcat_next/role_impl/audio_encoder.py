"""LongcatNext Audio Encoder Role —— 真音频塔接入（新框架 control_flow）。

编码流程
--------
encode(audio) ─►
  _resolve_audio_to_path (data URI / URL / 本地路径 / JSON{path} → 本地文件路径)
  ─► OmniAudioProcessor: load_audio_waveform → split_with_overlap → fbank → data_augment
  ─► LongcatAudioTokenizer.forward → audios_tokens
  ─► sum_i(audio_embed_layers[i](tokens[..., i])) → audio_emb [sum(bridge_length), hidden_size]
  ─► yield {"audio_emb": ...}

输入
----
- ``audio``：由 llm.parse_request 解析好的音频 payload（本地路径 / data URI / URL），
  直接传入，无需在本 role 内再解析 input_request。

输出
----
- ``audio_emb``：[sum(bridge_length), hidden_size] 音频嵌入（prefix_matching 用 emb.shape[0] 推算 extend_len）
"""

import base64
import os
import tempfile
from typing import Dict

from omni_flow.control_flow.roles.role import RoleImpl
from omni_flow.utils.logging import getLogger
from omni_flow.utils.model_utils import load_weights_from_safetensors_helper

# transformers/torch/encoder import 推迟到 __init__ 内部，
# 避免顶层 import 在 driver 进程的 sys.modules 里留下残留。
# audio actor 本身由 resource.yaml 指定独立环境启动，无需 path 修复。


logger = getLogger(__name__)


class LongcatNextAudioRole(RoleImpl):
    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        global torch, AutoConfig
        global LongcatAudioTokenizer
        global OmniAudioProcessor
        global preprocess_audio_from_path, compute_audio_emb
        import torch  # noqa: F401
        import torch.nn as nn  # noqa: F401
        from transformers import AutoConfig  # noqa: F401
        from omni_flow.examples.longcat_next.encoder.audio_modeling_omni import (
            LongcatAudioTokenizer,
        )
        from omni_flow.examples.longcat_next.encoder.processor_omni import (
            OmniAudioProcessor,
        )
        from omni_flow.examples.longcat_next.encoder.audio_encoder_helper import (
            preprocess_audio_from_path,
            compute_audio_emb,
        )

        backend_params = (config or {}).get("backend_params", {})
        device = backend_params.get("device", "cuda:0")
        dtype_str = backend_params.get("dtype", "bfloat16")
        dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[dtype_str]

        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

        self.wait_lower_order_roles_ready()

        self.device = torch.device(device)
        self.dtype = dtype

        model_path = backend_params.get("model_path") or os.environ.get("OMNI_FLOW_MODEL_ROOT")
        audio_weights_path = backend_params.get("audio_tokenizer_path") or model_path
        config_path = backend_params.get("config_path") or os.path.join(model_path, "nmm_infer")
        logger.info(
            f"[LongcatNextAudioRole] init device={device} dtype={dtype_str} "
            f"model_path={model_path} audio_tokenizer_path={audio_weights_path} "
            f"config_path={config_path}"
        )

        hf_config = AutoConfig.from_pretrained(config_path, trust_remote_code=True)
        self.hf_config = hf_config
        self.hidden_size = int(hf_config.hidden_size)

        # LongcatAudioTokenizer 单独从 model.audio_tokenizer.* 前缀加载
        self.audio_tokenizer = LongcatAudioTokenizer(hf_config)
        state_dicts = load_weights_from_safetensors_helper(
            audio_weights_path, ["model.audio_tokenizer."], "cpu"
        )
        self.audio_tokenizer.load_state_dict(state_dicts[0], strict=True)
        self.audio_tokenizer.to(self.device).to(self.dtype)

        # audio_embed_layers: 几个 nn.Embedding，权重从 embed_tokens 按偏移切片。
        # 不再加载整个 LongcatModel（避免重复加载视觉塔权重）。
        audio_cfg = hf_config.audio_config
        self.audio_embed_layers = nn.ModuleList([
            nn.Embedding(codedim, hf_config.hidden_size)
            for codedim in audio_cfg.vq_config.codebook_sizes
        ])
        embed_state = load_weights_from_safetensors_helper(
            model_path, ["model.embed_tokens."], "cpu"
        )[0]
        emb_state_dicts = {}
        offset = hf_config.audio_offset
        for i, codedim in enumerate(audio_cfg.vq_config.codebook_sizes):
            emb_state_dicts[f"{i}.weight"] = embed_state["weight"][offset:offset + codedim, :]
            offset += codedim
        self.audio_embed_layers.load_state_dict(emb_state_dicts, strict=True)
        self.audio_embed_layers.to(self.device).to(self.dtype)
        self.audio_embed_layers.eval()

        self.audio_processor = OmniAudioProcessor(hf_config.audio_config)

        logger.info(
            f"[LongcatNextAudioRole] initialized: hidden_size={self.hidden_size}"
        )
        self.start()

    # ------------------------------------------------------------------
    # audio payload → 本地文件路径
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_audio_to_path(payload) -> str:
        """audio payload（parse_request 已解析好的字段）→ 本地文件路径。

        支持格式：
        - 直接路径："/x.wav" / "file:///x.wav"
        - data URI："data:audio/...;base64,..."（写到 /tmp 临时文件返路径）
        - HTTP URL："http(s)://..."（下载到 /tmp 临时文件返路径）
        - dict {"url": "..."} / {"path": "..."}
        """
        if isinstance(payload, dict):
            payload = payload.get("path") or payload.get("url")
        if not isinstance(payload, str):
            raise TypeError(f"unsupported audio payload type: {type(payload)}")

        s = payload.strip()

        if s.startswith("data:"):
            _, _, b64 = s.partition(",")
            data = base64.b64decode(b64)
            ext = ".wav"
            head = s[:s.find(",")] if "," in s else ""
            for cand in (".wav", ".mp3", ".m4a", ".flac", ".ogg"):
                if cand[1:] in head.lower():
                    ext = cand
                    break
            tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
            tmp.write(data)
            tmp.flush()
            tmp.close()
            return tmp.name

        if s.startswith("http://") or s.startswith("https://"):
            import urllib.request
            with urllib.request.urlopen(s, timeout=30) as resp:
                data = resp.read()
            ext = os.path.splitext(s.split("?")[0])[1] or ".wav"
            tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
            tmp.write(data)
            tmp.flush()
            tmp.close()
            return tmp.name

        if s.startswith("file://"):
            s = s[len("file://"):]
        if not os.path.exists(s):
            raise FileNotFoundError(f"[LongcatNextAudioRole] audio file not found: {s!r}")
        return s

    # ------------------------------------------------------------------
    # 文件路径 → 音频塔原料
    # ------------------------------------------------------------------
    def _preprocess_audio_from_path(self, audio_path: str):
        """委托给 encoder.audio_encoder_helper.preprocess_audio_from_path。"""
        return preprocess_audio_from_path(audio_path, self.audio_processor, self.hf_config)

    # ------------------------------------------------------------------
    # 音频塔 forward
    # ------------------------------------------------------------------
    def _compute_audio_emb(self, audio_pixels, audio_encoder_length, audio_bridge_length):
        """委托给 encoder.audio_encoder_helper.compute_audio_emb。"""
        return compute_audio_emb(
            audio_pixels,
            audio_encoder_length,
            audio_bridge_length,
            self.audio_tokenizer,
            self.audio_embed_layers,
            self.device,
        )

    # ------------------------------------------------------------------
    # encode: audio payload → audio_emb
    # ------------------------------------------------------------------
    async def encode(self, meta, input_params: Dict):
        """encode(audio) -> {"audio_emb": [N, hidden_size]}

        输入 ``audio`` 由 llm.parse_request 解析好（本地路径 / data URI / URL），
        本 role 直接调用音频塔，无需再解析 input_request。
        prefix_matching 用 emb.shape[0] 推算 extend_len，pad_token_id 由 parse_request 提供。
        """
        input_params = self.memory_manager.get_real_tensor(input_params)
        audio_payload = input_params.get("audio")
        # 框架通过 inputs=[audio] 传递时会把字段值包成 list；解包取第一个元素
        if isinstance(audio_payload, list):
            audio_payload = audio_payload[0] if audio_payload else None

        with torch.no_grad():
            audio_path = self._resolve_audio_to_path(audio_payload)
            audios_cat, enc_lens, bri_lens = self._preprocess_audio_from_path(audio_path)
            enc_t = torch.tensor(enc_lens, dtype=torch.int64)
            bri_t = torch.tensor(bri_lens, dtype=torch.int64)
            local_emb = self._compute_audio_emb(audios_cat, enc_t, bri_t)
            logger.info(
                f"[LongcatNextAudioRole.encode] processed audio: "
                f"path={audio_path} bridge_lens={bri_lens} emb_shape={tuple(local_emb.shape)}"
            )

        emb_tensor = self.memory_manager.create_output(
            "audio_emb",
            req_id=meta.rid,
            session_id=meta.session_id,
            shape=tuple(local_emb.shape),
            dtype=local_emb.dtype,
            device="cpu",
        )
        emb_tensor.copy_(local_emb.detach().to(emb_tensor.device))

        yield self.memory_manager.wrap_output_for_return({
            "audio_emb": emb_tensor,
        })
