"""LongcatNext Vision Encoder Role —— 真视觉塔接入（新框架 control_flow）。

编码流程
--------
encode(image) ─►
  decode_image_payload (data URI / URL / path / bytes / PIL → PIL.Image)
  ─► OmniImageProcessor.image_transform → image_pixels / patch_nums / image_grid
  ─► DiscreteQwenVitEncoder(...) → visual_indices
  ─► VisualEmbeddingBridge(...) → image_emb [N_patch, hidden_size]
  ─► yield {"image_emb": ...}

输入
----
- ``image``：由 llm.parse_request 解析好的图像 payload（data URI / URL / 本地路径 / PIL），
  直接传入，无需在本 role 内再解析 input_request。

输出
----
- ``image_emb``：[N_patch, hidden_size] 视觉嵌入（prefix_matching 用 emb.shape[0] 推算 extend_len）
"""

import os
from typing import Dict

from omni_flow.control_flow.roles.role import RoleImpl
from omni_flow.utils.logging import getLogger

# transformers / torch / encoder 的 import 推迟到 __init__ 内部。
# 原因: driver 主进程的 _resolve_role_class 会 importlib.import_module 本模块来取类对象，
# 顶层 import transformers 会在 driver 进程的 sys.modules 里留下残留。
# vision actor 本身由 resource.yaml 指定独立环境启动，无需 path 修复。


logger = getLogger(__name__)


class LongcatNextVisionRole(RoleImpl):
    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        global torch, AutoConfig
        global DiscreteQwenVitEncoder, VisualEmbeddingBridge
        global OmniImageProcessor, load_weights_from_safetensors_helper
        global decode_image_payload, preprocess_image, compute_image_emb
        import torch  # noqa: F401
        import torch.nn as nn  # noqa: F401
        from transformers import AutoConfig  # noqa: F401
        from omni_flow.examples.longcat_next.encoder.visual_modeling_omni import (
            DiscreteQwenVitEncoder,
            VisualEmbeddingBridge,
        )
        from omni_flow.examples.longcat_next.encoder.processor_omni import (
            OmniImageProcessor,
        )
        from omni_flow.utils.model_utils import load_weights_from_safetensors_helper  # noqa: F401
        from omni_flow.examples.longcat_next.encoder.visual_encoder_helper import (
            decode_image_payload,
            preprocess_image,
            compute_image_emb,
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

        # 等 launch_order 更小的角色 (llm/sglang) 先把 GPU 显存 grab 完
        self.wait_lower_order_roles_ready()

        self.device = torch.device(device)
        self.dtype = dtype

        model_path = backend_params.get("model_path") or os.environ.get("OMNI_FLOW_MODEL_ROOT")
        image_model_path = backend_params.get("image_model_path") or model_path
        config_path = backend_params.get("config_path") or os.path.join(model_path, "nmm_infer")
        logger.info(
            f"[LongcatNextVisionRole] init device={device} dtype={dtype_str} "
            f"model_path={model_path} image_model_path={image_model_path} "
            f"config_path={config_path}"
        )

        hf_config = AutoConfig.from_pretrained(config_path, trust_remote_code=True)
        self.hf_config = hf_config
        self.hidden_size = int(hf_config.hidden_size)

        # 直接构造 visual_model + visual_bridge_model，不加载整个 LongcatModel
        # （避免加载无关的 audio_embed_layers / embed_tokens 通用权重）。
        self.visual_model = DiscreteQwenVitEncoder(hf_config)
        vis_state_dicts = load_weights_from_safetensors_helper(
            image_model_path,
            ["model.visual_tokenizer.visual_model.", "model.visual_tokenizer.visual_bridge_model."],
            "cpu",
        )
        self.visual_model.visual_model.load_state_dict(vis_state_dicts[0], strict=True)
        self.visual_model.visual_bridge_model.load_state_dict(vis_state_dicts[1], strict=True)
        self.visual_model.to(self.device).to(self.dtype).eval()

        self.visual_bridge_model = VisualEmbeddingBridge(hf_config)
        # embedding_layers: 从 embed_tokens 按 visual_offset 切片
        embed_state = load_weights_from_safetensors_helper(
            model_path, ["model.embed_tokens."], "cpu"
        )[0]
        emb_state_dicts = {}
        offset = hf_config.visual_offset
        for i, codedim in enumerate(hf_config.visual_quantizer_config.codebook_sizes):
            emb_state_dicts[f"{i}.weight"] = embed_state["weight"][offset:offset + codedim, :]
            offset += codedim
        self.visual_bridge_model.embedding_layers.load_state_dict(emb_state_dicts, strict=True)
        # transformer_block: pre_buffer 权重
        bridge_state_dicts = load_weights_from_safetensors_helper(
            model_path,
            ["model.visual_tokenizer.visual_embedding_layer.pre_buffer."],
            "cpu",
        )
        self.visual_bridge_model.transformer_block.load_state_dict(bridge_state_dicts[0], strict=True)
        self.visual_bridge_model.to(self.device).to(self.dtype).eval()

        self.image_processor = OmniImageProcessor(hf_config.visual_config)

        logger.info(
            f"[LongcatNextVisionRole] initialized: hidden_size={self.hidden_size}"
        )
        self.start()

    # ------------------------------------------------------------------
    # PIL.Image → 视觉塔原料
    # ------------------------------------------------------------------
    def _preprocess_image(self, pil_image):
        """委托给 encoder.visual_encoder_helper.preprocess_image。"""
        return preprocess_image(pil_image, self.image_processor)

    # ------------------------------------------------------------------
    # 视觉塔 forward
    # ------------------------------------------------------------------
    def _compute_image_emb(self, image_pixels, image_patch_nums, image_grid):
        """委托给 encoder.visual_encoder_helper.compute_image_emb。"""
        return compute_image_emb(
            image_pixels,
            image_patch_nums,
            image_grid,
            self.visual_model,
            self.visual_bridge_model,
            self.device,
        )

    # ------------------------------------------------------------------
    # encode: image payload → image_emb
    # ------------------------------------------------------------------
    async def encode(self, meta, input_params: Dict):
        """encode(image) -> {"image_emb": [N, hidden_size]}

        输入 ``image`` 由 llm.parse_request 解析好（data URI / URL / 本地路径 / PIL），
        本 role 直接调用视觉塔，无需再解析 input_request。
        prefix_matching 用 emb.shape[0] 推算 extend_len，pad_token_id 由 parse_request 提供。
        """
        input_params = self.memory_manager.get_real_tensor(input_params)
        image_payload = input_params.get("image")
        # 框架通过 inputs=[image] 传递时会把字段值包成 list；解包取第一个元素
        if isinstance(image_payload, list):
            image_payload = image_payload[0] if image_payload else None
        logger.info(f"[LongcatNextVisionRole.encode] image_payload={image_payload}")

        with torch.no_grad():
            pil = decode_image_payload(image_payload)
            pixels, patch_nums, grid = self._preprocess_image(pil)
            local_emb = self._compute_image_emb(
                pixels,
                torch.tensor([patch_nums], dtype=torch.int64),
                grid,
            )
            logger.info(
                f"[LongcatNextVisionRole.encode] processed image: "
                f"pil_size={pil.size} patch_nums={patch_nums} emb_shape={tuple(local_emb.shape)}"
            )

        emb_tensor = self.memory_manager.create_output(
            "image_emb",
            req_id=meta.rid,
            session_id=meta.session_id,
            shape=tuple(local_emb.shape),
            dtype=local_emb.dtype,
            device="cpu",
        )
        emb_tensor.copy_(local_emb.detach().to(emb_tensor.device))

        yield self.memory_manager.wrap_output_for_return({
            "image_emb": emb_tensor,
        })
