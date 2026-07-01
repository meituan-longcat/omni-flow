"""LongcatNext Image Decoder Role —— 图像 token → PNG 解码。

职责
----
接收 LLM 生成的 ``multi_tokens``（图像离散 token），调用视觉解码器（VisionTransformerDecoder
+ ImageRefinerContainer + RefinerPipeline）还原为图像并保存 PNG 文件。

decode forward 单路 or-group（sink 节点）
---------------------------------------------------------
or-group 0 [finish, step, mm_infos, all_multi_tokens]：
    最末 finish 帧触发。finish 帧同时携带 mm_infos（由 SglangBackendNext.generate 附加）
    和全量 all_multi_tokens（generate 内部逐帧累积后随 finish 帧一并附加）。
    解析 mm_infos 获取 gen_image / token_w，直接用 all_multi_tokens 决定是否解码图像。
    yield {"image_file": ...}。forward 返回后 ActivityTracker 注销本节点，
    等两个 decoder 都完成后触发 system_finish。

普通 token 帧不再路由到本 decoder，generate 内部完成 multi_tokens 的累积。

模型组件
--------
- VisualQuantizer（codebook-only）：仅加载 visual_bridge_model.quantizer 的权重，
  供 decode_image 通过 codebooks[idx].embed 查 embedding，不加载视觉 encoder/bridge。
- VisionTransformerDecoder：图像 token → latent feature 主解码器。
- ImageRefinerContainer + RefinerPipeline：latent → 高分辨率图像 refiner。

设备策略
--------
decoder role 加载权重较重，走独占 cuda:3
（避开 LLM TP rank-0 的 cuda:0），通过 resource.yaml env_vars 设置
``CUDA_VISIBLE_DEVICES`` + ``RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1``
让 actor 进程能访问全部物理卡，再由 ``backend_params.device`` 精确落点。

与 vision_encoder role 的关系
------------------------------
vision_encoder 负责图像 → token（编码），本 role 负责 token → 图像（解码）。
decode_image 只需查询各级 codebook 的 embed，因此本 role 只实例化 VisualQuantizer
并用 SimpleNamespace 包装成 visual_model.visual_bridge_model.quantizer 路径，
不再加载 OmniVisualEncoder / OmniVisualBridge，节省约 10G 显存。
"""

import os
import traceback
import types
from typing import Any, Dict, List

from omni_flow.control_flow.roles.role import RoleImpl
from omni_flow.utils import logging

# transformers / torch / decoder import 推迟到 __init__ 内部，
# 避免顶层 import 在 driver 进程的 sys.modules 里留下残留。


logger = logging.getLogger(__name__)

class LongcatNextImageDecoderRole(RoleImpl):
    """图像 multi_tokens → PNG 解码角色。

    decode forward 单路 or-group（sink 节点）：
    - or-group 0 [finish, step, mm_infos, all_multi_tokens]：
      从 finish 帧读 mm_infos 和全量 all_multi_tokens，决定是否解码（yield done）。
      普通 token 帧不再路由到本 decoder，generate 内部完成 multi_tokens 的累积。
    """

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        global torch, AutoConfig
        global VisualQuantizer
        global VisionTransformerDecoder, decode_image
        global FlowMatchEulerDiscreteScheduler
        global ImageRefinerContainer, RefinerPipeline
        global load_weights_from_safetensors_helper
        import torch  # noqa: F401
        from transformers import AutoConfig  # noqa: F401
        from omni_flow.examples.longcat_next.encoder.navit_vq_model import VisualQuantizer  # noqa: F401
        from omni_flow.examples.longcat_next.decoder.omni_gen2_new.modular_longcat_next_visual import (
            VisionTransformerDecoder,
            decode_image,
        )
        from omni_flow.examples.longcat_next.decoder.omni_gen2_new.refiner_modules import (
            FlowMatchEulerDiscreteScheduler,
        )
        from omni_flow.examples.longcat_next.decoder.omni_gen2_new.image_refiner import (
            ImageRefinerContainer,
            RefinerPipeline,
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
            "[LongcatNextImageDecoderRole] cannot resolve model path: "
            "set image_decoder.backend_params.model_path or OMNI_FLOW_MODEL_ROOT env"
        )
        self.model_path = model_path
        config_path = backend_params.get("config_path") or os.path.join(model_path, "nmm_infer")
        image_model_path = backend_params.get("image_model_path") or model_path
        decoder_path = backend_params.get("image_decoder_path") or os.path.join(
            model_path, "image_decoder/image_decoder.safetensors"
        )

        logger.info(
            f"[LongcatNextImageDecoderRole] init device={device} dtype={dtype_str} "
            f"model_path={model_path} config_path={config_path} "
            f"decoder_path={decoder_path}"
        )

        # ── 加载 hf_config ─────────────────────────────────────────────
        self.hf_config = AutoConfig.from_pretrained(config_path, trust_remote_code=True)

        # ── visual_model（codebook-only 轻量包装）────────────────────────
        # decode_image 只访问 visual_model.visual_bridge_model.quantizer.quantize.codebooks，
        # 不需要 OmniVisualEncoder / OmniVisualBridge，只实例化 VisualQuantizer 节省显存。
        quantizer = VisualQuantizer(self.hf_config.visual_quantizer_config)
        [quantizer_state_dict] = load_weights_from_safetensors_helper(
            image_model_path,
            ["model.visual_tokenizer.visual_bridge_model.quantizer."],
            "cpu",
        )
        quantizer.load_state_dict(quantizer_state_dict, strict=True)
        quantizer.to(self.device).to(self.dtype).eval()

        # 用 SimpleNamespace 模拟 visual_model.visual_bridge_model.quantizer 路径，
        # 与 decode_image 的访问方式保持一致，无需修改 decode_image 函数。
        _bridge_model = types.SimpleNamespace(quantizer=quantizer)
        self.visual_model = types.SimpleNamespace(visual_bridge_model=_bridge_model)

        # ── VisionTransformerDecoder：token → latent ─────────────────
        vd_config = self.hf_config.visual_decoder_config
        logger.info(
            f"[LongcatNextImageDecoderRole] loading image_decoder from {decoder_path}"
        )
        self.image_decoder = VisionTransformerDecoder.from_pretrained(
            vd_config.image_decoder_config, decoder_path,
        ).to(device=self.device, dtype=self.dtype)

        # ── ImageRefiner + RefinerPipeline：latent → 高分辨率图像 ────
        image_refiner = ImageRefinerContainer.from_pretrained(
            vd_config, decoder_path,
        ).to(device=self.device, dtype=self.dtype)

        sc = vd_config.scheduler_config
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=sc.num_train_timesteps,
            dynamic_time_shift=sc.dynamic_time_shift,
        )
        self.refiner_pipeline = RefinerPipeline(
            vae=image_refiner.vae,
            transformer=image_refiner.base_transformer,
            scheduler=scheduler,
            cond_proj=image_refiner.cond_proj,
        )
        self.refiner_pipeline.set_progress_bar_config(disable=True)

        # decode_image 闭包引用（避免 forward 里再 import）
        self._decode_image = decode_image

        # generate 内部已完成 multi_tokens 的累积，all_multi_tokens 随 finish 帧传入，
        # 本 role 无需维护 session 级别的累积缓冲区。

        logger.info(
            f"[LongcatNextImageDecoderRole] initialized: "
            f"image_decoder={type(self.image_decoder).__name__} "
            f"refiner_pipeline={type(self.refiner_pipeline).__name__}"
        )

        self.start()

    # ── 图像解码内部实现 ─────────────────────────────────────────────────────

    def _do_decode_image(
        self,
        multi_data: "torch.Tensor",
        file_name: str,
        token_w: int = 18,
        token_h: int = 18,
    ) -> None:
        """图像 multi_tokens → PNG 文件（内部调用，供 decode forward 使用）。

        参数
        ----
        multi_data : torch.Tensor
            累积的所有 multi_tokens，shape [N, num_codebooks]。
        file_name : str
            输出文件路径（不含 .png 后缀）。
        token_w : int
            token 网格宽度，默认 18。
        """
        try:
            import math
            # 过滤首列 < 0 的无效行
            multi_data = multi_data[multi_data[:, 0] >= 0]
            if len(multi_data) == 0:
                logger.warning(
                    f"[LongcatNextImageDecoderRole] no valid multi_tokens after filtering"
                )
                return

            # 以开方推算 token 网格尺寸
            tokens_w = token_w if token_w > 0 else (int(math.isqrt(len(multi_data))) or 18)
            tokens_h = token_h if token_h > 0 else (int(len(multi_data) / tokens_w) or 18)

            refined_images = self._decode_image(
                multi_data,
                self.visual_model,
                self.image_decoder,
                self.refiner_pipeline,
                tokens_h,
                tokens_w,
            )
            refined_images[0].save(f"{file_name}.png")
            torch.cuda.empty_cache()
            logger.info(
                f"[LongcatNextImageDecoderRole._do_decode_image] "
                f"image saved: {file_name}.png"
            )
        except Exception as e:
            logger.error(
                f"[LongcatNextImageDecoderRole._do_decode_image] failed: "
                f"{e}\n{traceback.format_exc()}"
            )
            raise

    # ── decode：graph forward 入口 ──────────────────────────────────────────

    async def decode(self, meta, input_params: Dict[str, Any]):
        """graph forward：单路 or-group。

        or-group 0 [finish, step, mm_infos, all_multi_tokens]
            最末 finish 帧触发。finish 帧同时携带 mm_infos（SglangBackendNext.generate 附加）
            和全量 all_multi_tokens（generate 内部逐帧累积后随 finish 帧一并传入）。
            解析 mm_infos 获取 gen_image / token_w，直接用 all_multi_tokens 按需解码图像。
            yield {"image_file": ...}。
            entry 通过 finish_flags_or 订阅该字段感知解码完成。
            每次请求仅 yield 一次，避免多次触发 entry 的 finish 回调。
        """
        import json as _json

        real_params = self.memory_manager.get_real_tensor(input_params)
        session_id = meta.session_id
        rid = meta.rid
        logger.info(f"[image_decoder] in! keys={list(real_params.keys())}")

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
        gen_image = bool(mm_infos.get("gen_image", False))
        token_w = int(mm_infos.get("token_w", 18) or 18)
        token_h = int(mm_infos.get("token_h", 18) or 18)

        # 直接从 finish 帧读取 image_tokens（gen_image=True 时为全量 tensor，否则为 None）
        multi_data = real_params.get("image_tokens")  # torch.Tensor [N, num_codebooks] or None
        mt_len = int(multi_data.shape[0]) if multi_data is not None and hasattr(multi_data, "shape") else 0

        logger.info(
            f"[image_decoder.decode.finish] session={session_id} rid={rid} "
            f"gen_image={gen_image} token_w={token_w} token_h={token_h} "
            f"multi_tokens_len={mt_len}"
        )

        if gen_image and multi_data is not None and mt_len > 0:
            file_name = rid.split("-")[-1] if rid else session_id
            try:
                self._do_decode_image(multi_data, file_name, token_w, token_h)
            except Exception as e:
                logger.error(
                    f"[image_decoder.decode.finish] decode failed: "
                    f"{e}\n{traceback.format_exc()}"
                )
            # finish 帧：yield done 信号，每次请求只触发一次，entry 通过 finish_flags_or 感知
            yield self.memory_manager.wrap_output_for_return({"image_file": f"{file_name}.png"})
