"""Generic Vision Role —— 图像理解路径的视觉编码角色基类。

职责
----
- 接收原始图像（PIL bytes / base64 / URL / 路径）
- 解码成 PIL 图像列表，交给子类做模型专有的预处理 + ViT/projector 前向
- 把视觉 embedding 写进 shared memory，供下游 LLM Role 注入

模式
----
- **real mode**：子类通过 ``_is_real_mode`` 判定 hf_config 含真实视觉权重时进入，
  ``_build_real`` 搭建 processor / vision_tower / projector 并加载权重，
  ``_encode_images`` 跑真实前向，输出 (num_image_tokens, hidden_size) 的 embedding。
- **stub mode**：缺关键字段时进入降级模式，encode 直接产出形状
  (n, hidden_size) 的零张量，仅用于打通拓扑。

子类钩子
--------
- ``_is_real_mode(hf_config) -> bool``：是否进入 real mode（默认 False）。
- ``_build_real() -> None``：real mode 下搭建 processor/vision_tower/projector，
  并 set ``self.hidden_size``（默认 NotImplementedError）。
- ``_stub_hidden_size() -> int``：stub mode 的输出维度（默认取 hf_config.hidden_size）。
- ``_encode_images(images) -> (local_embeds, spatial_grid)``：real mode 前向，
  返回 ``(Tensor[N, hidden], Tensor[B, 2] int32)``（默认 NotImplementedError）。

通用 helper
-----------
- ``_safetensors_load_subset``：从 safetensors 按 key 前缀加载权重子集。
- ``_decode_image``：把多种 image payload 形式解码成 PIL.Image。
"""

import base64
import io
import json
import os
import sys
from typing import Any, Dict, List, Tuple

# DIAG + workaround：vision actor 子进程在某些 PYTHONPATH 顺序下，
# transformers 4.56.x 的 lazy-loading 会让 `from transformers import AutoConfig`
# 直接失败。先 import 整个包并显式访问 AutoConfig，触发完整模块表初始化。
try:
    import transformers as _t  # noqa: F401
    _ = _t.AutoConfig  # type: ignore[attr-defined]  # 触发 lazy-load
    print(
        f"[DIAG][vision_role] transformers={_t.__version__} file={_t.__file__} "
        f"has_AutoConfig={hasattr(_t, 'AutoConfig')}",
        flush=True,
    )
except Exception as _e:
    print(f"[DIAG][vision_role] transformers preload failed: {_e}", flush=True)
    print(f"[DIAG][vision_role] sys.path[:6]={sys.path[:6]}", flush=True)
    print(f"[DIAG][vision_role] PYTHONPATH={os.environ.get('PYTHONPATH', '<unset>')[:300]}", flush=True)

import torch
from PIL import Image
from transformers.models.auto.configuration_auto import AutoConfig  # 显式路径，绕开 lazy-load

from omni_flow.compute_flow.utils._encode_cache import EncodeCacheMixin, encode_cache_enabled
from omni_flow.control_flow.roles.role import RoleImpl
from omni_flow.utils import logging

logger = logging.getLogger(__name__)

_STUB_NUM_IMAGE_TOKENS = 32
_STUB_HIDDEN_SIZE_FALLBACK = 2048
_VISION_ENCODE_CACHE_ENV = "OMNI_FLOW_VISION_ENCODE_CACHE"


class VisionRole(EncodeCacheMixin, RoleImpl):
    """通用视觉编码角色基类。模型专有逻辑由子类通过钩子方法注入。"""

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        backend_params = config.get("backend_params", {})
        model_path = backend_params["model_path"]
        dtype_str = backend_params.get("dtype", "bfloat16")
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_str]

        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

        # 进程内自决 device：framework 已通过 CUDA_VISIBLE_DEVICES 把可见性收敛到本 actor
        # 实际拥有的卡。yaml 不再需要写 device。
        if torch.cuda.is_available():
            self.device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.device = torch.device("cpu")
        self.dtype = dtype
        self.model_path = model_path

        try:
            self.hf_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        except Exception as e:
            logger.warning(f"[VisionRole] failed to load HF config from {model_path}: {e}; using stub")
            self.hf_config = None

        if self.hf_config is not None and self._is_real_mode(self.hf_config):
            print("[VisionRole] entering REAL mode", flush=True)
            self.stub_mode = False
            self.processor = None
            self.vision_tower = None
            self.projector = None
            self.hidden_size = None
            self._build_real()
            print(
                f"[VisionRole] REAL mode initialized: device={self.device} dtype={dtype_str} "
                f"hidden_size={self.hidden_size}",
                flush=True,
            )
        else:
            self.stub_mode = True
            self.processor = None
            self.vision_tower = None
            self.projector = None
            self.hidden_size = self._stub_hidden_size()
            print(
                f"[VisionRole] STUB mode: hidden_size={self.hidden_size}",
                flush=True,
            )

        self.start()

    # ── 子类钩子 ──────────────────────────────────────────────────────

    def _is_real_mode(self, hf_config) -> bool:
        """是否进入 real mode。默认 False（纯 stub）。子类按模型字段判定。"""
        return False

    def _build_real(self) -> None:
        """real mode 下搭建 processor / vision_tower / projector 并加载权重，
        且必须 set ``self.hidden_size``。"""
        raise NotImplementedError("real mode requires subclass to implement _build_real")

    def _stub_hidden_size(self) -> int:
        """stub mode 输出维度。默认取 hf_config.hidden_size，缺失时兜底。"""
        if self.hf_config is not None:
            return getattr(self.hf_config, "hidden_size", _STUB_HIDDEN_SIZE_FALLBACK)
        return _STUB_HIDDEN_SIZE_FALLBACK

    def _encode_images(self, images: List["Image.Image"]) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """real mode 前向：images -> (local_embeds[N, hidden], spatial_grid[B, 2] int32)。"""
        raise NotImplementedError("real mode requires subclass to implement _encode_images")

    # ── 通用 helper ──────────────────────────────────────────────────

    @staticmethod
    def _safetensors_load_subset(model_path: str, prefix: str) -> Dict[str, "torch.Tensor"]:
        """从 model_path 下的 safetensors（按 index.json）只加载以 prefix 开头的权重，
        返回 {key 去掉 prefix: tensor}。
        """
        from safetensors.torch import safe_open

        index_path = os.path.join(model_path, "model.safetensors.index.json")
        if not os.path.exists(index_path):
            # 单一 safetensors 兜底
            single = os.path.join(model_path, "model.safetensors")
            if not os.path.exists(single):
                raise FileNotFoundError(f"Neither index nor single safetensors found in {model_path}")
            files_to_keys = {single: None}
        else:
            with open(index_path, "r") as f:
                idx = json.load(f)
            weight_map = idx["weight_map"]
            # 反向：每个文件需要哪些 key
            files_to_keys: Dict[str, list] = {}
            for k, fname in weight_map.items():
                if k.startswith(prefix):
                    files_to_keys.setdefault(os.path.join(model_path, fname), []).append(k)

        out: Dict[str, torch.Tensor] = {}
        for fpath, keys in files_to_keys.items():
            with safe_open(fpath, framework="pt", device="cpu") as f:
                iter_keys = keys if keys is not None else [k for k in f.keys() if k.startswith(prefix)]
                for k in iter_keys:
                    out[k[len(prefix):]] = f.get_tensor(k)
        return out

    @staticmethod
    def _decode_image(payload) -> Image.Image:
        """支持四种 image_url 形式：
        - PIL.Image / bytes（直接喂图）
        - "data:image/...;base64,..."  data URI
        - "http(s)://..."              远程 URL
        - "file:///abs/path" 或 "/abs/path"  本地文件
        """
        if isinstance(payload, Image.Image):
            return payload
        if isinstance(payload, (bytes, bytearray)):
            return Image.open(io.BytesIO(payload)).convert("RGB")
        if not isinstance(payload, str):
            raise TypeError(f"unsupported image payload type: {type(payload)}")

        s = payload.strip()
        if s.startswith("data:"):
            _, _, b64 = s.partition(",")
            return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        if s.startswith("http://") or s.startswith("https://"):
            import urllib.request
            with urllib.request.urlopen(s, timeout=10) as resp:
                return Image.open(io.BytesIO(resp.read())).convert("RGB")
        if s.startswith("file://"):
            s = s[len("file://"):]
        if s.startswith("/") or s.startswith("./") or s.startswith("../"):
            return Image.open(s).convert("RGB")
        return Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")

    # ── 框架 I/O ─────────────────────────────────────────────────────

    @torch.no_grad()
    async def encode(self, meta, input_params: Dict):
        """encode(image_url) -> {"image_embeds": Tensor[num_tokens, hidden_size]}"""
        async for _item in self._encode_inner(meta, input_params):
            yield _item

    async def _encode_inner(self, meta, input_params: Dict):
        # 框架传进来的 input_params 是 {key: List[TensorMeta]}（inline value 形式
        # 时是字符串/标量），需要 get_real_tensor 解出来再用
        input_params = self.memory_manager.get_real_tensor(input_params)
        # Two input shapes are supported:
        #
        # (1) Legacy "whole-request" shape: input_params["input_request"]
        #     is a dict with messages + image_url / image fields. Vision
        #     Role itself walks the messages and extracts all image_url
        #     chunks. Used by hunyuan_image3_understanding/graph.py.
        #
        # (2) New "per-frame" shape: input_params has a top-level
        #     ``image`` field (the payload of one image_url chunk),
        #     emitted by ``llm.parse_request`` as a per-image-run
        #     frame. Each cond image triggers a separate vision.encode
        #     activation; framework auto-accumulates outputs into
        #     ``List[Tensor]`` for the downstream sink Role to cat.
        #     Used by hunyuan_image3_pipeline/e2e/graph.py.
        raw = input_params.get("image")

        # ``spatial_grid`` carries the actual ViT patch grid (h, w) per image
        # for downstream mRoPE 2D position computation. Stub / no-image paths
        # write a zero (0, 0) sentinel — the mRoPE helper falls back to a
        # sqrt(L) square grid when it sees zero entries.
        spatial_grid_local: torch.Tensor
        if self.stub_mode:
            n = _STUB_NUM_IMAGE_TOKENS if raw is not None else 1
            logger.info(f"[VisionRole/stub] encode: input_present={raw is not None} num_tokens={n}")
            local_embeds = torch.zeros(n, self.hidden_size, dtype=self.dtype, device=self.device).contiguous()
            spatial_grid_local = torch.zeros(1, 2, dtype=torch.int32, device=self.device)
        elif raw is None:
            # real mode 没图：仍然产 1 个零 token，避免下游空 tensor 处理麻烦。
            # 新图下 vision 只在 preprocess 的 image-run 帧里被触发（按字段
            # fanout），纯文本请求 image-frame 不存在 → vision 不会被激活，
            # 这条分支只在调用方手填了 image 字段但 payload 解析失败时进入。
            local_embeds = torch.zeros(1, self.hidden_size, dtype=self.dtype, device=self.device).contiguous()
            spatial_grid_local = torch.zeros(1, 2, dtype=torch.int32, device=self.device)
        elif isinstance(raw, str) and not (raw.startswith("[") and raw.endswith("]")):
            # Real-mode single image payload (url / path / base64 / data-uri):
            # route the ViT+projector forward through the cross-request LRU
            # cache keyed by the raw payload string, so a repeat image skips
            # the forward entirely. Pool-backed outputs are returned directly.
            def _forward_one(payload: str) -> Dict[str, "torch.Tensor"]:
                image = self._decode_image(payload)
                embeds, grid = self._encode_images([image])
                return {
                    "image_embeds": embeds.contiguous(),
                    "vit_spatial_shapes": grid.contiguous(),
                }

            out_dict = self._encode_one_cached(
                meta,
                raw,
                _forward_one,
                primary_name="image_embeds",
                aux_names=("vit_spatial_shapes",),
                salt="vision:",
                device="cpu",
                cache_enabled=encode_cache_enabled(_VISION_ENCODE_CACHE_ENV),
            )
            yield self.memory_manager.wrap_output_for_return(out_dict)
            return
        else:
            if isinstance(raw, str) and raw.startswith("[") and raw.endswith("]"):
                raw_list = json.loads(raw)
                images = [self._decode_image(p) for p in raw_list]
            else:
                images = [self._decode_image(raw)]
            local_embeds, spatial_grid_local = self._encode_images(images)
            local_embeds = local_embeds.contiguous()
            spatial_grid_local = spatial_grid_local.contiguous()

        # Allocate image_embeds in shared memory pool for cross-process zero-copy.
        out_tensor = self.memory_manager.create_output(
            "image_embeds",
            req_id=meta.rid,
            session_id=meta.session_id,
            shape=tuple(local_embeds.shape),
            dtype=local_embeds.dtype,
            device="cpu",
        )
        out_tensor.copy_(local_embeds.detach().to(out_tensor.device))

        # Allocate ``vit_spatial_shapes`` in shared memory too, so the LLM
        # Role can read the per-image ViT patch grid (h, w) for mRoPE 2D
        # position assignment.
        out_grid = self.memory_manager.create_output(
            "vit_spatial_shapes",
            req_id=meta.rid,
            session_id=meta.session_id,
            shape=tuple(spatial_grid_local.shape),
            dtype=spatial_grid_local.dtype,
            device="cpu",
        )
        out_grid.copy_(spatial_grid_local.detach().to(out_grid.device))

        # Build wrapped output. ``image_embeds`` is the shared-pool tensor
        # (zero-copy across actors).
        #
        # Prompt token construction happens in ``entry`` (HTTP layer): it
        # prepends ``num_img_tokens`` ``<img>`` placeholders to the user
        # message before forwarding to the LLM Role. Hunyuan tokenizer
        # treats ``<img>`` as a special token (id=128006), so each prepended
        # marker becomes exactly one input_id and the LLM's image_embeds
        # substitution mask (``input_ids == image_token_id``) lights up at
        # those positions. ``num_img_tokens`` is the fixed ``max_num_patches``
        # of the ViT processor (=1024 for HunyuanImage3 naflex), so entry
        # can hardcode it without round-tripping vision metadata.
        out_dict = {"image_embeds": out_tensor, "vit_spatial_shapes": out_grid}
        ret = self.memory_manager.wrap_output_for_return(out_dict)
        yield ret
