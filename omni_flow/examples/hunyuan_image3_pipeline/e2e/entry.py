# SPDX-License-Identifier: Apache-2.0
"""HunyuanImage-3 e2e Entry：多轮对话 + 多轮生成统一入口。

HTTP 协议（OpenAI 兼容 + task 字段）::

    {
      "name": "send_request",
      "meta": {"session_id": "<SID>"},
      "input_params": {
        "task": "understand" | "generate" | "auto_split",  # 默认 auto_split
        "messages": [...],                             # OpenAI 多模态格式
        "sampling_params": {...},                      # 文本采样：max_new_tokens / temperature
        # generate / auto_split 时可附加：
        #   diffusion_params: {height / width / num_inference_steps /
        #                      guidance_scale / seed / cfg_distilled}
        #   bot_task / system_prompt / use_system_prompt / infer_align_image_size
      }
    }

行为概览
--------
- ``task=understand``：messages 走 hunyuan chat 模板（复用 understanding/entry.py
  的 ``_build_hunyuan_chat_prompt``），下发 ``_graph_call(name="understand")``
- ``task=generate``：从 messages 中抽出 user 文本作为 prompt，过
  ``_HunyuanPromptEncoder.encode`` 拿 input_ids +
  gen_image_info，下发 ``_graph_call(name="generate")``
- ``task=auto_split``：两步派发，对齐 HF generate_image 两阶段结构。先
  ``_graph_call(name="auto_llm", session=<sid>-llm)`` 跑 LLM AR
  think→recaption→ratio token（命中 ratio token 时 abort，entry 收
  ``output_tokens`` + ``to_diffusion``）；entry 解析 ratio→尺寸 + 提取
  cot_text 后，再 ``_graph_call(name="auto_dit", session=<sid>-dit)`` 走
  diffusion 生图。AR 阶段与 diffusion 阶段用**不同** session_id（recaption
  KV 不等价，禁止跨阶段复用）。

多轮历史
--------
进程内 ``_session_history: dict[session_id, list[message]]`` 累计，
每轮：
  1. append 本轮 user message 到历史
  2. 用合并后的 messages 调 graph_call
  3. 拿到 assistant 输出后 append 到历史；若是图，把 PNG 路径作为
     ``image_url`` 加进 assistant content（下一轮 entry 重新 base64 编码）

跨轮 prefill：sglang RadixAttention 在同 session_id 下自动复用前缀。
"""
from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from aiohttp import web

from omni_flow.control_flow.roles.role import GraphCallResult
from omni_flow.control_flow.roles.entry_impl import EntryImpl
from omni_flow.utils import logging
from omni_flow.utils.http_server import HttpServer
from omni_flow.utils.openai_shim import (
    OpenAIStreamResponse,
    build_models_response,
    log_openai_request,
    openai_error as _openai_error,
)

from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_llm import (
    _build_hunyuan_chat_prompt,
)
logger = logging.getLogger(__name__)


class _ClientDisconnected(Exception):
    """Internal control-flow signal used after a response stream closes."""


async def _write_stream_chunk(stream_resp: web.StreamResponse, data: bytes, *, context: str) -> bool:
    """Write one response frame, returning False when the client has disconnected."""
    try:
        await stream_resp.write(data)
        return True
    except (ConnectionResetError, BrokenPipeError) as exc:
        # A browser abort, refresh, or network disconnect is an expected stream
        # termination signal.  Let the graph callback return False so upstream
        # work is cancelled without emitting an ERROR traceback for every frame.
        logger.info("[entry-hyi3-e2e] client disconnected while streaming %s: %s", context, exc)
        return False


_OPENAI_MODELS: Dict[str, Dict[str, Any]] = {
    "hunyuan-image3-understand": {
        "task": "understanding",
        "task_label": "Understanding",
        "dispatch_task": "understand",
        "input_modalities": ["text", "image"],
        "output_modalities": ["text"],
        "family": "hunyuan-image3",
        "family_label": "Hunyuan Image 3",
        "mode": "understand",
        "mode_label": "Understand",
        "sampling_params": {"max_new_tokens": 512, "temperature": 0.0},
    },
    "hunyuan-image3-generate": {
        "task": "generation",
        "task_label": "Generation",
        "dispatch_task": "generate",
        "bot_task": "image",
        "input_modalities": ["text", "image"],
        "output_modalities": ["image"],
        "sampling_params": {"max_new_tokens": 1},
        "diffusion_params": {
            "height": 1024, "width": 1024, "num_inference_steps": 50,
            "guidance_scale": 2.5, "seed": 42, "cfg_distilled": False,
        },
        "family": "hunyuan-image3",
        "family_label": "Hunyuan Image 3",
        "mode": "generate",
        "mode_label": "Generate",
    },
    "hunyuan-image3-auto": {
        "task": "automatic",
        "task_label": "Automatic",
        "dispatch_task": "auto_split",
        "bot_task": "think_recaption",
        "need_ratio": True,
        "input_modalities": ["text", "image"],
        "output_modalities": ["text", "image"],
        "sampling_params": {"max_new_tokens": 2048, "temperature": 0.0},
        "diffusion_params": {
            "height": 1024, "width": 1024, "num_inference_steps": 50,
            "guidance_scale": 2.5, "seed": 42, "cfg_distilled": False,
        },
        "family": "hunyuan-image3",
        "family_label": "Hunyuan Image 3",
        "mode": "auto",
        "mode_label": "Auto",
    },
}


class _MiniImageProcessor:
    """Minimal substitute for HunyuanImage3ImageProcessor: only
    ``build_gen_image_info``, which is all ``apply_chat_template`` needs.
    """

    def __init__(self, model_path: str):
        from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.tokenization_hunyuan_image_3 import (
            ResolutionGroup, Resolution, ImageInfo,
        )

        cfg_path = os.path.join(model_path, "config.json")
        with open(cfg_path) as f:
            self._cfg = json.load(f)

        # ckpt config.json has ``image_base_size: null``, but the vocab's
        # ``<img_size_X>`` tokens + patch grid all assume base_size=1024.
        cfg_base_size = self._cfg.get("image_base_size")
        base_size = int(cfg_base_size) if cfg_base_size else 1024
        self._ResolutionGroup = ResolutionGroup
        self._Resolution = Resolution
        self._ImageInfo = ImageInfo
        # Scale upstream extra_resolutions with base_size.
        scale = base_size / 1024.0
        def _sc(s: str) -> str:
            w, h = s.split("x")
            return f"{int(int(w) * scale)}x{int(int(h) * scale)}"
        self.vae_reso_group = ResolutionGroup(
            base_size=base_size,
            extra_resolutions=[
                Resolution(_sc("1024x768")),
                Resolution(_sc("1280x720")),
                Resolution(_sc("768x1024")),
                Resolution(_sc("720x1280")),
            ],
        )
        vae_factor = self._cfg.get("vae_downsample_factor") or [16, 16]
        # patch_size is null on Instruct; apply_chat_template needs 1.
        patch_size = int(self._cfg.get("patch_size") or 1)
        self.vae_info = type(
            "_VAEInfo", (),
            {"h_factor": int(vae_factor[0]), "w_factor": int(vae_factor[1]),
             "patch_size": patch_size},
        )()

    def build_gen_image_info(self, image_size, add_guidance_token=False, add_timestep_r_token=False):
        """Replica of HunyuanImage3ImageProcessor.build_gen_image_info for (H, W)."""
        h, w = int(image_size[0]), int(image_size[1])
        image_width, image_height = self.vae_reso_group.get_target_size(w, h)
        token_height = image_height // self.vae_info.h_factor
        token_width = image_width // self.vae_info.w_factor
        base_size, ratio_idx = self.vae_reso_group.get_base_size_and_ratio_index(w, h)
        return self._ImageInfo(
            image_type="gen_image", image_width=image_width, image_height=image_height,
            token_width=token_width, token_height=token_height,
            base_size=base_size, ratio_index=ratio_idx,
            add_guidance_token=add_guidance_token,
            add_timestep_r_token=add_timestep_r_token,
        )


class _HunyuanPromptEncoder:
    """Lazy wrapper: load tokenizer + mini image_processor on first use,
    expose a single :meth:`encode` that turns a prompt + (h, w) into a
    list of int input_ids ready for ``DiffusionSglangBackend.generate_image``.
    """

    def __init__(self, model_path: str):
        self.model_path = model_path
        self._lock = threading.Lock()
        self._tokenizer = None
        self._image_processor: Optional[_MiniImageProcessor] = None

    def _ensure(self) -> None:
        if self._tokenizer is not None:
            return
        with self._lock:
            if self._tokenizer is not None:
                return
            from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.tokenization_hunyuan_image_3 import (
                HunyuanImage3TokenizerFast,
            )
            t0 = time.time()
            self._tokenizer = HunyuanImage3TokenizerFast.from_pretrained(
                self.model_path, sequence_template="instruct",
            )
            self._patch_backend_tokenizer()
            self._image_processor = _MiniImageProcessor(self.model_path)
            logger.info(
                "[entry-hyi3-e2e] tokenizer loaded in %.1fs (model_path=%s)",
                time.time() - t0, self.model_path,
            )

    def _patch_backend_tokenizer(self) -> None:
        """Restore pre_tokenizer / decoder / model dropped by transformers 5.x.

        transformers >= 5.x loads HunyuanImage-3's tokenizer.json with a
        null pre_tokenizer/decoder and empty merges, so BPE stops running
        (``encode("photo")`` → per-byte ids). Reload the raw tokenizer.json
        and copy the lost fields back onto the HF backend.
        """
        import tokenizers
        try:
            raw = tokenizers.Tokenizer.from_file(
                os.path.join(self.model_path, "tokenizer.json")
            )
        except Exception as e:
            logger.warning(
                "[entry-hyi3-e2e] could not reload tokenizer.json "
                "for BPE patch: %s — proceeding without patch (BPE may "
                "be broken)", e,
            )
            return

        bt = self._tokenizer.backend_tokenizer
        # Only patch if the backend really lost its BPE pipeline.
        merges_count = 0
        try:
            merges_count = len(bt.model.merges) if hasattr(bt.model, "merges") else 0
        except Exception:
            pass
        needs_patch = (
            bt.pre_tokenizer is None or bt.decoder is None or merges_count == 0
        )
        if not needs_patch:
            logger.info(
                "[entry-hyi3-e2e] BPE backend looks fine "
                "(pre_tokenizer / decoder / merges all present), skipping patch"
            )
            return

        bt.pre_tokenizer = raw.pre_tokenizer
        bt.decoder = raw.decoder
        bt.model = raw.model
        if raw.normalizer is not None:
            bt.normalizer = raw.normalizer
        test_ids = self._tokenizer.encode(" photo", add_special_tokens=False)
        logger.info(
            "[entry-hyi3-e2e] BPE backend patched (transformers 5.x "
            "compat); .encode(' photo') → %s (expected single id ~6685)",
            test_ids,
        )

    def encode(
        self,
        prompt: str,
        height: int,
        width: int,
        *,
        cfg_factor: int = 1,
        system_prompt: Optional[str] = None,
        bot_task: str = "image",
        cond_images: Optional[list] = None,
        cond_image_type: str = "vae_vit",
    ):
        """Apply chat template; return ``(rows, gen_image_info, cond_meta)``.

        ``rows`` holds ``cfg_factor`` token-id lists (cond, then uncond
        when cfg_factor=2). ``cond_images`` (list of dicts) makes the
        template emit ``<boi><img>×N<eoi>`` placeholders for each cond
        image; ``cond_image_type`` picks the vae_vit/vae/vit section.
        """
        self._ensure()
        gen_image_info = self._image_processor.build_gen_image_info(
            (height, width),
            add_guidance_token=False,    # cfg_distilled=None on this ckpt
            add_timestep_r_token=False,  # use_meanflow=None on this ckpt
        )

        cond_meta_out: list[dict] = []
        if cond_images:
            from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.tokenization_hunyuan_image_3 import (
                CondImage, ImageInfo,
            )
            stub_cond_objs: list = []
            for ci in cond_images:
                vae_th = int(ci.get("vae_token_h", 0))
                vae_tw = int(ci.get("vae_token_w", 0))
                vit_n = int(ci.get("vit_token_count", 1024))
                img_h = int(ci.get("image_h", height))
                img_w = int(ci.get("image_w", width))
                vae_info = ImageInfo(
                    image_type="vae",
                    token_height=vae_th, token_width=vae_tw,
                    image_height=img_h, image_width=img_w,
                    add_timestep_token=False,         # cond images don't carry timestep
                    add_image_shape_token=True,
                    use_front_boi_token=True,
                )
                vit_info = ImageInfo(
                    image_type="vit",
                    token_height=1, token_width=vit_n,
                    image_height=img_h, image_width=img_w,
                    add_timestep_token=False,
                    add_image_shape_token=True,
                    use_front_boi_token=True,
                )
                # Real CondImage needs ImageTensors; the template only
                # reads .i/.section_type/.image_type, so a stub suffices.
                _StubCI = type("_StubCondImage", (), {})
                obj = _StubCI()
                if cond_image_type == "vae_vit":
                    from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.tokenization_hunyuan_image_3 import (
                        JointImageInfo,
                    )
                    obj.image_type = "vae_vit"
                    obj.section_type = "cond_joint_image"
                    obj.i = JointImageInfo(vae_info, vit_info)
                elif cond_image_type == "vae":
                    obj.image_type = "vae"
                    obj.section_type = "cond_vae_image"
                    obj.i = vae_info
                elif cond_image_type == "vit":
                    obj.image_type = "vit"
                    obj.section_type = "cond_vit_image"
                    obj.i = vit_info
                else:
                    raise ValueError(
                        f"cond_image_type must be vae_vit/vae/vit, "
                        f"got {cond_image_type!r}"
                    )
                stub_cond_objs.append(obj)
                cond_meta_out.append({
                    "vae_token_h": vae_th, "vae_token_w": vae_tw,
                    "vae_token_count": vae_th * vae_tw,
                    "vit_token_count": vit_n,
                    "section_type": obj.section_type,
                })

            out = self._tokenizer.apply_chat_template(
                batch_prompt=[prompt],
                batch_cond_images=[stub_cond_objs],
                mode="gen_image",
                batch_gen_image_info=[gen_image_info],
                batch_system_prompt=[system_prompt] if system_prompt else [None],
                max_length=None,
                bot_task=bot_task,
                image_base_size=self._image_processor.vae_reso_group.base_size,
                sequence_template="instruct",
                cfg_factor=cfg_factor,
            )
        else:
            out = self._tokenizer.apply_chat_template(
                batch_prompt=[prompt],
                mode="gen_image",
                batch_gen_image_info=[gen_image_info],
                batch_system_prompt=[system_prompt] if system_prompt else [None],
                max_length=None,
                bot_task=bot_task,
                image_base_size=self._image_processor.vae_reso_group.base_size,
                sequence_template="instruct",
                cfg_factor=cfg_factor,
            )
        tokens = out["output"].tokens  # tensor (B*cfg_factor, seq_len)
        pad_id = int(getattr(self._tokenizer, "pad_token_id", 0) or 0)
        rows: list[list[int]] = []
        for r in range(tokens.shape[0]):
            ids = tokens[r].tolist()
            while ids and ids[-1] == pad_id:
                ids.pop()
            rows.append(ids)
        return rows, gen_image_info, cond_meta_out


# Hunyuan ratio token ids — both ranges as documented in
# omni_flow/compute_flow/llm/sglang_backend.py:171-176 (HF reference
# modeling_hunyuan_image_3.py:3301). Used by auto-mode to detect that
# the LLM finished CoT/recaption and is ready for image generation.
def _extract_user_text(messages: List[Dict[str, Any]], latest_only: bool = False) -> str:
    """提取 user 文本。``latest_only=True`` 时只取最近一条 user 消息（用于
    task=generate：每轮 prompt 是用户最新指令，不拼接历史）。"""
    user_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    if latest_only:
        user_msgs = user_msgs[-1:] if user_msgs else []
    parts: List[str] = []
    for m in user_msgs:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for chunk in c:
                if isinstance(chunk, dict) and chunk.get("type") == "text":
                    parts.append(chunk.get("text", ""))
    return "".join(parts)


def _png_to_image_url(png_path: str) -> Optional[Dict[str, Any]]:
    """Read a PNG file and emit an OpenAI image_url chunk (base64 data URL)
    so the next round can re-feed it through vision Role.
    """
    try:
        p = Path(png_path)
        if not p.is_file():
            return None
        mime, _ = mimetypes.guess_type(str(p))
        if not mime:
            mime = "image/png"
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
        }
    except Exception as e:
        logger.warning("[entry-hyi3-e2e] _png_to_image_url(%s) failed: %s", png_path, e)
        return None


class Entry(EntryImpl):
    def __init__(self, graph_path, config: Dict, **kwargs):
        # auto_start_outer_http=False：本 entry 需在启动对外 http **之前**初始化
        # prompt_encoder（否则 http 已接客但 encoder 未就绪）。故让 EntryImpl 只做
        # super().__init__ + start()，http 由本类在业务初始化后自建。
        super().__init__(
            graph_path=graph_path,
            config=config,
            server_register_query_interval=0.1,
            auto_start_outer_http=False,
            **kwargs,
        )

        model_root = os.environ.get(
            "OMNI_FLOW_HUNYUAN3_MODEL_ROOT"
        )
        self._prompt_encoder = _HunyuanPromptEncoder(model_root)

        # session_id → cumulative OpenAI-style message list. Append-only;
        # cleared on session_clear (out of scope first cut).
        self._session_history: Dict[str, List[Dict[str, Any]]] = {}
        self._session_lock = asyncio.Lock()
        # Changes on every Entry process start. Clients use this to discard
        # browser-side conversations whose server-side context no longer exists.
        self._instance_id = uuid.uuid4().hex

        bind_host, bind_port = self.resolve_entry_bind(default_host="127.0.0.1", default_port=8181)
        self.outer_http_server = HttpServer(host=bind_host, port=bind_port)
        self.outer_http_server.register_route("POST", "/request", self._handle_http_request)
        self.outer_http_server.register_route("POST", "/v1/chat/completions", self._handle_openai_chat)
        self.outer_http_server.register_route("GET", "/v1/models", self._handle_openai_models)
        self.mount_timeline_http(self.outer_http_server)
        self.outer_http_server.start()
        logger.info(
            "[entry-hyi3-e2e] http listening on %s:%s "
            "(OpenAI: /v1/models, /v1/chat/completions; health: /health; "
            "override via OMNI_FLOW_ENTRY_HOST/OMNI_FLOW_ENTRY_PORT)",
            bind_host,
            bind_port,
        )

    # ── session helpers ──────────────────────────────────────────────

    async def _get_history(self, session_id: str) -> List[Dict[str, Any]]:
        async with self._session_lock:
            return list(self._session_history.get(session_id, []))

    async def _append_history(self, session_id: str, message: Dict[str, Any]) -> None:
        async with self._session_lock:
            self._session_history.setdefault(session_id, []).append(message)

    # ── graph_call payload builders ──────────────────────────────────

    @staticmethod
    def _flatten_for_single_turn(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """``_build_hunyuan_chat_prompt`` 当前只支持「单条 user 消息 + ≤1 张图」。
        多轮历史中如果累积了多张 image_url 或多个 user 消息，会让 preprocess
        端的 ``_split_prompt_ids_into_runs`` 校验失败（image_url runs 必须 ==
        image_data 数）。

        本函数做最小拍平：把所有 user 文本拼成一段，仅保留最近一张 image_url，
        其它 image_url 丢弃；assistant 消息全部丢弃（生成的图通过 image_url
        回流的语义是"作为下一轮的 cond 图"，但只能保留 1 张，复用最新一张）。
        多图历史 / assistant CoT 复用属于 v2 范畴。
        """
        text_parts: List[str] = []
        latest_image_chunk: Optional[Dict[str, Any]] = None
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            content = msg.get("content")
            if role not in ("user", "assistant"):
                continue
            if isinstance(content, str):
                if role == "user":
                    text_parts.append(content)
                continue
            if not isinstance(content, list):
                continue
            for chunk in content:
                if not isinstance(chunk, dict):
                    continue
                ctype = chunk.get("type")
                if ctype == "text" and role == "user":
                    text_parts.append(chunk.get("text", ""))
                elif ctype == "image_url":
                    latest_image_chunk = chunk

        new_content: List[Dict[str, Any]] = []
        if latest_image_chunk is not None:
            new_content.append(latest_image_chunk)
        new_content.append({"type": "text", "text": "\n".join(text_parts)})
        return [{"role": "user", "content": new_content}]

    def _build_understand_input_request(
        self,
        messages: List[Dict[str, Any]],
        sampling_params: Dict[str, Any],
        bot_task: Optional[str] = None,
        need_ratio: bool = False,
    ) -> Dict[str, Any]:
        flat = self._flatten_for_single_turn(messages)
        # ── cond-image understand (TI2T) → official chat-template route ──
        # When the request carries a cond image, drive the LLM Role's
        # gen_text+cond-image tokenize path (vae_vit joint) instead of the
        # raw_text single-ViT path. This emits BOTH a cond_vae and a cond_vit
        # span per image, aligning understand with the official
        # cond_image_type="vae_vit" contract. Pure-text understand keeps the
        # raw_text path untouched (zero regression).
        cond_urls = self._extract_cond_image_urls(flat)
        if cond_urls:
            ipr: Dict[str, Any] = {
                "messages": flat,
                # raw_text=False so parse_request runs the chat-template
                # dispatch in _messages_to_prompt_ids; the cond-image branch
                # reads the original messages (with image_url) to build the
                # vae+vit segments.
                "raw_text": False,
                "sampling_params": sampling_params,
                "input_extra_infos": {
                    "mode": "gen_text",
                    "cond_image_type": "vae_vit",
                    # NO system prompt — matches the official understand path.
                    # The HF reference (probe_hf_understand.py) goes through
                    # ``prepare_model_inputs(message_list=...)`` which IGNORES
                    # the system_prompt arg, so the released checkpoint produces
                    # an accurate description with NO system prompt at all
                    # (dump: 5141 tokens = image + 21 text tokens, first decoded
                    # token 'The'). Injecting the generation-oriented en_unified
                    # prompt is OUT of that distribution and made the model emit
                    # a stray ``<answer>`` header instead of prose.
                    "system_prompt": None,
                    # default cond-image meta size (only used as a fallback
                    # when peek_image_size fails); no diffusion here.
                    "height": 1024,
                    "width": 1024,
                },
            }
            # bot_task/need_ratio only matter for the auto (CoT→gen) path;
            # for plain understand leave them at the no-op defaults unless an
            # auto caller explicitly passes a CoT bot_task.
            if bot_task:
                ipr["input_extra_infos"]["bot_task"] = bot_task
                ipr["input_extra_infos"]["need_ratio"] = bool(need_ratio)
            # Preserve a top-level image_url so the vision/vae Roles that
            # read it directly still work.
            first = cond_urls[0]
            if first:
                ipr["image_url"] = first
            return ipr

        ipr: Dict[str, Any] = {
            "messages": flat,
            "raw_text": True,
            "sampling_params": sampling_params,
        }
        # ``input_extra_infos`` is the per-request side-channel that
        # SglangBackend.parse_request packs through to forward_batch.reqs[i]
        # — HunyuanImage3ForCausalLM.sample reads ``bot_task`` /
        # ``need_ratio`` from it to drive the stage_transitions force-queue
        # state machine (HF generate_image L3280-L3308 equivalent).
        # Only auto-mode requests need it; for plain understand we leave
        # it absent so the model takes the no-op path.
        if bot_task:
            ipr["input_extra_infos"] = {
                "bot_task": bot_task,
                "need_ratio": bool(need_ratio),
            }
        # _build_hunyuan_chat_prompt mutates in place; it also extracts the
        # first image_url chunk into the top-level "image_url" field so the
        # vision Role can read it directly.
        ipr = _build_hunyuan_chat_prompt(ipr) or ipr
        return ipr

    @staticmethod
    def _extract_cond_image_urls(messages: List[Dict[str, Any]]) -> List[str]:
        """Walk message_list (含历史用户图 + 历史 assistant 生图回流)
        按时间序提取所有 ``image_url.url`` 字符串。返回的顺序就是
        chat-template 渲染 cond image 占位段的顺序，下游 vision/vae
        Role 按同一顺序产出 image_embeds / vae_latents，模型 forward 端
        按 <img> 占位位置 splice。"""
        urls: List[str] = []
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            c = m.get("content")
            if not isinstance(c, list):
                continue
            for chunk in c:
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("type") != "image_url":
                    continue
                url_obj = chunk.get("image_url") or {}
                url = url_obj.get("url") if isinstance(url_obj, dict) else url_obj
                if url:
                    urls.append(str(url))
        return urls

    @staticmethod
    def _vae_token_count_for_size(image_h: int, image_w: int,
                                  vae_factor: int = 16) -> Tuple[int, int]:
        """Compute VAE-encoded (token_h, token_w) for a cond image.

        The vae Role's ``encode_cond_image`` resizes each cond image
        to /16-aligned dims before VAE encode. We mirror that math here
        so the chat template emits the right number of <img> placeholders
        without a roundtrip to the vae Role first.
        """
        h = max(vae_factor, (int(image_h) // vae_factor) * vae_factor)
        w = max(vae_factor, (int(image_w) // vae_factor) * vae_factor)
        return h // vae_factor, w // vae_factor

    def _peek_cond_image_sizes(self, urls: List[str],
                               default_h: int, default_w: int,
                               ) -> List[Tuple[int, int]]:
        """Quickly read each cond image's pixel (h, w) without loading
        the full content into a tensor. Used to size the chat template's
        cond image placeholder runs accurately. Returns ``[(h, w), ...]``.
        Falls back to ``(default_h, default_w)`` on decode failure.
        """
        from PIL import Image
        import base64 as _b64
        import io as _io
        sizes: List[Tuple[int, int]] = []
        for src in urls:
            try:
                if src.startswith("data:"):
                    _, payload = src.split(",", 1)
                    buf = _io.BytesIO(_b64.b64decode(payload))
                    img = Image.open(buf)
                elif src.startswith("file://"):
                    img = Image.open(src[len("file://"):])
                elif src.startswith("http://") or src.startswith("https://"):
                    # Skip remote fetch here — too slow for the size peek.
                    sizes.append((default_h, default_w))
                    continue
                else:
                    img = Image.open(src)
                w, h = img.size
                sizes.append((int(h), int(w)))
            except Exception as e:
                logger.warning(
                    "[entry-hyi3-e2e] _peek_cond_image_sizes failed for %s: %s",
                    src[:80], e,
                )
                sizes.append((default_h, default_w))
        return sizes

    def _resolve_gen_image_size(
        self, height: int, width: int,
    ) -> Tuple[int, int, int, int]:
        """Snap (height, width) onto vae_reso_group and return
        ``(snapped_h, snapped_w, token_h, token_w)``.

        Mirrors what ``_HunyuanPromptEncoder._image_processor.build_gen_image_info``
        does, but without doing chat-template tokenization (LLM Role
        will tokenize internally via parse_request → mode=gen_image).
        """
        try:
            self._prompt_encoder._ensure()
        except Exception as e:
            logger.warning(
                "[entry-hyi3-e2e] _resolve_gen_image_size: "
                "prompt encoder ensure failed (%s); falling back to "
                "request H/W with /16 grid", e,
            )
            return int(height), int(width), int(height) // 16, int(width) // 16
        ip = getattr(self._prompt_encoder, "_image_processor", None)
        if ip is None:
            return int(height), int(width), int(height) // 16, int(width) // 16
        gen_info = ip.build_gen_image_info(
            (height, width), add_guidance_token=False, add_timestep_r_token=False,
        )
        return (
            int(gen_info.image_height), int(gen_info.image_width),
            int(gen_info.token_height), int(gen_info.token_width),
        )

    def _build_generate_input_request(
        self,
        full_messages: List[Dict[str, Any]],
        height: int, width: int,
        cfg_factor: int,
        bot_task: str,
        system_prompt: Optional[str],
        num_inference_steps: int = 50,
        guidance_scale: float = 1.0,
        seed: int = 42,
        cfg_distilled: bool = False,
        cond_image_type: str = "vae_vit",
        max_new_tokens: int = 1,
        need_ratio: bool = False,
        mode: str = "gen_image",
        cot_text: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Build the ``input_request`` payload sent to llm.parse_request.

        Two disjoint param bags, mirroring the HF baseline split:
          * ``sampling_params`` — text sampling only (``max_new_tokens``).
            This is what reaches sglang's text ``SamplingParams`` on the
            AR/CoT ``llm.generate`` hop, which rejects unknown kwargs.
          * ``diffusion_params`` — diffusion-only scalars consumed by
            ``diffusion.generate_image`` (and, on the auto path, by generate's
            ``_on_trigger_token`` ratio-resolution hook).
        Keeping them separate at the source means the text sampling bag
        never carries ``height``/``guidance_scale``/... (no per-model
        blacklist needed). parse_request transports both as JSON strings;
        ``input_extra_infos`` still carries chat-template dispatch hints.
        """
        sampling_params: Dict[str, Any] = {"max_new_tokens": int(max_new_tokens)}
        if temperature is not None:
            sampling_params["temperature"] = float(temperature)
        return {
            "messages": full_messages,
            "raw_text": False,
            "sampling_params": sampling_params,
            "diffusion_params": {
                "height": int(height),
                "width": int(width),
                "num_inference_steps": int(num_inference_steps),
                "guidance_scale": float(guidance_scale),
                "seed": int(seed),
                "cfg_distilled": bool(cfg_distilled),
            },
            "input_extra_infos": {
                # mode + bot_task drive LLM Role's _messages_to_prompt_ids
                # (C3). mode="gen_image" → direct DiT prompt (t2i/ti2i
                # generate). mode="gen_text" + bot_task=think*/recaption →
                # auto-path AR (CoT) prompt; the DiT prompt is rebuilt by
                # generate's ``_on_trigger_token`` hook at the predicted ratio
                # size.
                "mode": mode,
                "bot_task": bot_task,
                "cfg_factor": int(cfg_factor),
                "cond_image_type": cond_image_type,
                # height/width here are duplicated for the chat-template
                # tokenize step (it reads input_extra_infos.height
                # to build gen_image_info). Same value as
                # sampling_params.height; keeping both for clarity.
                "height": int(height),
                "width": int(width),
                "system_prompt": system_prompt,
                # need_ratio asks sample stage_transitions to push the
                # decode through to a ratio token (auto mode only).
                "need_ratio": bool(need_ratio),
                # cot_text: split auto_dit path only — the AR-generated
                # think/recaption span, extracted at entry from the auto_llm
                # phase output and injected here so the DiT prompt conditions
                # on the rewritten caption (HF generate_image cot_text parity).
                # Absent (None) for plain generate / t2i.
                "cot_text": cot_text,
            },
        }

    def _peek_cond_image_count(
        self, full_messages: List[Dict[str, Any]],
    ) -> int:
        """Count image_url chunks in messages — entry pre-computes
        vit_token_lengths = [1024] * count for the diffusion stage's
        cond image splice (vision Role's ViT output always pads to
        1024 tokens/image).
        """
        n = 0
        for m in full_messages or []:
            if not isinstance(m, dict):
                continue
            c = m.get("content")
            if not isinstance(c, list):
                continue
            for chunk in c:
                if isinstance(chunk, dict) and chunk.get("type") == "image_url":
                    n += 1
        return n

    def _resolve_ratio_token_size(
        self, ratio_token_id: int,
    ) -> Optional[Tuple[int, int]]:
        """Map a model-emitted ``<img_ratio_X>`` token id to its (height,
        width) via the shared ``resolve_image_size_from_ratio_token`` helper.
        Returns ``None`` on failure (caller keeps the request default H/W).

        This is the entry-side half of the auto split's cot-rewrite: the
        auto_llm phase ends on a ratio token; entry resolves the size here
        (mirrors what the in-graph ``_attach_gen_image_prompt`` did for the old
        single-graph auto path).
        """
        try:
            self._prompt_encoder._ensure()
            from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import (
                resolve_image_size_from_ratio_token,
            )
            return resolve_image_size_from_ratio_token(
                self._prompt_encoder._tokenizer,
                self._prompt_encoder._image_processor,
                int(ratio_token_id),
            )
        except Exception as e:
            logger.warning(
                "[entry-hyi3-e2e] _resolve_ratio_token_size(%d) failed: %s",
                ratio_token_id, e,
            )
            return None

    def _extract_cot_text(
        self, output_tokens: List[int], cot_bot_task: str,
    ) -> Optional[str]:
        """Entry-side port of HunyuanImage3LlmBackend._extract_cot_text.

        Slice the AR output up to (and including) the first CoT end token
        (``end_of_recaption_token_id`` / ``end_of_think_token_id``), decode it,
        and prepend the ``recaption_token`` / ``think_token`` so the diffusion
        phase can inject it as an assistant CoT message (HF L3347-3358 parity).
        Returns ``None`` (no injection) when the span can't be recovered, so the
        diffusion path degrades to the plain user prompt rather than failing.
        """
        if not cot_bot_task:
            return None
        toks = [int(t) for t in (output_tokens or [])]
        if not toks:
            return None
        try:
            self._prompt_encoder._ensure()
        except Exception as e:
            logger.warning(
                "[entry-hyi3-e2e] _extract_cot_text: prompt encoder ensure "
                "failed: %s", e,
            )
            return None
        tk = self._prompt_encoder._tokenizer
        first_bot_task = cot_bot_task.split("_")[0]
        if "recaption" in cot_bot_task:
            end_id = getattr(tk, "end_of_recaption_token_id", None)
        else:
            end_id = getattr(tk, "end_of_think_token_id", None)
        prefix = (
            getattr(tk, "think_token", "")
            if first_bot_task == "think"
            else getattr(tk, "recaption_token", "")
        )
        cot_ids = toks
        if end_id is not None and int(end_id) in toks:
            cot_ids = toks[: toks.index(int(end_id)) + 1]
        try:
            body = tk.decode(cot_ids)
        except Exception as e:
            logger.warning(
                "[entry-hyi3-e2e] _extract_cot_text decode failed "
                "(cot_bot_task=%s, err=%s); skipping injection", cot_bot_task, e,
            )
            return None
        if not body:
            return None
        return f"{prefix}{body}"

    @staticmethod
    def _wire_serialize(d: Dict[str, Any]) -> Dict[str, Any]:
        """graph_call requires list/dict values to be JSON strings on the wire."""
        return {
            k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
            for k, v in d.items()
        }

    # ── HTTP handler ─────────────────────────────────────────────────

    async def _handle_openai_models(self, _web_req):
        return build_models_response(_OPENAI_MODELS, self._instance_id)

    async def _handle_openai_chat(self, web_req):
        try:
            payload = await web_req.json()
        except Exception as exc:
            return _openai_error(f"invalid JSON body: {exc}")
        log_openai_request(logger, payload, endpoint="/v1/chat/completions")
        model_id = str(payload.get("model") or "")
        model = _OPENAI_MODELS.get(model_id)
        if model is None:
            return _openai_error(
                f"unknown model {model_id!r}; available models: {', '.join(_OPENAI_MODELS)}"
            )
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            return _openai_error("messages must be a non-empty array")

        extra = payload.get("extra_body") or {}
        if not isinstance(extra, dict):
            return _openai_error("extra_body must be an object")
        sampling_params = dict(model.get("sampling_params") or {})
        requested_sampling_params = payload.get(
            "sampling_params", extra.get("sampling_params")
        ) or {}
        if not isinstance(requested_sampling_params, dict):
            return _openai_error("sampling_params must be an object")
        sampling_params.update(requested_sampling_params)
        for source, target in (("max_tokens", "max_new_tokens"),
                               ("max_completion_tokens", "max_new_tokens"),
                               ("temperature", "temperature"),
                               ("top_p", "top_p"), ("stop", "stop")):
            value = payload.get(source, extra.get(source))
            if value is not None:
                sampling_params[target] = value
        metadata = payload.get("metadata") or {}
        if not isinstance(metadata, dict):
            return _openai_error("metadata must be an object")
        diffusion_params = dict(model.get("diffusion_params") or {})
        requested_diffusion_params = payload.get(
            "diffusion_params", extra.get("diffusion_params")
        ) or {}
        if not isinstance(requested_diffusion_params, dict):
            return _openai_error("diffusion_params must be an object")
        diffusion_params.update(requested_diffusion_params)
        session_id = str(
            payload.get("session_id")
            or metadata.get("session_id")
            or f"chatcmpl-{uuid.uuid4().hex}"
        )
        input_params: Dict[str, Any] = {
            "task": str(model.get("dispatch_task") or model["task"]),
            "messages": messages,
            "sampling_params": sampling_params,
            "diffusion_params": diffusion_params,
        }
        for key in ("bot_task", "use_system_prompt", "system_prompt", "infer_align_image_size", "need_ratio"):
            value = payload.get(key, extra.get(key, model.get(key)))
            if value is not None:
                input_params[key] = value
        has_input_image = any(
            isinstance(message, dict)
            and isinstance(message.get("content"), list)
            and any(
                isinstance(part, dict) and part.get("type") == "image_url"
                for part in message["content"]
            )
            for message in messages
        )
        if model_id == "hunyuan-image3-auto" and has_input_image:
            input_params.setdefault("use_system_prompt", "en_unified")
            input_params.setdefault("infer_align_image_size", True)
        logger.info(
            "[hunyuan-internal-request] model=%s input_params=%s",
            model_id,
            json.dumps(input_params, ensure_ascii=False),
        )
        envelope = {
            "name": "send_request",
            "meta": {"session_id": session_id},
            "input_params": input_params,
            "timeout": payload.get("timeout", extra.get("timeout", 600)),
            "_openai": {
                "model": model_id,
                "stream": bool(payload.get("stream", False)),
                "request_id": f"chatcmpl-{uuid.uuid4().hex}",
            },
        }
        return await self._handle_http_request(web_req, request_data=envelope)

    async def _handle_http_request(self, web_req, request_data=None):
        try:
            is_native_request = request_data is None
            request_data = request_data if request_data is not None else await web_req.json()
            if is_native_request:
                log_openai_request(logger, request_data, endpoint="/request")
            meta = request_data.get("meta", {}) or {}
            session_id = meta.get("session_id") or f"e2e-{int(time.time())}"
            user_meta = request_data.get("user_meta", {}) or {}
            client_timeout: Optional[float] = request_data.get("timeout", None)

            ipr = request_data.get("input_params", {}) or {}
            task: str = str(ipr.get("task") or "auto_split").lower()
            if task not in ("understand", "generate", "auto_split"):
                return web.json_response(
                    {"error": f"unknown task {task!r}, expected understand|generate|auto_split"},
                    status=400,
                )

            new_messages = ipr.get("messages") or []
            history = await self._get_history(session_id)
            full_messages = history + list(new_messages)
            if task == "generate" and not _extract_user_text(full_messages, latest_only=True):
                return web.json_response(
                    {"error": "task=generate requires user text in messages"},
                    status=400,
                )

            # Resolve ``use_system_prompt`` enum (HF naming: en_unified /
            # en_recaption / en_think_recaption / en_vanilla / dynamic /
            # None) into the actual prompt text so downstream Roles see
            # only ``system_prompt``. Mirrors HF's
            # ``hunyuan_image_3.system_prompt.get_system_prompt``.
            use_sp = ipr.get("use_system_prompt")
            if use_sp is not None and not ipr.get("system_prompt"):
                try:
                    from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.system_prompt import get_system_prompt
                    resolved = get_system_prompt(
                        str(use_sp),
                        str(ipr.get("bot_task") or "auto"),
                        ipr.get("system_prompt"),
                    )
                    if resolved:
                        ipr["system_prompt"] = resolved
                except Exception as _e:
                    logger.warning(
                        "[entry-hyi3-e2e] use_system_prompt=%r resolve failed: %s",
                        use_sp, _e,
                    )

            # 纯文 T2I 的 think_recaption 幻觉修复：无图且用户没指定 system prompt
            # 时，模型默认会以 "分析所有输入图像" 开头凭空捏造参考图。注入纯 T2I 的
            # en_think_recaption 模板压掉，并追加语言指令保持中文输出。
            if (
                task == "auto_split"
                and "think_recaption" in str(ipr.get("bot_task") or "")
                and not ipr.get("system_prompt")
                and ipr.get("use_system_prompt") is None
                and not self._extract_cond_image_urls(full_messages)
            ):
                from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.system_prompt import get_system_prompt
                resolved = get_system_prompt("en_think_recaption", "think_recaption")
                ipr["system_prompt"] = (
                    resolved.rstrip()
                    + "\n\nRespond in the same language as the user's input."
                )

            openai = request_data.get("_openai")
            if openai:
                model_id = str(openai["model"])
                stream_resp = OpenAIStreamResponse(
                    request_id=str(openai["request_id"]),
                    model=model_id,
                    stream=bool(openai["stream"]),
                    text_frame_kinds=("wait", "finish"),
                    media_fields=("image_path",),
                    media_frame_kinds=("wait", "finish"),
                    media_loader=_png_to_image_url,
                    reasoning_tags=model_id == "hunyuan-image3-auto",
                    emit_ack=True,
                )
            else:
                stream_resp = web.StreamResponse(
                    status=200,
                    headers={"Content-Type": "application/x-ndjson"},
                )
            await stream_resp.prepare(web_req)
            t0 = time.time()

            await stream_resp.write(
                json.dumps({"kind": "ack", "data": {"task": task, "session_id": session_id}},
                           ensure_ascii=False).encode("utf-8") + b"\n"
            )

            # D7 重构：所有 task 都是单次 graph_call，不再 entry 两步派发。
            # auto 模式由 graph 内 inputs_or 自动从 llm.generate 触发流转
            # 到 diffusion.generate_image；entry 只负责拼 input_request 和
            # 收集流式 wait_outputs。
            if task == "understand":
                output_tokens, output_text = await self._dispatch_understand(
                    name="understand",
                    session_id=session_id,
                    full_messages=full_messages,
                    sampling_params=dict(ipr.get("sampling_params") or {}),
                    meta=meta,
                    user_meta=user_meta,
                    client_timeout=client_timeout,
                    web_req=web_req,
                    stream_resp=stream_resp,
                    bot_task=None,
                    need_ratio=False,
                )
                # 仅在 graph_call 成功后提交本轮历史，避免失败请求污染 session，
                # 导致客户端重试时同一条 user message 被重复拼入上下文。
                for message in new_messages:
                    await self._append_history(session_id, message)
                if output_text:
                    await self._append_history(session_id, {
                        "role": "assistant",
                        "content": [{"type": "text", "text": output_text}],
                    })

            elif task == "auto_split":
                # auto_split: 两步派发，对齐 HF generate_image 的两阶段结构。
                #   1) graph_call(name="auto_llm", session=<sid>-llm)：LLM AR
                #      think→recaption→ratio token。命中 ratio token 时 abort，
                #      entry 收 output_tokens + to_diffusion(=ratio token id)。
                #   2) entry 解析 ratio→尺寸 + 提取 cot_text（cot-rewrite 在 entry
                #      侧做，不再在 graph 内联）。
                #   3) graph_call(name="auto_dit", session=<sid>-dit)：重写后的
                #      gen_image prompt 走 diffusion → vae.decode 出图。
                # 两阶段用**不同** session_id：AR 阶段的 recaption KV 与 diffusion
                # 重 prefill 的 recaption KV 不等价，禁止跨阶段复用。
                output_text, image_path = await self._dispatch_auto_split(
                    session_id=session_id,
                    full_messages=full_messages,
                    sampling_params=dict(ipr.get("sampling_params") or {}),
                    diffusion_params=dict(ipr.get("diffusion_params") or {}),
                    meta=meta,
                    user_meta=user_meta,
                    client_timeout=client_timeout,
                    web_req=web_req,
                    stream_resp=stream_resp,
                    bot_task=str(ipr.get("bot_task") or "think_recaption"),
                    need_ratio=bool(ipr.get("need_ratio", True)),
                    system_prompt=ipr.get("system_prompt") or None,
                    infer_align_image_size=bool(ipr.get("infer_align_image_size", False)),
                )
                for message in new_messages:
                    await self._append_history(session_id, message)
                if image_path:
                    chunk = _png_to_image_url(image_path)
                    assistant_msg = {
                        "role": "assistant",
                        "content": ([chunk] if chunk else []) + [
                            {"type": "text", "text": f"[generated image @ {image_path}]"}
                        ],
                    }
                    await self._append_history(session_id, assistant_msg)
                elif output_text:
                    await self._append_history(session_id, {
                        "role": "assistant",
                        "content": [{"type": "text", "text": output_text}],
                    })

            else:  # task == "generate"
                # generate: name="generate" graph_call。graph_generate.py
                # 是 entry 直发独立图，``name="generate"`` 本身就是它的
                # 唯一激活路径，graph 内部不再需要 to_diffusion_from_entry
                # 信号字段。仅走 parse_request → vision/vae.encode
                # → get_embedding → diffusion → vae.decode。
                prompt = _extract_user_text(full_messages, latest_only=True)
                image_path = await self._dispatch_generate(
                    prompt=prompt,
                    ipr=ipr,
                    session_id=session_id,
                    meta=meta,
                    user_meta=user_meta,
                    client_timeout=client_timeout,
                    web_req=web_req,
                    stream_resp=stream_resp,
                    full_messages=full_messages,
                )
                if image_path:
                    # Only commit the turn after the graph actually produced an image.
                    # A graph that becomes idle before DiT/decoder output must remain
                    # retryable and must not duplicate the user's prompt in history.
                    for message in new_messages:
                        await self._append_history(session_id, message)
                    chunk = _png_to_image_url(image_path)
                    assistant_msg = {
                        "role": "assistant",
                        "content": ([chunk] if chunk else []) + [
                            {"type": "text", "text": f"[generated image @ {image_path}]"}
                        ],
                    }
                    await self._append_history(session_id, assistant_msg)
                else:
                    raise RuntimeError("generate graph completed without an image output")

            elapsed_ms = (time.time() - t0) * 1000
            logger.info("[entry-hyi3-e2e] done session=%s task=%s total=%.1fms",
                        session_id, task, elapsed_ms)
            try:
                await stream_resp.write_eof()
            except Exception:
                pass
            return stream_resp

        except (ConnectionResetError, BrokenPipeError, _ClientDisconnected) as exc:
            logger.info("[entry-hyi3-e2e] request stream closed: %s", exc)
            stream_resp = locals().get("stream_resp")
            if stream_resp is not None and stream_resp.prepared:
                return stream_resp
            return web.Response(status=499)
        except Exception as e:
            logger.error(f"[entry-hyi3-e2e] _handle_http_request error: {e}", exc_info=True)
            # 若流式响应已经 prepare，HTTP 头已发出，不能再返回一个新的 JSON
            # Response；否则 aiohttp 会在原异常之上再抛 response 状态错误。
            stream_resp = locals().get("stream_resp")
            if stream_resp is not None and stream_resp.prepared:
                try:
                    await stream_resp.write(
                        json.dumps(
                            {"kind": "error", "data": str(e)}, ensure_ascii=False,
                        ).encode("utf-8") + b"\n"
                    )
                    await stream_resp.write_eof()
                except Exception:
                    pass
                return stream_resp
            return web.json_response({"error": str(e)}, status=500)

    # ── dispatchers ──────────────────────────────────────────────────

    async def _dispatch_understand(
        self,
        *,
        name: str,
        session_id: str,
        full_messages: List[Dict[str, Any]],
        sampling_params: Dict[str, Any],
        meta: Dict,
        user_meta: Dict,
        client_timeout: Optional[float],
        web_req,
        stream_resp,
        bot_task: Optional[str] = None,
        need_ratio: bool = False,
    ) -> Tuple[List[int], str]:
        """Returns (output_tokens, output_text)."""
        sampling_params.setdefault("max_new_tokens", 512)
        ipr_obj = self._build_understand_input_request(
            full_messages, sampling_params,
            bot_task=bot_task, need_ratio=need_ratio,
        )
        input_params = self._wire_serialize({"input_request": ipr_obj})

        accumulated_text: List[str] = []
        last_tokens: List[int] = []
        client_disconnected = False

        async def on_result(ret: GraphCallResult) -> bool:
            nonlocal client_disconnected
            wait_outputs_or = self.memory_manager.get_real_tensor(ret.wait_outputs_or)
            finish_flags_or = self.memory_manager.get_real_tensor(ret.finish_flags_or)
            if wait_outputs_or:
                ot = wait_outputs_or.get("output_text")
                if ot is not None:
                    text_chunk = (
                        "".join(str(t) for t in ot) if isinstance(ot, list) else str(ot)
                    )
                    accumulated_text.append(text_chunk)
                otok = wait_outputs_or.get("output_tokens")
                if otok is not None:
                    if isinstance(otok, list):
                        for t in otok:
                            try:
                                last_tokens.append(int(t))
                            except Exception:
                                pass
                    else:
                        try:
                            last_tokens.append(int(otok))
                        except Exception:
                            pass
                chunk = {"kind": "wait", "task": name, "data": self.all_to_list(wait_outputs_or)}
                if not await _write_stream_chunk(
                    stream_resp,
                    json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n",
                    context=name,
                ):
                    client_disconnected = True
                    return False
            if finish_flags_or:
                chunk = {"kind": "finish", "task": name,
                         "data": self.all_to_list(finish_flags_or)}
                if not await _write_stream_chunk(
                    stream_resp,
                    json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n",
                    context=name,
                ):
                    client_disconnected = True
                    return False
            return True

        async def on_cancel():
            try:
                await stream_resp.write(
                    json.dumps({"kind": "error", "task": name, "data": "cancelled"}).encode("utf-8") + b"\n"
                )
            except Exception:
                pass

        await self.graph_call_with_cancel(
            name, session_id, input_params,
            on_result=on_result,
            meta=meta, user_meta=user_meta,
            timeout=client_timeout,
            transport=web_req.transport,
            on_cancel=on_cancel,
        )

        if client_disconnected:
            raise _ClientDisconnected(f"client disconnected during {name}")
        return last_tokens, "".join(accumulated_text)

    async def _dispatch_auto_split(
        self,
        *,
        session_id: str,
        full_messages: List[Dict[str, Any]],
        sampling_params: Dict[str, Any],
        diffusion_params: Dict[str, Any],
        meta: Dict,
        user_meta: Dict,
        client_timeout: Optional[float],
        web_req,
        stream_resp,
        bot_task: str,
        need_ratio: bool,
        system_prompt: Optional[str] = None,
        infer_align_image_size: bool = False,
    ) -> Tuple[str, Optional[str]]:
        """auto_split：两步派发，对齐 HF generate_image 的两阶段结构。

        Phase 1 — graph_call(name="auto_llm", session=<sid>-llm)：LLM AR
        think→recaption→ratio token。entry 收 output_text/output_tokens +
        to_diffusion(=ratio token id)。

        cot-rewrite（在 entry 侧）：ratio token → 尺寸（_resolve_ratio_token_size），
        output_tokens → cot_text（_extract_cot_text）。

        Phase 2 — graph_call(name="auto_dit", session=<sid>-dit)：用 mode=gen_image
        + cot_text + 解析尺寸重建的 input_request 走 diffusion → vae.decode 出图。

        两阶段用**不同** session_id（<sid>-llm / <sid>-dit），禁止跨阶段 KV 复用。
        返回 (cot_text_or_output_text, image_path)。
        """
        # 尺寸 / cfg_factor 解析与 _dispatch_generate 一致：infer_align_image_size 时
        # 用首张 cond image 原始 H/W 覆盖；snap 到 vae_reso_group；guidance_scale>1
        # 且非 cfg_distilled 时启用 2-row CFG（两阶段共用同一 cfg_factor）。
        height = int(diffusion_params.get("height") or 1024)
        width = int(diffusion_params.get("width") or 1024)
        if infer_align_image_size:
            cond_urls = self._extract_cond_image_urls(full_messages)
            if cond_urls:
                sizes = self._peek_cond_image_sizes(cond_urls, height, width)
                if sizes:
                    height, width = sizes[0]
        snapped_h, snapped_w, _token_h, _token_w = self._resolve_gen_image_size(
            height, width,
        )
        gs_value = diffusion_params.get("guidance_scale")
        gs = float(gs_value if gs_value is not None else 2.5)
        cfg_distilled = bool(diffusion_params.get("cfg_distilled") or False)
        cfg_factor = 2 if (gs > 1.0 and not cfg_distilled) else 1

        # ── Phase 1: LLM / CoT (auto_llm) ────────────────────────────────
        llm_input_request = self._build_generate_input_request(
            full_messages=full_messages,
            height=snapped_h, width=snapped_w,
            cfg_factor=cfg_factor,
            bot_task=bot_task,
            system_prompt=system_prompt,
            num_inference_steps=int(diffusion_params.get("num_inference_steps") or 50),
            guidance_scale=gs,
            seed=int(diffusion_params.get("seed") if diffusion_params.get("seed") is not None else 42),
            cfg_distilled=cfg_distilled,
            max_new_tokens=int(sampling_params.get("max_new_tokens") or 2048),
            need_ratio=need_ratio,
            mode="gen_text",
            temperature=sampling_params.get("temperature"),
        )
        llm_session = f"{session_id}-llm"
        llm_params = self._wire_serialize({"input_request": llm_input_request})

        accumulated_text: List[str] = []
        cot_tokens: List[int] = []
        llm_client_disconnected = False

        async def on_llm_result(ret: GraphCallResult) -> bool:
            nonlocal llm_client_disconnected
            wait_outputs_or = self.memory_manager.get_real_tensor(ret.wait_outputs_or)
            finish_flags_or = self.memory_manager.get_real_tensor(ret.finish_flags_or)
            payload = wait_outputs_or or finish_flags_or
            if not payload or not isinstance(payload, dict):
                return True
            chunk_data: Dict[str, Any] = {}
            ot = payload.get("output_text")
            if ot is not None:
                text_chunk = ("".join(str(t) for t in ot) if isinstance(ot, list) else str(ot))
                if text_chunk:
                    accumulated_text.append(text_chunk)
                    chunk_data["output_text"] = text_chunk
                    # directive: 逐帧 AR 文本调试日志——ti2i / t2i_distill 的 cot
                    # 阶段每个 token 都会触发一次，量很大会拖慢整体速度，默认降级
                    # 为 debug（不打印）；需要核对 output_text 是否逐帧拼全时，
                    # 临时把日志级别调到 DEBUG 即可看到。
                    logger.debug(
                        "[entry-hyi3-e2e] auto_llm recv text chunk session=%s "
                        "step=%s chunk=%r accum_chars=%d",
                        llm_session, payload.get("step"), text_chunk,
                        sum(len(t) for t in accumulated_text),
                    )
            otok = payload.get("output_tokens")
            if otok is not None:
                if isinstance(otok, list):
                    for t in otok:
                        try:
                            cot_tokens.append(int(t))
                        except Exception:
                            pass
                else:
                    try:
                        cot_tokens.append(int(otok))
                    except Exception:
                        pass
            # ratio token 不再从帧字段读取：graph_auto_llm.py 的 wait_outputs 不含
            # to_diffusion（它只在末尾 trigger 命中帧出现一次，放进 per-frame AND 的
            # wait-join 会压垮流式输出，见该图注释），故 wait_outputs_or 里永远没有
            # 这个字段。改在下方 cot-rewrite 处统一用 cot_tokens[-1] 取命中的 ratio
            # token（后端 abort 时已把它 append 进 output_tokens 末尾，精度等价）。
            if chunk_data:
                chunk_kind = "wait" if wait_outputs_or else "finish"
                if not await _write_stream_chunk(
                    stream_resp,
                    json.dumps({"kind": chunk_kind, "task": "auto_split", "phase": "llm",
                                "data": chunk_data}, ensure_ascii=False).encode("utf-8") + b"\n",
                    context="auto_split/llm",
                ):
                    llm_client_disconnected = True
                    return False
            return True

        async def on_cancel_llm():
            try:
                await stream_resp.write(
                    json.dumps({"kind": "error", "task": "auto_split", "phase": "llm",
                                "data": "cancelled"}).encode("utf-8") + b"\n"
                )
            except Exception:
                pass

        await self.graph_call_with_cancel(
            "auto_llm", llm_session, llm_params,
            on_result=on_llm_result,
            meta=meta, user_meta=user_meta,
            timeout=client_timeout,
            transport=web_req.transport,
            on_cancel=on_cancel_llm,
        )

        if llm_client_disconnected:
            raise _ClientDisconnected("client disconnected during auto_split/llm")

        # ── cot-rewrite (entry side) ─────────────────────────────────────
        # ratio token：取 output_tokens 末尾（后端在 trigger token 上 abort 时已把
        # 命中的 ratio token append 进 output_tokens，cot_tokens[-1] 即为它）。
        ratio_token = cot_tokens[-1] if cot_tokens else None
        if ratio_token is None:
            # 纯理解（无 ratio token）：没有生图，返回文本。
            logger.info(
                "[entry-hyi3-e2e] auto_split: no ratio token from auto_llm "
                "(session=%s); returning text-only", llm_session,
            )
            return "".join(accumulated_text), None

        hw = self._resolve_ratio_token_size(ratio_token)
        if hw is not None:
            dit_h, dit_w = hw
        else:
            dit_h, dit_w = snapped_h, snapped_w
        cot_text = self._extract_cot_text(cot_tokens, bot_task)
        logger.info(
            "[entry-hyi3-e2e] auto_split cot-rewrite: ratio_token=%s → (h=%s,w=%s) "
            "cot_chars=%d", ratio_token, dit_h, dit_w, len(cot_text or ""),
        )

        # ── Phase 2: diffusion (auto_dit) ────────────────────────────────
        dit_input_request = self._build_generate_input_request(
            full_messages=full_messages,
            height=dit_h, width=dit_w,
            cfg_factor=cfg_factor,
            bot_task="image",            # CoT 已生成，DiT prompt 用 image 任务
            system_prompt=system_prompt,
            num_inference_steps=int(diffusion_params.get("num_inference_steps") or 50),
            guidance_scale=gs,
            seed=int(diffusion_params.get("seed") if diffusion_params.get("seed") is not None else 42),
            cfg_distilled=cfg_distilled,
            max_new_tokens=16,           # 直发 diffusion：prefix_matching 末帧带
                                         # only_prefill（非 need_decode），generate
                                         # 走纯 prefill 分支不做 AR decode。
                                         # 但是为了触发diffusion generate 设置一个 >1 的随便数值
            mode="gen_image",
            cot_text=cot_text,
        )
        dit_session = f"{session_id}-dit"
        dit_params = self._wire_serialize({"input_request": dit_input_request})

        image_path: Optional[str] = None
        dit_client_disconnected = False

        async def on_dit_result(ret: GraphCallResult) -> bool:
            nonlocal image_path, dit_client_disconnected
            wait_outputs_or = self.memory_manager.get_real_tensor(ret.wait_outputs_or)
            finish_flags_or = self.memory_manager.get_real_tensor(ret.finish_flags_or)
            payload = wait_outputs_or or finish_flags_or
            if not payload or not isinstance(payload, dict):
                return True
            chunk_data: Dict[str, Any] = {}
            summary_str = payload.get("latents_summary")
            if summary_str:
                try:
                    chunk_data["latents_summary"] = json.loads(summary_str)
                except Exception:
                    chunk_data["latents_summary"] = str(summary_str)
            ip_ = payload.get("image_b64")
            if ip_:
                image_path = str(ip_)
                chunk_data["image_path"] = image_path
            if chunk_data:
                chunk_kind = "wait" if wait_outputs_or else "finish"
                if not await _write_stream_chunk(
                    stream_resp,
                    json.dumps({"kind": chunk_kind, "task": "auto_split", "phase": "dit",
                                "data": chunk_data}, ensure_ascii=False).encode("utf-8") + b"\n",
                    context="auto_split/dit",
                ):
                    dit_client_disconnected = True
                    return False
            return True

        async def on_cancel_dit():
            try:
                await stream_resp.write(
                    json.dumps({"kind": "error", "task": "auto_split", "phase": "dit",
                                "data": "cancelled"}).encode("utf-8") + b"\n"
                )
            except Exception:
                pass

        await self.graph_call_with_cancel(
            "auto_dit", dit_session, dit_params,
            on_result=on_dit_result,
            meta=meta, user_meta=user_meta,
            timeout=client_timeout,
            transport=web_req.transport,
            on_cancel=on_cancel_dit,
        )
        if dit_client_disconnected:
            raise _ClientDisconnected("client disconnected during auto_split/dit")
        return "".join(accumulated_text), image_path

    async def _dispatch_generate(
        self,
        *,
        prompt: str,
        ipr: Dict[str, Any],
        session_id: str,
        meta: Dict,
        user_meta: Dict,
        client_timeout: Optional[float],
        web_req,
        stream_resp,
        full_messages: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[str]:
        """Returns image_path on success, None otherwise.

        C5/C6 重构后：entry 不再本地 tokenize prompt。直接发原始
        ``input_request`` (含 messages + input_extra_infos.mode=gen_image)
        到 llm.parse_request；SglangBackend._messages_to_prompt_ids 内部
        派发到 Hunyuan chat-template gen_image 分支 (C2/C3)，跑出
        input_ids + text_emb 后通过 graph 自动流到 diffusion.generate_image。

        entry 端只负责：
          1. 把 H/W snap 到 vae_reso_group (token_h/w 必须与 LLM 端 chat
             template gen_image_info 一致，否则 latent 占位段对不齐)
          2. 数 cond image 数（每张图 1024 ViT tokens）
          3. 拼 input_extra_infos
        """
        # Per-request schema (G6): diffusion-only scalars live under
        # ``diffusion_params`` (height/width/steps/gs/seed/cfg_distilled),
        # disjoint from the text ``sampling_params`` bag — mirroring
        # parse_request's split. generate forces max_new_tokens=1, so the
        # text sampling bag isn't read here.
        dp = dict(ipr.get("diffusion_params") or {})
        height = int(dp.get("height") or 1024)
        width = int(dp.get("width") or 1024)
        steps = int(dp.get("num_inference_steps") or 50)
        gs_value = dp.get("guidance_scale")
        gs = float(gs_value if gs_value is not None else 2.5)
        seed_value = dp.get("seed")
        seed = int(seed_value if seed_value is not None else 42)
        cfg_distilled = bool(dp.get("cfg_distilled") or False)
        system_prompt = ipr.get("system_prompt") or None
        bot_task = str(ipr.get("bot_task", "image"))

        cfg_factor = 2 if (gs > 1.0 and not cfg_distilled) else 1

        # Snap H/W to vae_reso_group so chat-template's gen_image_info
        # uses canonical resolutions (matches what model expects).
        snapped_h, snapped_w, _token_h, _token_w = self._resolve_gen_image_size(
            height, width,
        )

        # Build the unified input_request — sampling_params carries
        # height/width/steps/gs/seed/cfg_distilled (F3); diffusion reads
        # them off the frame's input_params during parse_request 透传.
        input_request = self._build_generate_input_request(
            full_messages=full_messages or [],
            height=snapped_h, width=snapped_w,
            cfg_factor=cfg_factor,
            bot_task=bot_task,
            system_prompt=system_prompt,
            num_inference_steps=steps,
            guidance_scale=gs,
            seed=seed,
            cfg_distilled=cfg_distilled,
            max_new_tokens=1,  # forced-generate doesn't need text decode
        )

        # graph_call payload only carries input_request. All numerical
        # params (H/W, steps, seed, ...) ride inside
        # input_request.sampling_params; parse_request transports them
        # to diffusion automatically. graph_generate.py uses the
        # graph_call name itself as the activation signal — no separate
        # to_diffusion_from_entry field is needed.
        built = {
            "input_request": input_request,
        }
        input_params = self._wire_serialize(built)

        image_path: Optional[str] = None
        client_disconnected = False

        async def on_result(ret: GraphCallResult) -> bool:
            nonlocal image_path, client_disconnected
            wait_outputs_or = self.memory_manager.get_real_tensor(ret.wait_outputs_or)
            finish_flags_or = self.memory_manager.get_real_tensor(ret.finish_flags_or)
            payload = wait_outputs_or or finish_flags_or
            if payload and isinstance(payload, dict):
                chunk_data: Dict[str, Any] = {}
                summary_str = payload.get("latents_summary")
                if summary_str:
                    try:
                        chunk_data["latents_summary"] = json.loads(summary_str)
                    except Exception:
                        chunk_data["latents_summary"] = str(summary_str)
                ip = payload.get("image_b64")
                if ip:
                    image_path = str(ip)
                    chunk_data["image_path"] = image_path
                if chunk_data:
                    chunk_kind = "wait" if wait_outputs_or else "finish"
                    if not await _write_stream_chunk(
                        stream_resp,
                        json.dumps({"kind": chunk_kind, "task": "generate", "data": chunk_data},
                                   ensure_ascii=False).encode("utf-8") + b"\n",
                        context="generate",
                    ):
                        client_disconnected = True
                        return False
            return True

        async def on_cancel():
            try:
                await stream_resp.write(
                    json.dumps({"kind": "error", "task": "generate", "data": "cancelled"}).encode("utf-8") + b"\n"
                )
            except Exception:
                pass

        await self.graph_call_with_cancel(
            "generate", session_id, input_params,
            on_result=on_result,
            meta=meta, user_meta=user_meta,
            timeout=client_timeout,
            transport=web_req.transport,
            on_cancel=on_cancel,
        )
        if client_disconnected:
            raise _ClientDisconnected("client disconnected during generate")
        return image_path
