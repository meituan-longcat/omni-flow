"""LlamaMoE-ASR sglang backend role.

继承 ``omni_flow.compute_flow.llm.sglang_backend.SglangBackend``, 仅覆写与 ASR
场景相关的少量行为, 其余完全复用基类。

ASR vs LongcatNext 的差异
-------------------------
- ASR 模型词表里的 audio placeholder token id 是 ``<audio>=134`` /
  ``</audio>=135``, **不是 tokenizer 内置的 audio_token_id**,
  HF config 也无 ``audio_token_id`` 字段。因此覆写
  ``_resolve_modality_token_ids``, 直接从 ``backend_params`` 读特殊 token id。
- ASR 请求通常无 chat template (输入只有音频), 当 request 缺少 messages 时
  ``_messages_to_prompt_ids`` 返回空 list, 让 ``parse_request`` 走纯 audio frame
  路径; 否则委托基类 (复用 chat_template)。
- 推理 stop token 默认为 ``</s>=2`` (T_EOS), 与 mllm-infer-asr eval 脚本一致。
- NPU 特有的 ``attention_backend`` 切换、CUDA graph 关闭等在 yaml 里配置, 这里
  不再做额外处理。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.utils import logging

logger = logging.getLogger(__name__)


# 与 mllm-infer-asr / 训练保持一致
T_AUDIO_START_DEFAULT = 134   # <audio>
T_AUDIO_END_DEFAULT = 135     # </audio>
T_EOS_DEFAULT = 2             # </s>，ASR decode 终止信号


class LlamaMoEAsrSglangBackend(SglangBackend):
    """ASR 专用 sglang 后端 (基类 + audio modality 解析覆写)。"""

    # ── modality placeholder token id 集合 ─────────────────────────────────
    # ASR 没有 image / video, 仅声明 audio。基类按 token id 集合识别每个 run 的
    # modality (run 内所有 token 都属于该集合 → 归为该模态)。我们用
    # ``<audio_start>=134`` / ``<audio_end>=135`` 作为 audio run 的 placeholder。
    _MODALITY_TOKEN_KEYS = {
        "image": (),
        "video": (),
        "audio": ("audio_token_id", "audio_token_index"),
    }

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        backend_params = (config or {}).get("backend_params", {})
        # 这几个 ASR 专用 token id 只在本包装层 / audio_encoder 里使用,
        # **不是** sglang ``ServerArgs`` 的合法参数。必须用 ``pop`` 取走,
        # 否则它们会残留 in-place dict 里, 经基类 ``SglangBackend.__init__``
        # → ``build_server_args_from_backend_params`` → ``dict_to_cli_args``
        # 被原样透传成 ``--audio-start-token-id 134`` 等 CLI 参数, sglang
        # argparse 报 ``unrecognized arguments`` 直接退出 (exit 2)。
        # (基类只 pop request_cache_config / emit_recompute_frame /
        #  trigger_token_map, 不会替子类清理 ASR 专用 key。)
        self._asr_audio_start_id = int(
            backend_params.pop("audio_start_token_id", T_AUDIO_START_DEFAULT)
        )
        self._asr_audio_end_id = int(
            backend_params.pop("audio_end_token_id", T_AUDIO_END_DEFAULT)
        )
        self._asr_eos_id = int(
            backend_params.pop("eos_token_id", T_EOS_DEFAULT)
        )

        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

        logger.info(
            f"[LlamaMoEAsrSglangBackend] audio_start={self._asr_audio_start_id} "
            f"audio_end={self._asr_audio_end_id} eos={self._asr_eos_id} "
            f"mm_kv_cache_enabled={getattr(self, '_mm_kv_cache_enabled', None)}"
        )

    # ----------------------------------------------------------------------
    # 修复: ASR 不依赖 HF tokenizer 的 audio_token_id 字段, 我们直接给定
    # ----------------------------------------------------------------------
    def _resolve_modality_token_ids(self) -> Dict[str, set]:
        """audio modality 的 placeholder token id 集合。

        只包含 ``<audio_start>`` (134) —— 它是真正的 placeholder token,
        parse_request 检测到该 id 即把对应区段识别为 audio modality 并打成
        audio frame。

        ``<audio_end>`` (135) **不**放入集合: 框架要求非文本 run 内所有 token
        是同一个占位符 id (如 ``<img><img><img>``), 而 ASR 用 start/end 包裹
        对, 两个 id 同时出现会触发 "mixed placeholder token ids" 校验失败。
        audio_encoder 的 ``_build_full_audio_emb`` 已把完整序列
        ``[T_USER | prompt | <audio> | audio_embs | </audio> | T_ASSISTANT]``
        拼好返回, 框架用 ``emb.shape[0]`` 决定 extend_len, prompt_ids 中的
        placeholder 只是触发 audio frame 路径的标记。
        """
        result = super()._resolve_modality_token_ids()
        audio_ids = result.get("audio", set()) or set()
        audio_ids = set(int(x) for x in audio_ids)
        audio_ids.add(int(self._asr_audio_start_id))
        result["audio"] = audio_ids
        # ASR 用不到 image / video, 强制空集
        result["image"] = set()
        result["video"] = set()
        return result

    # ----------------------------------------------------------------------
    # ASR 请求可能直接传 audio 而无 messages, 或经 OpenAI messages 格式传入纯
    # 音频 content (无文本)。ASR 的 PhoneticBPETokenizer 没有 chat_template,
    # 无法走 apply_chat_template 路径, 需要在这两种情况下直接返回 audio 占位
    # token, 让 parse_request 走纯 audio frame 路径。
    # ----------------------------------------------------------------------
    def _messages_to_prompt_ids(
        self,
        messages: List[Dict[str, Any]],
        tokenizer,
        raw_text: bool = False,
        request: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        """纯 audio 请求时返回 [audio_start], 否则委托基类。

        两种纯 audio 场景:
        1. 请求体无 messages, 直接带 ``audio`` / ``audio_url`` 字段
        2. messages 中的 content 仅含 audio_url (无文本), 经
           ``_process_messages_via_sglang`` 抽取后 processed_messages 里
           没有有效文本——此时 ASR tokenizer 无 chat_template, 走基类会报错

        返回单个 ``[audio_start]`` 占位 token: 框架要求非文本 run 内所有 token
        是同一个 id, 不能用 ``[audio_start, audio_end]`` 对。audio_encoder 的
        ``_build_full_audio_emb`` 已把完整序列
        ``[T_USER | prompt | <audio> | audio_embs | </audio> | T_ASSISTANT]``
        拼好返回, 框架用 ``emb.shape[0]`` 决定 extend_len。
        """
        # 场景 1: 无 messages, 直接带 audio 字段
        if not messages and request is not None and (
            request.get("audio") or request.get("audio_url")
        ):
            return [int(self._asr_audio_start_id)]

        # 场景 2: 原始 messages 仅含 audio content (无文本), 跳过 chat_template。
        # 注意: 此时 messages 参数是 _process_messages_via_sglang 处理后的结果,
        # audio_url 可能已被抽取 / 替换为占位文本, 所以要检查 request 里的原始 messages。
        if request is not None:
            orig_messages = request.get("messages")
            if orig_messages and self._messages_audio_only(orig_messages):
                return [int(self._asr_audio_start_id)]

        # 场景 3: processed messages 无任何文本 (audio 已被抽走, 残留空 content)
        if self._messages_no_text(messages):
            return [int(self._asr_audio_start_id)]

        return super()._messages_to_prompt_ids(
            messages, tokenizer, raw_text=raw_text, request=request
        )

    @staticmethod
    def _messages_audio_only(messages: List[Dict[str, Any]]) -> bool:
        """判断 messages 是否仅含音频 content (无任何文本)。

        遍历所有 message 的 content, 如果存在非空文本则返回 False;
        如果存在 audio 类型的 chunk 且无文本则返回 True。
        """
        has_audio = False
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str):
                if content.strip():
                    return False
            elif isinstance(content, list):
                for chunk in content:
                    if not isinstance(chunk, dict):
                        continue
                    chunk_type = chunk.get("type", "")
                    if chunk_type == "text" and chunk.get("text", "").strip():
                        return False
                    if chunk_type in ("audio_url", "input_audio", "audio"):
                        has_audio = True
        return has_audio

    @staticmethod
    def _messages_no_text(messages: List[Dict[str, Any]]) -> bool:
        """判断 messages 是否完全没有文本内容 (content 为空或仅含非文本 chunk)。"""
        if not messages:
            return True
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str):
                if content.strip():
                    return False
            elif isinstance(content, list):
                for chunk in content:
                    if not isinstance(chunk, dict):
                        continue
                    if chunk.get("type", "") == "text" and chunk.get("text", "").strip():
                        return False
        return True
