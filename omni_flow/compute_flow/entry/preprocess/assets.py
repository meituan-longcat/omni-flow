"""Immutable tokenizer and modality assets exported at startup; no request execution."""
from functools import lru_cache
from typing import Dict
from omni_flow.utils import logging
logger = logging.getLogger(__name__)

@lru_cache(maxsize=128)
def _template_content_format(chat_template: str) -> str:
    # Cache successful analysis by immutable template content, never by model
    # identity or request. Exceptions are deliberately not cached.
    from .chat_template import detect_jinja_template_content_format
    return detect_jinja_template_content_format(chat_template)


def _detect_template_content_format(tokenizer, tools=None) -> str:
    """分析共享 Jinja template 的 content 格式。

    没有 jinja chat_template 时（如 HunyuanImage-3），fallback 成 "openai"
    而不是 "string"——后者在 process_content_for_template_format 里会
    **忽略 image/audio chunks**（jinja_template_utils.py:220-222），导致
    image_data 提取不出来；后续 _split_prompt_ids_into_runs 看到 prompt 里
    有 <img> placeholder 但 image_data 为空，会抛
    "image placeholder run but image_data exhausted"。

    "openai" 分支总是从 content list 里收集 image_url/video_url/audio_url
    到对应 *_data 列表，且对纯文本场景无副作用。
    """
    chat_template = getattr(tokenizer, "chat_template", None)
    if isinstance(chat_template, dict):
        chat_template = chat_template.get("tool_use" if tools is not None and "tool_use" in chat_template else "default")
    if not chat_template:
        return "openai"
    try:
        return _template_content_format(chat_template)
    except Exception as _e:
        logger.warning(f"[preprocess] detect content format failed: {_e}")
        return "openai"


class RequestAssets:
    _MODALITY_TOKEN_KEYS = {
        "image": ("image_token_id", "im_token_id", "image_token_index"),
        "video": ("video_token_id", "video_token_index"),
        "audio": ("audio_token_id", "audio_token_index"),
    }

    _require_max_new_tokens = True

    _COMPOSITE_MODALITIES = set()

    def _get_tokenizer(self):
        from .tokenizer import request_tokenizer
        source = getattr(self, "tokenizer", None)
        return request_tokenizer(self, source) if source is not None else None

    def _get_request_model_options(self):
        return self.request_model_options

    def _get_request_hf_config(self):
        return self.request_hf_config

    def _resolve_token_id_by_name(self, tokenizer, attr: str):
        """最后兜底：把字面 token 名解析成 token id。默认返回 ``None``。

        ``_MODALITY_TOKEN_KEYS`` 里大多是 tokenizer/model_config 属性名（如
        ``image_token_id``）。少数 tokenizer 没有这类属性、只能通过字面 token
        名查（如 longcat_next 的 ``<longcat_img_pad>`` / ``<longcat_audio_pad>``）
        —— 这类子类 override 此 hook 返回 ``tokenizer.convert_tokens_to_ids(attr)``。
        默认不做名→id 转换，避免把普通属性名误当 token 名解析出无意义 id。
        """
        return None

    def _resolve_modality_token_ids(self) -> Dict[str, set]:
        """收集 image / video / audio 的 placeholder token id 集合。

        查找顺序：tokenizer 上的属性 → model_config 字段 →
        ``_resolve_token_id_by_name`` hook（默认 no-op；字面 token 名子类用）。
        允许 single int 或 list。未找到时该模态返回空集（纯文本模型本来就不需要
        image_token_id 等属性）。

        约束：本方法不校验"集合是否应该非空"。真正的 fail-fast 在
        ``_split_prompt_ids_into_runs``：image_data 非空但本集合为空（或漏配）
        时，prompt_ids 切不出 image-placeholder run，末尾的
        ``image_data has N items but prompt_ids only contains 0 image
        placeholder run(s)`` 会直接 raise——不做"静默把 image 当 text 处理"
        的兜底。
        """
        tokenizer = self._get_tokenizer()
        model_config = getattr(self, "model_config", {}) or {}

        result: Dict[str, set] = {}
        for modality, attr_names in self._MODALITY_TOKEN_KEYS.items():
            ids: set = set()
            for attr in attr_names:
                v = getattr(tokenizer, attr, None) if tokenizer is not None else None
                if v is None:
                    v = model_config.get(attr)
                if v is None:
                    v = self._resolve_token_id_by_name(tokenizer, attr)
                if v is None:
                    continue
                if isinstance(v, (list, tuple, set)):
                    ids.update(int(x) for x in v if x is not None)
                else:
                    ids.add(int(v))
            result[modality] = ids
        return result
