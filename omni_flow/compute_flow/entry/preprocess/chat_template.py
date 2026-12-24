"""SGLang template detection and OmniFlow media descriptor preservation."""


def detect_jinja_template_content_format(chat_template):
    from omni_flow.compute_flow.llm.backends.sglang.runtime import select_bundled_sglang_path

    select_bundled_sglang_path()
    from sglang.srt.parser.jinja_template_utils import detect_jinja_template_content_format as detect

    return detect(chat_template)


def process_messages(messages, content_format):
    """Normalize template content and preserve complete media descriptors."""
    if content_format not in {"openai", "string"}:
        raise ValueError(f"Invalid content format: {content_format}")
    processed = []
    media = {"image": [], "video": [], "audio": []}
    media_types = {"image_url": "image", "input_image": "image",
                   "video_url": "video", "audio_url": "audio"}
    for message in messages:
        result = {key: value for key, value in message.items() if value is not None}
        content = message.get("content")
        if not isinstance(content, list):
            result["content"] = content if content is not None else ""
            processed.append(result)
            continue
        parts, texts = [], []
        for chunk in content:
            if not isinstance(chunk, dict):
                continue
            kind = chunk.get("type")
            if kind in {"text", "input_text"}:
                texts.append(chunk["text"])
                parts.append({"type": "text", "text": chunk["text"]})
            elif content_format == "openai" and kind in media_types:
                modality = media_types[kind]
                field = "image_url" if kind == "input_image" else kind
                descriptor = chunk[field]
                url = descriptor.get("url") if isinstance(descriptor, dict) else descriptor
                if not isinstance(url, str) or not url:
                    raise ValueError(f"{field} requires a nonempty url")
                media[modality].append(descriptor)
                parts.append({"type": modality})
            elif content_format == "openai" and kind == "tool_reference":
                parts.append(dict(chunk))
        result["content"] = parts if content_format == "openai" else " ".join(texts)
        processed.append(result)
    return processed, media["image"], media["video"], media["audio"]
