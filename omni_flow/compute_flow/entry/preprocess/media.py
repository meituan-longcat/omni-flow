"""Business descriptor extraction only; Entry media staging is native Rust."""
from collections.abc import Mapping


def extracted_media_descriptors(messages, field):
    """Preserve the complete descriptor when the tokenizer extracts a URL."""
    return [item[field] for message in messages if isinstance(message, Mapping)
            and isinstance(message.get("content"), list)
            for item in message["content"] if isinstance(item, Mapping)
            and item.get("type") == field and field in item]
