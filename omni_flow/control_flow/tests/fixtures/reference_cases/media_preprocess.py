"""Offline oracle of the removed Python Entry media preprocessing contract.

Never imported by the production Entry. Real MM/owner tests use native providers.
"""
from __future__ import annotations

import json
from collections.abc import Mapping

_MEDIA_FIELDS = {"image_url", "audio_url", "video_url"}


def prepare_request_media(host, meta, inputs):
    from omni_flow.utils.native_runtime.calls import run
    return run(prepare_request_media_steps(host, meta, inputs))


def prepare_request_media_steps(host, meta, inputs):
    raw = inputs.get("input_request")
    if raw is None:
        return inputs
    request = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(request, Mapping) or not isinstance(request.get("messages"), list):
        return inputs
    pending, encoded = [], []
    has_media = False

    def descriptor(value, outer_id=None):
        nonlocal has_media
        result = dict(value) if isinstance(value, Mapping) else {"url": value}
        url = result.get("url")
        if not isinstance(url, str) or not url:
            raise ValueError("media descriptor requires a nonempty url")
        has_media = True
        identity = result.get("id", outer_id)
        if identity is None:
            from omni_flow.data_flow.client.media import MediaBlobRef, is_media_uri
            if is_media_uri(url):
                identity = MediaBlobRef.from_uri(url).media_id
            else:
                pending.append(result)
        if identity is not None:
            if (not isinstance(identity, str) or not identity
                    or len(identity.encode("utf-8")) > 1024
                    or any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in identity)):
                raise ValueError("media id must be a nonempty string of at most 1024 bytes without control characters")
            result["id"] = identity
        if url.startswith("data:"):
            comma = url.find(",")
            header = url[5:comma].lower() if comma >= 0 else ""
            if not header.endswith(";base64") or header.split("/", 1)[0] not in {"image", "audio", "video"}:
                raise ValueError("media data URI requires base64 image/audio/video content")
            encoded.append(result)
        return result

    messages = []
    for message in request["messages"]:
        if not isinstance(message, Mapping) or not isinstance(message.get("content"), list):
            messages.append(message)
            continue
        content = []
        for original in message["content"]:
            if not isinstance(original, Mapping):
                content.append(original)
                continue
            item = dict(original)
            field = item.get("type")
            if field in _MEDIA_FIELDS:
                item[field] = descriptor(item.get(field), item.get("id"))
            elif field == "input_audio" and isinstance(item.get(field), Mapping):
                audio = item[field]
                data, fmt = audio.get("data"), audio.get("format")
                if not isinstance(data, str) or not isinstance(fmt, str) or not fmt:
                    raise ValueError("input_audio requires base64 data and format")
                item = {**item, "type": "audio_url", "audio_url": descriptor(
                    {"url": f"data:audio/{fmt};base64,{data}"}, audio.get("id", item.get("id")))}
                item.pop("input_audio", None)
            content.append(item)
        messages.append({**message, "content": content})
    if not has_media:
        return inputs
    timeline = getattr(host, "_timeline", None)
    def mark(name):
        if timeline is not None:
            timeline.mark(name)
    if pending:
        from omni_flow.control_flow import native
        mark("parse_request_media_identity_begin")
        try:
            identities = native().request_media_ids([item["url"] for item in pending])
        finally:
            mark("parse_request_media_identity_end")
        for item, identity in zip(pending, identities, strict=True):
            item["id"] = identity
    if encoded:
        from omni_flow.utils.native_runtime.calls import adapter_call
        from omni_flow.control_flow.sdk.protocol import RequestKey
        mark("parse_request_media_publish_begin")
        try:
            published = yield adapter_call(host, "stage_media_inputs",
                RequestKey(meta.session_id, meta.gc_id), encoded)
        finally:
            mark("parse_request_media_publish_end")
        for original, value in zip(encoded, published, strict=True):
            original.update(value)
    return {**inputs, "input_request": {**request, "messages": messages}}
