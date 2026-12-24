"""V1 Gradio client for Omni Flow's graph-NDJSON MiniCPM-o endpoint."""

from __future__ import annotations

import argparse
import base64
import io
import json
import uuid
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from omni_flow.utils.client.sync_http import open_response
from omni_flow.utils.client.openai import graph_envelope_to_chat, iter_native_frames
import soundfile as sf
from PIL import Image


def image_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def audio_url(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        raw = Path(value).read_bytes()
    else:
        sample_rate, audio = value
        buffer = io.BytesIO()
        sf.write(buffer, np.asarray(audio), int(sample_rate), format="WAV")
        raw = buffer.getvalue()
    return "data:audio/wav;base64," + base64.b64encode(raw).decode()


def request_once(endpoint: str, text: str, image: Any, audio: Any, reference: Any, speech: bool):
    messages = []
    reference_data = audio_url(reference)
    if reference_data:
        messages.append(
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "模仿音频样本的音色，用自然的方式认真回复用户。"},
                    {"type": "audio_url", "audio_url": {"url": reference_data}},
                ],
            }
        )
    content = []
    if image is not None:
        content.append({"type": "image_url", "image_url": {"url": image_url(image)}})
    audio_data = audio_url(audio)
    if audio_data:
        content.append({"type": "audio_url", "audio_url": {"url": audio_data}})
    content.append({"type": "text", "text": text})
    messages.append({"role": "user", "content": content})
    body = {
        "name": "send_request",
        "meta": {"session_id": f"gradio-{uuid.uuid4().hex}"},
        "input_params": {
            "input_request": {
                "messages": messages,
                "modalities": ["text", "audio"] if speech else ["text"],
                "sampling_params": {"max_new_tokens": 512, "temperature": 0.0},
            }
        },
    }
    text_parts: list[str] = []
    pcm_parts: list[np.ndarray] = []
    sample_rate = 24000
    with open_response(endpoint, graph_envelope_to_chat(body, endpoint), timeout=3600) as response:
        for line in iter_native_frames(response):
            if not line:
                continue
            record = json.loads(line)
            if record.get("kind") != "wait":
                continue
            data = record.get("data") or {}
            if data.get("output_text"):
                text_parts.append(str(data["output_text"]))
            decoder_audio = data.get("audio") or {}
            if decoder_audio.get("data"):
                if decoder_audio.get("format") != "pcm_s16le":
                    raise ValueError("unsupported decoder audio format")
                channels = int(decoder_audio.get("channels", 1))
                pcm = np.frombuffer(base64.b64decode(decoder_audio["data"], validate=True), dtype="<i2")
                pcm_parts.append(pcm.reshape(-1, channels).astype(np.float32) / 32768)
                sample_rate = int(decoder_audio.get("sample_rate", sample_rate))
            elif data.get("audio_parts") is not None:
                pcm_parts.append(np.asarray(data["audio_parts"], dtype=np.float32))
                sample_rate = int(data.get("sample_rate", sample_rate))
    audio_output = (
        (sample_rate, np.concatenate(pcm_parts)) if pcm_parts else None
    )
    return "".join(text_parts), audio_output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:8183/v1/chat/completions")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--ssl-certfile", default=None)
    parser.add_argument("--ssl-keyfile", default=None)
    args = parser.parse_args()
    with gr.Blocks(title="MiniCPM-o 4.5 · Omni Flow V1") as demo:
        gr.Markdown("# MiniCPM-o 4.5 · Omni Flow V1\n半双工多模态对话；V2 双工/打断尚未启用。")
        prompt = gr.Textbox(label="Prompt", value="请描述输入内容并自然地回答。")
        with gr.Row():
            image = gr.Image(type="pil", label="Image")
            audio = gr.Audio(type="numpy", label="Input audio")
            reference = gr.Audio(type="numpy", label="Reference voice")
        speech = gr.Checkbox(value=True, label="Generate speech")
        submit = gr.Button("Send", variant="primary")
        text_output = gr.Textbox(label="Text response")
        audio_output = gr.Audio(label="Speech response")
        submit.click(
            lambda *values: request_once(args.endpoint, *values),
            [prompt, image, audio, reference, speech],
            [text_output, audio_output],
        )
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
    )


if __name__ == "__main__":
    main()
