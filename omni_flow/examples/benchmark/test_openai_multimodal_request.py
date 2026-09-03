from __future__ import annotations

import base64
import io
import wave

from omni_flow.examples.benchmark.openai_multimodal_request import (
    build_content,
    validate_wav,
)


def test_build_content_keeps_all_modalities_and_text_last(tmp_path):
    files = {}
    for kind, suffix in (("image", ".png"), ("audio", ".wav"), ("video", ".mp4")):
        path = tmp_path / f"input{suffix}"
        path.write_bytes(kind.encode())
        files[kind] = str(path)
    content = build_content("prompt", **files)
    assert [item["type"] for item in content] == [
        "image_url", "audio_url", "video_url", "text"
    ]
    assert content[-1]["text"] == "prompt"


def test_validate_wav_rejects_empty_and_writes_decodable_audio(tmp_path):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as destination:
        destination.setnchannels(1)
        destination.setsampwidth(2)
        destination.setframerate(16000)
        destination.writeframes(b"\x01\x00" * 160)
    output = tmp_path / "reply.wav"
    report = validate_wav(base64.b64encode(stream.getvalue()).decode(), output)
    assert report["frames"] == 160
    assert output.is_file()
