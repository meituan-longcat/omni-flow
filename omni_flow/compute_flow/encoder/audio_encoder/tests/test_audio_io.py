"""Container compatibility and failure boundaries for shared audio loading."""

import io

import av
import numpy as np
import pytest
import soundfile as sf

from ..audio_io import load_audio


def encoded_audio(container_format, codec):
    output = io.BytesIO()
    samples = (0.2 * np.sin(np.arange(48000) * (2 * np.pi * 440 / 48000))).astype("float32")
    with av.open(output, "w", format=container_format) as container:
        stream = container.add_stream(codec, rate=48000)
        stream.layout = "stereo"
        frame = av.AudioFrame.from_ndarray(np.stack([samples, samples]), format="fltp", layout="stereo")
        frame.sample_rate = 48000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return output.getvalue()


def test_mp4_aac_is_decoded_from_bytes():
    raw = encoded_audio("ipod", "aac")
    audio = load_audio(raw, sample_rate=16000)
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert 15500 < audio.size < 17000
    assert np.isfinite(audio).all() and np.max(np.abs(audio)) > 0.1


def test_mp3_decode_failure_does_not_use_mp4_decoder(monkeypatch):
    from .. import audio_io

    def unsupported(*args, **kwargs):
        raise RuntimeError("invalid MP3 trailer")

    def unexpected(*args, **kwargs):
        pytest.fail("MP3 must not use the MP4 decoder")

    monkeypatch.setattr(sf, "read", unsupported)
    monkeypatch.setattr(audio_io, "_decode_mp4_audio", unexpected)
    with pytest.raises(ValueError, match="invalid MP3 trailer"):
        load_audio(b"ID3" + b"invalid trailer")


def test_wav_stereo_path_preserves_existing_mono_behavior():
    raw = io.BytesIO()
    wave = np.stack([np.full(160, 0.25), np.full(160, -0.125)], axis=1)
    sf.write(raw, wave, 16000, format="WAV", subtype="FLOAT")
    np.testing.assert_array_equal(load_audio(raw.getvalue()), np.full(160, 0.0625, dtype="float32"))


@pytest.mark.parametrize("raw", [b"", b"not audio", b"\xff\xfb" + b"\0" * 100])
def test_invalid_audio_is_not_silently_accepted(raw):
    with pytest.raises(ValueError, match="unable to decode audio payload"):
        load_audio(raw)


def test_damaged_mp4_is_rejected():
    with pytest.raises(ValueError, match="unable to decode audio payload"):
        load_audio(b"\x00\x00\x00\x18ftypmp42" + b"broken")
