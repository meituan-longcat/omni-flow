"""Pure PersonaPlex frame and prefill policy."""

ZERO_TEXT_TOKEN = 3
SILENCE_TOKENS = (948, 243, 1178, 546, 1736, 1030, 1978, 2008)
SINE_TOKENS = (430, 1268, 381, 1611, 1095, 1495, 56, 472)
AUDIO_INITIAL_TOKEN = 2048
TEXT_INITIAL_TOKEN = 32000
AUDIO_SILENCE_FRAME_CNT = 6


def wrap_with_system_tags(text: str) -> str:
    value = text.strip()
    return value if value.startswith("<system>") else f"<system> {value} <system>"


__all__ = [
    "AUDIO_INITIAL_TOKEN",
    "AUDIO_SILENCE_FRAME_CNT",
    "SILENCE_TOKENS",
    "SINE_TOKENS",
    "TEXT_INITIAL_TOKEN",
    "ZERO_TEXT_TOKEN",
    "wrap_with_system_tags",
]
