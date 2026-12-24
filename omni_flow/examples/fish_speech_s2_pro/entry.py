"""Fish Speech entry metadata; serving lives in compute_flow.entry."""

from omni_flow.compute_flow.entry import TtsEntry


class FishSpeechS2ProEntry(TtsEntry):
    OUTPUT_PROTOCOLS = {'speech': {'kind': 'media', 'tools': False}}

    MODEL_IDS = ("fish-speech-s2-pro",)
    DEFAULT_SAMPLE_RATE = 44100
    # Without reference VQ conditioning, every AR prefill can choose a visibly
    # different speaker. Keep long text in one generation even when an old
    # WebUI conversation still sends sentence-splitting parameters.
    ALLOW_UNCONDITIONED_TEXT_SPLIT = False


__all__ = ["FishSpeechS2ProEntry"]
