"""SGLang external-model package for Qwen3-ASR."""

# Register the checkpoint's nested thinker/text configuration before SGLang
# resolves the external architecture.
from . import configuration_qwen3_asr as _configuration_qwen3_asr  # noqa: F401
