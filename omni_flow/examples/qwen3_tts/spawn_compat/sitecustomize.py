"""Apply Qwen3-TTS compatibility before multiprocessing unpickling starts.

Python imports ``sitecustomize`` during interpreter initialization. SGLang's
spawned scheduler therefore receives the Transformers shim before it unpickles
objects whose classes live in ``qwen_tts``.
"""

import sys
from pathlib import Path


_PROJECT_ROOT = str(Path(__file__).resolve().parents[4])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from omni_flow.examples.qwen3_tts.compat import register_qwen3_tts_hf_config

# A spawned SGLang scheduler has a fresh Transformers registry. Registering in
# the Ray actor alone is insufficient because AutoConfig reads the checkpoint
# again in the child process.
register_qwen3_tts_hf_config()
