"""Register Fish Speech configs in freshly spawned SGLang interpreters."""

import sys
from pathlib import Path


# SGLang scheduler processes do not necessarily inherit the repository root in
# PYTHONPATH and may start from a different working directory.  This file is
# imported because its own directory is explicitly placed in PYTHONPATH, so use
# that stable location to make the project package importable first.
_PROJECT_ROOT = str(Path(__file__).resolve().parents[4])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from omni_flow.examples.fish_speech_s2_pro.compat import (
    register_fish_speech_hf_configs,
)

register_fish_speech_hf_configs()
