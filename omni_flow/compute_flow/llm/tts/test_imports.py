from __future__ import annotations

import subprocess
import sys


def test_lightweight_package_import_does_not_import_backend_or_torch() -> None:
    code = (
        "import sys; import omni_flow.compute_flow.llm.tts; "
        "assert 'omni_flow.compute_flow.llm.tts.backend' not in sys.modules; "
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_tts_entry_reuses_common_entry_lifecycle() -> None:
    from omni_flow.compute_flow.entry import EntryImpl
    from omni_flow.compute_flow.entry import TtsEntry

    assert issubclass(TtsEntry, EntryImpl)
