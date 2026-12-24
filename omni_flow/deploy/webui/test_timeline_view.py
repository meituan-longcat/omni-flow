"""Run the unified Timeline interaction regression without a browser install."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_unified_timeline_interactions():
    node = shutil.which('node')
    if node is None:
        pytest.skip('Node.js is not installed')
    subprocess.run([node, '--test', str(Path(__file__).parent / 'static/timeline_view.test.mjs')],
                   check=True, capture_output=True, text=True, timeout=30)
