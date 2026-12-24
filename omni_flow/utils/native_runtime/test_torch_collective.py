"""Opt-in real TP2 Gloo gate for the explicit torch-collective build.

No test here may be reported as passed when the feature/extension is absent.
Default repositories do not acquire a libtorch dependency from this opt-in file.
"""
import os
from pathlib import Path
import subprocess
import sys
import time
import pytest

if os.environ.get('OMNI_TEST_NATIVE_COLLECTIVE') != '1':
    pytest.skip('requires explicit torch-collective matched extension', allow_module_level=True)


@pytest.mark.parametrize('mode', ['success', 'mismatch'])
def test_original_gloo_tp2_completion_and_unknown(tmp_path, mode):
    worker = Path(__file__).with_name('tests') / 'torch_collective_worker.py'
    children, logs = [], []
    try:
        for rank in range(2):
            log = (tmp_path / f'rank-{rank}.log').open('w')
            logs.append(log)
            children.append(subprocess.Popen([sys.executable, str(worker), str(rank),
                str(tmp_path / 'original-group-store'), mode, str(tmp_path / f'rank-{rank}.json')],
                stdout=log, stderr=subprocess.STDOUT))
        deadline = time.monotonic()+75
        for child in children:
            assert child.wait(timeout=max(1, deadline-time.monotonic())) == 0, list(tmp_path.glob('*.log'))
        import json
        records = [json.loads((tmp_path / f'rank-{rank}.json').read_text()) for rank in range(2)]
        assert [row['rank'] for row in records] == [0, 1]
        assert all(all(row['result'].values()) for row in records)
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait()
        for log in logs:
            log.close()
