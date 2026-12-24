"""Benchmark accounting/transport contracts, without launching native IO."""
import importlib.util
from pathlib import Path
import subprocess
import sys


def load(monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'native_python' / 'benchmark_allocation_publication.py'
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location('allocation_publication_benchmark', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def test_summary_excludes_warmup_and_does_not_sum_nested_publication_windows(monkeypatch):
    module, _ = load(monkeypatch)
    keys = ('request_admission_ms', 'allocation_ms', 'producer_prepare_ms', 'payload_write_ms', 'publication_plan_ms', 'publication_submit_ms',
            'publication_submit_to_receipt_ms', 'verify_ms', 'retire_ms', 'total_ms')
    warmup = dict.fromkeys(keys, 1000)
    warmup['warmup'] = True
    measured = dict.fromkeys(keys, 1)
    measured.update(warmup=False, publication_submit_to_receipt_ms=9, total_ms=15)
    summary = module.aggregate([warmup, measured])
    assert summary['total_ms'] == dict(count=1, mean=15, p50=15, p95=15, p99=15)
    assert summary['publication_submit_ms']['mean'] == 1
    assert summary['publication_submit_to_receipt_ms']['mean'] == 9


def test_unconnected_cross_mm_transport_fails_before_binary_loading(monkeypatch, tmp_path):
    _, path = load(monkeypatch)
    output = tmp_path / 'result.json'
    result = subprocess.run([sys.executable, str(path), '--library', '/nonexistent.so',
        '--daemon', '/nonexistent-daemon', '--output', str(output), '--mm-count', '2',
        '--transport', 'cross-mm'], text=True, capture_output=True, timeout=10)
    assert result.returncode == 2
    assert 'no cross-machine result can be reported' in result.stderr
    assert not output.exists()
