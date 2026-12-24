"""The service benchmark always launches and fingerprints the Rust runtime."""
from types import SimpleNamespace

import pytest
from benchmark.control_flow.benchmark import configure_role_allocator, runtime_fingerprints, service_command


def test_service_command_preserves_concurrency_and_control_only_without_a_selector(tmp_path):
    args = SimpleNamespace(requests=1024, warmup=128, timeout=30, run_timeout=1800,
                           stop_file=str(tmp_path / 'stop'), control_only=True)
    command = service_command(args, tmp_path / 'run', [64, 128], 1)
    assert '--control-only' in command
    assert command[command.index('--concurrency') + 1:] == ['64', '128', '--control-only']
    assert '--control-flow-backend' not in command


def test_fingerprint_identifies_native_extension_and_excludes_build_cache():
    rust = runtime_fingerprints()
    assert 'sdk/execution.py' in rust
    assert 'src/runtime/node.rs' in rust
    assert 'shared/Cargo.lock' in rust
    assert 'shared/Cargo.toml' in rust
    assert 'bindings/lib.rs' in rust
    assert 'shared/omni_flow/examples/native_bundle/lib.rs' in rust
    assert 'shared/omni_flow/utils/native_sdk/lib.rs' in rust
    assert 'shared/omni_flow/compute_flow/entry/native_bindings.rs' not in rust
    assert len(rust['loaded_native_extension']) == 64
    assert not any(path.startswith(('target/', 'tests/', 'tools/')) for path in rust)
    assert not any('control_flow_api' in path for path in rust)


def test_missing_native_extension_fails_before_service_measurement(monkeypatch):
    monkeypatch.setattr('importlib.util.find_spec', lambda name: None)
    with pytest.raises(RuntimeError, match='native extension is not installed'):
        runtime_fingerprints()


def test_role_allocator_preserves_preloads_without_mutating_driver(monkeypatch, tmp_path):
    import hashlib
    import os
    library = tmp_path / "allocator.so"
    library.write_bytes(b"allocator identity")
    monkeypatch.setenv("LD_PRELOAD", "/driver-library.so")
    roles = [{"name": "one"}, {"name": "two", "ray_actor_options": {
        "env_vars": {"LD_PRELOAD": "/role-library.so", "PRESERVE": "yes"}}}]
    resource = {"resources": {"resource_groups": [{"roles": roles}]}}
    assert configure_role_allocator(resource, "") is None
    assert "ray_actor_options" not in roles[0]
    identity = configure_role_allocator(resource, str(library))
    assert identity == {"path": str(library), "sha256": hashlib.sha256(library.read_bytes()).hexdigest()}
    assert roles[0]["ray_actor_options"]["env_vars"]["LD_PRELOAD"] == f"{library}:/driver-library.so"
    assert roles[1]["ray_actor_options"]["env_vars"] == {
        "LD_PRELOAD": f"{library}:/role-library.so", "PRESERVE": "yes"}
    assert os.environ["LD_PRELOAD"] == "/driver-library.so"
    with pytest.raises(FileNotFoundError):
        configure_role_allocator(resource, str(tmp_path / "missing.so"))


def test_service_command_forwards_role_allocator_to_independent_startups(tmp_path):
    args = SimpleNamespace(requests=1, warmup=0, timeout=30, run_timeout=1800,
                           stop_file="", control_only=True,
                           role_allocator_library="/allocator.so")
    command = service_command(args, tmp_path, [1])
    assert command[-2:] == ["--role-allocator-library", "/allocator.so"]


def test_decode_wait_and_token_range_reach_each_independent_startup(tmp_path):
    args = SimpleNamespace(requests=512, warmup=128, timeout=120, run_timeout=1800,
                           stop_file="", control_only=True, stream_items=256,
                           stream_start=1, decode_delay_ms=10, rust_interfaces=True,
                           fixed_parser=True)
    command = service_command(args, tmp_path, [128])
    for flag, value in (("--decode-delay-ms", "10"), ("--stream-items", "256"), ("--stream-start", "1")):
        assert command[command.index(flag)+1] == value
