"""The generation scheduler advances original RPC owners without Python glue."""
from .native_request_batch_fixture import NativeBatchFixture


def test_generation_poll_and_close_do_not_dispatch_python_framework_methods():
    def forbidden(*args, **kwargs):
        raise AssertionError("Python RPC framework callback was invoked")

    with NativeBatchFixture() as fixture:
        # Startup already captured the actual typed owners. A subsequent
        # Python framework override must not become the runtime dispatcher.
        fixture.rpc.poll = forbidden
        fixture.rpc.close = forbidden
        fixture.rpc.pending = property(forbidden)
        fixture.rpc.rpc.poll = forbidden
        fixture.rpc.rpc.close = forbidden
        assert not fixture.scheduler.pending
        fixture.scheduler.poll()
        assert not fixture.rpc.rpc.completions.pending
        assert not fixture.rpc.rpc.embedding.pending
    # __exit__ checks real native generation, transport, progress and MM drain.


def test_failed_numerical_startup_closes_original_generation_projection(monkeypatch):
    from types import SimpleNamespace
    import pytest
    from sglang.srt.integration import request_runtime
    import os
    from pathlib import Path
    if os.environ.get("SGLANG_SOURCE_DIR"):
        expected = Path(os.environ["SGLANG_SOURCE_DIR"]) / "python/sglang/srt/integration/request_runtime.py"
        assert Path(request_runtime.__file__).resolve() == expected.resolve()

    error = TypeError("explicit numerical binding rejected")
    with NativeBatchFixture() as fixture:
        def fail_binding(runner, bridge):
            assert bridge is fixture.scheduler
            raise error
        cache = SimpleNamespace(bind_numerical_driver=fail_binding)
        fixture.engine.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(request_cache=cache))
        monkeypatch.setattr(request_runtime, "create_request_bridge",
                            lambda scheduler, cache_type: fixture.scheduler)
        with pytest.raises(TypeError) as caught:
            request_runtime.initialize_scheduler_bridge(fixture.engine)
        assert caught.value is error
        assert fixture.progress.retained_count == 0
        assert not fixture.rpc.rpc.completions.pending
        assert not fixture.rpc.rpc.embedding.pending
