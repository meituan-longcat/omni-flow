"""Terminal observers must not extend physical MM input-view lifetimes."""
import asyncio
import os
import json
from pathlib import Path
import sys
import weakref

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "data_flow/tests/native_python"))

@pytest.mark.skipif(not os.environ.get("OMNI_FLOW_V2_DAEMON"), reason="requires native MM daemon")
@pytest.mark.parametrize("mode", ["local", "redis"])
@pytest.mark.parametrize("outcome", ["success", "cancel", "failure", "unacknowledged"])
def test_terminal_removal_drops_business_payloads_after_drain(mode, outcome):
    import torch
    import test_native_client as base
    from test_native_resources import adapter
    from test_native_grants import configure
    from ..synthetic.runtime import SyntheticDiffusionRole, make_synthetic_request
    from ..identity import RequestGeneration, RequestKey
    from ..artifacts import ArtifactKind, ArtifactSpec
    from ..runtime.state import ArtifactValue
    from ..runtime.orchestrator import OrchestratorError
    from ..runtime.abort import AbortReason

    with base.fixture(configure=configure, metadata_mode=mode) as (client, _):
        resources = adapter(client)
        numeric = client.begin_request("terminal-observer", "terminal-observer")
        async def exercise():
            tensor = (await resources.create_outputs_async([dict(param_name="input",
                req_id=numeric, shape=(4,), dtype=torch.int32, device="cpu")]))[0]
            tensor.fill_(7)
            orchestrator = SyntheticDiffusionRole(max_batch_size=1)
            generation = RequestGeneration(RequestKey("terminal-observer", "terminal-observer"), 0)
            await orchestrator.submit(make_synthetic_request(generation, num_steps=2))
            observer = orchestrator.request(generation)
            state = observer.managed.state
            item = ArtifactValue(ArtifactSpec("condition.observer_input", ArtifactKind.CONDITION,
                (4,), "int32"), {"input": tensor})
            state.initial_artifacts = (*state.initial_artifacts, item)
            state.artifacts[item.spec.name] = item
            for container in (state.solver_state, state.cache_state, state.region_state):
                container["input"] = tensor
            del container
            reference = weakref.ref(tensor)
            del tensor, item
            with pytest.raises(OrchestratorError, match="non-terminal"):
                orchestrator.remove(generation)
            assert reference() is not None
            if outcome == "cancel":
                await orchestrator.abort(generation, reason=AbortReason.CLIENT)
            elif outcome == "failure":
                def fail_local(*args, **kwargs):
                    raise RuntimeError("injected compute failure")
                orchestrator.adapter.execute_local = fail_local
            elif outcome == "unacknowledged":
                while orchestrator.terminal(generation) is None:
                    await orchestrator.tick()
                with pytest.raises(OrchestratorError, match="unacknowledged"):
                    orchestrator.remove(generation)
                assert reference() is not None
                with pytest.raises(RuntimeError, match="live views"):
                    await resources.release_tmp_cache_async(numeric)
            frames = [frame async for frame in orchestrator.stream(generation)]
            event = orchestrator.remove(generation)
            assert event.request_generation == generation
            assert observer.managed.lifecycle.terminal
            assert orchestrator.request_count == 0
            assert reference() is None, "a terminal observer still holds the original MM tensor"
            assert state.initial_artifacts == ()
            assert not any((state.artifacts, state.solver_state, state.cache_state, state.region_state))
            await resources.release_tmp_cache_async(numeric)
            await orchestrator.close()
            await resources.close_resources_async()
        asyncio.run(asyncio.wait_for(exercise(), 30))
        client.end_request_named("terminal-observer", "terminal-observer")
        assert base.call(client, "health")["tmp_used_bytes"] == 0
