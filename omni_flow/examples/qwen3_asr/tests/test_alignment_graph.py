import asyncio
from pathlib import Path
from types import SimpleNamespace

import torch

from omni_flow.control_flow.sdk.graph import compile_graph
from omni_flow.control_flow.sdk.graph import GraphParser


def test_alignment_graph_compiles():
    path = Path(__file__).parents[1] / "graph.py"
    structured = GraphParser(str(path)).structured_graph
    assert compile_graph(structured) is not None


# Native graph/HTTP terminal timing and timestamp decode are exercised in
# control_flow/tests/test_terminal_result_binding.py.


def test_shared_align_endpoint_runs_in_inference_mode_off_event_loop():
    import threading
    from omni_flow.compute_flow.encoder.audio_encoder.role import BatchedAudioEncoderRole
    role = object.__new__(BatchedAudioEncoderRole)
    main_thread = threading.get_ident()
    activated = []
    role.device_adapter = SimpleNamespace(activate=lambda: activated.append(threading.get_ident()))
    async def get_real_tensor(values, **kwargs):
        return values
    async def wrap_output_for_return(value):
        return value
    role.memory_manager = SimpleNamespace(
        resolve_request=lambda *args: 7,
        get_real_tensor_async=get_real_tensor,
        wrap_output_for_return_async=wrap_output_for_return,
    )
    role._forward_executor = None
    @torch.inference_mode()
    def align(inputs, *, resource_context):
        assert resource_context == (role.memory_manager, 7)
        assert torch.is_inference_mode_enabled()
        assert threading.get_ident() != main_thread
        assert activated and set(activated) == {threading.get_ident()}
        return {"timestamps": inputs["payload"]}
    async def align_async(inputs, *, resource_context):
        from functools import partial
        from omni_flow.compute_flow.utils.resource_program import invoke_compute_async
        return await invoke_compute_async(partial(align, resource_context=resource_context), (inputs,))
    role.hook = SimpleNamespace(align_async=align_async)
    async def run():
        results = []
        for _ in range(2):
            results.extend([result async for result in role.align(SimpleNamespace(gc_id="alignment", session_id="session"), {"payload": "aligned"})])
        return results
    assert asyncio.run(run()) == [{"timestamps": "aligned"}] * 2
    assert len(activated) == 2 and len(set(activated)) == 1
