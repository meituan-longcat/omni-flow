"""Default engine startup must transfer sockets before native RPC owners exist."""
import pytest


@pytest.mark.parametrize("pipeline_stages", [1, 2])
def test_default_startup_resolves_native_transport_including_single_stage(pipeline_stages):
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.integration.rpc import resolve_async_rpc_adapter
    from omni_flow.compute_flow.llm.backends.sglang.initialization import SglangStartup
    args = ServerArgs(model_path="unused", pp_size=pipeline_stages)
    SglangStartup.bind_resources(args, None, has_kv=True)
    adapter = resolve_async_rpc_adapter(args)
    assert adapter.native_transport_version == 1
    assert adapter.native_completion_version == 1
    assert callable(adapter.bind_transport_socket)


def test_startup_keeps_explicit_adapter_for_real_protocol_validation():
    from sglang.srt.server_args import ServerArgs
    from omni_flow.compute_flow.llm.backends.sglang.initialization import SglangStartup
    args = ServerArgs(model_path="unused", async_rpc_adapter="invalid:binding")
    SglangStartup.bind_resources(args, None, has_kv=False)
    assert args.async_rpc_adapter == "invalid:binding"
    from sglang.srt.integration.rpc import resolve_async_rpc_adapter
    with pytest.raises(ModuleNotFoundError):
        resolve_async_rpc_adapter(args)
