"""Real prepared endpoint fixtures; only numerical callbacks are replaceable.

All resource parsing/import/claim/scatter/fences use the production Rust core.
This helper joins its actual receipt before a parent pipe can report success.
"""
import torch


async def join_receipt(native, receipt):
    from omni_flow.utils.native_runtime.asyncio import call_native
    return await call_native(receipt.wait_async, native.NativeCompletionPort)


def bind_stream_reader(native, client, device):
    if torch.device(device).type == "cuda":
        from pathlib import Path
        ordinal = torch.device(device).index
        if ordinal is None:
            raise ValueError("fixture requires an explicit actual CUDA ordinal")
        client.bind_cuda_streams(native.NativeCudaStreams(
            str(Path(torch.__file__).parent / "lib/libtorch_cuda.so"), [ordinal]))


class PreparedWorkerProbe:
    """The real external core with fixed tensor multiplication as numerical work."""
    def __init__(self, native, client, device, rank, compute):
        self.native, self.rank = native, rank

        def initialize(layout, slots, actual_device):
            # This fixture does not build a SGLang ForwardBatch. There is no
            # resource operation or resource object in this numerical callback.
            return None, None

        def numerical(inputs, prepared, scope):
            compute(inputs["model_extras"], inputs["output"])

        self.prepare_endpoint, self.forward_endpoint = native.bind_external_worker_endpoints(
            client, rank, str(device), False, initialize, numerical, "stage-local")

    async def prepare(self, workspace):
        receipt = self.prepare_endpoint(capabilities_by_consumer=workspace.peer_caps,
            native_kv_capabilities=[])
        await join_receipt(self.native, receipt)

    def wire(self, workspace, values, output, first):
        return dict(input_ids_meta=values[first], slot_ids_meta=values[first],
            output_meta=output, model_extras=values, forward_mode="decode",
            batch_size=1, seq_lens=[1], extend_seq_lens=[1],
            extend_prefix_lens=[0], req_pool_indices=[0], capture_hidden_mode="all",
            output_rank=workspace.input_caps.index(workspace.output_cap), native_kv_capabilities=[],
            native_kv_retained=True,
            native_kv_workspaces=[row[0] for row in workspace.peer_caps])

    async def forward(self, workspace, values, output, first):
        receipt = self.forward_endpoint(spec=self.wire(workspace, values, output, first))
        await join_receipt(self.native, receipt)
