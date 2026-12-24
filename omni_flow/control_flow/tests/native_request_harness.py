"""Native request role backed by real MM Tensor buffers and retained grants."""
import asyncio
import tempfile
from pathlib import Path

from omni_flow.compute_flow.entry.preprocess.native_role import NativeRequestRole
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import NullMemoryManager
from omni_flow.data_flow.client.types import AllocationInfo
from omni_flow.utils.native_runtime.hook_adapters import async_implementation


class InlineMemory(NullMemoryManager):
    def copy_output_to_input(self, *args, **kwargs):
        raise AssertionError('synchronous MM')

    def native_async_method(self, name):
        if name == 'copy_output_to_input':
            return self.copy_output_to_input_async
        return super().native_async_method(name)

    @async_implementation(copy_output_to_input)
    async def copy_output_to_input_async(self, request, session, payload, **kwargs):
        assert all(item.source is None for items in payload.values() for item in items)
        return payload


from contextlib import contextmanager

@contextmanager
def tensor_memory(*, max_outputs=None, max_output_bytes=None):
    # Standalone MM probes share the same explicitly selected extension/daemon.
    import sys
    probe_dir=Path(__file__).resolve().parents[2]/'data_flow/tests/native_python'
    if str(probe_dir) not in sys.path: sys.path.insert(0,str(probe_dir))
    import test_native_client as base
    from omni_flow.data_flow.client.manager import NativeDataFlowManager
    def configure(config):
        config['pools'].append(dict(name='parser_tmp',slots=4096,page_bytes=4096,storage=dict(medium='host')))
        config.setdefault('pool_domains',{})['parser_tmp']='tmp'
        if max_outputs is not None:
            config['tmp']['max_outputs_per_owner'] = max_outputs
        if max_output_bytes is not None:
            config['tmp']['max_output_bytes'] = max_output_bytes
    with base.fixture(configure=configure) as (_,config):
        memory=NativeDataFlowManager(config=dict(socket=config['socket'],model='parser-test',revision='v1',
            devices={'cpu':dict(weight='cpu',tmp='parser_tmp')}))
        try: yield memory
        finally: asyncio.run(memory.stop_async())

async def tensor_values(memory,value, *, require_physical=True):
    if isinstance(value,AllocationInfo):
        if value.is_tensor:
            if require_physical:
                assert value.source is not None and value.value is None
            tensor=(await memory.get_real_tensor_async({"value":[value]}))["value"]
            return tensor.tolist()
        return value.value
    if isinstance(value,list):
        return [await tensor_values(memory,item,require_physical=require_physical) for item in value]
    return value


async def collect_tensor_results(memory,handle, *, require_physical=True):
    frames=[];values=[]
    async for frame in handle:
        frames.append(frame)
        values.append({key:await tensor_values(memory,value,require_physical=require_physical)
                       for key,value in frame.wait_outputs_or.items()})
    await handle.drain()
    return frames,values


def native_request(policy, config, payload, names, *, dtypes=None, media=False,
                   max_output_bytes=None, memory=None):
    async def run(memory):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'graph.py'
            path.write_text('from omni_flow.control_flow.sdk.graph import Role,Placeholder\n'
                'entry=Role()\ninput_request=Placeholder()\n' + ','.join(names) +
                "=entry.parse_request(inputs=[input_request],config={'join_mode':True})\n" +
                "entry._graph_call(name='run',inputs=[input_request],wait_outputs_or=[" +
                ','.join('[' + name + ']' for name in names) + '])\n')
            class Entry(NativeRequestRole):
                REQUEST_IMPLEMENTATION = policy
                def native_request_config(self):
                    return config
                def bind_rust_implementation(self, name, options=None, **kwargs):
                    if media and self._media_scopes is None:
                        # Test-mode startup omits infrastructure. Media tests
                        # still need the production inbound owner and drain.
                        self._build_media_store()
                    service = self._media_store.native_read_service() if media else None
                    return super().bind_rust_implementation(name, options, forward_service=service, **kwargs)
            role = Entry('entry', '', {}, _test_mode=True,
                _compiled_plans={'g': GraphParser(str(path)).compile()}, memory_manager=memory)
            role._ensure_engine('g')
            role._install_cancel_coordinator(asyncio.get_running_loop())
            try:
                handle = await role.start_graph_call('run', 'session', {'input_request':payload},
                    gc_id='g', cancel_pre_call=False)
                frames,decoded = await collect_tensor_results(memory,handle)
                assert role._admission.active_request_count == 0
                failures = [frame.error for frame in frames if not frame.success]
                if failures:
                    raise ValueError(str(failures))
                assert frames[-1].is_system_finish
                fields = {}
                for frame,values in zip(frames,decoded):
                    for key, value in frame.wait_outputs_or.items():
                        if dtypes and key in dtypes:
                            for item in value:
                                assert str(item.dtype) == dtypes[key], (key, item.dtype)
                        value = values[key]
                        fields[key] = value[0] if isinstance(value, list) and len(value) == 1 else value
                return fields
            finally:
                await role.stop_async()
    if memory is not None:
        try:
            return asyncio.run(run(memory))
        finally:
            asyncio.run(memory.stop_async())
    with tensor_memory(max_output_bytes=max_output_bytes) as memory:
        return asyncio.run(run(memory))
