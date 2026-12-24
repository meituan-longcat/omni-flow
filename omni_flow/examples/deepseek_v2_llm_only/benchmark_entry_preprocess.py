"""CPU-only native Entry graph benchmark with exact tokenizer parity checks.

Uses the production Rust graph forward and owner with inline MM descriptors.
It measures graph parsing, admission and result drain, excluding GPU and HTTP.
"""
from __future__ import annotations
import argparse
import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
from omni_flow.compute_flow.entry.preprocess.runtime import EntryRequestParsingMixin
from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
from omni_flow.control_flow.sdk.graph import compile_graph, Dependency, StructuredGraph, GraphCallNode, InterfaceNode


class InlineMemory(NullMemoryManager):
    """No allocations or IO: preserve only source-free benchmark descriptors."""
    from omni_flow.utils.native_runtime.hook_adapters import async_implementation

    def copy_output_to_input(self, *args, **kwargs):
        raise AssertionError('synchronous MM is not part of this benchmark')

    def native_async_method(self, name):
        if name == 'copy_output_to_input':
            return self.copy_output_to_input_async
        return super().native_async_method(name)

    @async_implementation(copy_output_to_input)
    async def copy_output_to_input_async(self, request, session, payload, **kwargs):
        assert all(item.source is None for items in payload.values() for item in items)
        return payload


class Host(EntryRequestParsingMixin, RoleImpl):
    def __init__(self, model_path, threads):
        marker = 'Placeholder(name="input_request")'
        root = GraphCallNode(role='entry', call_name='run', inputs_or=[[Dependency(source=marker, local_name=marker)]])
        node = InterfaceNode(role='entry', interface_name='parse_request', inputs_or=[[
            Dependency(source=root.full_name, source_output='input_request', local_name='input_request')]],
            config={'join_mode': True, 'request_parser': {'implementation': 'entry.parse_text_request',
                'class': 'omni_flow.compute_flow.entry.preprocess.runtime.RequestParser', 'source_role': 'llm'}})
        root.wait_outputs_or = [[Dependency(source=node.full_name, source_output='full_text_ids', local_name='full_text_ids')]]
        plan = compile_graph(StructuredGraph(roles=['entry'], interface_nodes={node.full_name: node},
            graph_call_nodes={root.full_name: root}, all_nodes=[root, node]))
        start = time.perf_counter()
        super().__init__('entry', '', {'preprocess': {'threads': threads, 'template_mode': 'rust'}, 'max_running_requests': 256},
            global_config={'llm': {'backend_params': {'model_path': model_path, 'trust_remote_code': True}}},
            memory_manager=InlineMemory(), _compiled_plans={'run': plan}, _test_mode=True)
        self.start()
        self.startup_s = time.perf_counter() - start
        self.sequence = 0

    async def parse(self, request, index):
        self.sequence += 1
        index = self.sequence
        handle = await self.start_graph_call('run', f'bench-{index}', {'input_request': request},
                                             gc_id=f'request-{index}', cancel_pre_call=False)
        result = None
        async for frame in handle:
            if not frame.success:
                raise RuntimeError(frame.error)
            if 'full_text_ids' in frame.wait_outputs_or:
                descriptor, = frame.wait_outputs_or['full_text_ids']
                assert descriptor.source is None
                result = descriptor.value
        await handle.drain()
        assert result is not None
        return result


def percentile(values, fraction):
    return sorted(values)[min(len(values)-1, int((len(values)-1)*fraction))]


async def benchmark(args):
    from transformers import AutoTokenizer
    reference = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    results = {'settings': vars(args), 'cpu_affinity': sorted(os.sched_getaffinity(0)), 'runs': []}
    host = Host(args.model_path, args.threads)
    host._install_cancel_coordinator(asyncio.get_running_loop())
    try:
        for words in args.words:
            request = {'messages': [{'role': 'user', 'content': 'hello world ' * words}],
                       'sampling_params': {'max_new_tokens': 64}}
            expected = reference.apply_chat_template(request['messages'], add_generation_prompt=True, return_dict=False)
            for concurrency in args.concurrency:
                gate = asyncio.Semaphore(concurrency)
                async def one(index):
                    async with gate:
                        start = time.perf_counter()
                        actual = await host.parse(request, index)
                        elapsed = (time.perf_counter()-start)*1000
                        if actual != expected:
                            raise AssertionError('native graph token IDs differ from checkpoint tokenizer')
                        return elapsed
                await asyncio.gather(*(one(i) for i in range(max(16, concurrency))))
                start = time.perf_counter()
                timings = await asyncio.gather(*(one(i) for i in range(args.requests)))
                duration = time.perf_counter()-start
                record = {'concurrency': concurrency, 'words': words, 'prompt_tokens': len(expected),
                    'requests': len(timings), 'startup_s': host.startup_s, 'elapsed_s': duration,
                    'requests_s': len(timings)/duration, 'avg_ms': sum(timings)/len(timings),
                    'p95_ms': percentile(timings,.95), 'p99_ms': percentile(timings,.99),
                    'max_ms': max(timings), 'raw_ms': timings,
                    'output_sha256': hashlib.sha256(json.dumps(expected).encode()).hexdigest()}
                results['runs'].append(record)
                Path(args.output).write_text(json.dumps(results, indent=2))
                print(json.dumps({k:v for k,v in record.items() if k!='raw_ms'}), flush=True)
    finally:
        await host.stop_async()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--requests', type=int, default=512)
    parser.add_argument('--concurrency', type=int, nargs='+', default=[1, 8, 32, 64])
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--words', type=int, nargs='+', default=[256, 2048])
    args = parser.parse_args()
    if min([args.requests, args.threads, *args.concurrency, *args.words]) <= 0:
        parser.error('workload dimensions must be positive')
    asyncio.run(benchmark(args))


if __name__ == '__main__':
    main()
