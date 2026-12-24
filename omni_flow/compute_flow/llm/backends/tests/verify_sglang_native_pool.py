"""Verify real native MM mappings in .21 MHA/MLA pools on CPU.

This checks startup storage and kernel-facing buffer aliases, not model serving,
GPU kernels, hybrid scheduling, or end-to-end request lifecycle.
"""
import argparse
import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / 'omni_flow/data_flow/tests/native_python'))
import test_native_client as harness


def verify(config, *, mla, hybrid=False, linear=False):
    import torch
    from omni_flow.data_flow.client.manager import NativeDataFlowManager
    from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager
    from omni_flow.compute_flow.llm.backends.sglang.adapter import configure_sglang_model_layout
    from sglang.srt.integration import external_pool
    from omni_flow.compute_flow.llm.backends.sglang.slots import create_external_allocator
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool

    cache = SharedKVAndWeightManager.__new__(SharedKVAndWeightManager)
    cache.enable_omni_kv_cache = True
    manager = NativeDataFlowManager(config=dict(socket=config['socket'],
        model='pool-linear' if linear else ('pool-swa' if hybrid else ('pool-mla' if mla else 'pool-mha')), revision='v1', devices={}))
    cache.params_manager = manager
    model_config = NS(get_total_num_kv_heads=lambda: 2,
                      is_hybrid_swa=hybrid, is_hybrid_ssm=linear, sliding_window_size=6)
    group = NS(rank_in_group=0, world_size=1)
    runner = NS(tp_group=group, tp_rank=0, tp_size=1,
                use_mla_backend=mla, model_config=model_config, device="cpu")
    configure_sglang_model_layout(cache, model_config, runner)
    cache.attn_tp_group = group
    try:
        with patch.object(external_pool, 'initialized_external_cache', return_value=cache):
            common = dict(size=12, page_size=4, dtype=torch.float32,
                          layer_num=2, device='cpu', enable_memory_saver=False)
            if linear:
                from sglang.srt.mem_cache.memory_pool import MambaPool
                pool = external_pool.construct_subpool(MHATokenToKVPool,
                    layer_ids=[2, 4], **common, head_num=2, head_dim=4,
                    v_head_dim=3, enable_alt_stream=False)
                state = MambaPool(size=5, spec_state_size=2, device='cpu',
                    mamba_layer_ids=[0, 3], cache_params=NS(
                        shape=NS(conv=[(4, 3)], temporal=(2, 3, 4)),
                        dtype=NS(conv=torch.float16, temporal=torch.float32)))
                assert state.external_state_slot_capacity == 6
                buffers = pool.k_buffer + pool.v_buffer + state.mamba_cache.conv + [state.mamba_cache.temporal]
            elif hybrid:
                from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
                pool = SWAKVPool(size=12, size_swa=8, page_size=4,
                    dtype=torch.float32, head_num=2, head_dim=4, v_head_dim=3,
                    swa_attention_layer_ids=[0], full_attention_layer_ids=[2],
                    device='cpu', enable_alt_stream=False)
                assert pool.full_kv_pool.external_layer_ids == (2,)
                assert pool.swa_kv_pool.external_layer_ids == (0,)
                assert pool.swa_kv_pool.external_sliding_window == 6
                buffers = (pool.full_kv_pool.k_buffer + pool.full_kv_pool.v_buffer +
                           pool.swa_kv_pool.k_buffer + pool.swa_kv_pool.v_buffer)
            elif mla:
                pool = MLATokenToKVPool(**common, kv_lora_rank=4, qk_rope_head_dim=2)
                buffers = pool.kv_buffer
            else:
                pool = MHATokenToKVPool(**common, head_num=2, head_dim=4, v_head_dim=3,
                                       enable_alt_stream=False)
                buffers = pool.k_buffer + pool.v_buffer
            cache.seal_model_pools()
            allocator = create_external_allocator(pool.full_kv_pool if hybrid else pool)
            req = NS(input_extra_infos={'omni_flow': {'slots': [1, 3]}})
            assert allocator.map_extend([req], [3], [6], 3).tolist() == [7, 12, 13]
            handles = manager._model_tensors['kv_cache']
            assert len(handles) == len(buffers)
            for buffer, handle in zip(buffers, handles, strict=True):
                native_view = torch.utils.dlpack.from_dlpack(handle.dlpack()).as_strided(buffer.shape, buffer.stride())
                assert native_view.data_ptr() == buffer.data_ptr()
                if linear and buffer.ndim > 3:
                    buffer[:, 1:].fill_(7)
                    assert torch.equal(native_view[:, 1:], buffer[:, 1:])
                    assert torch.count_nonzero(native_view[:, 0]) == 0
                else:
                    buffer[4:].fill_(7)
                    assert torch.equal(native_view[4:], buffer[4:])
                    assert torch.count_nonzero(native_view[:4]) == 0
            print('PASS', 'linear independent state' if linear else ('SWA independent pools' if hybrid else ('MLA' if mla else 'MHA')), 'native mapping, aliases, padding, seal, slot translation')
    finally:
        asyncio.run(manager.stop_async())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', required=True)
    parser.add_argument('--daemon', required=True)
    args = parser.parse_args()
    harness.native = harness.load_extension(args.library)
    harness.daemon_binary = args.daemon
    with harness.fixture() as (_, config):
        verify(config, mla=False)
    with harness.fixture() as (_, config):
        verify(config, mla=True)
    with harness.fixture() as (_, config):
        verify(config, mla=False, hybrid=True)
    with harness.fixture() as (_, config):
        verify(config, mla=False, linear=True)


if __name__ == '__main__':
    main()
