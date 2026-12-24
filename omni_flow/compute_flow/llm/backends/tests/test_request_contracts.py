import pytest
from omni_flow.compute_flow.llm.sampling import publication_generation
import torch
from omni_flow.compute_flow.llm.request_schema import merge_decode_graph_schema


@pytest.mark.parametrize('declared,budget,expected', [(False, 3, 9), (True, 3, 3), (True, 0, 0)])
def test_generation_preserves_original_budget_until_explicitly_replaced(declared, budget, expected):
    metadata = {'generation': {'max_new_tokens': 9, 'other': 'preserved'}}
    sampling = {'max_new_tokens': 1, 'temperature': 0.25}
    result = publication_generation(metadata, sampling, budget, declared=declared)
    assert result == {'max_new_tokens': expected, 'other': 'preserved',
                      'sampling_params': {'max_new_tokens': expected, 'temperature': 0.25}}
    assert metadata['generation']['max_new_tokens'] == 9
    assert sampling['max_new_tokens'] == 1


def test_configured_history_fields_merge_with_model_defaults():
    result = merge_decode_graph_schema({'mode': (1, torch.int32, 7)}, {
        'request_cache_name_dtype_dim': ['input_embs,bfloat16,8', 'mode,int32,1'],
        'request_cache_input_names': ['input_embs', 'mode'],
        'request_cache_input_defaults': {'mode': 3},
    }, embedding_width=8, embedding_dtype=torch.float16)
    assert result['mode'] == (1, torch.int32, 7)
    assert result['input_embs'] == (8, torch.bfloat16, 0)
    assert result['__input_embeddings'] == (8, torch.float16, 0)


@pytest.mark.parametrize('declaration', ['mode,int32,2', 'mode,float32,1'])
def test_configured_graph_geometry_cannot_override_model_contract(declaration):
    with pytest.raises(ValueError, match='conflicts'):
        merge_decode_graph_schema({'mode': (1, torch.int32)}, {
            'request_cache_name_dtype_dim': [declaration], 'request_cache_input_names': ['mode'],
        }, embedding_width=8, embedding_dtype=torch.float16)


def test_configured_default_applies_when_model_does_not_override_it():
    result = merge_decode_graph_schema({'mode': (1, torch.int32)}, {
        'request_cache_name_dtype_dim': ['mode,int32,1'],
        'request_cache_input_names': ['mode'], 'request_cache_input_defaults': {'mode': 3},
    }, embedding_width=8, embedding_dtype=torch.float16)
    assert result['mode'] == (1, torch.int32, 3)


@pytest.mark.parametrize('fault', [None, 'participant', 'duplicate', 'owner', 'bundle', 'bundle_disagreement'])
def test_engine_startup_uses_shared_native_identity_contract(fault):
    from types import SimpleNamespace as NS
    from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter
    rows = [dict(participant=i, world_rank=i, owner=dict(epoch=7, id=10+i),
                 bundle_keys=['engine']) for i in range(2)]
    if fault == 'participant': rows[0]['participant'] = True
    elif fault == 'duplicate': rows[1]['participant'] = 0
    elif fault == 'owner': rows[0]['owner']['id'] = 2**64
    elif fault == 'bundle': rows[0]['bundle_keys'] = ['unknown']
    elif fault == 'bundle_disagreement': rows[1]['bundle_keys'] = ['target', 'draft']
    adapter = SglangEngineAdapter(NS(_scheduler_init_result=NS(
        scheduler_infos=[dict(serving_participants=rows)])))
    if fault:
        with pytest.raises(ValueError):
            adapter.serving_bundle_keys()
    else:
        assert adapter.serving_bundle_keys() == ['engine']
        exported = adapter.serving_participants()
        exported[0]['owner']['id'] = 99
        assert rows[0]['owner']['id'] == 10


@pytest.mark.parametrize('attention_dp,expected', [(False, 11), (True, 3)])
def test_sglang_bridge_exports_native_identity_using_actual_launch_topology(monkeypatch, attention_dp, expected):
    from types import SimpleNamespace as NS
    from sglang.srt import runtime_context
    from sglang.srt.managers.scheduler import Scheduler
    from omni_flow.compute_flow.llm.backends.sglang.request_bridge import SchedulerBridge
    monkeypatch.setattr(runtime_context, 'get_parallel', lambda: NS(
        launch_world_rank=3, dp_rank=1, tp_size=4, pp_size=2,
        attn_dp_enabled=attention_dp, attn_dp_rank=1, num_dp_ranks=2))
    monkeypatch.setattr('sglang.srt.managers.scheduler.get_serving', lambda: NS(grpc_port=None))
    cache = NS(params_manager=NS(_native_client=NS(owner=(7, 19))), enable_omni_kv_cache=False)
    scheduler = NS(tp_worker=NS(model_runner=NS(request_cache=cache, model=NS(), model_config=NS(vocab_size=32000))),
                   draft_worker=None,
                   rust_server=None,
                   _hicache_l3_layout=lambda: None,
                   max_total_num_tokens=128, max_req_input_len=32, page_size=16, startup_time=0)
    bridge = object.__new__(SchedulerBridge)
    bridge.scheduler = scheduler
    scheduler.request_bridge = bridge
    rows = Scheduler.get_init_info(scheduler)['serving_participants']
    assert rows == [dict(participant=expected, owner=dict(epoch=7, id=19),
                         bundle_keys=['engine'], world_rank=3, dp_rank=1, kv_page_size=None,
                         input_token_domain={'ranges': [[0, 32000]]})]
    scheduler.request_bridge = None
    assert Scheduler.get_init_info(scheduler)['serving_participants'] == []
