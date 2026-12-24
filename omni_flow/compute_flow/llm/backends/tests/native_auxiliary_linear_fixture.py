"""Tiny real SGLang recurrent target/draft kernels with dummy-initialized weights.

This fixture validates state/acceptance protocols, not pretrained accuracy or
native checkpoint weight loading. The target has one window layer; the draft has full attention plus recurrence.
"""


def build_checkpoint(directory, tp_size, *, draft_window=False):
    from sglang.srt.configs.inkling import InklingModelConfig, InklingMMConfig
    text = InklingModelConfig(
        vocab_size=128, padded_vocab_size=128, hidden_size=128,
        intermediate_size=128, dense_intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        head_dim=64, v_head_dim=64, d_rel=16, rel_extent=256,
        local_layer_ids=[1], mtp_local_layer_ids=[0] if draft_window else [], sliding_window_size=32,
        use_sconv=True, sconv_kernel_size=4, dense_mlp_idx=2, n_routed_experts=0,
        num_nextn_predict_layers=1, max_position_embeddings=256)
    config = InklingMMConfig(text_config=text, mtp_config={'n_layers': 1},
        architectures=['InklingForConditionalGeneration'])
    config.save_pretrained(directory)
    return None


def configure_native(config):
    config['weights']['max_weight_bytes'] = 256 * 1024


def configure_sglang_native(config):
    config['registration'].update(max_slots=32768, max_resources=64, max_pools=128)


def sglang_engine_kwargs(tp_size):
    if tp_size not in (1, 2):
        raise ValueError('auxiliary recurrence fixture supports TP1/TP2')
    return dict(load_format='dummy', max_total_tokens=2048, max_mamba_cache_size=24,
        speculative_algorithm='EAGLE', speculative_num_steps=1,
        speculative_eagle_topk=1, speculative_num_draft_tokens=2,
        enable_multi_layer_eagle=True, disable_cuda_graph=True,
        attention_backend='triton', chunked_prefill_size=32, context_length=256)


def validate_sglang_startup(adapter):
    for worker in adapter._serving_descriptors():
        fields = worker['state_checkpoint_fields']
        auxiliary = {name: spec for name, spec in fields.items() if name.startswith('auxiliary.')}
        assert auxiliary and len(fields) > len(auxiliary), fields
        assert worker['state_workspace_slots'] == {'auxiliary.0.linear_state': 1}
        assert set(worker['state_checkpoint_field_lookahead']) == set(auxiliary)
        assert set(worker['state_checkpoint_field_lookahead'].values()) == {1}
        assert all(spec['shape'] and all(d > 0 for d in spec['shape']) for spec in fields.values())
        print('INDEPENDENT_AUXILIARY_STATE_SCHEMA', worker['participant'], fields, flush=True)
