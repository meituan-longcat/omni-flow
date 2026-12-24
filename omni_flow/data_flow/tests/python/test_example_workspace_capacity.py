"""Declared request capacities cover actual numerical forward tensor layouts."""
from types import SimpleNamespace
import pytest
import torch
from omni_flow.data_flow.client.forward.workspace import dense_layout_capacity


def tensor_capacity(tree):
    layout = []
    def visit(value):
        if isinstance(value, torch.Tensor):
            span = 0 if value.numel() == 0 else 1 + sum(
                (size - 1) * stride for size, stride in zip(value.shape, value.stride(), strict=True))
            layout.append(((span,), value.dtype))
        elif isinstance(value, dict):
            for child in value.values(): visit(child)
        elif isinstance(value, (tuple, list)):
            for child in value: visit(child)
    visit(tree)
    return dense_layout_capacity(layout)


@pytest.mark.parametrize('step', [0, 1])
def test_bagel_capacity_covers_cold_cfg_embeddings_and_warm_prefixes(step):
    from omni_flow.examples.bagel_pipeline.role_impl.bagel_diffusion import _BagelNumerics
    model = _BagelNumerics(SimpleNamespace(device='cpu', model_config={'hidden_size': 33}), None)
    generation = SimpleNamespace(digest='request')
    latent = torch.zeros((6, 64))
    prefix_lens = (0, 5, 7)
    layout = dict(query_rows=tuple(torch.ones(8, dtype=torch.int32) for _ in range(3)),
        prefix_lens=prefix_lens, latent_positions=torch.arange(6),
        prefix_ids=tuple(torch.ones(n, dtype=torch.int32) for n in prefix_lens),
        prefix_embs=tuple(torch.ones((n, 33), dtype=torch.bfloat16) for n in prefix_lens),
        prefix_masks=tuple(torch.ones(n, dtype=torch.bool) for n in prefix_lens),
        prefix_positions=tuple(torch.arange(n) for n in prefix_lens),
        rope_positions=prefix_lens, text_blocks=[])
    model._layouts[generation.digest] = layout
    values = dict(query_rows=[[1] * 8] * 3, prefix_len=11,
                  schedule=SimpleNamespace(steps=[SimpleNamespace(sigma=1)] * 2))
    plan = SimpleNamespace(slot_ids=torch.arange(36))
    input_bytes, output_bytes = model._forward_workspace_bounds(values, layout, latent, plan)
    rows, lengths, extras = model._forward_layout(generation, values, latent, step)
    actual = dict(input_ids=torch.cat(rows), slot_ids=torch.arange(sum(lengths)), extras=extras,
                  prefix_slot_ids=torch.arange(11 if step == 0 else 23))
    assert tensor_capacity(actual) <= input_bytes
    assert tensor_capacity(torch.empty((3 * latent.numel(), 1), dtype=torch.bfloat16)) <= output_bytes


@pytest.mark.parametrize('distilled', [False, True])
def test_hunyuan_capacity_covers_cfg_and_source_image_payload(distilled):
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_image3_diffusion import _HunyuanImage3Numerics
    model = _HunyuanImage3Numerics(None, None, image_token_id=99)
    latent = torch.zeros((1, 4, 1, 2), dtype=torch.bfloat16)
    # One VAE token, separator, one ViT token, then timestep + 2 generated tokens.
    private = [99, 7, 99]
    suffix = [8, 99, 99]
    values = dict(diffusion_params={'cfg_distilled': distilled},
        vae_latents=[torch.zeros((1, 14), dtype=torch.float32)[:, ::2]],
        image_embeds=[torch.zeros((1, 11), dtype=torch.bfloat16)],
        vae_spatial_shapes=torch.tensor([[1, 1]]), vit_spatial_shapes=torch.tensor([[1, 1]]))
    layouts = [dict(private_prefix_ids=private, suffix_ids=suffix, prefix_len=3)] * 2
    inputs, outputs = model._forward_workspace_bounds(values, layouts, latent, SimpleNamespace(slot_ids=torch.arange(12)))
    extras = model._extras(values, latent, 1, 0, private + suffix, 0, cache_metadata={})
    actual = dict(input_ids=torch.tensor(private + suffix, dtype=torch.int32),
                  slot_ids=torch.arange(6), extras=extras)
    assert tensor_capacity(actual) <= inputs
    assert tensor_capacity(torch.empty((2 * latent.numel(), 1), dtype=torch.bfloat16)) <= outputs


@pytest.mark.parametrize('action_count', [0, 5])
def test_cosmos_capacity_covers_actual_video_action_extras_and_negative_prefix(action_count):
    from omni_flow.examples.cosmos3.role_impl.diffusion import _Cosmos3Numerics
    model = object.__new__(_Cosmos3Numerics)
    model.runtime = SimpleNamespace(model_config={'hidden_size': 129})
    latent = dict(video=torch.zeros((1, 48, 2, 4, 4), dtype=torch.bfloat16),
        video_mask=torch.ones((1, 1, 2, 1, 1), dtype=torch.bfloat16),
        action=torch.zeros((1, action_count, 64), dtype=torch.bfloat16) if action_count else None,
        action_mask=torch.ones((1, action_count, 1), dtype=torch.bfloat16) if action_count else None)
    values = dict(prefix_len=3, negative_input_ids=list(range(17)))
    inputs, outputs = model._forward_workspace_bounds(SimpleNamespace(branches=[0, 1]), values, latent,
                                                      SimpleNamespace(slot_ids=torch.arange(64)))
    video, actions, positions = model._layout(latent, {}, 3, 'cpu')
    count = video + actions
    extras = model._model_extras(latent, 1, positions, 0)
    actual = dict(input_ids=torch.zeros(2 * count, dtype=torch.int32), slot_ids=torch.arange(2 * count),
                  prefix_slot_ids=torch.arange(20), extras={key: torch.cat([value, value]) if isinstance(value, torch.Tensor) else value for key, value in extras.items()})
    actual['extras']['output_row_ids'] = torch.zeros(2 * count, dtype=torch.int64)
    assert tensor_capacity(actual) <= inputs
    assert tensor_capacity(torch.empty((2 * (video * 192 + actions * 64), 1), dtype=torch.bfloat16)) <= outputs
    assert tensor_capacity(dict(input_ids=torch.zeros(17, dtype=torch.int32), slot_ids=torch.arange(17), prefix_slot_ids=torch.arange(16))) <= inputs


@pytest.mark.parametrize('fused', [False, True])
def test_smolvla_capacity_covers_fused_and_single_step_action_payload(fused):
    from omni_flow.examples.smolvla.role_impl.diffusion import _SmolVLANumerics
    from omni_flow.compute_flow.llm.resident_forward_spec import build_flow_euler_extras
    model = object.__new__(_SmolVLANumerics)
    latent = torch.zeros((1, 9, 13))
    inputs, outputs = model._forward_workspace_bounds(dict(chunk_size=9, prefix_len=23, prefix_valid_mask=[True] * 23), latent,
                                                      SimpleNamespace(slot_ids=torch.arange(9)))
    extras = dict(prefix_valid_mask=torch.ones((1, 23), dtype=torch.bool))
    if fused:
        extras = build_flow_euler_extras(extras, state=latent, model_input_key='actions', sigmas=[[1.0], [0.5]], deltas=[[-0.5], [-0.5]])
    else:
        extras.update(actions=latent, timesteps=torch.ones(1))
    actual = dict(input_ids=torch.zeros(9, dtype=torch.int32), slot_ids=torch.arange(9), prefix_slot_ids=torch.arange(23), extras=extras)
    assert tensor_capacity(actual) <= inputs
    assert tensor_capacity(torch.empty((latent.numel(), 1))) <= outputs


@pytest.mark.parametrize("mode", ["text_to_video", "policy", "inverse_dynamics"])
def test_cosmos_graph_output_declaration_matches_existing_numerical_dtype(mode):
    from omni_flow.examples.cosmos3.role_impl.diffusion import Cosmos3DiffusionBackend, _Cosmos3Numerics
    from omni_flow.compute_flow.diffusion.identity import RequestGeneration
    backend = object.__new__(Cosmos3DiffusionBackend)
    backend._new_diffusion_generation = lambda key: RequestGeneration(key, 0)
    backend._bundle = SimpleNamespace(adapter=SimpleNamespace(
        numerics=SimpleNamespace(kv_planner=SimpleNamespace(page_size=64)),
        register_graph_values=lambda *_: None))
    params = dict(mode=mode, guidance_scale=1, num_frames=5, height=32, width=32, action_chunk_size=4)
    values = dict(diffusion_params=params, prefix_len=2, prefix_hash_ids=[1, 2])
    request = backend._project_diffusion_request(SimpleNamespace(session_id="session", gc_id="dtype"), values)
    numerics = object.__new__(_Cosmos3Numerics)
    numerics.runtime = SimpleNamespace(device="cpu")
    latent = numerics._prepare_latent(request, values)
    final = numerics.final_value(request, values, SimpleNamespace(artifact=lambda _: SimpleNamespace(value=latent)))
    product = request.output.products[0]
    assert product.dtype == str(final.dtype).removeprefix("torch.") == "bfloat16"
    assert product.shape == tuple(final.shape)
