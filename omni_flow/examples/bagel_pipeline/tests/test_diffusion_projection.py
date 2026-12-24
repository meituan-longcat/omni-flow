from types import SimpleNamespace
import asyncio

import pytest
import torch

from omni_flow.compute_flow.diffusion.identity import RequestGeneration, stable_digest
from omni_flow.examples.bagel_pipeline.role_impl.bagel_diffusion import BagelDiffusionBackend


@pytest.mark.parametrize("with_image", [False, True])
def test_projection_uses_materialized_history_for_cfg_prefixes(with_image):
    backend = object.__new__(BagelDiffusionBackend)
    backend._new_diffusion_generation = lambda key: RequestGeneration(key, 0)
    blocks = [{"start": 1, "end": 3}] if with_image else []
    condition = {
        "joined_input_ids": torch.tensor([[10, 11, 12, 13]]),
        "joined_emb": torch.zeros(1, 4, 8),
        "prefix_hash_ids": (20, 21, 22, 23),
        "history_extra_metadata": {"bagel": {
            "version": 1, "blocks": blocks,
            "rounds": [{"source_end": 3, "end": 4}],
        }},
    }
    async def condition_inputs(generation, values, prefix_len):
        return condition
    backend._condition_inputs_async = condition_inputs
    registered = []
    backend._bundle = SimpleNamespace(adapter=SimpleNamespace(
        numerics=SimpleNamespace(kv_planner=SimpleNamespace(page_size=64)),
        register_graph_values=lambda generation, values: registered.append(values),
    ))
    request = asyncio.run(backend._project_diffusion_request_async(
        SimpleNamespace(session_id="session", gc_id="request"),
        {"cond_input_ids": [[100, 101, 102]] * 3, "prefix_len": 4,
         "joined_input_ids": torch.tensor([[99]]),
         "diffusion_params": {"height": 16, "width": 16, "num_inference_steps": 2}},
    ))
    cond, text_uncond, image_uncond = request.branches
    assert cond.prefix_ref.prefix_length == 4
    assert cond.prefix_ref.content_digest == stable_digest("bagel/prefix", (20, 21, 22, 23))
    assert text_uncond.full_input_ids == (10, 11, 12, 100, 101, 102)
    expected_image_prefix = (10, 13) if with_image else (10, 11, 12, 13)
    assert image_uncond.full_input_ids == expected_image_prefix + (100, 101, 102)
    assert registered[0]["joined_input_ids"] is condition["joined_input_ids"]


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_initial_noise_preserves_explicit_seed_and_global_rng(seed):
    from omni_flow.examples.bagel_pipeline.role_impl.bagel_diffusion import _seeded_initial_noise
    before = torch.random.get_rng_state()
    first = _seeded_initial_noise(8, seed, "cpu")
    _seeded_initial_noise(8, seed + 1, "cpu")
    second = _seeded_initial_noise(8, seed, "cpu")
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert torch.equal(before, torch.random.get_rng_state())
    assert not torch.equal(first, _seeded_initial_noise(8, seed + 1, "cpu"))

@pytest.mark.parametrize(
    ("backend", "text_scale", "img_scale", "expected_rows"),
    [
        ("none", 4.0, 1.5, (3, 3, 1)),
        ("none", 4.0, 1.0, (3, 2, 1)),
        ("none", 1.0, 2.0, (3, 1, 1)),
        ("cache_dit", 4.0, 1.5, (3, 3, 3)),
    ],
)
def test_guidance_row_plan_tracks_predictions_and_preserves_private_kv(
    backend, text_scale, img_scale, expected_rows,
):
    from omni_flow.control_flow.sdk.protocol import RequestKey
    from omni_flow.examples.bagel_pipeline.role_impl.bagel_diffusion import _BagelNumerics

    runtime = SimpleNamespace(device="cpu", model_config={"hidden_size": 4},
                              cache_acceleration_config=SimpleNamespace(backend=backend))
    numerics = _BagelNumerics(runtime, SimpleNamespace(page_size=64))
    generation = RequestGeneration(RequestKey("session", "graph"))
    names = ("cond", "text_uncond", "image_uncond")
    request = SimpleNamespace(request_generation=generation,
                              output=SimpleNamespace(primary_product_id="image"),
                              branches=tuple(SimpleNamespace(branch_id=name) for name in names))
    latent = torch.ones((1, 64))
    schedule = SimpleNamespace(steps=[SimpleNamespace(sigma=s) for s in (1., .7, .4)])
    values = dict(query_rows=((100, 151655, 102),) * 3,
                  joined_input_ids=torch.tensor([10, 11]),
                  joined_emb=torch.zeros(2, 4), token_grid=(1, 1),
                  history_extra_metadata={"bagel": {"version": 1, "blocks": [],
                                                    "rounds": [{"source_end": 1, "end": 2}]}},
                  cfg_interval=(.4, .7), cfg_text_scale=text_scale, cfg_img_scale=img_scale,
                  prefix_len=2, schedule=schedule)
    numerics._prepare_layout(request, values, latent)
    numerics._slot_plans[generation.digest] = SimpleNamespace(row_views=((), (), ()))
    state = SimpleNamespace(solver_state={"schedule": schedule})
    for step, count in enumerate(expected_rows):
        context = SimpleNamespace(iteration_index=step, inputs=(),
                                  input=lambda name: SimpleNamespace(value=latent))
        plan = numerics.plan_leaf(request, values, state, SimpleNamespace(context=context))
        assert tuple(row.row_key.branch_id for row in plan.forward_rows) == names[:count]
        assert plan.demand.physical_rows == count
        assert plan.demand.private_kv_pages == 3
        assert plan.demand.output_bytes == count * latent.numel() * latent.element_size()
        rows, lens, extras = numerics._forward_layout(
            generation, values, latent, step, tuple(range(count)),
        )
        assert len(rows) == count and sum(lens) == plan.demand.current_tokens
        assert extras["bagel_target_mask"].sum().item() == count


def test_guidance_reducer_rejects_missing_live_predictions_and_preserves_fp32():
    from omni_flow.examples.bagel_pipeline.role_impl.diffusion_v2_adapter import bagel_cfg_reduce

    cond = torch.ones(2, 3, dtype=torch.bfloat16)
    kwargs = dict(cfg_img_scale=1.5, cfg_renorm_type="global", cfg_renorm_min=0.)
    result = bagel_cfg_reduce(cond, cfg_text_scale=1., **kwargs)
    torch.testing.assert_close(result, cond.float(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="text-unconditional"):
        bagel_cfg_reduce(cond, cfg_text_scale=4., **kwargs)
    with pytest.raises(ValueError, match="image-unconditional"):
        bagel_cfg_reduce(cond, cond, cfg_text_scale=4., **kwargs)


def test_fused_guidance_rows_pack_prefix_slots_and_split_predictions_in_order():
    from omni_flow.compute_flow.diffusion.artifacts import ArtifactKind, ArtifactSpec
    from omni_flow.examples.bagel_pipeline.role_impl.bagel_diffusion import _BagelNumerics

    def forward(slot_plans, callback, **kwargs):
        assert len(slot_plans) == 2
        assert kwargs["extend_prefix_lens"] == [2, 2, 1]
        assert kwargs["extend_seq_lens"] == [3, 3, 3]
        assert kwargs["prefix_slot_ids"].tolist() == [50, 51, 150, 151, 103]
        assert kwargs["slot_ids"].tolist() == [0, 1, 2, 100, 101, 102, 104, 105, 106]
        assert kwargs["req_pool_indices"] == [0, 1, 2]
        assert kwargs["output_shape"] == [3 * 64, 1]
        return torch.arange(3 * 64, dtype=torch.bfloat16)

    runtime = SimpleNamespace(device="cpu", forward_async=None)
    numerics = _BagelNumerics(runtime, SimpleNamespace(forward=forward))
    output = ArtifactSpec("noise", ArtifactKind.NOISE_PREDICTION, (1, 64), "bfloat16")
    plans = []
    for index, branch_ids in enumerate((("cond",), ("cond", "text_uncond"))):
        generation = SimpleNamespace(digest=str(index))
        query_rows = (torch.arange(3),) * 3
        numerics._layouts[generation.digest] = dict(
            query_rows=query_rows, prefix_lens=(0, 1, 2), latent_positions=torch.tensor([0]),
            rope_positions=(2, 1, 2),
        )
        numerics._slot_plans[generation.digest] = SimpleNamespace(
            slot_ids=100 * index + torch.arange(12),
            prefix_slot_ids=100 * index + torch.tensor([50, 51]),
        )
        values = {"condition.ready": dict(query_rows=query_rows, prefix_len=2),
                  "latent.loop": torch.ones((1, 64)),
                  "timestep.schedule": SimpleNamespace(steps=[SimpleNamespace(sigma=.5)] * 2)}
        inputs = tuple(SimpleNamespace(spec=SimpleNamespace(name=k), value=v) for k, v in values.items())
        rows = tuple(SimpleNamespace(inputs=inputs, row_key=SimpleNamespace(branch_id=name),
                                     metadata={"step_index": 1}) for name in branch_ids)
        plans.append(SimpleNamespace(rows=rows, plan_id=str(index), request_generation=generation,
                                     operation=SimpleNamespace(outputs=(output,))))
    result = numerics.batch_forward(runtime, SimpleNamespace(plans=plans, batch_id="mixed"))
    assert len(result["0"]) == 1 and len(result["1"]) == 2
    chunks = [item[0].value.flatten() for key in ("0", "1") for item in result[key]]
    torch.testing.assert_close(torch.cat(chunks), torch.arange(3 * 64, dtype=torch.bfloat16))


def test_t2i_aliases_image_uncond_to_cond_for_two_branch_cfg():
    from omni_flow.control_flow.sdk.protocol import RequestKey
    from omni_flow.examples.bagel_pipeline.role_impl.bagel_diffusion import _BagelNumerics

    runtime = SimpleNamespace(device="cpu", model_config={"hidden_size": 4},
                              cache_acceleration_config=SimpleNamespace(backend="none"))
    numerics = _BagelNumerics(runtime, SimpleNamespace(page_size=64))
    generation = RequestGeneration(RequestKey("session", "t2i-alias"))
    names = ("cond", "text_uncond", "image_uncond")
    request = SimpleNamespace(request_generation=generation,
                              output=SimpleNamespace(primary_product_id="image"),
                              branches=tuple(SimpleNamespace(branch_id=name) for name in names))
    latent = torch.ones((1, 64))
    schedule = SimpleNamespace(steps=[SimpleNamespace(sigma=s) for s in (1.0, 0.7, 0.3)])
    values = dict(query_rows=((100, 151655, 102),) * 3,
                  joined_input_ids=torch.tensor([10, 11]),
                  joined_emb=torch.zeros(2, 4), token_grid=(1, 1),
                  history_extra_metadata={"bagel": {"version": 1, "blocks": [],
                                                    "rounds": [{"source_end": 0, "end": 2}],
                                                    "rope_length": 2}},
                  cfg_interval=(0.4, 1.0), cfg_text_scale=4.0, cfg_img_scale=1.5,
                  cfg_renorm_min=0.0, cfg_renorm_type="global",
                  prefix_len=2, schedule=schedule)
    layout = numerics._prepare_layout(request, values, latent)
    assert layout["image_uncond_aliases_cond"] is True
    assert layout["guided_branches"] == ("cond", "text_uncond")
    numerics._slot_plans[generation.digest] = SimpleNamespace(row_views=((), (), ()))
    state = SimpleNamespace(solver_state={"schedule": schedule})
    for step, expected in ((0, ("cond", "text_uncond")), (1, ("cond", "text_uncond")), (2, ("cond",))):
        context = SimpleNamespace(iteration_index=step, inputs=(),
                                  input=lambda name: SimpleNamespace(value=latent))
        plan = numerics.plan_leaf(request, values, state, SimpleNamespace(context=context))
        assert tuple(row.row_key.branch_id for row in plan.forward_rows) == expected
    # Step 0 has no private prefix, so it takes the full-extend FA3 fast path
    _rows, lens, extras = numerics._forward_layout(generation, values, latent, 0, (0, 1))
    assert lens == [3, 3]
    assert extras["skip_kv_cache_write"] is True


def test_i2i_shares_cond_prefix_kv_for_text_uncond():
    from omni_flow.control_flow.sdk.protocol import RequestKey
    from omni_flow.examples.bagel_pipeline.role_impl.bagel_diffusion import _BagelNumerics

    runtime = SimpleNamespace(device="cpu", model_config={"hidden_size": 4},
                              cache_acceleration_config=SimpleNamespace(backend="none"))
    numerics = _BagelNumerics(runtime, SimpleNamespace(page_size=64))
    generation = RequestGeneration(RequestKey("session", "i2i-share"))
    names = ("cond", "text_uncond", "image_uncond")
    request = SimpleNamespace(request_generation=generation,
                              output=SimpleNamespace(primary_product_id="image"),
                              branches=tuple(SimpleNamespace(branch_id=name) for name in names))
    latent = torch.ones((1, 64))
    schedule = SimpleNamespace(steps=[SimpleNamespace(sigma=s) for s in (1.0, 0.7)])
    values = dict(query_rows=((100, 151655, 102),) * 3,
                  joined_input_ids=torch.tensor([151652, 151655, 151653, 10, 11]),
                  joined_emb=torch.zeros(5, 4), token_grid=(1, 1),
                  history_extra_metadata={"bagel": {"version": 1,
                                                    "blocks": [{"start": 0, "end": 3, "rope_position": 0}],
                                                    "rounds": [{"source_end": 3, "end": 5}],
                                                    "rope_length": 3}},
                  cfg_interval=(0.4, 1.0), cfg_text_scale=4.0, cfg_img_scale=2.0,
                  prefix_len=5, schedule=schedule)
    layout = numerics._prepare_layout(request, values, latent)
    assert layout["image_uncond_aliases_cond"] is False
    assert layout["share_text_uncond_kv"] is True
    assert layout["shared_text_uncond_len"] == 3
    assert layout["prefix_lens"] == (0, 0, 2)
    slot_plan = SimpleNamespace(
        slot_ids=torch.arange(11),
        prefix_slot_ids=torch.tensor([50, 51, 52, 53, 54]),
    )
    prefix_lens, _slots, prefix_slots = numerics._static_slot_cache(layout, slot_plan, (0, 1, 2), 3, 5)
    assert prefix_lens == [5, 3, 2]
    assert prefix_slots.tolist() == [50, 51, 52, 53, 54, 50, 51, 52, 6, 7]


def test_fused_segments_freeze_cleanly_in_request_parameters():
    from omni_flow.control_flow.sdk.protocol import RequestKey
    from omni_flow.examples.bagel_pipeline.role_impl.bagel_diffusion import _BagelNumerics

    runtime = SimpleNamespace(device="cpu", model_config={"hidden_size": 4},
                              cache_acceleration_config=SimpleNamespace(backend="none"))
    numerics = _BagelNumerics(runtime, SimpleNamespace(page_size=64))
    numerics._max_request_batch_size = 1
    generation = RequestGeneration(RequestKey("session", "fused-freeze"))
    request = SimpleNamespace(
        request_generation=generation,
        sampling=SimpleNamespace(num_steps=10),
        stream=SimpleNamespace(),
    )
    values = dict(
        joined_input_ids=torch.tensor([10, 11]),
        history_extra_metadata={"bagel": {"version": 1, "blocks": [],
                                          "rounds": [{"source_end": 0, "end": 2}],
                                          "rope_length": 2}},
        cfg_interval=(0.4, 1.0), cfg_text_scale=4.0, cfg_img_scale=1.5,
        timestep_shift=3.0, prefix_len=2,
    )
    params = numerics.request_parameters(request, values)
    segments = params["bagel_fused_segments"]
    assert params["request"]["num_steps"] == len(segments)
    assert sum(len(seg["step_indices"]) for seg in segments) == 10
    assert any(seg["kind"] == "fused" for seg in segments)
