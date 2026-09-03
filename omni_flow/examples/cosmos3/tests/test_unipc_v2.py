from __future__ import annotations

import json

import torch

from omni_flow.examples.cosmos3.role_impl.unipc_v2 import CosmosUniPCSchedulerV2


def test_cosmos_v2_unipc_fixed_trace_golden() -> None:
    scheduler = CosmosUniPCSchedulerV2(
        num_inference_steps=8,
        shift=3.0,
        device="cpu",
    )
    assert scheduler.timesteps.tolist() == [999, 954, 899, 832, 749, 642, 499, 299]
    generator = torch.Generator().manual_seed(7)
    sample = torch.randn((1, 3, 4), generator=generator)
    for timestep in scheduler.timesteps:
        prediction = torch.randn(sample.shape, generator=generator)
        sample = scheduler.step(
            prediction, timestep, sample, return_dict=False
        )[0]
    expected = torch.tensor(
        [
            -0.90909898,
            1.47395647,
            1.36871946,
            -1.81770849,
            1.47491014,
            -1.27204216,
            0.32311288,
            1.61310196,
            0.19140543,
            -1.91602731,
            0.30292401,
            0.56464005,
        ]
    ).reshape_as(sample)
    assert torch.allclose(sample, expected, atol=1e-5, rtol=1e-5)


def test_cosmos_v2_unipc_honors_checkpoint_karras_flow_schedule(tmp_path) -> None:
    scheduler_dir = tmp_path / "scheduler"
    scheduler_dir.mkdir()
    (scheduler_dir / "scheduler_config.json").write_text(
        json.dumps(
            {
                "prediction_type": "flow_prediction",
                "predict_x0": True,
                "solver_order": 2,
                "solver_type": "bh2",
                "lower_order_final": True,
                "disable_corrector": [],
                "num_train_timesteps": 1000,
                "thresholding": False,
                "use_dynamic_shifting": False,
                "use_flow_sigmas": True,
                "use_karras_sigmas": True,
                "sigma_min": 0.147,
                "sigma_max": 200.0,
                "final_sigmas_type": "zero",
            }
        ),
        encoding="utf-8",
    )
    scheduler = CosmosUniPCSchedulerV2.from_model_root(
        tmp_path,
        num_inference_steps=35,
        # The official Karras branch does not apply the legacy flow shift.
        shift=3.0,
        device="cpu",
    )
    assert scheduler.timesteps.tolist() == [
        995, 994, 993, 992, 991, 990, 988, 986, 984, 981, 978, 975,
        970, 965, 958, 950, 941, 929, 915, 898, 877, 852, 822, 785,
        742, 693, 636, 572, 504, 432, 361, 292, 229, 174, 128,
    ]
    expected_sigmas = torch.tensor(
        [
            0.99502486, 0.99431717, 0.99349266, 0.99252933, 0.99140072,
            0.99007446, 0.98851132, 0.98666346, 0.98447222, 0.98186564,
            0.97875541, 0.97503257, 0.97056288, 0.96518081, 0.95868212,
            0.95081562, 0.94127321, 0.92967933, 0.91558081, 0.89843810,
            0.87762231, 0.85242277, 0.82207298, 0.78580523, 0.74294508,
            0.69305241, 0.63610464, 0.57269406, 0.50418139, 0.43272525,
            0.36111680, 0.29240865, 0.22942150, 0.17428450, 0.12816042,
            0.0,
        ]
    )
    assert torch.allclose(scheduler.sigmas, expected_sigmas, atol=1e-7, rtol=1e-7)


def test_cosmos_v2_unipc_honors_official_edge_model_card_override(tmp_path) -> None:
    scheduler_dir = tmp_path / "scheduler"
    scheduler_dir.mkdir()
    (scheduler_dir / "scheduler_config.json").write_text(
        json.dumps(
            {
                "prediction_type": "flow_prediction",
                "predict_x0": True,
                "solver_order": 2,
                "solver_type": "bh2",
                "lower_order_final": True,
                "disable_corrector": [],
                "num_train_timesteps": 1000,
                "thresholding": False,
                "use_dynamic_shifting": False,
                "use_flow_sigmas": True,
                "use_karras_sigmas": True,
                "shift_terminal": None,
                "final_sigmas_type": "zero",
            }
        ),
        encoding="utf-8",
    )
    scheduler = CosmosUniPCSchedulerV2.from_model_root(
        tmp_path,
        num_inference_steps=20,
        shift=12.0,
        device="cpu",
        use_karras_sigmas=False,
    )
    assert scheduler.timesteps.tolist() == [
        999, 995, 990, 985, 979, 973, 965, 957, 947, 936,
        923, 907, 889, 866, 837, 800, 750, 680, 573, 391,
    ]
    expected_sigmas = torch.tensor(
        [
            0.99999899, 0.99563777, 0.99083579, 0.98552406,
            0.97961682, 0.97300804, 0.96556479, 0.95711839,
            0.94745147, 0.93627876, 0.92321879, 0.90774924,
            0.88913548, 0.86631048, 0.83766282, 0.80063862,
            0.75093496, 0.68069267, 0.57386607, 0.39181006, 0.0,
        ]
    )
    assert torch.allclose(scheduler.sigmas, expected_sigmas, atol=1e-7, rtol=1e-7)
