import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.decoder.vae_decoder.diffusion import (
    DiffusionVaeDecoderRole,
)
from omni_flow.compute_flow.utils import sglang_multimodal as _common
from omni_flow.examples.hunyuan_image3_pipeline.decoder.vae import (
    HunyuanImage3VaeDecoderRole,
)


def test_registry_free_server_args_do_not_resolve_model_index(monkeypatch):
    class FakePipelineConfig:
        def __init__(self, *, model_path):
            self.model_path = model_path

    class FakeServerArgs:
        @classmethod
        def from_kwargs(cls, **_kwargs):
            raise AssertionError("registry-backed from_kwargs must not be called")

        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    server_args_module = ModuleType(
        "sglang.multimodal_gen.runtime.server_args"
    )
    server_args_module.ServerArgs = FakeServerArgs
    pipeline_config_module = ModuleType(
        "sglang.multimodal_gen.configs.pipeline_configs.base"
    )
    pipeline_config_module.PipelineConfig = FakePipelineConfig
    monkeypatch.setitem(
        sys.modules,
        "sglang.multimodal_gen.runtime.server_args",
        server_args_module,
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.multimodal_gen.configs.pipeline_configs.base",
        pipeline_config_module,
    )

    args = _common.build_diff_server_args(
        {"model_path": "/models/transformers-layout"},
        resolve_pipeline_config=False,
    )

    assert args.model_path == "/models/transformers-layout"
    assert args.pipeline_config.model_path == "/models/transformers-layout"


def test_hunyuan_decoder_selects_registry_free_server_args(monkeypatch):
    role = object.__new__(HunyuanImage3VaeDecoderRole)
    role.backend_params = {
        "model_path": "/models/hunyuan-image-3",
        "vae_enable_tiling": False,
    }
    captured = {}

    def fake_build(diff_kwargs, *, resolve_pipeline_config):
        captured["diff_kwargs"] = diff_kwargs
        captured["resolve_pipeline_config"] = resolve_pipeline_config
        return SimpleNamespace()

    monkeypatch.setattr(_common, "build_diff_server_args", fake_build)
    monkeypatch.setattr(role, "_ensure_pipeline", lambda: None)

    role._initialize_decoder()

    assert captured == {
        "diff_kwargs": {"model_path": "/models/hunyuan-image-3"},
        "resolve_pipeline_config": False,
    }


def test_standard_decoder_keeps_registry_pipeline_resolution():
    assert DiffusionVaeDecoderRole.resolve_pipeline_config_from_registry is True


def test_decoder_converts_only_matching_3d_convolution_weights():
    class FakeVae(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv3d = torch.nn.Conv3d(4, 8, 3)
            self.conv2d = torch.nn.Conv2d(4, 8, 3)

    role = object.__new__(DiffusionVaeDecoderRole)
    role._vae_memory_format = "channels_last_3d"
    vae = FakeVae()

    role._configure_vae_memory_format(vae)

    assert vae.conv3d.weight.is_contiguous(memory_format=torch.channels_last_3d)
    assert vae.conv2d.weight.is_contiguous()


def test_decoder_rejects_memory_format_without_matching_convolution():
    role = object.__new__(DiffusionVaeDecoderRole)
    role._vae_memory_format = "channels_last_3d"

    with pytest.raises(ValueError, match="contains no compatible convolutions"):
        role._configure_vae_memory_format(torch.nn.Conv2d(4, 8, 3))


def test_decoder_applies_configured_spatial_tile_geometry():
    class FakeVae:
        ffactor_spatial = 16
        tile_sample_min_size = 384
        tile_latent_min_size = 24
        tile_overlap_factor = 0.125

        def enable_tiling(self, *, use_tiling):
            self.tiling_enabled = use_tiling

    role = object.__new__(DiffusionVaeDecoderRole)
    role._vae_enable_tiling = True
    role._vae_tile_sample_min_size = 640
    role._vae_tile_overlap_factor = 0.125
    vae = FakeVae()

    role._configure_vae_tiling(vae)

    assert vae.tile_sample_min_size == 640
    assert vae.tile_latent_min_size == 40
    assert vae.tile_overlap_factor == 0.125
    assert vae.tiling_enabled is True


def test_decoder_rejects_tile_size_not_aligned_to_spatial_factor():
    role = object.__new__(DiffusionVaeDecoderRole)
    role._vae_enable_tiling = True
    role._vae_tile_sample_min_size = 610
    role._vae_tile_overlap_factor = None
    vae = SimpleNamespace(
        ffactor_spatial=16,
        tile_sample_min_size=384,
        tile_latent_min_size=24,
    )

    try:
        role._configure_vae_tiling(vae)
    except ValueError as exc:
        assert "divisible by ffactor_spatial=16" in str(exc)
    else:
        raise AssertionError("misaligned VAE tile size must be rejected")


def test_hunyuan_decoder_rejects_rounding_that_changes_output_geometry():
    role = object.__new__(HunyuanImage3VaeDecoderRole)
    role._vae_enable_tiling = True
    vae = SimpleNamespace(
        ffactor_spatial=16,
        tile_sample_min_size=608,
        tile_latent_min_size=38,
        tile_overlap_factor=0.125,
    )

    try:
        role._validate_tile_geometry(vae)
    except ValueError as exc:
        assert "changes decoded spatial size" in str(exc)
    else:
        raise AssertionError("inconsistent Hunyuan tile strides must be rejected")


def test_hunyuan_decoder_accepts_exact_tile_geometry():
    role = object.__new__(HunyuanImage3VaeDecoderRole)
    role._vae_enable_tiling = True
    vae = SimpleNamespace(
        ffactor_spatial=16,
        tile_sample_min_size=640,
        tile_latent_min_size=40,
        tile_overlap_factor=0.125,
    )

    role._validate_tile_geometry(vae)


@pytest.mark.parametrize('degree', [None, 1, 2, 4])
def test_distributed_initialization_uses_actual_021_cfg_degree(monkeypatch, degree):
    import ast
    import inspect
    from pathlib import Path

    path = Path(__file__).resolve().parents[5] / 'sglang/python/sglang/multimodal_gen/runtime/distributed/parallel_state.py'
    tree = ast.parse(path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == 'maybe_init_distributed_environment_and_model_parallel')
    function.body = [ast.Pass()]
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(path), 'exec'), namespace)
    signature = inspect.signature(namespace[function.name])
    calls = []

    def initialize(**kwargs):
        signature.bind(**kwargs)
        calls.append(kwargs)

    module = ModuleType('sglang.multimodal_gen.runtime.distributed')
    module.maybe_init_distributed_environment_and_model_parallel = initialize
    module.model_parallel_is_initialized = lambda: False
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'):
        monkeypatch.delenv(key, raising=False)
    _common.maybe_init_distributed(SimpleNamespace(cfg_parallel_degree=degree), 'test')
    assert len(calls) == 1
    assert calls[0]['cfg_degree'] == (degree or 1)
    assert calls[0]['tp_size'] == calls[0]['sp_size'] == 1
    assert calls[0]['dp_size'] == 1
