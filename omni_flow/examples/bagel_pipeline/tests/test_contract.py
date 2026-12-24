import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

from omni_flow.compute_flow.utils.attention_masks import (
    FULL_EXTEND_ATTENTION_KEY,
    materialize_compact_attention_mask,
)

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.compute_flow.encoder.output import declared_output_device
from omni_flow.compute_flow.encoder.vision_encoder.base import VisionEncoderBatch
from omni_flow.control_flow.sdk.graph import ABC_MERGE_GROUP, compile_graph
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.examples.bagel_pipeline.entry import Entry
from omni_flow.examples.bagel_pipeline.request import (
    build_payload,
    forward_validated_stream,
)
from omni_flow.examples.bagel_pipeline.role_impl.bagel_diffusion import (
    _BagelNumerics,
)
from omni_flow.examples.bagel_pipeline.role_impl.bagel_llm import BagelLlmBackend
from omni_flow.examples.bagel_pipeline.role_impl.vision_hook import (
    BagelVisionEncoderHook,
)
from omni_flow.examples.bagel_pipeline.role_impl.modeling.bagel import (
    ATTENTION_BLOCK_IDS_KEY,
    build_bagel_joint_full_mask,
)


ROOT = Path(__file__).parents[1]


def _source(relative):
    return ROOT.joinpath(relative).read_text(encoding="utf-8")


def test_ci_entry_admission_has_headroom_over_mixed_baseline():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text())
    manifest = yaml.safe_load((root / "ci/ci.yaml").read_text())
    baseline_root = root / "ci/baselines"
    catalog = json.loads((baseline_root / "index.json").read_text())
    entry = next(
        item for item in catalog["active"]
        if item["key"].endswith("--performance--mixed_batch--all_suites")
    )
    baseline = json.loads((baseline_root / entry["path"]).read_text())
    admission = manifest["execution"]["max_service_concurrency"]
    assert config["entry"]["max_running_requests"] > admission
    assert baseline["dimensions"]["service_request_queue"]["max_concurrency"] == admission


def test_python_sources_parse_and_do_not_use_legacy_backends():
    forbidden = ("LlmBackboneHook", "direct_model_backend", "import vllm")
    for path in ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(path))
        if path.name != "test_contract.py":
            assert all(term not in source for term in forbidden), path


def test_resource_uses_concrete_native_sglang_roles():
    resource = yaml.safe_load(_source("resource.yaml"))
    roles = {
        role["name"]: role
        for role in resource["resources"]["resource_groups"][0]["roles"]
    }
    assert roles["llm"]["role_class"].endswith("bagel_llm.BagelLlmBackend")
    assert roles["diffusion"]["role_class"].endswith(
        "bagel_diffusion.BagelDiffusionBackend"
    )
    for name in ("llm", "diffusion"):
        env = roles[name]["ray_actor_options"]["env_vars"]
        assert env["SGLANG_EXTERNAL_MODEL_PACKAGE"].endswith("role_impl.modeling")
        assert roles[name]["resource"]["accelerator"] == 1
        assert roles[name]["resource"]["layer"] == 0

    config = yaml.safe_load(_source("config.yaml"))
    assert config["llm"]["backend_params"]["tp_size"] == 1
    assert config["diffusion"]["llm_backbone_params"]["tensor_parallel_size"] == 1
    assert config["diffusion"]["runtime"]["max_batch_size"] == 1
    diffusion_backbone = config["diffusion"]["llm_backbone_params"]
    for backend in (config["llm"]["backend_params"], diffusion_backbone):
        assert not backend.get("enable_deterministic_inference", False)
        assert not backend.get("disable_overlap_schedule", False)
        assert backend["disable_piecewise_cuda_graph"] is True
    assert diffusion_backbone["quantization"] == "fp8"
    cache_dit = diffusion_backbone["cache_acceleration"]["cache_dit"]
    assert cache_dit["threshold"] == 0.1
    assert cache_dit["max_continuous_skips"] == 2
    overrides = config["llm"]["backend_params"]["json_model_override_args"]
    assert overrides["sparse_route_mlp"] is True
    assert overrides["sparse_route_attention"] is True


def test_local_resource_disables_optional_cpu_l2_tier():
    resource = yaml.safe_load(_source("resource.yaml"))
    memory_manager = resource["resources"]["resource_groups"][0]["memory_manager"]
    assert memory_manager["global_params_cpu_radio"] == 0.0


def test_config_selects_llm_config_and_external_architecture():
    config = yaml.safe_load(_source("config.yaml"))
    llm = config["llm"]["backend_params"]
    assert llm["decrypted_config_file"] == "llm_config.json"
    override = llm["json_model_override_args"]
    assert override["omni_architectures"] == ["OmniFlowBagelForConditionalGeneration"]
    assert override["qk_norm"] is True
    assert override["max_latent_size"] == 64
    assert config["diffusion"]["model_class"].endswith(
        ".OmniFlowBagelForConditionalGeneration"
    )


def test_bagel_runtime_is_bundled_with_the_pipeline():
    runtime_modules = {
        "bagel_embeddings.py",
        "bagel_preprocessing.py",
        "bagel_vae.py",
        "bagel_vision.py",
    }
    role_impl = ROOT / "role_impl"
    assert runtime_modules <= {path.name for path in role_impl.glob("bagel_*.py")}
    assert not ROOT.joinpath("BAGEL_LICENSE").exists()
    for module in runtime_modules:
        assert "Copyright" in ROOT.joinpath("role_impl", module).read_text()
    assert not ROOT.joinpath("bagel").exists()
    assert "OMNI_FLOW_BAGEL_SOURCE" not in _source("start.sh")
    start = _source("start.sh")
    assert "OMNI_FLOW_LOG_DIR" in start
    assert "OMNI_FLOW_SHM_PREFIX" in start
    assert "/dev/shm/omni_flow_${USER}_bagel" in start
    assert 'LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/omni_flow.log}"' in start
    assert '> "${LOG_FILE}" 2>&1' in start
    config = yaml.safe_load(_source("config.yaml"))
    assert all(
        "source_path" not in section.get("backend_params", {})
        for section in config.values()
        if isinstance(section, dict)
    )


def test_model_owning_roles_use_compute_flow_managed_loading():
    vision = _source("role_impl/vision_hook.py")
    vae_encoder = _source("role_impl/vae_hook.py")
    decoder = _source("role_impl/decoder.py")
    assert 'weight_root=f"{self.model_path}::bagel_vision"' in vision
    assert 'weight_root=f"{self.model_path}::bagel_vae"' in vae_encoder
    assert 'weight_root=f"{self.model_path}::bagel_vae"' in decoder
    assert "self.load_managed_model(" in vision
    assert vae_encoder.count("self.load_managed_model(") == 2
    assert "self.load_managed_model(" in decoder


def test_vision_output_uses_the_available_cross_role_cpu_pool():
    hook = object.__new__(BagelVisionEncoderHook)
    hook.device = torch.device("cuda:0")
    batch = VisionEncoderBatch(
        tensors={}, token_lengths=torch.tensor([2, 1], dtype=torch.int32)
    )

    results = hook.split(torch.zeros(3, 4), batch)

    assert [result.token_count for result in results] == [2, 1]
    assert [result.embedding.device.type for result in results] == ["cpu", "cpu"]
    assert [declared_output_device(result.embedding) for result in results] == [
        "cpu",
        "cpu",
    ]


def test_vae_checkpoint_loading_is_strict_and_in_place():
    source = _source("role_impl/bagel_vae.py")
    assert "load_state_dict(state, strict=True)" in source
    assert "assign=True" not in source


def test_external_model_has_both_mot_routes_and_native_weight_mapping():
    source = _source("role_impl/modeling/bagel.py")
    common = ROOT.parents[1].joinpath(
        "compute_flow/utils/modeling/sglang_mot.py"
    ).read_text(encoding="utf-8")
    for term in (
        "vae2llm",
        "llm2vae",
        "time_embedder",
        "latent_pos_embed",
        "EntryClass = [OmniFlowBagelForConditionalGeneration]",
    ):
        assert term in source
    for term in (
        "qkv_proj_moe_gen", "mlp_moe_gen", "norm_moe_gen", "RadixAttention",
    ):
        assert term in common
    assert "class BagelMLP" not in source
    assert "class BagelAttention" not in source
    assert 'name.startswith("language_model.")' in common


def test_joint_full_mask_keeps_resident_condition_prefix_visible():
    forward_batch = SimpleNamespace(
        request_cache_input={
            ATTENTION_BLOCK_IDS_KEY: torch.tensor([7, 7, 7]),
            "custom_mask_required": True,
        },
        seq_lens=torch.tensor([5]),
        extend_seq_lens=torch.tensor([3]),
    )
    ctx = SimpleNamespace(
        device=torch.device("cpu"),
        enable_deterministic=False,
        mask_indptr_buf=None,
    )

    compact = build_bagel_joint_full_mask(
        forward_batch,
        torch.tensor([0, 3]),
        1,
        ctx,
    )
    flat_mask, indptr = materialize_compact_attention_mask(
        compact,
        torch.tensor([0, 3]),
        forward_batch.seq_lens,
        forward_batch.extend_seq_lens,
    )
    mask = flat_mask.reshape(3, 5)

    # The first two columns are resident prompt/reference KV.  Custom masking
    # only changes attention inside the three-token joint-full extend window.
    assert mask[:, :2].all()
    assert mask[:, 2:].all()
    assert indptr.tolist() == [0, 15]
    assert compact.block_ids.numel() == 3


def test_joint_full_mask_uses_generic_full_extend_fast_path():
    forward_batch = SimpleNamespace(
        request_cache_input={
            FULL_EXTEND_ATTENTION_KEY: True,
            "custom_mask_required": True,
        },
    )
    ctx = SimpleNamespace(device=torch.device("cpu"))
    compact = build_bagel_joint_full_mask(
        forward_batch, torch.tensor([0, 3]), 1, ctx,
    )
    assert compact.full_attention is True
    assert all(value is None for value in compact.tensors())


def test_diffusion_reuses_layout_and_omits_consumed_condition_tensors():
    numerics = object.__new__(_BagelNumerics)
    numerics.runtime = SimpleNamespace(
        device=torch.device("cpu"),
        model_config={"hidden_size": 8, "max_latent_size": 4},
    )
    generation = SimpleNamespace(digest="generation")
    query_rows = tuple(
        torch.tensor([1, 151655, 151655, 151655, 151655, 2])
        for _ in range(3)
    )
    numerics._layouts = {
        generation.digest: {
            "query_rows": query_rows,
            "prefix_ids": (
                torch.empty(0, dtype=torch.int32),
                torch.tensor([10, 11], dtype=torch.int32),
                torch.tensor([12], dtype=torch.int32),
            ),
            "prefix_embs": (
                torch.empty((0, 8), dtype=torch.bfloat16),
                torch.ones((2, 8), dtype=torch.bfloat16),
                torch.full((1, 8), 2, dtype=torch.bfloat16),
            ),
            "prefix_masks": (
                torch.empty(0, dtype=torch.bool),
                torch.tensor([True, False]),
                torch.tensor([True]),
            ),
            "prefix_lens": (0, 2, 1),
            "text_blocks": [],
            "prefix_positions": (
                None,
                torch.tensor([0, 1]),
                torch.tensor([0]),
            ),
            "rope_positions": (3, 2, 1),
            "grid": (2, 2),
            "latent_positions": torch.tensor([0, 1, 4, 5]),
        }
    }
    schedule = SimpleNamespace(
        steps=[SimpleNamespace(sigma=1.0), SimpleNamespace(sigma=0.5)]
    )
    values = {"query_rows": query_rows, "schedule": schedule}
    latent = torch.randn((4, 64), dtype=torch.float32)

    _rows, first_lens, first = numerics._forward_layout(
        generation, values, latent, 0
    )
    _rows, later_lens, later = numerics._forward_layout(
        generation, values, latent, 1
    )

    assert first_lens == [6, 8, 7]
    assert later_lens == [6, 6, 6]
    assert "bagel_condition_embeddings" in first
    assert "bagel_condition_mask" in first
    assert "bagel_condition_embeddings" not in later
    assert "bagel_condition_mask" not in later
    assert "attention_block_ids" in first
    assert "attention_block_ids" not in later
    assert later[FULL_EXTEND_ATTENTION_KEY] is True
    assert later["bagel_latent_position_ids"][1:5, 0].tolist() == [0, 1, 4, 5]
    for start in (1, 7, 13):
        torch.testing.assert_close(
            later["bagel_latents"][start : start + 4],
            latent.to(torch.bfloat16),
        )


def test_generate_graph_uses_common_apis_and_seeded_vae_options():
    source = _source("graph_generate.py")
    assert "llm.generate" in source
    assert "diffusion.generate_image" in source
    assert "vae_encoder.encode" in source
    assert "diffusion_params" in source.split("vae_encoder.encode", 1)[1]
    assert "as_llm_prefill" not in source
    # Current condition tensors travel with their absolute start.
    for current_edge in (
        "joined_input_ids",
        "joined_hash_ids",
        "joined_emb",
        "input_start_len",
    ):
        assert current_edge in source
    assert "activate_by_count" in source
    assert (
        "BatchingStrategy.DynamicBatching" in source.split("vae_decoder.decode", 1)[1]
    )


def test_join_counts_source_names_before_forward_input_rename():
    parsed = GraphParser(str(ROOT / "graph_generate.py")).structured_graph
    parameters = {item.name: item.params for item in parsed.global_parameters}
    assert "history_info" not in parameters
    plan = compile_graph(parsed)
    node = "llm.interface.generate"
    abc = plan.group_plan(node, ABC_MERGE_GROUP)
    assert dict(abc.count_thresholds) == {
        "image_emb": "vit_count",
        "vae_latents": "vae_count",
        "full_text_ids": 1,
    }
    assert plan.input_name_map(node) == {"vae_latents": "image_emb"}
    facets = {facet.group_id: facet for facet in abc.abc_facets}
    assert facets["input_0"].trigger_fields == {"image_emb"}
    assert facets["input_1"].trigger_fields == {"vae_latents"}
    assert facets["input_2"].trigger_fields == {"full_text_ids"}


def test_understanding_graph_has_no_diffusion_call():
    source = _source("graph_understand.py")
    assert "llm.generate" in source
    assert "diffusion.generate_image" not in source
    assert 'config={"assemble_input": True}' in source
    assert 'activate_by_count={"image_emb": vit_count, "full_text_ids": 1}' in source


def test_webui_declares_all_bagel_tasks():
    source = _source("webui/model.yaml")
    manifest = yaml.safe_load(source)
    EntryImpl._validate_webui_models(manifest["models"], ROOT / "webui/model.yaml")
    for model in (
        "bagel-text2img",
        "bagel-img2img",
        "bagel-img2text",
        "bagel-text2text",
    ):
        assert model in source
    multi_turn = {
        model["id"]: model["capabilities"]["multi_turn"]
        for model in manifest["models"]
    }
    assert multi_turn == {
        "bagel-text2img": False,
        "bagel-img2img": True,
        "bagel-img2text": False,
        "bagel-text2text": True,
    }
    routes = {
        model["id"]: model["request_defaults"]["graph_name"]
        for model in manifest["models"]
    }
    assert routes == {
        "bagel-text2img": "send_request",
        "bagel-img2img": "send_request",
        "bagel-img2text": "understand",
        "bagel-text2text": "understand",
    }
    assert "think" not in {
        item["id"]
        for model in manifest["models"]
        for item in model.get("parameters", [])
    }
    edit = next(model for model in manifest["models"] if model["id"] == "bagel-img2img")
    assert edit["constraints"]["attachments"]["image"] == {"min": 1, "max": 1}
    assert not hasattr(Entry, "GRAPH_HTTP_SESSION_PAGE_NAMES")


def test_entry_and_native_request_use_common_graph_adapter():
    assert issubclass(Entry, EntryImpl)
    assert Entry.WEBUI_API == "openai_chat"
    payload = build_payload(task="text2img", prompt="a red panda")
    assert payload["name"] == "send_request"
    request = payload["input_params"]["input_request"]
    assert request["task"] == "text2img"
    assert request["seed"] == 42
    assert not ROOT.joinpath("request_adapter.py").exists()
    assert "_mot_entry" not in _source("entry.py")
    assert "_mot_request_utils" not in _source("request.py")


def test_request_forwards_each_stream_frame_with_flush_enabled():
    tree = ast.parse(_source("request.py"))
    streaming_prints = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
        and any(
            keyword.arg == "flush"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True
            for keyword in node.keywords
        )
    ]
    assert streaming_prints


def test_request_stream_requires_known_frames_and_terminal_finish():
    emitted = []
    forward_validated_stream([
        b'{"kind":"wait","data":{"output_text":"beach"}}\n',
        b'{"kind":"finish","data":{"full_output_text":"beach"}}\n',
        b'{"kind":"finish","data":{"__system_finish__":[]}}\n',
    ], emitted.append)
    assert len(emitted) == 3

    invalid_streams = [
        [b"not-json\n"],
        [b'{"kind":"bogus","data":{}}\n'],
        [b'{"kind":"error","data":{"message":"failed"}}\n'],
        [b'{"kind":"wait","data":{"output_text":"beach"}}\n'],
        [b'{"kind":"finish","data":{"full_output_text":"beach"}}\n'],
        [
            b'{"kind":"finish","data":{"__system_finish__":[]}}\n',
            b'{"kind":"wait","data":{"output_text":"late"}}\n',
        ],
        [
            b'{"kind":"finish","data":{"__system_finish__":[]}}\n',
            b'{"kind":"finish","data":{"__system_finish__":[]}}\n',
        ],
    ]
    for stream in invalid_streams:
        with pytest.raises(RuntimeError):
            forward_validated_stream(stream, lambda _value: None)


def test_bagel_generation_defaults_match_official_app(tmp_path):
    backend = object.__new__(BagelLlmBackend)

    text_request = {"task": "text2img"}
    from omni_flow.examples.bagel_pipeline.tests.test_bagel_pipeline_native_request import parse
    text_request["diffusion_params"] = json.loads(parse("text2img")[-1]["diffusion_params"])
    assert text_request["diffusion_params"]["cfg_img_scale"] == 1.5
    assert text_request["diffusion_params"]["cfg_interval"] == [0.4, 1.0]
    assert text_request["diffusion_params"]["cfg_renorm_type"] == "global"

    edit_request = {"task": "img2img"}
    edit_request["diffusion_params"] = json.loads(parse("img2img", {"url":"sample"})[-1]["diffusion_params"])
    assert edit_request["diffusion_params"]["cfg_img_scale"] == 2.0
    assert edit_request["diffusion_params"]["cfg_interval"] == [0.0, 1.0]
    assert edit_request["diffusion_params"]["cfg_renorm_type"] == "text_channel"

    explicit = {
        "task": "img2img",
        "cfg_img_scale": 3.0,
        "cfg_interval": [0.25, 0.75],
        "cfg_renorm_type": "channel",
    }
    explicit["diffusion_params"] = json.loads(parse("img2img", {"url":"sample"}, **{k:v for k,v in explicit.items() if k != "task"})[-1]["diffusion_params"])
    assert explicit["diffusion_params"]["cfg_img_scale"] == 3.0
    assert explicit["diffusion_params"]["cfg_interval"] == [0.25, 0.75]
    assert explicit["diffusion_params"]["cfg_renorm_type"] == "channel"

    image = tmp_path / "reference.png"
    image.write_bytes(b"test")
    payload = build_payload(
        task="img2img", prompt="make it blue", image=str(image)
    )
    request = payload["input_params"]["input_request"]
    assert request["cfg_img_scale"] == 2.0
    assert request["cfg_interval"] == [0.0, 1.0]
    assert request["cfg_renorm_type"] == "text_channel"


def test_bagel_webui_edit_defaults_match_official_app():
    manifest = yaml.safe_load((ROOT / "webui/model.yaml").read_text())
    edit = next(model for model in manifest["models"] if model["id"] == "bagel-img2img")
    params = {item["id"]: item["default"] for item in edit["parameters"]}
    assert params["cfg_img_scale"] == 2.0
    assert edit["request_defaults"]["cfg_interval"] == [0.0, 1.0]
    assert edit["request_defaults"]["cfg_renorm_type"] == "text_channel"


def test_request_direct_script_help_does_not_require_pythonpath(tmp_path):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str((ROOT / "request.py").resolve()), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr
