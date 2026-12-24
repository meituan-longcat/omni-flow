"""History input contracts must not opt token-only models into typed feedback."""
import pytest

from omni_flow.compute_flow.llm.llm_backend import (
    parse_request_cache_layout_declarations,
    register_history_cache_fields,
    validate_sequence_checkpoint_config,
)


def test_default_history_preserves_embedding_input_and_authored_output():
    config = {"request_cache_output_names": ["input_embs"]}
    register_history_cache_fields(config, "bfloat16", 128)
    assert "input_embs" in config["request_cache_input_names"]
    assert "input_embs" in config["request_cache_output_names"]
    assert parse_request_cache_layout_declarations(config["request_cache_name_dtype_dim"])["input_embs"] == ("bfloat16", 128)


def test_token_history_only_registers_identity_fields_and_is_idempotent():
    config = {"history_store_embeddings": False}
    register_history_cache_fields(config, "bfloat16", 128)
    register_history_cache_fields(config, "bfloat16", 128)
    from omni_flow.compute_flow.llm.request_schema import declare_transport_token_input
    declare_transport_token_input(config)
    identity = ["sequence_input_ids", "sequence_hash_ids"]
    assert config["request_cache_input_names"] == []
    assert config["request_cache_output_names"] == identity
    assert set(parse_request_cache_layout_declarations(config["request_cache_name_dtype_dim"])) == set(identity)


@pytest.mark.parametrize("key,value", [
    ("request_cache_name_dtype_dim", ["input_embs,bfloat16,128"]),
    ("request_cache_input_names", ["input_embs"]),
    ("request_cache_output_names", ["input_embs"]),
    ("request_cache_server_output_names", ["input_embs"]),
    ("request_cache_sparse_input_names", ["input_embs"]),
])
def test_token_history_rejects_embedding_declarations(key, value):
    with pytest.raises(ValueError, match="conflicts"):
        register_history_cache_fields({"history_store_embeddings": False, key: value}, "bfloat16", 128)


@pytest.mark.parametrize("value", [0, 1, "false", None])
def test_embedding_storage_option_is_strict_boolean(value):
    with pytest.raises(ValueError, match="boolean"):
        register_history_cache_fields({"history_store_embeddings": value}, "bfloat16", 128)


@pytest.mark.parametrize("key,value", [
    ("sequence_checkpoint_stride", -1),
    ("sequence_checkpoint_stride", True),
    ("sequence_checkpoint_stride", "32"),
    ("sequence_checkpoint_bounded_staging", 1),
    ("sequence_checkpoint_storage_pages", 0),
    ("sequence_checkpoint_storage_pages", True),
    ("sequence_checkpoint_storage_arena", []),
])
def test_invalid_checkpoint_policy_fails_before_engine_start(key, value):
    from unittest.mock import patch
    from omni_flow.compute_flow.llm.llm_backend import LlmBackend
    with patch("omni_flow.compute_flow.llm.engine.create_engine_startup") as startup:
        with pytest.raises(ValueError, match=key):
            LlmBackend("test", "", {key: value})
        startup.assert_not_called()


def test_default_and_bounded_interval_checkpoint_policy():
    validate_sequence_checkpoint_config({})
    validate_sequence_checkpoint_config(dict(sequence_checkpoint_stride=32,
        sequence_checkpoint_bounded_staging=True, sequence_checkpoint_storage_pages=2))
    validate_sequence_checkpoint_config(dict(sequence_checkpoint_stride="auto",
        sequence_checkpoint_kv_ratio_multiplier=16))


def test_auto_checkpoint_stride_derivation_formula():
    from omni_flow.compute_flow.llm.llm_backend import derive_auto_checkpoint_stride
    # Qwen3.6-35B-A3B: 61.41 MiB state / 20 KiB per-token KV = 3144 tok; x16 = 50304 (already 128-aligned)
    assert derive_auto_checkpoint_stride(
        checkpoint_bytes=64_389_120, kv_bytes_per_token=20_480, page_size=128
    ) == 50304
    # Gemma-4-E4B: 20 MiB SWA state / 16 KiB per-token full KV = 1280 tok; x16 = 20480 (128-aligned)
    assert derive_auto_checkpoint_stride(
        checkpoint_bytes=20_971_520, kv_bytes_per_token=16_384, page_size=128
    ) == 20480
    # Non-multiple rounds up to page_size
    assert derive_auto_checkpoint_stride(
        checkpoint_bytes=1024, kv_bytes_per_token=512, page_size=128, multiplier=16
    ) == 128


def test_request_cache_param_helpers_and_authoring_dim_validation():
    from omni_flow.compute_flow.llm.llm_backend import validate_request_cache_authoring
    from omni_flow.compute_flow.llm.request_schema import (
        parse_positive_int_param,
        register_request_cache_param,
        remove_request_cache_param,
    )

    config = {}
    register_request_cache_param(config, "deepstack", "bfloat16", 128, is_sparse_input=True)
    register_request_cache_param(config, "codes", "int64", 16, is_server_output=True)
    assert "deepstack" in config["request_cache_input_names"]
    assert "deepstack" in config["request_cache_sparse_input_names"]
    assert "codes" in config["request_cache_output_names"]
    assert "codes" in config["request_cache_server_output_names"]
    remove_request_cache_param(config, "deepstack")
    assert all("deepstack" not in config.get(k, ()) for k in (
        "request_cache_input_names", "request_cache_output_names",
        "request_cache_server_output_names", "request_cache_sparse_input_names",
    ))
    assert all(not str(e).startswith("deepstack,") for e in config["request_cache_name_dtype_dim"])

    with pytest.raises(ValueError, match="non-positive dim"):
        validate_request_cache_authoring({
            "request_cache_name_dtype_dim": ["bad,int32,0"],
            "request_cache_input_names": [],
            "request_cache_output_names": [],
            "request_cache_server_output_names": [],
        })
    with pytest.raises(ValueError, match="must not be empty"):
        validate_request_cache_authoring({
            "request_cache_name_dtype_dim": ["bad,,4"],
            "request_cache_input_names": [],
            "request_cache_output_names": [],
            "request_cache_server_output_names": [],
        })

    params = {"count": "12", "none_ok": None}
    assert parse_positive_int_param(params, "count") == 12
    assert "count" not in params
    assert parse_positive_int_param(params, "none_ok", allow_none=True) is None
    for bad in (True, False, 0, -1, 1.5, "abc", ""):
        with pytest.raises(ValueError, match="positive integer"):
            parse_positive_int_param({"k": bad}, "k")
    with pytest.raises(ValueError, match=">= 2"):
        parse_positive_int_param({"k": 1}, "k", minimum=2)


def test_init_storage_supports_bool_and_float64_history_fields():
    import torch
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.llm_backend import LlmBackend
    from omni_flow.data_flow.client.protocol.sequence_schema import PersistedSequenceSchema

    schema = PersistedSequenceSchema.from_cache_info(
        [
            ("sequence_input_ids", torch.int32, 1),
            ("sequence_hash_ids", torch.int32, 1),
            ("state_mask", torch.bool, 1),
            ("precise_coord", torch.float64, 2),
        ],
        input_names=["sequence_input_ids", "state_mask", "precise_coord"],
        output_names=["sequence_input_ids", "sequence_hash_ids"],
        server_output_names=[],
        sample_input_names=[],
    )
    dtypes = {field.name: field.dtype for field in schema.fields}
    assert dtypes["state_mask"] is torch.bool
    assert dtypes["precise_coord"] is torch.float64

    backend = object.__new__(LlmBackend)
    backend._has_kv_cache = False
    backend._has_history_info = True
    backend.server_args = SimpleNamespace(page_size=16, max_total_tokens=64)
    backend.model_config = {}
    backend.memory_manager = SimpleNamespace(revision="r1")
    backend._LlmBackend__init_storage()
    assert backend.history_capacity_tokens == 0
    assert backend.page_count == 4
    assert backend.kv_capacity_tokens == 64


def test_profiler_backend_control_resets_session_and_preserves_start_error():
    import asyncio
    from omni_flow.compute_flow.llm.llm_backend import LlmBackend

    backend = object.__new__(LlmBackend)
    backend.instance_id = "inst/0"

    async def fail_start(_):
        raise RuntimeError("start boom")

    async def fail_stop(_):
        raise RuntimeError("stop boom")

    backend.start_profile = fail_start
    backend.stop_profile = fail_stop
    with pytest.raises(RuntimeError, match="start boom"):
        asyncio.run(backend._profiler_backend_control({"action": "start", "session": "s1"}))
    assert backend._native_backend_profiler_session is None


def test_stop_before_start_is_idempotent():
    import asyncio
    from unittest.mock import MagicMock, AsyncMock
    from omni_flow.compute_flow.llm.llm_backend import LlmBackend

    backend = object.__new__(LlmBackend)
    backend._started = False
    adapter = MagicMock()
    backend._engine_adapter = adapter
    backend.stop()
    backend.stop()
    adapter.shutdown_startup.assert_called_once()

    adapter_async = MagicMock()
    adapter_async.engine = object()
    adapter_async.close = AsyncMock()
    backend._engine_adapter = adapter_async
    asyncio.run(backend.stop_async())
    asyncio.run(backend.stop_async())
    adapter_async.close.assert_awaited_once()


def test_write_to_request_cache_sample_handles_none_outputs():
    import torch
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache

    rc = RequestCache.__new__(RequestCache)
    rc.output_keys = []
    rc.output_cache_init_info_list = []
    tokens = torch.tensor([1, 2], dtype=torch.int64)
    out_tokens, out_dict = rc.write_to_request_cache_sample(SimpleNamespace(), 2, tokens, None)
    assert out_tokens is tokens
    assert out_dict is None

    rc.output_keys = ["audio_codes"]
    with pytest.raises(ValueError, match="no request-cache output tensors"):
        rc.write_to_request_cache_sample(SimpleNamespace(), 2, tokens, None)
