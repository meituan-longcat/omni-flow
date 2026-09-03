from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


def _transport():
    from omni_flow.compute_flow.utils import sglang_external_forward

    return sglang_external_forward


def _spec(transport, **overrides):
    values = {
        "input_ids_meta": {},
        "output_meta": {},
        "slot_ids_meta": {},
        "forward_mode": "extend",
        "batch_size": 2,
        "seq_lens": [5, 3],
        "extend_seq_lens": [2, 3],
        "extend_prefix_lens": [3, 0],
        "req_pool_indices": [0, 1],
        "prefix_slot_ids_meta": {"present": True},
    }
    values.update(overrides)
    return transport.ForwardSpec(**values)


def test_forward_spec_rejects_unsafe_packed_layouts() -> None:
    transport = _transport()
    _spec(transport).validate()
    with pytest.raises(ValueError, match="unique"):
        _spec(transport, req_pool_indices=[0, 0]).validate()
    with pytest.raises(ValueError, match="extend_len must be positive"):
        _spec(
            transport, seq_lens=[3, 0], extend_seq_lens=[0, 0]
        ).validate()
    with pytest.raises(ValueError, match="prefix_slot_ids_meta is missing"):
        _spec(transport, prefix_slot_ids_meta=None).validate()
    with pytest.raises(ValueError, match="output_rank"):
        _spec(transport, output_rank=-1).validate()
    with pytest.raises(ValueError, match="output_rank"):
        _spec(transport, output_rank=True).validate()


def test_external_extras_recursively_use_ipc_and_keep_tensors_alive(
    monkeypatch,
) -> None:
    transport = _transport()
    class _Encoded:
        def __init__(self, tensor, name):
            self.tensor = tensor
            self.name = name

        def to_dict(self):
            return {
                "buffer_name": self.name,
                "dtype": str(self.tensor.dtype),
                "shape": list(self.tensor.shape),
                "device": str(self.tensor.device),
                "tensor": self.tensor,
            }

    class _Decoded:
        def __init__(self, value):
            self.value = value

        def to_tensor(self):
            return self.value["tensor"]

    monkeypatch.setattr(
        transport.IpcMeta,
        "from_tensor",
        staticmethod(lambda tensor, name: _Encoded(tensor, name)),
    )
    monkeypatch.setattr(
        transport.IpcMeta,
        "from_dict",
        staticmethod(lambda value: _Decoded(value)),
    )
    tensor = torch.arange(4)
    holders = []
    packed = transport._pack_extras(
        {"nested": [{"tensor": tensor}], "scalar": 3},
        device=torch.device("cpu"),
        holders=holders,
    )
    assert len(holders) == 1 and holders[0] is tensor
    resolved = transport._resolve_extras(packed)
    assert torch.equal(resolved["nested"][0]["tensor"], tensor)
    assert resolved["scalar"] == 3


def test_tp_consumer_envelope_selects_independent_tickets(monkeypatch) -> None:
    transport = _transport()

    class _Encoded:
        def __init__(self, tensor, name):
            self.tensor = tensor
            self.name = name

        def to_dict(self):
            return {
                "buffer_name": self.name,
                "dtype": str(self.tensor.dtype),
                "shape": list(self.tensor.shape),
                "device": str(self.tensor.device),
                "tensor": self.tensor,
            }

    class _Decoded:
        def __init__(self, value):
            self.value = value

        def to_tensor(self):
            return self.value["tensor"]

    tensor = torch.arange(4)
    monkeypatch.setattr(
        transport.IpcMeta,
        "from_dict",
        staticmethod(lambda value: _Decoded(value)),
    )
    packed = {
        transport._IPC_CONSUMER_METAS_KEY: [
            _Encoded(tensor + index, f"x-{index}").to_dict()
            for index in range(2)
        ]
    }
    first = transport._resolve_extra_value(
        packed, device=None, consumer_index=0,
    )
    second = transport._resolve_extra_value(
        packed, device=None, consumer_index=1,
    )
    torch.testing.assert_close(first, tensor)
    torch.testing.assert_close(second, tensor + 1)
    with pytest.raises(ValueError, match="outside"):
        transport._select_consumer_meta(packed, 2)


def test_tp_fanout_can_publish_one_physical_replica_per_device(
    monkeypatch,
) -> None:
    transport = _transport()

    class _Tensor:
        def __init__(self, device):
            self.device = torch.device(device)

        def to(self, device, *, non_blocking):
            assert non_blocking is True
            return _Tensor(device)

    class _Encoded:
        def __init__(self, tensor, name):
            self.tensor = tensor
            self.name = name

        def to_dict(self):
            return {"buffer_name": self.name, "device": str(self.tensor.device)}

    monkeypatch.setattr(
        transport.IpcMeta,
        "from_tensor",
        staticmethod(lambda tensor, name: _Encoded(tensor, name)),
    )
    holders = []
    packed = transport._pack_tensor_meta_for_consumers(
        _Tensor("cuda:0"),
        "latent",
        2,
        consumer_devices=(torch.device("cuda:0"), torch.device("cuda:1")),
        holders=holders,
    )

    metas = packed[transport._IPC_CONSUMER_METAS_KEY]
    assert [item["device"] for item in metas] == ["cuda:0", "cuda:1"]
    assert [str(item.device) for item in holders] == ["cuda:0", "cuda:1"]

    holders.clear()
    packed_from_cpu = transport._pack_tensor_meta_for_consumers(
        _Tensor("cpu"),
        "latent",
        2,
        consumer_devices=(torch.device("cuda:0"), torch.device("cuda:1")),
        holders=holders,
    )
    assert transport._IPC_CONSUMER_METAS_KEY in packed_from_cpu
    assert [
        item["device"]
        for item in packed_from_cpu[transport._IPC_CONSUMER_METAS_KEY]
    ] == ["cuda:0", "cuda:1"]


def test_packing_materializes_only_received_cuda_ipc_storage(monkeypatch) -> None:
    transport = _transport()

    class _Tensor:
        device = torch.device("cuda:0")

        def __init__(self, *, received):
            self.received = received
            self.clone_count = 0

        def to(self, device, *, non_blocking):
            assert torch.device(device) == self.device
            assert non_blocking is True
            return self

        def clone(self):
            self.clone_count += 1
            return _Tensor(received=False)

    class _Encoded:
        def __init__(self, tensor):
            self.tensor = tensor

        def to_dict(self):
            return {"tensor": self.tensor}

    def encode(tensor, _name):
        if tensor.received:
            raise RuntimeError(transport._CUDA_IPC_REEXPORT_ERROR)
        return _Encoded(tensor)

    monkeypatch.setattr(
        transport.IpcMeta,
        "from_tensor",
        staticmethod(encode),
    )

    received = _Tensor(received=True)
    holders = []
    packed = transport._pack_tensor_meta_for_consumers(
        received,
        "received",
        1,
        consumer_devices=(torch.device("cuda:0"),),
        holders=holders,
    )
    assert packed["tensor"] is holders[0]
    assert packed["tensor"] is not received
    assert received.clone_count == 1

    local = _Tensor(received=False)
    holders.clear()
    packed = transport._pack_tensor_meta_for_consumers(
        local,
        "local",
        1,
        consumer_devices=(torch.device("cuda:0"),),
        holders=holders,
    )
    assert packed["tensor"] is local
    assert holders == [local]
    assert local.clone_count == 0

    def fail_export(_tensor, _name):
        raise RuntimeError("other")

    monkeypatch.setattr(
        transport.IpcMeta,
        "from_tensor",
        staticmethod(fail_export),
    )
    with pytest.raises(RuntimeError, match="other"):
        transport._pack_tensor_meta_for_consumers(
            local,
            "broken",
            1,
            consumer_devices=(torch.device("cuda:0"),),
            holders=[],
        )
    assert local.clone_count == 0


def test_tp_fanout_rejects_misaligned_device_resources() -> None:
    transport = _transport()
    with pytest.raises(ValueError, match="align"):
        transport._pack_tensor_meta_for_consumers(
            torch.arange(2),
            "x",
            2,
            holders=[],
            consumer_devices=(torch.device("cpu"),),
        )


def test_external_output_copy_requires_an_exact_shape() -> None:
    from omni_flow.compute_flow.utils.sglang_external_forward_cache import (
        _copy_hidden_states_to_output,
    )

    hidden = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    output = torch.empty(2, 3, dtype=torch.bfloat16)
    _copy_hidden_states_to_output(output, hidden)
    torch.testing.assert_close(output.float(), hidden)

    oversized = torch.empty(3, 3)
    with pytest.raises(RuntimeError, match="output buffer mismatch"):
        _copy_hidden_states_to_output(oversized, hidden)


def test_flow_euler_lowering_is_model_and_modality_neutral() -> None:
    transport = _transport()
    state = torch.ones((2, 3, 2, 2), dtype=torch.float32)
    extras = transport.build_flow_euler_extras(
        {"conditioning": "kept"},
        state=state,
        model_input_key="video_latents",
        model_timestep_key="noise_level",
        sigmas=[[1.0, 0.9], [0.5, 0.4]],
        deltas=[[-0.5, -0.25], [-0.5, -0.4]],
    )
    assert extras[transport.FLOW_EULER_STATE_KEY] is state
    assert extras[transport.FLOW_EULER_MODEL_INPUT_KEY] == "video_latents"
    assert extras[transport.FLOW_EULER_MODEL_TIMESTEP_KEY] == "noise_level"
    assert extras["conditioning"] == "kept"


def test_common_flow_euler_step_supports_ragged_state_axes() -> None:
    transport = _transport()
    state = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    velocity = torch.ones_like(state)

    result = transport.batched_flow_euler_step(
        state, velocity, [-0.25, -0.5]
    )

    torch.testing.assert_close(
        result,
        state + torch.tensor([-0.25, -0.5]).reshape(2, 1, 1),
    )


def test_flow_euler_lowering_rejects_ambiguous_wire_contracts() -> None:
    transport = _transport()
    state = torch.ones((2, 4))
    with pytest.raises(ValueError, match=r"\[steps, batch\]"):
        transport.build_flow_euler_extras(
            {},
            state=state,
            model_input_key="latents",
            sigmas=[[1.0]],
            deltas=[[-0.5]],
        )
    with pytest.raises(ValueError, match="reserved keys"):
        transport.build_flow_euler_extras(
            {transport.FLOW_EULER_STATE_KEY: state},
            state=state,
            model_input_key="latents",
            sigmas=[[1.0, 1.0]],
            deltas=[[-0.5, -0.5]],
        )
    with pytest.raises(ValueError, match="model keys.*reserved"):
        transport.build_flow_euler_extras(
            {},
            state=state,
            model_input_key=transport.FLOW_EULER_STATE_KEY,
            sigmas=[[1.0, 1.0]],
            deltas=[[-0.5, -0.5]],
        )
    with pytest.raises(ValueError, match="model-owned keys"):
        transport.build_flow_euler_extras(
            {"latents": state},
            state=state,
            model_input_key="latents",
            sigmas=[[1.0, 1.0]],
            deltas=[[-0.5, -0.5]],
        )
    with pytest.raises(ValueError, match=r"\[steps, batch\]"):
        transport.build_flow_euler_extras(
            {},
            state=state,
            model_input_key="latents",
            sigmas=[1.0],
            deltas=[[-0.5, -0.5]],
        )


def test_external_forward_collects_released_cuda_ipc_views() -> None:
    """The scheduler hook must not retain IPC views or autograd graphs."""
    endpoint = __import__(
        "omni_flow.compute_flow.utils.sglang_external_forward_cache",
        fromlist=["unused"],
    ).RequestCache._external_forward.__func__
    assert "ipc_collect" in endpoint.__code__.co_names
    implementation = endpoint.__wrapped__.__code__
    assert "inference_mode" in implementation.co_names
    assert "synchronize" in implementation.co_names


def test_v1_diffusion_adapter_exposes_canonical_scheduler_endpoint() -> None:
    from omni_flow.compute_flow.diffusion.request_cache import RequestCache

    scheduler = SimpleNamespace(tp_worker=object(), tp_rank=0, gpu_id=0)
    RequestCache.register_scheduler_endpoints(scheduler)
    assert callable(scheduler.diffusion_backbone_ping)
    assert callable(scheduler.forward_for_diffusion)

    legacy_scheduler = SimpleNamespace(tp_worker=object(), tp_rank=0, gpu_id=0)
    RequestCache.register_diffusion_hooks(legacy_scheduler)
    assert callable(legacy_scheduler.diffusion_backbone_ping)
    assert callable(legacy_scheduler.forward_for_diffusion)

    # CUDA IPC sent-storage/reference counters are owned by the parent
    # runtime, so it must collect after every completed collective too.
    producer_source = (
        __import__(
            "omni_flow.compute_flow.utils.sglang_external_forward",
            fromlist=["unused"],
        )
        .SglangExternalForwardRuntime.forward.__code__
    )
    assert "ipc_collect" in producer_source.co_names
