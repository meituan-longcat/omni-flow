"""Native Hunyuan policies over the production output-service ABI and real MM."""
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "omni_flow/data_flow/tests/native_python"))


def _native():
    try:
        import omni_hunyuan_generate_native
        return omni_hunyuan_generate_native
    except ModuleNotFoundError:
        target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
        path = target / "debug/libomni_hunyuan_generate_native.so"
        spec = importlib.util.spec_from_file_location("omni_hunyuan_generate_native", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def _call(service, value):
    from native_service_probe import calls
    return json.loads(calls(service, [json.dumps(value).encode()])[0])


def test_native_join_and_history_metadata():
    import test_native_client as base
    from test_native_prepared_outputs import configure
    from native_service_probe import calls
    from test_native_sequence_generate import query
    with base.kv_fixture(configure=configure) as (client, _):
        request = client.begin_request("hunyuan-native", "hunyuan-native")
        resources = client.resources(json.dumps(dict(model="fixture", revision="v1",
            devices={"cpu": dict(weight="cpu", tmp="prepared_outputs")})))
        prompt, business = _native().services(json.dumps(dict(image_token=128006,
            separator=128018, dtype="bf16", triggers={"11": "ratio_token"}, reuse_prefix=True)), resources.export_output_service())
        def tensor(value):
            return {"__omni_transport_adapter_v1__": "omni.allocation-info/v1", "value": dict(
                shape=[len(value), len(value[0])], dtype="torch.float32", device="cpu", is_tensor=True, value=value)}
        def int_tensor(value):
            return {"__omni_transport_adapter_v1__": "omni.allocation-info/v1", "value": dict(
                shape=[len(value), len(value[0])], dtype="torch.int64", device="cpu", is_tensor=True, value=value)}
        def scalar_meta(value):
            return {"__omni_transport_adapter_v1__": "omni.allocation-info/v1", "value": dict(
                shape=[], dtype="object", device="cpu", is_tensor=False, value=value)}
        common = dict(joint_layout=dict(vae_token_h=1, vae_token_w=1, vit_token_h=1, vit_token_w=4),
            modality_offset=1, modality_source_length=4, hash_id=777, pad_token_id=128006)
        reply = _call(business, dict(version=1, call=dict(operation="prepare", activation="a",
            context=dict(request=dict(gc_id="hunyuan-native", session_id="hunyuan-native")),
            input=dict(kind="grouped", value=dict(extras={}, groups=[
                dict(common, image_emb=tensor([[2., 2.], [3., 3.]]), vit_spatial_shapes=[[int_tensor([[1, 2]])]]),
                dict(common, vae_emb=tensor([[1., 1.]]), vae_spatial_shapes=[[int_tensor([[1, 1]])]]),
                dict(full_text_ids=[9, 128006, 128018, 128006, 128006, 10], max_new_tokens=4)])))))
        assert reply["reply"]["kind"] == "input", reply
        groups = reply["reply"]["value"]["value"]["groups"]
        assert groups[0]["full_text_ids"] == [9, 128006, 128018, 128006, 128006, 10]
        joint = groups[1]
        allocation = joint["image_emb"][0]["value"]
        raw = calls(resources.export_output_service(), [json.dumps([dict(field="image_emb", index=0,
            allocation=allocation, start=0, count=8)]).encode()])[0]
        assert list(struct.unpack("=8H", raw[22:])) == [0x3f80, 0x3f80, 0, 0, 0x4000, 0x4000, 0x4040, 0x4040]
        assert json.loads(joint["_hyi3_joint_layout"][0]["value"]["value"])["vit_shape"] == [1, 2]
        multi_common = dict(
            joint_layout=[
                [scalar_meta(json.dumps(dict(vae_token_h=1, vae_token_w=1, vit_token_h=1, vit_token_w=4)))],
                [scalar_meta(json.dumps(dict(vae_token_h=1, vae_token_w=2, vit_token_h=1, vit_token_w=4)))],
            ],
            modality_offset=[[scalar_meta(8)], [scalar_meta(20)]],
            modality_source_length=[[scalar_meta(6)], [scalar_meta(7)]],
            hash_id=[[scalar_meta(778)], [scalar_meta(779)]],
            pad_token_id=[[scalar_meta(128006)], [scalar_meta(128006)]],
        )
        multi_reply = _call(business, dict(version=1, call=dict(operation="prepare", activation="multi",
            context=dict(request=dict(gc_id="hunyuan-native", session_id="hunyuan-native")),
            input=dict(kind="grouped", value=dict(extras={}, groups=[
                dict(multi_common, image_emb=[[tensor([[2., 2.]] * 4)], [tensor([[3., 3.]] * 4)]],
                     vit_spatial_shapes=[[int_tensor([[2, 2]])], [int_tensor([[1, 3]])]]),
                dict(multi_common, vae_emb=[[tensor([[1., 1.]])], [tensor([[1., 1.], [2., 2.]])]],
                     vae_spatial_shapes=[[int_tensor([[1, 1]])], [int_tensor([[1, 2]])]]),
                dict(full_text_ids=[[scalar_meta([9, 10])]], max_new_tokens=[[scalar_meta(4)]])])))))
        assert multi_reply["reply"]["kind"] == "input", multi_reply
        multi_layouts = [json.loads(item["_hyi3_joint_layout"][0]["value"]["value"]) for item in multi_reply["reply"]["value"]["value"]["groups"][1:]]
        assert [item["vit_shape"] for item in multi_layouts] == [[2, 2], [1, 3]]
        assert [item["vae_shape"] for item in multi_layouts] == [[1, 1], [1, 2]]
        assert _call(business, dict(version=1, call=dict(operation="finish", activation="multi", cancelled=False)))["reply"]["kind"] == "complete"
        layout = dict(source_offset=0, vae_len=1, sep_len=1, vit_len=2, vae_shape=[1, 1], vit_shape=[1, 2])
        metadata = _call(prompt, dict(version=1, history_rows=3, input_ids=[1, 2, 3, 4], history_metadata={},
            controls={"_hyi3_joint_layout": [layout]}, assembled=False, input_context=dict(joined_ranges=[[[0, 4]]])))
        assert "history_metadata" in metadata, metadata
        assert metadata["history_metadata"]["atomic_groups"] == [dict(start=3, end=7, cache_variant="hunyuan_image3/joint_full/v1")]
        assert metadata["metadata"]["prefill_atomic_ranges"] == [[3, 7]]
        assert _call(business, dict(version=1, call=dict(operation="finish", activation="a", cancelled=False)))["reply"]["kind"] == "complete"
        # Cancellation before prepare is remembered until the shared owner finishes.
        assert _call(business, dict(version=1, call=dict(operation="cancel", activation="cancelled")))["reply"]["kind"] == "complete"
        denied = _call(business, dict(version=1, call=dict(operation="prepare", activation="cancelled", context={}, input={})))
        assert denied["reply"] == dict(kind="error", value="activation cancelled")
        _call(business, dict(version=1, call=dict(operation="finish", activation="cancelled", cancelled=True)))
        prepared = _call(business, dict(version=1, call=dict(operation="prepare", activation="ratio",
            context=dict(request=dict(gc_id="hunyuan-native", session_id="hunyuan-native")),
            input=dict(kind="mapping", value=dict(input_extra_infos=dict(mode="gen_image"))))))
        assert prepared["reply"]["kind"] == "input", prepared
        output = _call(business, dict(version=1, call=dict(operation="output", activation="ratio", fields=dict(output_tokens=[11]))))
        assert "ratio_token" in output["reply"]["value"][0], output
        _call(business, dict(version=1, call=dict(operation="finish", activation="ratio", cancelled=False)))
        malformed = _call(prompt, dict(version=1, history_rows=0, input_ids=[1], history_metadata={},
            controls={"_hyi3_joint_layout": [{}]}, assembled=False, input_context=dict(joined_ranges=[[[0, 1]]])))
        assert malformed["error"] == "missing joint source offset"
        query(resources, "release_tmp", request=request, streams_json="{}")
        query(client, "end_request_named", name="hunyuan-native", session="hunyuan-native", cancel=False)
        assert base.call(client, "health")["tmp_used_bytes"] == 0
