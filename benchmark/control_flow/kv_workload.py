"""Startup-only real model geometry and prefix seeding; requests stay Rust.

No weight load or model forward: this isolates the actual global_param KV path.
The checkpoint configuration is an explicit workload declaration, never a runtime
algorithm switch. The caller owns real native model pools and request leases.
"""
import json
import os
from pathlib import Path


def configure_kv(manager):
    import torch
    import omni_flow_data_flow_v2_native as native
    from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
    model = Path(os.environ["MINIMAL_BENCH_KV_MODEL"])
    config = json.loads((model / "config.json").read_text())
    # Explicit MLA geometry: fail rather than silently benchmark a tiny fixture.
    width = config["kv_lora_rank"] + config["qk_rope_head_dim"]
    layers = config["num_hidden_layers"]
    page = int(os.environ["MINIMAL_BENCH_KV_PAGE"])
    hit = int(os.environ["MINIMAL_BENCH_KV_HIT"])
    slots = int(os.environ["MINIMAL_BENCH_KV_SLOTS"])
    device = os.environ["MINIMAL_BENCH_KV_DEVICE"]
    client = manager._native_client
    manager.configure_model_layout(1, [["0"]])
    tensors, count = manager.alloc_global_param_views("kv_cache",
        sub_names_list=[["kv"], list(map(str, range(layers)))],
        page_count=slots, page_size=page, mid_shape=[1], slice_names_list=[["0"]],
        post_shape=[width], dtype=torch.bfloat16, device=device,
        first_n_token_for_dummy_output=page, slot_group="token-pages",
        resource_group=dict(group_id="full-attention", kind="token_pages", same_slots=True))
    assert count == slots
    manifests = manager.global_params_final_handle()
    manifest = manifests["kv_cache"]
    kv, actual_page, _ = KvResourceProjection.kv_config_from_manifests([manifest])
    assert actual_page == page and len(kv["components"]) == layers
    # Seed through real original request/producer grants and physical fences.
    # Startup is outside timing; all measured operations use the exported Rust service.
    name = "prefix-bootstrap"
    request = client.begin_request(name, name)
    pages = native.derive_page_ids(list(range(hit)), page)
    lease = client.kv_sequence_prepare(json.dumps(kv), request,
        json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=len(pages))))
    assigned = json.loads(lease.summary_json)["assignment"]["private_slots"]
    try:
        for offset in range(0, len(pages), 128):
            selected = assigned[offset:offset+128]
            producer = lease.begin_kv(selected)
            producers = [producer]
            for capability in json.loads(producer.capabilities_json):
                grant = client.attach_owned_grant(json.dumps(capability), ordinal=0,
                                                  host=device == "cpu")
                try:
                    for index in range(len(selected)):
                        tensor = torch.utils.dlpack.from_dlpack(grant.dlpack(index,
                            json.dumps(dict(dtype="bf16", shape=[page,1,1,width]))))
                        tensor.zero_()
                        del tensor
                    if device.startswith("cuda"):
                        grant.record_completion(torch.cuda.current_stream(0).cuda_stream)
                        grant.wait_completion(30)
                finally:
                    grant.close()
            receipt = lease.publish_complete(producers, selected, pages[offset:offset+128])
            result = json.loads(receipt.result(120))
            assert result["page_count"] == len(selected) * layers, result
            print(f"KV seed: {offset + len(selected)}/{len(pages)} pages, {layers} components", flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        client.cancel_named_request(name, name)
        client.end_request_named(name, name, cancel=True)
        raise
    else:
        lease.close()
        client.end_request_named(name, name)
    # Keep tensor owners on manager; they are registrations, not request state.
    del tensors
    manager._benchmark_kv_manifest = manifest
    kv_publish = os.environ.get("MINIMAL_BENCH_KV_PUBLISH") == "1"
    device_ordinal = int(device.split(":")[1]) if device.startswith("cuda:") else 0
    return client.benchmark_kv(manager._resources, json.dumps(kv), page, hit,
        int(os.environ["MINIMAL_BENCH_ITEMS"]), history_config_json=None,
        kv_publish=kv_publish, device_ordinal=device_ordinal)
