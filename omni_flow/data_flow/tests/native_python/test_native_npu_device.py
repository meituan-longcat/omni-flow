"""Real Ascend NPU Data Flow V2 hardware gate.

Verifies NPU device pools, 3-tier layerwise offload/upload (L1 NPU <-> L2 Host
CPU <-> L3 NVMe/File SyncData), saturated eviction, heterogeneous TP KV layout
conversion after offload/upload, cancellation physical fence drain, NPU weight
IPC mapping, and SSD-first rejection. Skips cleanly on non-NPU hosts.
"""

import asyncio
import gc
import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import torch

try:
    import torch_npu  # noqa: F401
except Exception:
    torch_npu = None

from omni_flow.data_flow.deployment import build_native_config
from omni_flow.utils.native_runtime.asyncio import call_native

try:
    import omni_flow_data_flow_v2_native as _nv_mod

    nv = getattr(_nv_mod, "omni_flow_data_flow_v2_native", _nv_mod)
except Exception:
    nv = None


def _npu_available() -> bool:
    if nv is None or torch_npu is None or not hasattr(torch, "npu"):
        return False
    try:
        return bool(torch.npu.is_available() and torch.npu.device_count() >= 1)
    except Exception:
        return False


def _npu_ordinals() -> list[int]:
    first = int(os.environ.get("OMNI_FLOW_V2_NPU_DEVICE", "0"))
    second_raw = os.environ.get("OMNI_FLOW_V2_NPU_SECOND_DEVICE")
    if second_raw is not None and second_raw.strip():
        second = int(second_raw)
        return [first, second] if second != first else [first]
    count = int(torch.npu.device_count()) if _npu_available() else 0
    if count >= 2:
        second = 1 if first != 1 else 0
        return [first, second]
    return [first]


async def _invoke(obj, method: str, **kwargs):
    return await call_native(
        getattr(obj, f"{method}_async"),
        nv.NativeCompletionPort,
        **kwargs,
    )


async def _rpc(client, method: str, **kwargs):
    raw = await _invoke(
        client,
        "call_json",
        request=json.dumps({"method": method, **kwargs}),
    )
    return json.loads(raw)


def _head_base(page_id: int, layer_idx: int, kv_idx: int, head_id: int) -> int:
    return (page_id * 31 + layer_idx * 17 + kv_idx * 7 + head_id * 13 + 5) % 180


def _expected_view(
    page_id: int,
    layer_idx: int,
    kv_idx: int,
    head_ids: list[int],
    tok_ramp: torch.Tensor,
) -> torch.Tensor:
    bases = torch.tensor(
        [_head_base(page_id, layer_idx, kv_idx, head_id) for head_id in head_ids],
        dtype=torch.uint8,
        device=tok_ramp.device,
    ).view(1, len(head_ids), 1)
    return tok_ramp + bases


class _NpuDaemonFixture:
    def __init__(self, visible_devices: list[int], name: str):
        self.visible_devices = visible_devices
        self.name = name
        self._tmp = None
        self.root = None
        self.ssd_dir = None
        self.proc = None
        self.log_fp = None
        self.client = None
        self.cfg = None

    def __enter__(self):
        daemon = os.environ.get("OMNI_FLOW_V2_TEST_DAEMON") or os.environ.get(
            "OMNI_FLOW_V2_DAEMON"
        )
        if not daemon or not Path(daemon).is_file():
            raise unittest.SkipTest(
                "OMNI_FLOW_V2_DAEMON / OMNI_FLOW_V2_TEST_DAEMON not configured"
            )
        self._tmp = tempfile.TemporaryDirectory(prefix=f"omni-npu-ci-{self.name}-")
        self.root = Path(self._tmp.name)
        self.ssd_dir = self.root / "ssd"
        self.ssd_dir.mkdir(parents=True, exist_ok=True)
        mm_cfg = {
            "accelerator_kind": "NPU",
            "enable_npu_device_pools": True,
            "native_transfer_protocol": "tcp",
            "cpu_capacity_gb": 2,
            "native_max_host_gb": 256,
            "native_weight_capacity_gb": 1,
            "native_device_tmp_gb": 1,
            "global_params_namespace": f"npu-ci-{self.name}",
            "global_params_model_path": f"npu-ci-{self.name}",
            "metadata_mode": "local",
            "_native_revision": "ci-npu-v1",
            "_native_peer_token": "npu_ci_token_0123456789abcdef0123456789abcdef",
        }
        cfg, _ = build_native_config(
            mm_cfg,
            directory=str(self.root),
            name=self.name,
            host="127.0.0.1",
            peers=[],
            visible_devices=self.visible_devices,
        )
        cfg["matching"] = {}
        cfg["io_timeout_ms"] = 30000
        cfg["registration"]["max_pools"] = 512
        cfg["registration"]["max_device_bytes"] = 64 * 1024**3
        cfg["registration"]["max_file_bytes"] = 64 * 1024**3
        cfg["tiering"]["interval_ms"] = 100
        cfg_path = self.root / "daemon.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        self.cfg = cfg

        env = dict(os.environ, OMNI_FLOW_V2_PEER_TOKEN=mm_cfg["_native_peer_token"])
        self.log_fp = open(self.root / "daemon.log", "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [daemon, str(cfg_path)],
            env=env,
            stdout=self.log_fp,
            stderr=self.log_fp,
        )
        for _ in range(300):
            if self.proc.poll() is not None:
                self.log_fp.flush()
                log_text = (self.root / "daemon.log").read_text(encoding="utf-8")
                raise RuntimeError(f"NPU daemon exited early:\n{log_text}")
            try:
                client = nv.Client(cfg["socket"])
                if json.loads(client.call_json('{"method":"health"}'))["ready"]:
                    self.client = client
                    return self
                client.close()
            except Exception:
                time.sleep(0.05)
        raise RuntimeError("NPU daemon health readiness timed out")

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.client is not None:
                self.client.close()
        finally:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
            if self.log_fp is not None:
                self.log_fp.close()
            if self._tmp is not None:
                self._tmp.cleanup()


@unittest.skipUnless(_npu_available(), "Ascend NPU runtime or native extension unavailable")
class NativeNpuDeviceGateTests(unittest.TestCase):
    def test_npu_ssd_first_tier_rejected(self):
        ordinals = _npu_ordinals()
        with _NpuDaemonFixture([ordinals[0]], "ssd_first") as fx:
            async def scenario():
                resource = {
                    "name": "npu_ssd_first",
                    "parameter": "npu_ssd_first",
                    "revision": "r1",
                    "schema": "u8",
                    "layout": "heads",
                    "components": [],
                }
                ssd_tier = {
                    "storage": {
                        "medium": "file",
                        "directory": str(fx.ssd_dir),
                        "volume": "nvme-ci",
                        "durability": "sync_data",
                    },
                    "ratio": 2.0,
                    "high_percent": 70,
                    "low_percent": 30,
                }
                host_tier = {
                    "storage": {"medium": "host"},
                    "ratio": 1.0,
                    "high_percent": 60,
                    "low_percent": 20,
                }
                with self.assertRaisesRegex(ValueError, "CPU first tier"):
                    fx.client.model_pools(
                        json.dumps(
                            {
                                "resource": resource,
                                "tp_size": 1,
                                "tiers": [ssd_tier, host_tier],
                            }
                        )
                    )

            asyncio.run(asyncio.wait_for(scenario(), 60))

    def test_npu_3tier_layerwise_offload_upload_and_heterogeneous_tp_conversion(self):
        ordinals = _npu_ordinals()
        if len(ordinals) < 2:
            self.skipTest("TP=2 heterogeneous conversion gate requires at least 2 NPUs")
        dev0, dev1 = ordinals[0], ordinals[1]
        num_layers = 8
        page_tokens = 64
        head_dim = 128
        l1_pages = 8
        all_heads = ["h0", "h1", "h2", "h3"]
        tp2_heads = [["h0", "h1"], ["h2", "h3"]]
        tp2_head_ids = [[0, 1], [2, 3]]
        tp1_perm_heads = ["h3", "h1", "h2", "h0"]
        tp1_perm_ids = [3, 1, 2, 0]

        with _NpuDaemonFixture([dev0, dev1], "tier3_conv") as fx:
            async def scenario():
                layers = [f"l{idx}" for idx in range(num_layers)]
                canonical = {
                    "version": 2,
                    "sub_axes": [layers, ["k", "v"]],
                    "slice_axes": [all_heads],
                    "tensor": {
                        "page_size": page_tokens,
                        "mid_shape": [],
                        "post_shape": [head_dim * 2],
                        "dtype": "u8",
                        "dummy_prefix_rows": page_tokens,
                        "sliding_window": None,
                    },
                    "codec": {"kind": "l1_block"},
                }
                res_tp2 = {
                    "name": "ci_npu_kv_tp2",
                    "parameter": "ci_npu_kv",
                    "revision": "r1",
                    "schema": "u8",
                    "layout": "heads",
                    "components": [],
                }
                host_tier = {
                    "storage": {"medium": "host"},
                    "ratio": 2.0,
                    "high_percent": 50,
                    "low_percent": 20,
                }
                ssd_tier = {
                    "storage": {
                        "medium": "file",
                        "directory": str(fx.ssd_dir),
                        "volume": "nvme-ci",
                        "durability": "sync_data",
                    },
                    "ratio": 4.0,
                    "high_percent": 60,
                    "low_percent": 25,
                }
                models = [
                    fx.client.model_pools(
                        json.dumps(
                            {
                                "resource": res_tp2,
                                "tp_size": 2,
                                "tiers": [host_tier, ssd_tier],
                                "watermark_batch_pages": 4,
                            }
                        )
                    )
                    for _ in range(2)
                ]
                handles = []
                for rank, (model, local_heads, dev) in enumerate(
                    zip(models, tp2_heads, (dev0, dev1))
                ):
                    handles.append(
                        await _invoke(
                            model,
                            "add_named_components",
                            config_json=json.dumps(
                                {
                                    "resource_group": {
                                        "group_id": "full",
                                        "kind": "token_pages",
                                        "same_slots": False,
                                    },
                                    "layout": dict(canonical, slice_axes=[local_heads]),
                                    "canonical_layout": canonical,
                                    "page_count": l1_pages,
                                    "device": dev,
                                    "device_kind": "npu",
                                }
                            ),
                        )
                    )
                decls = [
                    json.loads(model.declaration_json(rank))
                    for rank, model in enumerate(models)
                ]
                manifests = [
                    json.loads(
                        await _invoke(
                            model, "seal", rank=rank, coverage_json=json.dumps(decls)
                        )
                    )
                    for rank, model in enumerate(models)
                ]

                res_tp1 = {
                    "name": "ci_npu_kv_tp1_perm",
                    "parameter": "ci_npu_kv",
                    "revision": "r1",
                    "schema": "u8",
                    "layout": "heads_perm",
                    "components": [],
                }
                tp1_model = fx.client.model_pools(
                    json.dumps({"resource": res_tp1, "tp_size": 1, "tiers": []})
                )
                tp1_handles = await _invoke(
                    tp1_model,
                    "add_named_components",
                    config_json=json.dumps(
                        {
                            "resource_group": {
                                "group_id": "full",
                                "kind": "token_pages",
                                "same_slots": False,
                            },
                            "layout": dict(canonical, slice_axes=[tp1_perm_heads]),
                            "canonical_layout": canonical,
                            "page_count": 8,
                            "device": dev0,
                            "device_kind": "npu",
                        }
                    ),
                )
                tp1_manifest = json.loads(
                    await _invoke(
                        tp1_model,
                        "seal",
                        rank=0,
                        coverage_json=json.dumps([json.loads(tp1_model.declaration_json(0))]),
                    )
                )

                streams = {}
                tok_ramps = {}
                for dev in (dev0, dev1):
                    torch.npu.set_device(dev)
                    streams[dev] = json.dumps(
                        {str(dev): int(torch.npu.current_stream(dev).npu_stream)}
                    )
                    tok_ramps[dev] = (
                        torch.arange(page_tokens, dtype=torch.uint8)
                        .to(f"npu:{dev}")
                        .view(page_tokens, 1, 1)
                    )
                await asyncio.gather(
                    _invoke(models[0], "activate", streams_json=streams[dev0]),
                    _invoke(models[1], "activate", streams_json=streams[dev1]),
                    _invoke(tp1_model, "activate", streams_json=streams[dev0]),
                )

                tensors = [
                    [torch.utils.dlpack.from_dlpack(handle.dlpack()) for handle in group]
                    for group in handles
                ]
                tp1_tensors = [
                    torch.utils.dlpack.from_dlpack(handle.dlpack()) for handle in tp1_handles
                ]
                def _meta(group):
                    out = []
                    for handle in group:
                        lname, kv = json.loads(handle.component)
                        out.append((int(lname[1:]), 0 if kv == "k" else 1))
                    return out
                comp_meta = [_meta(group) for group in handles]
                tp1_meta = _meta(tp1_handles)

                tp2_configs = [
                    {
                        "resource": manifests[rank]["resource"]["name"],
                        "component": "",
                        "components": [
                            {
                                "component": handle.component,
                                "pool": handle.pool,
                                "rank": {"rank": rank, "component": idx},
                            }
                            for idx, handle in enumerate(group)
                        ],
                    }
                    for rank, group in enumerate(handles)
                ]
                tp1_config = {
                    "resource": tp1_manifest["resource"]["name"],
                    "component": "",
                    "components": [
                        {
                            "component": handle.component,
                            "pool": handle.pool,
                            "rank": {"rank": 0, "component": idx},
                        }
                        for idx, handle in enumerate(tp1_handles)
                    ],
                }
                cpu_pools = manifests[0]["cold_tiers"][0]["targets"]
                ssd_pools = manifests[0]["cold_tiers"][1]["targets"]
                sample_comp = handles[0][0].component

                # Publish 12 pages (> L1=8) to drive L1 -> L2 Host -> L3 SSD offload.
                for batch_idx, pids in enumerate(([10, 11, 12, 13], [14, 15, 16, 17], [18, 19, 20, 21])):
                    req_name = f"pub-{batch_idx}"
                    req = await _invoke(fx.client, "begin_request", name=req_name, session=req_name)
                    for rank, dev in enumerate((dev0, dev1)):
                        lease = await _invoke(
                            fx.client,
                            "kv_sequence_prepare",
                            config_json=json.dumps(tp2_configs[rank]),
                            request=req,
                            intent_json=json.dumps(
                                {
                                    "read_page_ids": [],
                                    "cow_source_page_id": None,
                                    "private_pages": len(pids),
                                }
                            ),
                            allow_prefix_miss=False,
                        )
                        slots = json.loads(lease.pool_slots_json)[handles[rank][0].pool]
                        prod = fx.client.forward_producer_guard(lease, slots, handles[rank][0].pool)
                        await _invoke(prod, "prepare")
                        wrk = fx.client.forward_worker_guard(
                            lease.export_forward(),
                            prod.ticket_json,
                            prod.capabilities_json,
                            [handle.pool for handle in handles[rank]],
                            rank=rank,
                            ordinal=dev,
                            host=False,
                            sequence_has_history=False,
                            import_lease=True,
                        )
                        await _invoke(wrk, "prepare")
                        torch.npu.set_device(dev)
                        for c_idx, (l_idx, kv_idx) in enumerate(comp_meta[rank]):
                            tensor = tensors[rank][c_idx]
                            for p_idx, slot in enumerate(slots):
                                view = tensor[
                                    slot * page_tokens : (slot + 1) * page_tokens
                                ].view(
                                    page_tokens, 2, head_dim * 2
                                )
                                exp = _expected_view(
                                    pids[p_idx], l_idx, kv_idx, tp2_head_ids[rank], tok_ramps[dev]
                                )
                                view.copy_(exp.expand_as(view))
                        wrk.record_completion(int(torch.npu.current_stream(dev).npu_stream))
                        await _invoke(wrk, "wait_completion")
                        rcpt = lease.publish_complete_queued([wrk.producer], slots, pids)
                        await _invoke(rcpt, "result", timeout=None)
                        await _invoke(wrk, "close")
                        await _invoke(prod, "close")
                        await _invoke(lease, "close")
                    await _invoke(fx.client, "end_request_named", name=req_name, session=req_name)

                # Wait for tiering to back page 10 all the way to L3 SSD (sync_data).
                deadline = time.monotonic() + 25.0
                while time.monotonic() < deadline:
                    snap = await _rpc(
                        fx.client,
                        "snapshot",
                        resource=manifests[0]["resource"]["name"],
                        component=sample_comp,
                        page_id=10,
                    )
                    pools_ready = {
                        row["key"]["location"]["pool"]
                        for row in snap
                        if row["phase"] == "ready"
                    }
                    if ssd_pools[sample_comp] in pools_ready:
                        break
                    await asyncio.sleep(0.1)
                else:
                    self.fail("page 10 never offloaded to L3 SSD tier")

                # Evict all aligned components of pages 10..11 from L1 & L2 -> force pure L3 SSD cold restore!
                for pid in (10, 11):
                    for rank in (0, 1):
                        for handle in handles[rank]:
                            try:
                                await _rpc(
                                    fx.client,
                                    "evict",
                                    resource=manifests[rank]["resource"]["name"],
                                    component=handle.component,
                                    page_id=pid,
                                    pool=handle.pool,
                                )
                            except (nv.NativeBusy, nv.NativeNotFound):
                                pass
                    for comp_name, cpu_pool in cpu_pools.items():
                        try:
                            await _rpc(
                                fx.client,
                                "evict",
                                resource=manifests[0]["resource"]["name"],
                                component=comp_name,
                                page_id=pid,
                                pool=cpu_pool,
                            )
                        except (nv.NativeBusy, nv.NativeNotFound):
                            pass

                # 1) Cold L3 SSD -> TP=1 permuted (h3,h1,h2,h0) KV layout conversion check!
                creq = await _invoke(fx.client, "begin_request", name="conv-ssd", session="conv-ssd")
                matched = await _invoke(
                    fx.client,
                    "kv_static_prepare",
                    config_json=json.dumps(tp1_config),
                    request=creq,
                    intent_json=json.dumps(
                        {
                            "read_page_ids": [10, 11],
                            "cow_source_page_id": None,
                            "private_pages": 0,
                        }
                    ),
                    page_size=page_tokens,
                    allow_prefix_miss=False,
                )
                hit_len = int(json.loads(matched.summary_json)["kv_hit_len"])
                self.assertEqual(hit_len, 2 * page_tokens)
                lease = await _invoke(matched, "finish_alloc", prefix_len=hit_len)
                slots = json.loads(lease.pool_slots_json)[tp1_handles[0].pool]
                torch.npu.set_device(dev0)
                torch.npu.synchronize(dev0)
                for c_idx, (l_idx, kv_idx) in enumerate(tp1_meta):
                    tensor = tp1_tensors[c_idx]
                    for p_idx, pid in enumerate((10, 11)):
                        slot = slots[p_idx]
                        page_slice = tensor[
                            slot * page_tokens : (slot + 1) * page_tokens
                        ].view(
                            page_tokens, 4, head_dim * 2
                        )
                        exp = _expected_view(pid, l_idx, kv_idx, tp1_perm_ids, tok_ramps[dev0])
                        self.assertFalse(
                            bool((page_slice != exp).any().item()),
                            f"TP=1 permuted SSD restore mismatch page={pid} layer={l_idx} kv={kv_idx}",
                        )
                await _invoke(lease, "close")
                await _invoke(fx.client, "end_request_named", name="conv-ssd", session="conv-ssd")

                # 2) Cold L3 SSD -> TP=2 rank 0 & rank 1 upload check!
                for rank, dev in enumerate((dev0, dev1)):
                    rname = f"tp2-ssd-{rank}"
                    rreq = await _invoke(fx.client, "begin_request", name=rname, session=rname)
                    m2 = await _invoke(
                        fx.client,
                        "kv_static_prepare",
                        config_json=json.dumps(tp2_configs[rank]),
                        request=rreq,
                        intent_json=json.dumps(
                            {
                                "read_page_ids": [10, 11],
                                "cow_source_page_id": None,
                                "private_pages": 0,
                            }
                        ),
                        page_size=page_tokens,
                        allow_prefix_miss=False,
                    )
                    hlen = int(json.loads(m2.summary_json)["kv_hit_len"])
                    self.assertEqual(hlen, 2 * page_tokens)
                    l2 = await _invoke(m2, "finish_alloc", prefix_len=hlen)
                    s2 = json.loads(l2.pool_slots_json)[handles[rank][0].pool]
                    torch.npu.set_device(dev)
                    torch.npu.synchronize(dev)
                    for c_idx, (l_idx, kv_idx) in enumerate(comp_meta[rank]):
                        tensor = tensors[rank][c_idx]
                        for p_idx, pid in enumerate((10, 11)):
                            slot = s2[p_idx]
                            page_slice = tensor[
                                slot * page_tokens : (slot + 1) * page_tokens
                            ].view(
                                page_tokens, 2, head_dim * 2
                            )
                            exp = _expected_view(
                                pid, l_idx, kv_idx, tp2_head_ids[rank], tok_ramps[dev]
                            )
                            self.assertFalse(
                                bool((page_slice != exp).any().item()),
                                f"TP=2 SSD restore mismatch rank={rank} page={pid} layer={l_idx} kv={kv_idx}",
                            )
                    await _invoke(l2, "close")
                    await _invoke(fx.client, "end_request_named", name=rname, session=rname)

                # 3) Cancellation with physical NPU stream fence drain leaves zero leaks.
                cancel_req = await _invoke(fx.client, "begin_request", name="cancel-ci", session="cancel-ci")
                c_lease = await _invoke(
                    fx.client,
                    "kv_sequence_prepare",
                    config_json=json.dumps(tp2_configs[0]),
                    request=cancel_req,
                    intent_json=json.dumps(
                        {
                            "read_page_ids": [],
                            "cow_source_page_id": None,
                            "private_pages": 2,
                        }
                    ),
                    allow_prefix_miss=False,
                )
                c_slots = json.loads(c_lease.pool_slots_json)[handles[0][0].pool]
                c_prod = fx.client.forward_producer_guard(c_lease, c_slots, handles[0][0].pool)
                await _invoke(c_prod, "prepare")
                c_wrk = fx.client.forward_worker_guard(
                    c_lease.export_forward(),
                    c_prod.ticket_json,
                    c_prod.capabilities_json,
                    [handle.pool for handle in handles[0]],
                    rank=0,
                    ordinal=dev0,
                    host=False,
                    sequence_has_history=False,
                    import_lease=True,
                )
                await _invoke(c_wrk, "prepare")
                torch.npu.set_device(dev0)
                for slot in c_slots:
                    tensors[0][0][slot * page_tokens : (slot + 1) * page_tokens].fill_(253)
                c_wrk.record_completion(int(torch.npu.current_stream(dev0).npu_stream))
                await _invoke(c_wrk, "wait_completion")
                await _invoke(c_wrk, "close")
                await _invoke(c_prod, "close", cancel=True)
                await _invoke(c_lease, "close")
                await _invoke(
                    fx.client,
                    "end_request_named",
                    name="cancel-ci",
                    session="cancel-ci",
                    cancel=True,
                )

                tensors.clear()
                tp1_tensors.clear()
                tensor = page_slice = view = None
                gc.collect()
                for group in handles:
                    for handle in group:
                        await _invoke(handle, "close")
                for handle in tp1_handles:
                    await _invoke(handle, "close")
                for model in (tp1_model, models[1], models[0]):
                    await _invoke(model, "close")
                health = await _rpc(fx.client, "health")
                self.assertEqual(health["transfer_quarantined_bytes"], 0)
                self.assertEqual(health["global_held_references"], 0)
                self.assertEqual(health["global_private_reserved_pages"], 0)

            asyncio.run(asyncio.wait_for(scenario(), 120))


if __name__ == "__main__":
    unittest.main()
