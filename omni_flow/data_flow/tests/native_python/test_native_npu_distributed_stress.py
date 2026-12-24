"""Real Ascend NPU distributed multi-topology, RDMA PD, and soak stress CI gate.

Exercises hardware-agnostic Data Flow V2 capabilities on real Ascend NPUs:
  1. TP=4 <-> TP=2 (6 NPUs) with 3-tier L1 NPU -> L2 Host -> L3 PackedFileVolume
     SSD (SyncData) offload/upload and permuted head conversion.
  2. PP=2 x TP=2 -> L3 SSD -> PP=1 x TP=1 merged layerwise restore (5 NPUs).
  3. Macro-page (macro_pages=4) + 3-tier L1/L2/L3 SSD + TP=2 -> TP=1 conversion.
  4. DP=2 dual-daemon bidirectional cross-replica KV reuse over RDMA/TCP + Redis.
  5. Dual-daemon PD (Prefill <-> Decode + Redis): >64 MiB wave-pipelined
     RDMA || H2D transfer, cold RemoteFile (Prefill SSD -> RDMA -> Decode NPU),
     cross-daemon heterogeneous TP=2 -> TP=4, prefix_cost regression gating, and
     physical [TRANSFER-DIAG] receipts.
  6. Opt-in sustained saturated-eviction soak (OMNI_FLOW_NPU_STRESS_SECONDS > 0):
     Phase A 32-comp 3-tier saturated eviction + concurrent writers/readers +
     mid-flight cancellations; Phase B dual-daemon RDMA/TCP PD continuous soak.

Skips cleanly on non-NPU hosts or when fewer NPUs / Redis are available.
"""

import asyncio
import gc
import json
import os
import shutil
import socket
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


_PEER_TOKEN = "npu_dist_ci_token_0123456789abcdef0123456789abcd"


def _npu_available() -> bool:
    if nv is None or torch_npu is None or not hasattr(torch, "npu"):
        return False
    try:
        return bool(torch.npu.is_available() and torch.npu.device_count() >= 1)
    except Exception:
        return False


def _npu_ordinals() -> list[int]:
    raw = os.environ.get("OMNI_FLOW_V2_NPU_DEVICES", "").strip()
    if raw:
        return [int(part.strip()) for part in raw.split(",") if part.strip()]
    count = int(torch.npu.device_count()) if _npu_available() else 0
    return list(range(count))


def _redis_binary() -> str | None:
    env_bin = os.environ.get("REDIS_SERVER_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    return shutil.which("redis-server")


def _detect_host_ip() -> str:
    explicit = os.environ.get("OMNI_FLOW_HOST_IP", "").strip()
    if explicit:
        return explicit
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.254", 1))
            addr = sock.getsockname()[0]
            if addr and not addr.startswith("127."):
                return addr
    except OSError:
        pass
    try:
        addr = socket.gethostbyname(socket.gethostname())
        if addr and not addr.startswith("127."):
            return addr
    except OSError:
        pass
    return "127.0.0.1"


def _detect_remote_protocol() -> str:
    explicit = os.environ.get("OMNI_FLOW_V2_RDMA_PROTOCOL", "").strip().lower()
    if explicit in ("rdma", "tcp"):
        return explicit
    ib_dir = Path("/sys/class/infiniband")
    if ib_dir.is_dir() and any(ib_dir.iterdir()):
        return "rdma"
    return "tcp"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("0.0.0.0", 0))
        return sock.getsockname()[1]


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


def _expected_slice(
    page_id: int,
    layer_idx: int,
    kv_idx: int,
    head_ids: list[int],
    tok_ramp: torch.Tensor,
) -> torch.Tensor:
    cols = []
    for head_id in head_ids:
        base = (page_id * 31 + layer_idx * 17 + kv_idx * 7 + head_id * 13 + 5) % 180
        cols.append(((tok_ramp.to(torch.int32) + base) % 251).to(torch.uint8))
    return torch.cat(cols, dim=1)


def _proc_stats(pid: int, ssd_dir: Path) -> tuple[float, int, int]:
    rss_mb = 0.0
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_mb = int(line.split()[1]) / 1024.0
                break
    except OSError:
        pass
    total_fds = 0
    ssd_fds = 0
    try:
        for entry in Path(f"/proc/{pid}/fd").iterdir():
            total_fds += 1
            try:
                if str(ssd_dir) in os.readlink(entry):
                    ssd_fds += 1
            except OSError:
                pass
    except OSError:
        pass
    return rss_mb, total_fds, ssd_fds


class _RedisFixture:
    def __init__(self, root: Path, binary: str):
        self.root = root
        self.binary = binary
        self.port = _free_port()
        self.url = f"redis://127.0.0.1:{self.port}/0"
        self.proc = None
        self.log = None

    def __enter__(self):
        self.log = open(self.root / "redis.log", "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [
                self.binary,
                "--port",
                str(self.port),
                "--bind",
                "127.0.0.1",
                "--save",
                "",
                "--appendonly",
                "no",
            ],
            stdout=self.log,
            stderr=self.log,
        )
        for _ in range(100):
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.2):
                    return self
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("managed redis-server failed to start")

    def __exit__(self, *exc):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
        if self.log is not None:
            self.log.close()


class _NpuDaemonFixture:
    def __init__(
        self,
        root: Path,
        name: str,
        devices: list[int],
        *,
        protocol: str = "tcp",
        host_ip: str = "127.0.0.1",
        redis_url: str | None = None,
        peers: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
        macro_pages: int = 1,
        cpu_gb: int = 4,
        matching_cfg: dict | None = None,
    ):
        self.root = root / name
        self.root.mkdir(parents=True, exist_ok=True)
        self.ssd_dir = self.root / "ssd"
        self.ssd_dir.mkdir(exist_ok=True)
        self.name = name
        self.devices = devices
        self.protocol = protocol
        self.host_ip = host_ip
        self.redis_url = redis_url
        self.peers = peers or []
        self.extra_env = extra_env or {}
        self.macro_pages = macro_pages
        self.cpu_gb = cpu_gb
        self.matching_cfg = matching_cfg if matching_cfg is not None else {}
        self.proc = None
        self.client = None
        self.log_fp = None

    def __enter__(self):
        daemon = (
            os.environ.get("OMNI_FLOW_V2_TEST_DAEMON")
            or os.environ.get("OMNI_FLOW_V2_DAEMON")
            or shutil.which("omni-data-flow-v2")
        )
        if not daemon or not Path(daemon).is_file():
            raise RuntimeError("omni-data-flow-v2 binary missing; set OMNI_FLOW_V2_DAEMON")
        mm_cfg = {
            "accelerator_kind": "NPU",
            "enable_npu_device_pools": True,
            "native_transfer_protocol": self.protocol,
            "cpu_capacity_gb": self.cpu_gb,
            "native_max_host_gb": 256,
            "native_weight_capacity_gb": 1,
            "native_device_tmp_gb": 1,
            "global_params_namespace": f"npu-dist-{self.root.parent.name}",
            "global_params_model_path": f"npu-dist-{self.root.parent.name}",
            "metadata_mode": "redis" if self.redis_url else "local",
            "_native_revision": "npu-dist-ci-v1",
            "_native_peer_token": _PEER_TOKEN,
        }
        if self.redis_url:
            mm_cfg["redis_url"] = self.redis_url
        cfg, _ = build_native_config(
            mm_cfg,
            directory=str(self.root),
            name=self.name,
            host=self.host_ip if self.protocol == "rdma" else "127.0.0.1",
            peers=self.peers,
            visible_devices=self.devices,
        )
        cfg["matching"] = self.matching_cfg
        cfg["io_timeout_ms"] = 60000
        cfg["registration"]["max_pools"] = 512
        cfg["registration"]["max_device_bytes"] = 64 * 1024**3
        cfg["registration"]["max_file_bytes"] = 64 * 1024**3
        cfg["tiering"]["interval_ms"] = 100
        cfg_path = self.root / "daemon.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        env = dict(
            os.environ,
            OMNI_FLOW_V2_PEER_TOKEN=_PEER_TOKEN,
            OMNI_FLOW_TRANSFER_DIAGNOSTICS="1",
        )
        if self.redis_url:
            env["OMNI_FLOW_V2_REDIS_URL"] = self.redis_url
        if self.macro_pages > 1:
            env["OMNI_FLOW_MACRO_PAGE_PAGES"] = str(self.macro_pages)
        env.update(self.extra_env)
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
                raise RuntimeError(f"daemon {self.name} exited early:\n{log_text}")
            try:
                client = nv.Client(cfg["socket"])
                if json.loads(client.call_json('{"method":"health"}'))["ready"]:
                    self.client = client
                    return self
                client.close()
            except Exception:
                time.sleep(0.05)
        raise RuntimeError(f"daemon {self.name} readiness timed out")

    def ssd_fds(self) -> int:
        return _proc_stats(self.proc.pid, self.ssd_dir)[2]

    def __exit__(self, *exc):
        try:
            if self.client is not None:
                self.client.close()
        except Exception:
            pass
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
        if self.log_fp is not None:
            self.log_fp.close()


async def _register_tp_model(
    client,
    res_name: str,
    param: str,
    layout_name: str,
    layers: list[str],
    all_heads: list[str],
    rank_heads: list[list[str]],
    devices: list[int],
    page_tokens: int,
    head_dim: int,
    l1_pages: int,
    ssd_dir: Path,
    *,
    with_tiers: bool = True,
    host_ratio: float = 1.0,
    host_high: int = 20,
    host_low: int = 5,
    ssd_ratio: float = 4.0,
    watermark_batch: int = 4,
):
    canonical = {
        "version": 2,
        "sub_axes": [layers, ["k", "v"]],
        "slice_axes": [all_heads],
        "tensor": {
            "page_size": page_tokens,
            "mid_shape": [],
            "post_shape": [head_dim],
            "dtype": "u8",
            "dummy_prefix_rows": page_tokens,
            "sliding_window": None,
        },
        "codec": {"kind": "l1_block"},
    }
    res = {
        "name": res_name,
        "parameter": param,
        "revision": "r1",
        "schema": "u8",
        "layout": layout_name,
        "components": [],
    }
    tiers = []
    if with_tiers:
        tiers = [
            {
                "storage": {"medium": "host"},
                "ratio": host_ratio,
                "high_percent": host_high,
                "low_percent": host_low,
            },
            {
                "storage": {
                    "medium": "file",
                    "directory": str(ssd_dir),
                    "volume": "nvme0",
                    "durability": "sync_data",
                },
                "ratio": ssd_ratio,
                "high_percent": 85,
                "low_percent": 40,
            },
        ]
    tp = len(devices)
    models = [
        client.model_pools(
            json.dumps(
                {
                    "resource": res,
                    "tp_size": tp,
                    "tiers": tiers,
                    "watermark_batch_pages": watermark_batch,
                }
            )
        )
        for _ in range(tp)
    ]
    handles = []
    for rank, (model, local_h, dev) in enumerate(zip(models, rank_heads, devices)):
        grp = await _invoke(
            model,
            "add_named_components",
            config_json=json.dumps(
                {
                    "resource_group": {
                        "group_id": "full",
                        "kind": "token_pages",
                        "same_slots": tp == 1,
                    },
                    "layout": dict(canonical, slice_axes=[local_h]),
                    "canonical_layout": canonical,
                    "page_count": l1_pages,
                    "device": dev,
                    "device_kind": "npu",
                }
            ),
        )
        handles.append(grp)
    decls = [json.loads(model.declaration_json(rank)) for rank, model in enumerate(models)]
    manifests = [
        json.loads(await _invoke(model, "seal", rank=rank, coverage_json=json.dumps(decls)))
        for rank, model in enumerate(models)
    ]
    for model, dev in zip(models, devices):
        torch.npu.set_device(dev)
        sjson = json.dumps({str(dev): int(torch.npu.current_stream(dev).npu_stream)})
        await _invoke(model, "activate", streams_json=sjson)
    tensors = [[torch.utils.dlpack.from_dlpack(h.dlpack()) for h in grp] for grp in handles]
    cfgs = [
        {
            "resource": manifests[rank]["resource"]["name"],
            "component": "",
            "components": [
                {
                    "component": h.component,
                    "pool": h.pool,
                    "rank": {"rank": rank, "component": idx},
                }
                for idx, h in enumerate(grp)
            ],
        }
        for rank, grp in enumerate(handles)
    ]
    meta = [
        [
            (int(json.loads(h.component)[0][1:]), 0 if json.loads(h.component)[1] == "k" else 1)
            for h in grp
        ]
        for grp in handles
    ]
    return models, handles, manifests, tensors, cfgs, meta


async def _publish_pages(
    client,
    cfgs,
    handles,
    tensors,
    meta,
    rank_head_ids: list[list[int]],
    devices: list[int],
    page_tokens: int,
    head_dim: int,
    pids: list[int],
    req_name: str,
):
    req = await _invoke(client, "begin_request", name=req_name, session=req_name)
    for rank, dev in enumerate(devices):
        torch.npu.set_device(dev)
        ramp = torch.arange(page_tokens, dtype=torch.uint8).to(f"npu:{dev}").view(page_tokens, 1, 1)
        lease = await _invoke(
            client,
            "kv_sequence_prepare",
            config_json=json.dumps(cfgs[rank]),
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
        prod = client.forward_producer_guard(lease, slots, handles[rank][0].pool)
        await _invoke(prod, "prepare")
        wrk = client.forward_worker_guard(
            lease.export_forward(),
            prod.ticket_json,
            prod.capabilities_json,
            [h.pool for h in handles[rank]],
            rank=rank,
            ordinal=dev,
            host=False,
            sequence_has_history=False,
            import_lease=True,
        )
        await _invoke(wrk, "prepare")
        n_heads = len(rank_head_ids[rank])
        for c_i, (l_i, kv_i) in enumerate(meta[rank]):
            tensor = tensors[rank][c_i]
            for p_i, slot in enumerate(slots):
                view = tensor[slot * page_tokens : (slot + 1) * page_tokens].view(
                    page_tokens, n_heads, head_dim
                )
                exp = _expected_slice(pids[p_i], l_i, kv_i, rank_head_ids[rank], ramp)
                view.copy_(exp.expand_as(view))
        wrk.record_completion(int(torch.npu.current_stream(dev).npu_stream))
        await _invoke(wrk, "wait_completion")
        rcpt = lease.publish_complete_queued([wrk.producer], slots, pids)
        await _invoke(rcpt, "result", timeout=None)
        await _invoke(wrk, "close")
        await _invoke(prod, "close")
        await _invoke(lease, "close")
    await _invoke(client, "end_request_named", name=req_name, session=req_name)


async def _wait_ssd_ready(client, manifests, handles, pids: list[int], timeout_s: float = 30.0):
    ssd_pools = manifests[0]["cold_tiers"][1]["targets"]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ok = True
        for pid in pids:
            for rank in range(len(handles)):
                for handle in (handles[rank][0], handles[rank][-1]):
                    snap = await _rpc(
                        client,
                        "snapshot",
                        resource=manifests[rank]["resource"]["name"],
                        component=handle.component,
                        page_id=pid,
                    )
                    if not any(
                        row["phase"] == "ready"
                        and row["key"]["location"]["pool"] == ssd_pools[handle.component]
                        for row in snap
                    ):
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            return
        await asyncio.sleep(0.1)
    raise AssertionError(f"pages {pids} never offloaded to L3 SSD")


async def _evict_l1_l2(client, manifests, handles, pids: list[int]):
    cpu_pools = manifests[0]["cold_tiers"][0]["targets"]
    res0 = manifests[0]["resource"]["name"]
    for pid in pids:
        for rank, grp in enumerate(handles):
            for handle in grp:
                try:
                    await _rpc(
                        client,
                        "evict",
                        resource=manifests[rank]["resource"]["name"],
                        component=handle.component,
                        page_id=pid,
                        pool=handle.pool,
                    )
                except Exception:
                    pass
        canonical_layout = None
        for comp_name, pool_name in cpu_pools.items():
            if canonical_layout is None:
                try:
                    snap = await _rpc(client, "snapshot", resource=res0, component=comp_name, page_id=pid)
                    canonical_layout = next(
                        (row["key"]["layout"] for row in snap if row["key"]["location"]["pool"] == pool_name),
                        None,
                    )
                except Exception:
                    pass
            payload = {
                "resource": res0,
                "component": comp_name,
                "page_id": pid,
                "pool": pool_name,
            }
            if canonical_layout is not None:
                payload["layout"] = canonical_layout
            try:
                await _rpc(client, "evict", **payload)
            except Exception:
                pass


async def _restore_and_verify(
    client,
    cfgs,
    handles,
    tensors,
    meta,
    rank_head_ids: list[list[int]],
    devices: list[int],
    page_tokens: int,
    head_dim: int,
    pids: list[int],
    req_name: str,
) -> float:
    req = await _invoke(client, "begin_request", name=req_name, session=req_name)
    t0 = time.perf_counter()
    leases = []
    for rank, dev in enumerate(devices):
        torch.npu.set_device(dev)
        matched = await _invoke(
            client,
            "kv_static_prepare",
            config_json=json.dumps(cfgs[rank]),
            request=req,
            intent_json=json.dumps(
                {
                    "read_page_ids": pids,
                    "cow_source_page_id": None,
                    "private_pages": 0,
                }
            ),
            page_size=page_tokens,
            allow_prefix_miss=False,
        )
        hit_len = int(json.loads(matched.summary_json)["kv_hit_len"])
        if hit_len != len(pids) * page_tokens:
            raise AssertionError(f"rank {rank}: expected {len(pids) * page_tokens}, got {hit_len}")
        lease = await _invoke(matched, "finish_alloc", prefix_len=hit_len)
        torch.npu.synchronize(dev)
        leases.append(lease)
    xfer_dt = time.perf_counter() - t0
    for rank, (dev, lease) in enumerate(zip(devices, leases)):
        torch.npu.set_device(dev)
        ramp = torch.arange(page_tokens, dtype=torch.uint8).to(f"npu:{dev}").view(page_tokens, 1, 1)
        slots = json.loads(lease.pool_slots_json)[handles[rank][0].pool]
        n_heads = len(rank_head_ids[rank])
        for c_i, (l_i, kv_i) in enumerate(meta[rank]):
            tensor = tensors[rank][c_i]
            for p_i, pid in enumerate(pids):
                slot = slots[p_i]
                view = tensor[slot * page_tokens : (slot + 1) * page_tokens].view(
                    page_tokens, n_heads, head_dim
                )
                exp = _expected_slice(pid, l_i, kv_i, rank_head_ids[rank], ramp).expand_as(view)
                if bool((view != exp).any().item()):
                    raise AssertionError(
                        f"byte mismatch req={req_name} rank={rank} layer={l_i} kv={kv_i} pid={pid}"
                    )
        await _invoke(lease, "close")
    await _invoke(client, "end_request_named", name=req_name, session=req_name)
    return xfer_dt


async def _close_models(models, handles, tensors):
    tensors.clear()
    gc.collect()
    for grp in handles:
        for handle in grp:
            await _invoke(handle, "close")
    for model in reversed(models):
        await _invoke(model, "close")


@unittest.skipUnless(_npu_available(), "requires Ascend NPU runtime and omni_flow_data_flow_v2_native")
class NativeNpuDistributedStressTests(unittest.TestCase):
    def _require_devices(self, count: int) -> list[int]:
        devs = _npu_ordinals()
        if len(devs) < count:
            self.skipTest(f"requires at least {count} Ascend NPUs (found {len(devs)})")
        return devs[:count]

    def _require_redis(self) -> str:
        redis_bin = _redis_binary()
        if not redis_bin:
            self.skipTest("requires redis-server (set REDIS_SERVER_BIN)")
        return redis_bin

    def _assert_clean_health(self, health: dict, label: str = "daemon"):
        self.assertEqual(health["transfer_quarantined_bytes"], 0, f"{label} quarantined bytes != 0")
        self.assertEqual(health["global_held_references"], 0, f"{label} held refs != 0")
        self.assertEqual(health["global_private_reserved_pages"], 0, f"{label} private pages != 0")

    def test_tp4_to_tp2_and_tp2_to_tp4_3tier_packed_ssd(self):
        devs = self._require_devices(6)

        async def scenario():
            with tempfile.TemporaryDirectory(prefix="omni-npu-tp4tp2-") as tmp:
                root = Path(tmp)
                with _NpuDaemonFixture(root, "tp4_tp2", devs) as fx:
                    layers = [f"l{i}" for i in range(16)]
                    all_heads = [f"h{i}" for i in range(8)]
                    tp4_heads = [["h0", "h1"], ["h2", "h3"], ["h4", "h5"], ["h6", "h7"]]
                    tp4_ids = [[0, 1], [2, 3], [4, 5], [6, 7]]
                    tp2_heads = [["h3", "h1", "h7", "h5"], ["h6", "h2", "h4", "h0"]]
                    tp2_ids = [[3, 1, 7, 5], [6, 2, 4, 0]]
                    m4, h4, man4, t4, cfg4, meta4 = await _register_tp_model(
                        fx.client, "kv_tp4", "kv_reshard", "tp4", layers, all_heads, tp4_heads,
                        devs[:4], 64, 256, 8, fx.ssd_dir, with_tiers=True,
                    )
                    m2, h2, _man2, t2, cfg2, meta2 = await _register_tp_model(
                        fx.client, "kv_tp2", "kv_reshard", "tp2_perm", layers, all_heads, tp2_heads,
                        devs[4:6], 64, 256, 8, fx.ssd_dir, with_tiers=False,
                    )
                    self.assertLessEqual(fx.ssd_fds(), 2, "32 aligned File components must pack into 1 volume")
                    for batch_i, pids in enumerate(([10, 11, 12, 13], [14, 15, 16, 17], [18, 19, 20, 21])):
                        await _publish_pages(fx.client, cfg4, h4, t4, meta4, tp4_ids, devs[:4], 64, 256, pids, f"tp4-pub-{batch_i}")
                    await _wait_ssd_ready(fx.client, man4, h4, [10, 11, 12, 13])
                    await _evict_l1_l2(fx.client, man4, h4, [10, 11, 12, 13])
                    await _restore_and_verify(fx.client, cfg2, h2, t2, meta2, tp2_ids, devs[4:6], 64, 256, [10, 11, 12, 13], "cold-tp4-to-tp2")
                    await _publish_pages(fx.client, cfg2, h2, t2, meta2, tp2_ids, devs[4:6], 64, 256, [30, 31, 32, 33], "tp2-pub-rev")
                    await _restore_and_verify(fx.client, cfg4, h4, t4, meta4, tp4_ids, devs[:4], 64, 256, [30, 31, 32, 33], "rev-tp2-to-tp4")
                    await _close_models(m2, h2, t2)
                    await _close_models(m4, h4, t4)
                    self._assert_clean_health(await _rpc(fx.client, "health"), "tp4_tp2")

        asyncio.run(asyncio.wait_for(scenario(), 180))

    def test_pp2_tp2_to_pp1_tp1_3tier_merged_ssd(self):
        devs = self._require_devices(5)

        async def scenario():
            with tempfile.TemporaryDirectory(prefix="omni-npu-pp2tp2-") as tmp:
                root = Path(tmp)
                with _NpuDaemonFixture(root, "pp2_tp2", devs) as fx:
                    s0_layers = [f"l{i}" for i in range(8)]
                    s1_layers = [f"l{i}" for i in range(8, 16)]
                    all_heads = ["h0", "h1", "h2", "h3"]
                    tp2_heads = [["h0", "h1"], ["h2", "h3"]]
                    tp2_ids = [[0, 1], [2, 3]]
                    m_s0, h_s0, man_s0, t_s0, cfg_s0, meta_s0 = await _register_tp_model(
                        fx.client, "kv_pp_s0", "kv_pp", "pp2_tp2_s0", s0_layers, all_heads, tp2_heads,
                        devs[:2], 64, 256, 8, fx.ssd_dir, with_tiers=True,
                    )
                    m_s1, h_s1, man_s1, t_s1, cfg_s1, meta_s1 = await _register_tp_model(
                        fx.client, "kv_pp_s1", "kv_pp", "pp2_tp2_s1", s1_layers, all_heads, tp2_heads,
                        devs[2:4], 64, 256, 8, fx.ssd_dir, with_tiers=True,
                    )
                    m_full, h_full, _man_full, t_full, cfg_full, meta_full = await _register_tp_model(
                        fx.client, "kv_pp_full", "kv_pp", "pp1_tp1", s0_layers + s1_layers, all_heads,
                        [["h3", "h2", "h1", "h0"]], [devs[4]], 64, 256, 8, fx.ssd_dir, with_tiers=False,
                    )
                    for batch_i, pids in enumerate(([10, 11, 12, 13], [14, 15, 16, 17], [18, 19, 20, 21])):
                        await _publish_pages(fx.client, cfg_s0, h_s0, t_s0, meta_s0, tp2_ids, devs[:2], 64, 256, pids, f"pp-s0-{batch_i}")
                        await _publish_pages(fx.client, cfg_s1, h_s1, t_s1, meta_s1, tp2_ids, devs[2:4], 64, 256, pids, f"pp-s1-{batch_i}")
                    await _wait_ssd_ready(fx.client, man_s0, h_s0, [10, 11, 12, 13])
                    await _wait_ssd_ready(fx.client, man_s1, h_s1, [10, 11, 12, 13])
                    await _evict_l1_l2(fx.client, man_s0, h_s0, [10, 11, 12, 13])
                    await _evict_l1_l2(fx.client, man_s1, h_s1, [10, 11, 12, 13])
                    await _restore_and_verify(fx.client, cfg_full, h_full, t_full, meta_full, [[3, 2, 1, 0]], [devs[4]], 64, 256, [10, 11, 12, 13], "pp2-to-pp1-ssd")
                    await _close_models(m_full, h_full, t_full)
                    await _close_models(m_s1, h_s1, t_s1)
                    await _close_models(m_s0, h_s0, t_s0)
                    self._assert_clean_health(await _rpc(fx.client, "health"), "pp2_tp2")

        asyncio.run(asyncio.wait_for(scenario(), 180))

    def test_macro_page_4_3tier_ssd_heterogeneous_tp(self):
        devs = self._require_devices(3)

        async def scenario():
            with tempfile.TemporaryDirectory(prefix="omni-npu-macro4-") as tmp:
                root = Path(tmp)
                with _NpuDaemonFixture(root, "macro4", devs, macro_pages=4) as fx:
                    layers = [f"l{i}" for i in range(8)]
                    all_heads = ["h0", "h1", "h2", "h3"]
                    m2, h2, man2, t2, cfg2, meta2 = await _register_tp_model(
                        fx.client, "kv_m_tp2", "kv_macro", "tp2", layers, all_heads, [["h0", "h1"], ["h2", "h3"]],
                        devs[:2], 64, 256, 8, fx.ssd_dir, with_tiers=True,
                    )
                    m1, h1, _man1, t1, cfg1, meta1 = await _register_tp_model(
                        fx.client, "kv_m_tp1", "kv_macro", "tp1", layers, all_heads, [["h2", "h0", "h3", "h1"]],
                        [devs[2]], 64, 256, 8, fx.ssd_dir, with_tiers=False,
                    )
                    for batch_i, pids in enumerate(([100, 101, 102, 103], [104, 105, 106, 107], [108, 109, 110, 111])):
                        await _publish_pages(fx.client, cfg2, h2, t2, meta2, [[0, 1], [2, 3]], devs[:2], 64, 256, pids, f"m-pub-{batch_i}")
                    await _wait_ssd_ready(fx.client, man2, h2, [100, 101, 102, 103])
                    await _evict_l1_l2(fx.client, man2, h2, [100, 101, 102, 103])
                    await _restore_and_verify(fx.client, cfg1, h1, t1, meta1, [[2, 0, 3, 1]], [devs[2]], 64, 256, [100, 101, 102, 103], "m-ssd-restore")
                    await _close_models(m1, h1, t1)
                    await _close_models(m2, h2, t2)
                    self._assert_clean_health(await _rpc(fx.client, "health"), "macro4")

        asyncio.run(asyncio.wait_for(scenario(), 180))

    def test_dp2_bidirectional_cross_replica_kv_reuse(self):
        devs = self._require_devices(4)
        redis_bin = self._require_redis()
        host_ip = _detect_host_ip()
        protocol = _detect_remote_protocol()
        peer_ip = host_ip if protocol == "rdma" else "127.0.0.1"

        async def scenario():
            with tempfile.TemporaryDirectory(prefix="omni-npu-dp2-") as tmp:
                root = Path(tmp)
                with _RedisFixture(root, redis_bin) as rds:
                    with _NpuDaemonFixture(root, "dp0", devs[:2], protocol=protocol, host_ip=host_ip, redis_url=rds.url, peers=[peer_ip]) as dp0, \
                         _NpuDaemonFixture(root, "dp1", devs[2:4], protocol=protocol, host_ip=host_ip, redis_url=rds.url, peers=[peer_ip]) as dp1:
                        layers = [f"l{i}" for i in range(8)]
                        heads = ["h0", "h1", "h2", "h3"]
                        m0, h0, _man0, t0, cfg0, meta0 = await _register_tp_model(
                            dp0.client, "dp_kv_0", "kv_dp2", "tp2", layers, heads, [["h0", "h1"], ["h2", "h3"]],
                            devs[:2], 64, 256, 8, dp0.ssd_dir, with_tiers=True,
                        )
                        m1, h1, _man1, t1, cfg1, meta1 = await _register_tp_model(
                            dp1.client, "dp_kv_1", "kv_dp2", "tp2", layers, heads, [["h0", "h1"], ["h2", "h3"]],
                            devs[2:4], 64, 256, 8, dp1.ssd_dir, with_tiers=True,
                        )
                        await _publish_pages(dp0.client, cfg0, h0, t0, meta0, [[0, 1], [2, 3]], devs[:2], 64, 256, [10, 11, 12, 13], "dp0-pub")
                        await _publish_pages(dp1.client, cfg1, h1, t1, meta1, [[0, 1], [2, 3]], devs[2:4], 64, 256, [20, 21, 22, 23], "dp1-pub")
                        await asyncio.sleep(0.3)
                        await _restore_and_verify(dp1.client, cfg1, h1, t1, meta1, [[0, 1], [2, 3]], devs[2:4], 64, 256, [10, 11, 12, 13], "dp1-fetch-dp0")
                        await _restore_and_verify(dp0.client, cfg0, h0, t0, meta0, [[0, 1], [2, 3]], devs[:2], 64, 256, [20, 21, 22, 23], "dp0-fetch-dp1")
                        await _close_models(m1, h1, t1)
                        await _close_models(m0, h0, t0)
                        self._assert_clean_health(await _rpc(dp0.client, "health"), "dp0")
                        self._assert_clean_health(await _rpc(dp1.client, "health"), "dp1")

        asyncio.run(asyncio.wait_for(scenario(), 180))

    def test_pd_wave_pipelined_remote_ssd_hetero_and_cost_model(self):
        devs = self._require_devices(6)
        redis_bin = self._require_redis()
        host_ip = _detect_host_ip()
        protocol = _detect_remote_protocol()
        peer_ip = host_ip if protocol == "rdma" else "127.0.0.1"

        async def scenario():
            with tempfile.TemporaryDirectory(prefix="omni-npu-pd-") as tmp:
                root = Path(tmp)
                with _RedisFixture(root, redis_bin) as rds:
                    with _NpuDaemonFixture(
                        root, "prefill", devs[:2], protocol=protocol, host_ip=host_ip,
                        redis_url=rds.url, peers=[peer_ip], cpu_gb=8,
                    ) as prefill, _NpuDaemonFixture(
                        root, "decode", devs[2:6], protocol=protocol, host_ip=host_ip,
                        redis_url=rds.url, peers=[peer_ip], cpu_gb=8,
                        matching_cfg={"parameters": {"kv_pd_big": {"prefix_cost": {"enabled": True, "auto_calibrate": True}}}},
                        extra_env={
                            "OMNI_FLOW_REMOTE_PIPELINE_WAVE_BYTES": str(32 * 1024 * 1024),
                            "OMNI_FLOW_PREFIX_COST_AUTO": "1",
                        },
                    ) as decode:
                        layers16 = [f"l{i}" for i in range(16)]
                        heads4 = ["h0", "h1", "h2", "h3"]
                        mp, hp, manp, tp, cfgp, metap = await _register_tp_model(
                            prefill.client, "pd_big_p", "kv_pd_big", "tp1_big", layers16, heads4, [heads4],
                            [devs[0]], 64, 2048, 16, prefill.ssd_dir, with_tiers=True, watermark_batch=16,
                        )
                        md, hd, mand, td, cfgd, metad = await _register_tp_model(
                            decode.client, "pd_big_d", "kv_pd_big", "tp1_big", layers16, heads4, [heads4],
                            [devs[2]], 64, 2048, 16, decode.ssd_dir, with_tiers=False,
                        )
                        pids16 = list(range(500, 516))
                        await _publish_pages(prefill.client, cfgp, hp, tp, metap, [[0, 1, 2, 3]], [devs[0]], 64, 2048, pids16, "pd-big-pub")
                        await asyncio.sleep(0.3)
                        await _restore_and_verify(decode.client, cfgd, hd, td, metad, [[0, 1, 2, 3]], [devs[2]], 64, 2048, pids16, "pd-big-hot")

                        await _wait_ssd_ready(prefill.client, manp, hp, pids16[:4])
                        await _evict_l1_l2(prefill.client, manp, hp, pids16[:4])
                        for pid in pids16[:4]:
                            for h in hd[0]:
                                try:
                                    await _rpc(decode.client, "evict", resource=mand[0]["resource"]["name"], component=h.component, page_id=pid, pool=h.pool)
                                except Exception:
                                    pass
                        await asyncio.sleep(0.3)
                        await _restore_and_verify(decode.client, cfgd, hd, td, metad, [[0, 1, 2, 3]], [devs[2]], 64, 2048, pids16[:4], "pd-remote-ssd")

                        layers8 = [f"l{i}" for i in range(8)]
                        heads8 = [f"h{i}" for i in range(8)]
                        mp2, hp2, _manp2, tp2, cfgp2, metap2 = await _register_tp_model(
                            prefill.client, "pd_het_tp2", "kv_pd_het", "tp2", layers8, heads8,
                            [["h0", "h1", "h2", "h3"], ["h4", "h5", "h6", "h7"]],
                            devs[:2], 64, 256, 8, prefill.ssd_dir, with_tiers=True,
                        )
                        md4, hd4, _mand4, td4, cfgd4, metad4 = await _register_tp_model(
                            decode.client, "pd_het_tp4", "kv_pd_het", "tp4_perm", layers8, heads8,
                            [["h7", "h0"], ["h5", "h2"], ["h3", "h4"], ["h1", "h6"]],
                            devs[2:6], 64, 256, 8, decode.ssd_dir, with_tiers=False,
                        )
                        await _publish_pages(prefill.client, cfgp2, hp2, tp2, metap2, [[0, 1, 2, 3], [4, 5, 6, 7]], devs[:2], 64, 256, [700, 701, 702, 703], "pd-het-pub")
                        await asyncio.sleep(0.3)
                        await _restore_and_verify(decode.client, cfgd4, hd4, td4, metad4, [[7, 0], [5, 2], [3, 4], [1, 6]], devs[2:6], 64, 256, [700, 701, 702, 703], "pd-het-tp2-to-tp4")

                        r_off = await _rpc(
                            prefill.client, "record_compute_observation",
                            parameter="kv_pd_big", prefix_tokens=1024, extend_tokens=512, compute_us=25000, active_inflight=1,
                        )
                        self.assertFalse(r_off.get("recorded"))
                        for pref_tok, ext_tok, us in ((0, 1024, 30000), (1024, 1024, 38000), (4096, 512, 26000)):
                            r_on = await _rpc(
                                decode.client, "record_compute_observation",
                                parameter="kv_pd_big", prefix_tokens=pref_tok, extend_tokens=ext_tok, compute_us=us, active_inflight=1,
                            )
                            self.assertTrue(r_on.get("recorded"))

                        decode.log_fp.flush()
                        dlog = (decode.root / "daemon.log").read_text(encoding="utf-8")
                        receipts = [line for line in dlog.splitlines() if "[TRANSFER-DIAG]" in line and "remote_copy_to" in line]
                        self.assertGreaterEqual(len(receipts), 3)

                        await _close_models(md4, hd4, td4)
                        await _close_models(mp2, hp2, tp2)
                        await _close_models(md, hd, td)
                        await _close_models(mp, hp, tp)
                        self._assert_clean_health(await _rpc(prefill.client, "health"), "prefill")
                        self._assert_clean_health(await _rpc(decode.client, "health"), "decode")

        asyncio.run(asyncio.wait_for(scenario(), 240))

    def test_sustained_3tier_saturated_eviction_and_pd_soak(self):
        duration_s = float(os.environ.get("OMNI_FLOW_NPU_STRESS_SECONDS", "0").strip() or "0")
        if duration_s <= 0:
            self.skipTest("opt-in soak test; set OMNI_FLOW_NPU_STRESS_SECONDS>0 to run")
        devs = self._require_devices(5)
        redis_bin = self._require_redis()
        host_ip = _detect_host_ip()
        protocol = _detect_remote_protocol()
        peer_ip = host_ip if protocol == "rdma" else "127.0.0.1"
        report: dict = {"duration_s_per_phase": duration_s, "protocol": protocol}

        async def scenario():
            with tempfile.TemporaryDirectory(prefix="omni-npu-soak-") as tmp:
                root = Path(tmp)
                # Phase A: 32-comp layerwise 3-tier saturated eviction + concurrent writers/readers + cancels
                with _NpuDaemonFixture(root, "soak_tier3", devs[:5], cpu_gb=4) as fx:
                    layers = [f"l{i}" for i in range(16)]
                    heads = ["h0", "h1", "h2", "h3"]
                    tp2_heads = [["h0", "h1"], ["h2", "h3"]]
                    tp2_ids = [[0, 1], [2, 3]]
                    tp1_ids = [[3, 1, 2, 0]]
                    page_tokens, head_dim = 64, 256

                    mw, hw, manw, tw, cfgw, metaw = await _register_tp_model(
                        fx.client, "soak_tp2_w", "soak_kv", "tp2", layers, heads, tp2_heads,
                        devs[:2], page_tokens, head_dim, 16, fx.ssd_dir,
                        with_tiers=True, host_ratio=1.0, host_high=35, host_low=10, ssd_ratio=2.0,
                    )
                    m1, h1, man1, t1, cfg1, meta1 = await _register_tp_model(
                        fx.client, "soak_tp1_r", "soak_kv", "tp1_perm", layers, heads, [["h3", "h1", "h2", "h0"]],
                        [devs[2]], page_tokens, head_dim, 12, fx.ssd_dir, with_tiers=False,
                    )
                    m2, h2, _man2, t2, cfg2, meta2 = await _register_tp_model(
                        fx.client, "soak_tp2_r", "soak_kv", "tp2_r", layers, heads, tp2_heads,
                        devs[3:5], page_tokens, head_dim, 12, fx.ssd_dir, with_tiers=False,
                    )
                    ramps = {
                        dev: torch.arange(page_tokens, dtype=torch.uint8).to(f"npu:{dev}").view(page_tokens, 1, 1)
                        for dev in devs[:5]
                    }
                    cpu_pools = manw[0]["cold_tiers"][0]["targets"]
                    ssd_pools = manw[0]["cold_tiers"][1]["targets"]
                    sample_comp = hw[0][0].component
                    stats = {
                        "pub_pages": 0, "tp1_cold_ssd": 0, "tp2_reads": 0,
                        "write_cancels": 0, "read_cancels": 0, "verified_pages": 0,
                        "mismatches": 0, "errors": [],
                    }
                    ring: list[int] = []
                    next_pid = 1000
                    for seed_i in range(5):
                        pids = list(range(next_pid, next_pid + 4))
                        next_pid += 4
                        await _publish_pages(fx.client, cfgw, hw, tw, metaw, tp2_ids, devs[:2], page_tokens, head_dim, pids, f"seed-{seed_i}")
                        ring.extend(pids)
                    await asyncio.sleep(0.8)
                    rss0, fds0, sfds0 = _proc_stats(fx.proc.pid, fx.ssd_dir)
                    stop_at = time.monotonic() + duration_s

                    async def writer():
                        nonlocal next_pid
                        seq = 0
                        while time.monotonic() < stop_at:
                            seq += 1
                            pids = list(range(next_pid, next_pid + 4))
                            next_pid += 4
                            rname = f"w-{seq}"
                            try:
                                if seq % 7 == 0:
                                    req = await _invoke(fx.client, "begin_request", name=rname, session=rname)
                                    lease = await _invoke(
                                        fx.client, "kv_sequence_prepare", config_json=json.dumps(cfgw[0]), request=req,
                                        intent_json=json.dumps({"read_page_ids": [], "cow_source_page_id": None, "private_pages": 2}),
                                        allow_prefix_miss=False,
                                    )
                                    slots = json.loads(lease.pool_slots_json)[hw[0][0].pool]
                                    prod = fx.client.forward_producer_guard(lease, slots, hw[0][0].pool)
                                    await _invoke(prod, "prepare")
                                    wrk = fx.client.forward_worker_guard(
                                        lease.export_forward(), prod.ticket_json, prod.capabilities_json,
                                        [h.pool for h in hw[0]], rank=0, ordinal=devs[0], host=False,
                                        sequence_has_history=False, import_lease=True,
                                    )
                                    await _invoke(wrk, "prepare")
                                    torch.npu.set_device(devs[0])
                                    tw[0][0][slots[0] * page_tokens : (slots[0] + 1) * page_tokens].fill_(252)
                                    wrk.record_completion(int(torch.npu.current_stream(devs[0]).npu_stream))
                                    await _invoke(wrk, "wait_completion")
                                    await _invoke(wrk, "close")
                                    await _invoke(prod, "close", cancel=True)
                                    await _invoke(lease, "close")
                                    await _invoke(fx.client, "end_request_named", name=rname, session=rname, cancel=True)
                                    stats["write_cancels"] += 1
                                else:
                                    await _publish_pages(fx.client, cfgw, hw, tw, metaw, tp2_ids, devs[:2], page_tokens, head_dim, pids, rname)
                                    stats["pub_pages"] += len(pids)
                                    ring.extend(pids)
                                    if len(ring) > 64:
                                        del ring[: len(ring) - 64]
                            except Exception as exc:
                                stats["errors"].append(f"writer({rname}): {exc!r}")
                            await asyncio.sleep(0.02)

                    async def tp1_cold_reader():
                        seq = 0
                        while time.monotonic() < stop_at:
                            seq += 1
                            await asyncio.sleep(0.05)
                            if len(ring) < 8:
                                continue
                            ssd_hits = []
                            for pid in list(ring[:16]):
                                try:
                                    snap = await _rpc(fx.client, "snapshot", resource=manw[0]["resource"]["name"], component=sample_comp, page_id=pid)
                                    if any(row["phase"] == "ready" and row["key"]["location"]["pool"] == ssd_pools[sample_comp] for row in snap):
                                        ssd_hits.append(pid)
                                except Exception:
                                    pass
                                if len(ssd_hits) >= 2:
                                    break
                            if not ssd_hits:
                                continue
                            await _evict_l1_l2(fx.client, manw, hw, ssd_hits)
                            for pid in ssd_hits:
                                for h in h1[0]:
                                    try:
                                        await _rpc(fx.client, "evict", resource=man1[0]["resource"]["name"], component=h.component, page_id=pid, pool=h.pool)
                                    except Exception:
                                        pass
                            rname = f"tp1r-{seq}"
                            try:
                                req = await _invoke(fx.client, "begin_request", name=rname, session=rname)
                                matched = await _invoke(
                                    fx.client, "kv_static_prepare", config_json=json.dumps(cfg1[0]), request=req,
                                    intent_json=json.dumps({"read_page_ids": ssd_hits, "cow_source_page_id": None, "private_pages": 0}),
                                    page_size=page_tokens, allow_prefix_miss=True,
                                )
                                hit_len = int(json.loads(matched.summary_json)["kv_hit_len"])
                                if seq % 9 == 0:
                                    del matched
                                    await _invoke(fx.client, "end_request_named", name=rname, session=rname, cancel=True)
                                    stats["read_cancels"] += 1
                                    continue
                                if hit_len > 0:
                                    lease = await _invoke(matched, "finish_alloc", prefix_len=hit_len)
                                    torch.npu.set_device(devs[2])
                                    torch.npu.synchronize(devs[2])
                                    slots = json.loads(lease.pool_slots_json)[h1[0][0].pool]
                                    n_hit = hit_len // page_tokens
                                    for c_i, (l_i, kv_i) in enumerate(meta1[0]):
                                        tensor = t1[0][c_i]
                                        for p_i in range(n_hit):
                                            view = tensor[slots[p_i] * page_tokens : (slots[p_i] + 1) * page_tokens].view(page_tokens, 4, head_dim)
                                            exp = _expected_slice(ssd_hits[p_i], l_i, kv_i, tp1_ids[0], ramps[devs[2]]).expand_as(view)
                                            if bool((view != exp).any().item()):
                                                stats["mismatches"] += 1
                                    stats["tp1_cold_ssd"] += 1
                                    stats["verified_pages"] += n_hit
                                    await _invoke(lease, "close")
                                else:
                                    del matched
                                await _invoke(fx.client, "end_request_named", name=rname, session=rname)
                            except Exception as exc:
                                stats["errors"].append(f"tp1({rname}): {exc!r}")
                                try:
                                    await _invoke(fx.client, "end_request_named", name=rname, session=rname, cancel=True)
                                except Exception:
                                    pass

                    async def tp2_reader():
                        seq = 0
                        while time.monotonic() < stop_at:
                            seq += 1
                            await asyncio.sleep(0.06)
                            if len(ring) < 6:
                                continue
                            pids = list(ring[-8:-4])
                            rname = f"tp2r-{seq}"
                            try:
                                req = await _invoke(fx.client, "begin_request", name=rname, session=rname)
                                for rank, dev in enumerate(devs[3:5]):
                                    matched = await _invoke(
                                        fx.client, "kv_static_prepare", config_json=json.dumps(cfg2[rank]), request=req,
                                        intent_json=json.dumps({"read_page_ids": pids, "cow_source_page_id": None, "private_pages": 0}),
                                        page_size=page_tokens, allow_prefix_miss=True,
                                    )
                                    hit_len = int(json.loads(matched.summary_json)["kv_hit_len"])
                                    if hit_len > 0:
                                        lease = await _invoke(matched, "finish_alloc", prefix_len=hit_len)
                                        torch.npu.set_device(dev)
                                        torch.npu.synchronize(dev)
                                        slots = json.loads(lease.pool_slots_json)[h2[rank][0].pool]
                                        n_hit = hit_len // page_tokens
                                        for c_i, (l_i, kv_i) in enumerate(meta2[rank]):
                                            tensor = t2[rank][c_i]
                                            for p_i in range(n_hit):
                                                view = tensor[slots[p_i] * page_tokens : (slots[p_i] + 1) * page_tokens].view(page_tokens, 2, head_dim)
                                                exp = _expected_slice(pids[p_i], l_i, kv_i, tp2_ids[rank], ramps[dev]).expand_as(view)
                                                if bool((view != exp).any().item()):
                                                    stats["mismatches"] += 1
                                        stats["verified_pages"] += n_hit
                                        await _invoke(lease, "close")
                                    else:
                                        del matched
                                stats["tp2_reads"] += 1
                                await _invoke(fx.client, "end_request_named", name=rname, session=rname)
                            except Exception as exc:
                                stats["errors"].append(f"tp2({rname}): {exc!r}")
                                try:
                                    await _invoke(fx.client, "end_request_named", name=rname, session=rname, cancel=True)
                                except Exception:
                                    pass

                    await asyncio.gather(writer(), tp1_cold_reader(), tp2_reader())
                    rss1, fds1, sfds1 = _proc_stats(fx.proc.pid, fx.ssd_dir)
                    await _close_models(m2, h2, t2)
                    await _close_models(m1, h1, t1)
                    await _close_models(mw, hw, tw)
                    health_a = await _rpc(fx.client, "health")
                    self._assert_clean_health(health_a, "phase_a")
                    self.assertEqual(stats["mismatches"], 0)
                    self.assertEqual(stats["errors"], [])
                    self.assertEqual(sfds1, sfds0)
                    self.assertGreater(stats["pub_pages"], 0)
                    self.assertGreater(stats["verified_pages"], 0)
                    report["phase_a"] = {
                        **{k: v for k, v in stats.items() if k != "errors"},
                        "rss_mib_start": round(rss0, 1),
                        "rss_mib_end": round(rss1, 1),
                        "fds_start": fds0,
                        "fds_end": fds1,
                        "ssd_fds": sfds1,
                    }

                # Phase B: Dual-daemon RDMA/TCP PD + Redis continuous soak (100%-hit physical transfers)
                with _RedisFixture(root, redis_bin) as rds:
                    with _NpuDaemonFixture(root, "pd_p", devs[:2], protocol=protocol, host_ip=host_ip, redis_url=rds.url, peers=[peer_ip]) as prefill, \
                         _NpuDaemonFixture(root, "pd_d", devs[2:5], protocol=protocol, host_ip=host_ip, redis_url=rds.url, peers=[peer_ip]) as decode:
                        layers = [f"l{i}" for i in range(16)]
                        heads = ["h0", "h1", "h2", "h3"]
                        tp2_heads = [["h0", "h1"], ["h2", "h3"]]
                        tp2_ids = [[0, 1], [2, 3]]
                        tp1_ids = [[3, 1, 2, 0]]
                        page_tokens, head_dim = 64, 256

                        mp, hp, _manp, tp, cfgp, metap = await _register_tp_model(
                            prefill.client, "pd_soak_p", "pd_soak_kv", "tp2", layers, heads, tp2_heads,
                            devs[:2], page_tokens, head_dim, 16, prefill.ssd_dir, with_tiers=True,
                        )
                        md2, hd2, mand2, td2, cfgd2, metad2 = await _register_tp_model(
                            decode.client, "pd_soak_d2", "pd_soak_kv", "tp2", layers, heads, tp2_heads,
                            devs[2:4], page_tokens, head_dim, 16, decode.ssd_dir, with_tiers=False,
                        )
                        md1, hd1, mand1, td1, cfgd1, metad1 = await _register_tp_model(
                            decode.client, "pd_soak_d1", "pd_soak_kv", "tp1_perm", layers, heads, [["h3", "h1", "h2", "h0"]],
                            [devs[4]], page_tokens, head_dim, 16, decode.ssd_dir, with_tiers=False,
                        )
                        ramps = {
                            dev: torch.arange(page_tokens, dtype=torch.uint8).to(f"npu:{dev}").view(page_tokens, 1, 1)
                            for dev in devs[2:5]
                        }
                        next_pid = 8000
                        ring_b: list[int] = []
                        for seed_i in range(4):
                            pids = list(range(next_pid, next_pid + 4))
                            next_pid += 4
                            await _publish_pages(prefill.client, cfgp, hp, tp, metap, tp2_ids, devs[:2], page_tokens, head_dim, pids, f"pd-seed-{seed_i}")
                            ring_b.extend(pids)
                        await asyncio.sleep(0.6)

                        stop_b = time.monotonic() + duration_s
                        seq = 0
                        rdma_tp2_hits = 0
                        rdma_tp1_hits = 0
                        cancels = 0
                        verified_b = 0
                        mismatches_b = 0
                        errors_b: list[str] = []
                        view = exp = None
                        while time.monotonic() < stop_b:
                            seq += 1
                            new_pids = list(range(next_pid, next_pid + 4))
                            next_pid += 4
                            try:
                                await _publish_pages(prefill.client, cfgp, hp, tp, metap, tp2_ids, devs[:2], page_tokens, head_dim, new_pids, f"pd-w-{seq}")
                                hot_pids = ring_b[-4:]
                                ring_b.extend(new_pids)
                                if len(ring_b) > 32:
                                    del ring_b[: len(ring_b) - 32]
                                for pid in hot_pids:
                                    for rank in (0, 1):
                                        for h in hd2[rank]:
                                            try:
                                                await _rpc(decode.client, "evict", resource=mand2[rank]["resource"]["name"], component=h.component, page_id=pid, pool=h.pool)
                                            except Exception:
                                                pass
                                req = await _invoke(decode.client, "begin_request", name=f"r2-{seq}", session=f"r2-{seq}")
                                hit_any = False
                                for rank, dev in enumerate(devs[2:4]):
                                    matched = await _invoke(
                                        decode.client, "kv_static_prepare", config_json=json.dumps(cfgd2[rank]), request=req,
                                        intent_json=json.dumps({"read_page_ids": hot_pids, "cow_source_page_id": None, "private_pages": 0}),
                                        page_size=page_tokens, allow_prefix_miss=True,
                                    )
                                    hit_len = int(json.loads(matched.summary_json)["kv_hit_len"])
                                    if seq % 9 == 0 and rank == 0:
                                        del matched
                                        cancels += 1
                                        break
                                    if hit_len > 0:
                                        hit_any = True
                                        lease = await _invoke(matched, "finish_alloc", prefix_len=hit_len)
                                        torch.npu.set_device(dev)
                                        torch.npu.synchronize(dev)
                                        slots = json.loads(lease.pool_slots_json)[hd2[rank][0].pool]
                                        for c_i, (l_i, kv_i) in enumerate(metad2[rank]):
                                            for p_i in range(hit_len // page_tokens):
                                                view = td2[rank][c_i][slots[p_i] * page_tokens : (slots[p_i] + 1) * page_tokens].view(page_tokens, 2, head_dim)
                                                exp = _expected_slice(hot_pids[p_i], l_i, kv_i, tp2_ids[rank], ramps[dev]).expand_as(view)
                                                if bool((view != exp).any().item()):
                                                    mismatches_b += 1
                                        verified_b += hit_len // page_tokens
                                        await _invoke(lease, "close")
                                    else:
                                        del matched
                                await _invoke(decode.client, "end_request_named", name=f"r2-{seq}", session=f"r2-{seq}", cancel=(seq % 9 == 0))
                                if hit_any and seq % 9 != 0:
                                    rdma_tp2_hits += 1

                                cold_pids = ring_b[4:8]
                                for pid in cold_pids:
                                    for h in hd1[0]:
                                        try:
                                            await _rpc(decode.client, "evict", resource=mand1[0]["resource"]["name"], component=h.component, page_id=pid, pool=h.pool)
                                        except Exception:
                                            pass
                                req1 = await _invoke(decode.client, "begin_request", name=f"r1-{seq}", session=f"r1-{seq}")
                                matched1 = await _invoke(
                                    decode.client, "kv_static_prepare", config_json=json.dumps(cfgd1[0]), request=req1,
                                    intent_json=json.dumps({"read_page_ids": cold_pids, "cow_source_page_id": None, "private_pages": 0}),
                                    page_size=page_tokens, allow_prefix_miss=True,
                                )
                                hit1 = int(json.loads(matched1.summary_json)["kv_hit_len"])
                                if hit1 > 0:
                                    lease1 = await _invoke(matched1, "finish_alloc", prefix_len=hit1)
                                    torch.npu.set_device(devs[4])
                                    torch.npu.synchronize(devs[4])
                                    slots1 = json.loads(lease1.pool_slots_json)[hd1[0][0].pool]
                                    for c_i, (l_i, kv_i) in enumerate(metad1[0]):
                                        for p_i in range(hit1 // page_tokens):
                                            view = td1[0][c_i][slots1[p_i] * page_tokens : (slots1[p_i] + 1) * page_tokens].view(page_tokens, 4, head_dim)
                                            exp = _expected_slice(cold_pids[p_i], l_i, kv_i, tp1_ids[0], ramps[devs[4]]).expand_as(view)
                                            if bool((view != exp).any().item()):
                                                mismatches_b += 1
                                    verified_b += hit1 // page_tokens
                                    rdma_tp1_hits += 1
                                    await _invoke(lease1, "close")
                                else:
                                    del matched1
                                await _invoke(decode.client, "end_request_named", name=f"r1-{seq}", session=f"r1-{seq}")
                            except Exception as exc:
                                errors_b.append(f"pd_seq_{seq}: {exc!r}")

                        snap = await _rpc(decode.client, "tier_cost_snapshot", parameter="pd_soak_kv")
                        decode.log_fp.flush()
                        receipts = sum(
                            1
                            for line in (decode.root / "daemon.log").read_text(encoding="utf-8").splitlines()
                            if "[TRANSFER-DIAG]" in line and "remote_copy_to" in line
                        )
                        view = exp = None
                        gc.collect()
                        await _close_models(md1, hd1, td1)
                        await _close_models(md2, hd2, td2)
                        await _close_models(mp, hp, tp)
                        self._assert_clean_health(await _rpc(prefill.client, "health"), "pd_prefill")
                        self._assert_clean_health(await _rpc(decode.client, "health"), "pd_decode")
                        self.assertEqual(mismatches_b, 0)
                        self.assertEqual(errors_b, [])
                        self.assertGreater(rdma_tp2_hits, 0)
                        self.assertGreater(receipts, 0)
                        report["phase_b"] = {
                            "iters": seq,
                            "rdma_tp2_hits": rdma_tp2_hits,
                            "rdma_tp1_het_hits": rdma_tp1_hits,
                            "rdma_receipts": receipts,
                            "cancels": cancels,
                            "verified_pages": verified_b,
                            "mismatches": mismatches_b,
                            "active_tiers": {
                                k: v.get("samples")
                                for k, v in snap.get("tiers", {}).items()
                                if v.get("samples", 0) > 0
                            },
                        }
                report_path = os.environ.get("OMNI_FLOW_NPU_STRESS_REPORT", "").strip()
                if report_path:
                    Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")

        asyncio.run(asyncio.wait_for(scenario(), max(300.0, duration_s * 3.0 + 120.0)))


if __name__ == "__main__":
    unittest.main()
