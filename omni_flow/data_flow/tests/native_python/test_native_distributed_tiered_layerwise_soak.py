"""Hardware-agnostic (CUDA GPU / Ascend NPU) byte-exact calibration and sustained
soak CI suite for Data Flow V2:
  1. Local 3-tier L1 Device -> L2 Host CPU -> L3 PackedFileVolume SSD (SyncData)
     offload/upload with non-trivial head-sharded layout format conversion
     (TP=4 <-> TP=2 permuted <-> TP=1 reversed).
  2. PP=2 x TP=2 -> L3 SSD -> PP=1 x TP=1 merged layerwise restore and
     macro_pages=4 + 3-tier SSD heterogeneous TP conversion.
  3. Dual-daemon RDMA/TCP remote format conversion across ALL source tiers
     (RemoteDevice, RemoteHost CPU, RemoteFile SSD) covering both sender_permute
     and receiver_permute with OMNI_FLOW_VERIFY_REMOTE_BYTES=1 (BLAKE3 digests +
     Host-reference layout integrity verification).
  4. Multi-stage Layerwise Staged Preload (staged_wave -> staged_commit ->
     staged_adopt) with remote format conversion, mid-stream abort atomicity,
     and post-adoption GPU -> CPU -> SSD offload/re-upload calibration.
  5. Opt-in sustained soak (OMNI_FLOW_SOAK_SECONDS > 0):
     Phase A saturated 3-tier CPU->SSD format-conversion soak with cancellations;
     Phase B dual-daemon RDMA PD soak combining RemoteDevice / RemoteHost /
     RemoteFile format conversions + continuous 4-stage Layerwise Staged Preload
     with mid-stream aborts and BLAKE3/Host-reference verification.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import re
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


_PEER_TOKEN = "dist_tiered_lw_soak_token_0123456789abcdef0123456789abcd"


class _Accel:
    """Thin device abstraction so the same suite runs on CUDA GPUs and Ascend NPUs."""

    def __init__(self, kind: str, ordinals: list[int]):
        self.kind = kind
        self.ordinals = ordinals

    @property
    def accelerator_kind(self) -> str:
        return "GPU" if self.kind == "cuda" else "NPU"

    @property
    def device_kind(self) -> str:
        return "cuda" if self.kind == "cuda" else "npu"

    def torch_device(self, ordinal: int) -> str:
        return f"{self.kind}:{ordinal}"

    def set_device(self, ordinal: int) -> None:
        if self.kind == "cuda":
            torch.cuda.set_device(ordinal)
        else:
            torch.npu.set_device(ordinal)

    def synchronize(self, ordinal: int) -> None:
        if self.kind == "cuda":
            torch.cuda.synchronize(ordinal)
        else:
            torch.npu.synchronize(ordinal)

    def stream_ptr(self, ordinal: int) -> int:
        if self.kind == "cuda":
            return int(torch.cuda.current_stream(ordinal).cuda_stream)
        return int(torch.npu.current_stream(ordinal).npu_stream)


def _detect_accel() -> _Accel | None:
    if nv is None:
        return None
    forced = os.environ.get("OMNI_FLOW_SOAK_DEVICE_KIND", "").strip().lower()
    if forced in ("", "cuda") and torch.cuda.is_available() and torch.cuda.device_count() >= 1:
        raw = os.environ.get("OMNI_FLOW_V2_CUDA_DEVICES", "").strip()
        ordinals = (
            [int(part.strip()) for part in raw.split(",") if part.strip()]
            if raw
            else list(range(int(torch.cuda.device_count())))
        )
        return _Accel("cuda", ordinals)
    if (
        forced in ("", "npu")
        and torch_npu is not None
        and hasattr(torch, "npu")
        and torch.npu.is_available()
        and torch.npu.device_count() >= 1
    ):
        raw = os.environ.get("OMNI_FLOW_V2_NPU_DEVICES", "").strip()
        ordinals = (
            [int(part.strip()) for part in raw.split(",") if part.strip()]
            if raw
            else list(range(int(torch.npu.device_count())))
        )
        return _Accel("npu", ordinals)
    return None


def _redis_binary() -> str | None:
    env_bin = os.environ.get("REDIS_SERVER_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    return shutil.which("redis-server")


def _detect_host_ip() -> str:
    explicit = os.environ.get("OMNI_FLOW_HOST_IP", "").strip()
    if explicit and explicit != "127.0.0.1":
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


def _detect_roce_gid_index() -> int:
    for key in ("OMNI_FLOW_SOAK_GID_INDEX", "MC_GID_INDEX"):
        raw = os.environ.get(key, "").strip()
        if raw:
            return int(raw)
    ib_dir = Path("/sys/class/infiniband")
    if ib_dir.is_dir():
        for dev in sorted(ib_dir.iterdir()):
            port_dir = dev / "ports" / "1"
            gids_dir = port_dir / "gids"
            types_dir = port_dir / "gid_attrs" / "types"
            ndevs_dir = port_dir / "gid_attrs" / "ndevs"
            if not gids_dir.is_dir():
                continue
            candidates = []
            for gid_file in sorted(gids_dir.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 999):
                if not gid_file.name.isdigit():
                    continue
                idx = int(gid_file.name)
                try:
                    gid = gid_file.read_text(encoding="utf-8").strip().lower()
                    gtype = (types_dir / gid_file.name).read_text(encoding="utf-8").strip() if (types_dir / gid_file.name).is_file() else ""
                    ndev = (ndevs_dir / gid_file.name).read_text(encoding="utf-8").strip() if (ndevs_dir / gid_file.name).is_file() else ""
                except OSError:
                    continue
                if gid.startswith("0000:0000:0000:0000:0000:ffff:") and not gid.endswith("0000:0000"):
                    is_v2 = "roce v2" in gtype.lower()
                    candidates.append((0 if (is_v2 and ndev) else (1 if is_v2 else 2), idx))
            if candidates:
                candidates.sort()
                return candidates[0][1]
    return 7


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


async def _rpc(client, method: str, **payload):
    body = {"method": method, **payload}
    raw = await _invoke(client, "call_json", request=json.dumps(body))
    return json.loads(raw)


def _proc_stats(pid: int, ssd_dir: Path | None = None) -> tuple[float, int, int]:
    rss_mib = 0.0
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_mib = int(line.split()[1]) / 1024.0
                break
    except OSError:
        pass
    total_fds = 0
    ssd_fds = 0
    ssd_prefix = str(ssd_dir) if ssd_dir is not None else ""
    try:
        fd_dir = Path(f"/proc/{pid}/fd")
        for entry in fd_dir.iterdir():
            total_fds += 1
            if ssd_prefix:
                try:
                    if os.readlink(entry).startswith(ssd_prefix):
                        ssd_fds += 1
                except OSError:
                    pass
    except OSError:
        pass
    return rss_mib, total_fds, ssd_fds


def _expected_slice(
    page_id: int,
    layer_idx: int,
    kv_idx: int,
    head_ids: list[int],
    token_ramp: torch.Tensor,
) -> torch.Tensor:
    head_vals = torch.tensor(
        [(page_id * 31 + layer_idx * 17 + kv_idx * 7 + hid * 3) % 251 for hid in head_ids],
        dtype=torch.int32,
        device=token_ramp.device,
    ).view(1, len(head_ids), 1)
    return ((token_ramp.to(torch.int32) + head_vals) % 251).to(torch.uint8)


def _assign_devices(ordinals: list[int], count: int) -> list[int]:
    return [ordinals[idx % len(ordinals)] for idx in range(count)]


class _RedisFixture:
    def __init__(self, root: Path, redis_bin: str):
        self.root = root / "redis"
        self.root.mkdir(parents=True, exist_ok=True)
        self.redis_bin = redis_bin
        self.port = _free_port()
        self.url = f"redis://127.0.0.1:{self.port}/0"
        self.proc = None
        self.log_fp = None

    def __enter__(self):
        self.log_fp = open(self.root / "redis.log", "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [
                self.redis_bin,
                "--bind",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--save",
                "",
                "--appendonly",
                "no",
                "--dir",
                str(self.root),
            ],
            stdout=self.log_fp,
            stderr=self.log_fp,
        )
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.2):
                    return self
            except OSError:
                time.sleep(0.05)
        raise RuntimeError(f"redis-server on port {self.port} failed to start")

    def __exit__(self, *exc):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
        if self.log_fp is not None:
            self.log_fp.close()


async def _register_tp_model(
    client,
    accel: _Accel,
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
    host_high: int = 15,
    host_low: int = 5,
    ssd_ratio: float = 4.0,
    ssd_high: int = 15,
    ssd_low: int = 5,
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
                "high_percent": ssd_high,
                "low_percent": ssd_low,
            },
        ]
    rank_count = len(devices)
    models = [
        client.model_pools(
            json.dumps(
                {
                    "resource": res,
                    "tp_size": rank_count,
                    "tiers": tiers,
                    "watermark_batch_pages": watermark_batch,
                }
            )
        )
        for _ in range(rank_count)
    ]
    handles = []
    for rank, (model, local_heads, dev) in enumerate(
        zip(models, rank_heads, devices)
    ):
        local_layout = dict(canonical, slice_axes=[local_heads])
        grp = await _invoke(
            model,
            "add_named_components",
            config_json=json.dumps(
                {
                    "resource_group": {
                        "group_id": "full",
                        "kind": "token_pages",
                        "same_slots": rank_count == 1,
                    },
                    "layout": local_layout,
                    "canonical_layout": canonical,
                    "page_count": l1_pages,
                    "device": dev,
                    "device_kind": accel.device_kind,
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
        accel.set_device(dev)
        sjson = json.dumps({str(dev): accel.stream_ptr(dev)})
        await _invoke(model, "activate", streams_json=sjson)
    tensors = [[torch.utils.dlpack.from_dlpack(handle.dlpack()) for handle in grp] for grp in handles]
    cfgs = [
        {
            "resource": manifests[rank]["resource"]["name"],
            "component": "",
            "components": [
                {
                    "component": handle.component,
                    "pool": handle.pool,
                    "rank": {"rank": rank, "component": idx},
                }
                for idx, handle in enumerate(grp)
            ],
        }
        for rank, grp in enumerate(handles)
    ]
    meta = [
        [
            (int(json.loads(handle.component)[0][1:]), 0 if json.loads(handle.component)[1] == "k" else 1)
            for handle in grp
        ]
        for grp in handles
    ]
    return models, handles, manifests, tensors, cfgs, meta


async def _publish_pages(
    client,
    accel: _Accel,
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
        accel.set_device(dev)
        ramp = torch.arange(page_tokens, dtype=torch.uint8).to(accel.torch_device(dev)).view(page_tokens, 1, 1)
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
            [handle.pool for handle in handles[rank]],
            rank=rank,
            ordinal=dev,
            host=False,
            sequence_has_history=False,
            import_lease=True,
        )
        await _invoke(wrk, "prepare")
        n_heads = len(rank_head_ids[rank])
        for comp_idx, (layer_idx, kv_idx) in enumerate(meta[rank]):
            tensor = tensors[rank][comp_idx]
            for page_idx, slot in enumerate(slots):
                view = tensor[slot * page_tokens : (slot + 1) * page_tokens].view(
                    page_tokens, n_heads, head_dim
                )
                exp = _expected_slice(pids[page_idx], layer_idx, kv_idx, rank_head_ids[rank], ramp)
                view.copy_(exp.expand_as(view))
        wrk.record_completion(accel.stream_ptr(dev))
        await _invoke(wrk, "wait_completion")
        rcpt = lease.publish_complete_queued([wrk.producer], slots, pids)
        await _invoke(rcpt, "result", timeout=None)
        await _invoke(wrk, "close")
        await _invoke(prod, "close")
        await _invoke(lease, "close")
    await _invoke(client, "end_request_named", name=req_name, session=req_name)


async def _publish_pages_layerwise_staged(
    client,
    accel: _Accel,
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
    *,
    param: str,
    target_endpoint: str,
    total_stages: int = 4,
    abort_after_stage: int | None = None,
    stream_id: int = 1,
    decode_client=None,
    decode_manifests=None,
    decode_handles=None,
    wait_staged_commit_s: float = 15.0,
) -> dict[str, int]:
    """Write and stream KV layers incrementally in `total_stages` waves via
    `notify_staged_preload_wave_compact_async` before terminal publication."""
    req = await _invoke(client, "begin_request", name=req_name, session=req_name)
    selector = {
        "role": "consumer",
        "endpoint": target_endpoint,
        "parameters": [param],
        "revision": "r1",
        "placement": "highest",
        "direction": "forward",
    }
    held = await _invoke(
        client,
        "preload",
        session=req_name,
        request=req,
        target_json=json.dumps(selector),
    )
    rank_state = []
    delivered_waves = 0
    aborted = False
    try:
        for rank, dev in enumerate(devices):
            accel.set_device(dev)
            ramp = torch.arange(page_tokens, dtype=torch.uint8).to(accel.torch_device(dev)).view(page_tokens, 1, 1)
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
                [handle.pool for handle in handles[rank]],
                rank=rank,
                ordinal=dev,
                host=False,
                sequence_has_history=False,
                import_lease=True,
            )
            await _invoke(wrk, "prepare")
            rank_state.append((rank, dev, ramp, lease, slots, prod, wrk))

        all_layer_ids = sorted({layer_idx for rank_meta in meta for (layer_idx, _) in rank_meta})
        layers_per_stage = max(1, (len(all_layer_ids) + total_stages - 1) // total_stages)
        for stage_id in range(total_stages):
            stage_layers = set(all_layer_ids[stage_id * layers_per_stage : (stage_id + 1) * layers_per_stage])
            if not stage_layers:
                continue
            is_last = stage_id == total_stages - 1
            for rank, dev, ramp, _lease, slots, _prod, _wrk in rank_state:
                accel.set_device(dev)
                n_heads = len(rank_head_ids[rank])
                stage_components: list[str] = []
                for comp_idx, (layer_idx, kv_idx) in enumerate(meta[rank]):
                    if layer_idx not in stage_layers:
                        continue
                    tensor = tensors[rank][comp_idx]
                    for page_idx, slot in enumerate(slots):
                        view = tensor[slot * page_tokens : (slot + 1) * page_tokens].view(
                            page_tokens, n_heads, head_dim
                        )
                        exp = _expected_slice(pids[page_idx], layer_idx, kv_idx, rank_head_ids[rank], ramp)
                        view.copy_(exp.expand_as(view))
                    stage_components.append(handles[rank][comp_idx].component)
                accel.synchronize(dev)
                if stage_components:
                    reply = await _invoke(
                        client,
                        "notify_staged_preload_wave_compact",
                        request=int(req),
                        stream_id=int(stream_id),
                        stage_id=int(stage_id),
                        total_stages=int(total_stages),
                        parameter=param,
                        revision="r1",
                        schema="u8",
                        components=stage_components,
                        page_ids=[int(pid) for pid in pids],
                        commit=bool(is_last and abort_after_stage is None),
                        abort=False,
                    )
                    delivered_waves += int(json.loads(reply).get("delivered", 0) if isinstance(reply, str) else reply)
            if abort_after_stage is not None and stage_id == abort_after_stage:
                await asyncio.sleep(0.12)
                aborted = True
                await _invoke(
                    client,
                    "notify_staged_preload_wave_compact",
                    request=int(req),
                    stream_id=int(stream_id),
                    stage_id=int(stage_id),
                    total_stages=int(total_stages),
                    parameter=param,
                    revision="r1",
                    schema="u8",
                    components=[],
                    page_ids=[],
                    commit=False,
                    abort=True,
                )
                await asyncio.sleep(0.12)
                break
            if not is_last:
                await asyncio.sleep(0.015)

        if not aborted and decode_client is not None and decode_manifests is not None and decode_handles is not None:
            # Wait for pre-publish Layerwise Staged Preload commit to land on
            # Decode L1 BEFORE Prefill publishes to Redis, proving true
            # incremental staged handoff rather than post-publish fallback.
            deadline = time.monotonic() + wait_staged_commit_s
            d_res0 = decode_manifests[0]["resource"]["name"]
            sample_handles = [decode_handles[0][0], decode_handles[0][-1]]
            while True:
                all_ready = True
                for pid in pids:
                    for d_handle in sample_handles:
                        snap = await _rpc(
                            decode_client,
                            "snapshot",
                            resource=d_res0,
                            component=d_handle.component,
                            page_id=pid,
                        )
                        if not any(
                            row["phase"] == "ready" and row["key"]["location"]["pool"] == d_handle.pool
                            for row in snap
                        ):
                            all_ready = False
                            break
                    if not all_ready:
                        break
                if all_ready:
                    break
                if time.monotonic() >= deadline:
                    raise AssertionError(
                        f"Decode did not receive pre-publish Layerwise staged_commit for pids={pids} within {wait_staged_commit_s}s"
                    )
                await asyncio.sleep(0.02)

        for rank, dev, _ramp, lease, slots, prod, wrk in rank_state:
            accel.set_device(dev)
            wrk.record_completion(accel.stream_ptr(dev))
            await _invoke(wrk, "wait_completion")
            if not aborted:
                rcpt = lease.publish_complete_queued([wrk.producer], slots, pids)
                await _invoke(rcpt, "result", timeout=None)
            await _invoke(wrk, "close")
            await _invoke(prod, "close", cancel=aborted)
            await _invoke(lease, "close")
    finally:
        try:
            await _invoke(held, "close")
        except Exception:
            pass
        del held
        await _invoke(client, "end_request_named", name=req_name, session=req_name, cancel=aborted)
    return {"delivered_waves": delivered_waves, "aborted": int(aborted)}


async def _wait_tier_ready(
    client,
    manifests,
    handles,
    pids: list[int],
    tier_index: int,
    timeout_s: float = 30.0,
) -> None:
    tier_pools = manifests[0]["cold_tiers"][tier_index]["targets"]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ready = True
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
                        and row["key"]["location"]["pool"] == tier_pools[handle.component]
                        for row in snap
                    ):
                        ready = False
                        break
                if not ready:
                    break
            if not ready:
                break
        if ready:
            return
        await asyncio.sleep(0.1)
    raise AssertionError(f"tier[{tier_index}] did not reach ready for pids={pids} within {timeout_s}s")


async def _evict_pools(
    client,
    manifests,
    handles,
    pids: list[int],
    *,
    evict_l1: bool = True,
    evict_l2_host: bool = False,
    verify_remaining_tier: int | None = None,
    timeout_s: float = 15.0,
) -> None:
    """Evict L1 (and optionally canonical L2 Host) replicas cleanly in tier order
    so active watermark workers cannot recreate evicted downstream tiers."""
    cold_tiers = manifests[0].get("cold_tiers") or []
    host_pools = cold_tiers[0]["targets"] if evict_l2_host and len(cold_tiers) >= 1 else {}
    l1_pool_map: dict[str, tuple[str, str]] = {}
    if evict_l1:
        for rank, grp in enumerate(handles):
            rname = manifests[rank]["resource"]["name"]
            for handle in grp:
                l1_pool_map[handle.pool] = (rname, handle.component)
    l2_pool_set = set(host_pools.values())
    target_pools = set(l1_pool_map) | l2_pool_set
    if not target_pools:
        return
    all_components = sorted({h.component for grp in handles for h in grp})
    res0 = manifests[0]["resource"]["name"]

    async def _evict_one(resource: str, component: str, pid: int, pool: str, layout: str | None) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            payload = {"resource": resource, "component": component, "page_id": pid, "pool": pool}
            if layout is not None:
                payload["layout"] = layout
            try:
                await _rpc(client, "evict", **payload)
                return
            except Exception as exc:
                msg = str(exc).lower()
                if (
                    isinstance(exc, nv.NativeNotFound)
                    or "not found" in msg
                    or "absent" in msg
                    or "slot member inventory unavailable" in msg
                ):
                    return
                if (isinstance(exc, nv.NativeBusy) or "busy" in msg or "lease" in msg) and time.monotonic() < deadline:
                    await asyncio.sleep(0.02)
                    continue
                raise

    for pid in pids:
        # Drain L1 sources first, then canonical L2 Host backups.
        if evict_l1:
            for rank, grp in enumerate(handles):
                rname = manifests[rank]["resource"]["name"]
                for handle in grp:
                    await _evict_one(rname, handle.component, pid, handle.pool, None)
        if evict_l2_host:
            # Aligned-group eviction retires every component together, so loop
            # on snapshot until every canonical Host replica is gone.
            deadline = time.monotonic() + timeout_s
            canonical_layout: str | None = None
            while True:
                remaining = []
                for comp_name in all_components:
                    host_pool = host_pools.get(comp_name)
                    if not host_pool:
                        continue
                    if canonical_layout is None:
                        snap = await _rpc(client, "snapshot", resource=res0, component=comp_name, page_id=pid)
                        for row in snap:
                            if row["key"]["location"]["pool"] == host_pool:
                                canonical_layout = row["key"]["layout"]
                                remaining.append((comp_name, host_pool, canonical_layout))
                                break
                    else:
                        remaining.append((comp_name, host_pool, canonical_layout))
                if not remaining:
                    break
                for comp_name, host_pool, lay in remaining:
                    await _evict_one(res0, comp_name, pid, host_pool, lay)
                # Confirm zero L1/L2 replicas remain in snapshot for anchor component.
                chk = await _rpc(client, "snapshot", resource=res0, component=all_components[0], page_id=pid)
                still_present = [
                    row for row in chk
                    if row["key"]["location"]["pool"] in target_pools
                ]
                if not still_present:
                    break
                # Re-evict any recreated L1 copy before retrying L2.
                for row in still_present:
                    pool = row["key"]["location"]["pool"]
                    rname = l1_pool_map[pool][0] if pool in l1_pool_map else res0
                    await _evict_one(rname, all_components[0], pid, pool, row["key"]["layout"])
                if time.monotonic() >= deadline:
                    raise AssertionError(f"failed to evict L1/L2 pools for pid={pid}; remaining={still_present}")
                await asyncio.sleep(0.02)
        if verify_remaining_tier is not None:
            keep_pools = cold_tiers[verify_remaining_tier]["targets"]
            for comp_name in (all_components[0], all_components[-1]):
                snap = await _rpc(client, "snapshot", resource=res0, component=comp_name, page_id=pid)
                pools_seen = [(row["key"]["location"]["pool"], row["phase"]) for row in snap]
                expected_pool = keep_pools[comp_name]
                if any(p in target_pools for p, _ in pools_seen):
                    raise AssertionError(
                        f"expected evicted pools absent for pid={pid} comp={comp_name}; snapshot={pools_seen}"
                    )
                if not any(p == expected_pool and ph == "ready" for p, ph in pools_seen):
                    raise AssertionError(
                        f"expected tier[{verify_remaining_tier}] pool={expected_pool} ready for pid={pid} comp={comp_name}; snapshot={pools_seen}"
                    )


async def _restore_and_verify(
    client,
    accel: _Accel,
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
) -> int:
    req = await _invoke(client, "begin_request", name=req_name, session=req_name)
    verified_pages = 0
    try:
        for rank, dev in enumerate(devices):
            accel.set_device(dev)
            ramp = torch.arange(page_tokens, dtype=torch.uint8).to(accel.torch_device(dev)).view(page_tokens, 1, 1)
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
            expected_len = len(pids) * page_tokens
            if hit_len != expected_len:
                raise AssertionError(f"{req_name} rank={rank}: expected hit_len={expected_len}, got {hit_len}")
            lease = await _invoke(matched, "finish_alloc", prefix_len=hit_len)
            accel.synchronize(dev)
            slots = json.loads(lease.pool_slots_json)[handles[rank][0].pool]
            n_heads = len(rank_head_ids[rank])
            for comp_idx, (layer_idx, kv_idx) in enumerate(meta[rank]):
                tensor = tensors[rank][comp_idx]
                for page_idx, slot in enumerate(slots):
                    view = tensor[slot * page_tokens : (slot + 1) * page_tokens].view(
                        page_tokens, n_heads, head_dim
                    )
                    exp = _expected_slice(pids[page_idx], layer_idx, kv_idx, rank_head_ids[rank], ramp).expand_as(view)
                    if bool((view != exp).any().item()):
                        diff_idx = int((view != exp).nonzero(as_tuple=False)[0][0].item())
                        raise AssertionError(
                            f"BYTE MISMATCH in {req_name} rank={rank} comp={handles[rank][comp_idx].component} "
                            f"pid={pids[page_idx]} token={diff_idx}"
                        )
            verified_pages += len(pids)
            await _invoke(lease, "close")
    finally:
        await _invoke(client, "end_request_named", name=req_name, session=req_name)
    return verified_pages


async def _close_models(models, handles, tensors) -> None:
    tensors.clear()
    handles.clear()
    gc.collect()
    for model in models:
        await _invoke(model, "close")


def _parse_transfer_diag_lines(log_text: str) -> list[dict]:
    records: list[dict] = []
    for line in log_text.splitlines():
        if "[TRANSFER-DIAG]" not in line:
            continue
        match = re.search(r"\[TRANSFER-DIAG\]\s*(\{.*\})", line)
        if match:
            try:
                records.append(json.loads(match.group(1)))
            except Exception:
                pass
    return records


class NativeDistributedTieredLayerwiseSoakTests(unittest.TestCase):
    def _require_accel(self) -> _Accel:
        accel = _detect_accel()
        if accel is None or not accel.ordinals:
            self.skipTest("requires native Data Flow V2 extension + at least 1 CUDA GPU or Ascend NPU")
        return accel

    def _require_redis(self) -> str:
        redis_bin = _redis_binary()
        if not redis_bin:
            self.skipTest("redis-server binary unavailable")
        return redis_bin

    def _assert_clean_health(self, health: dict, label: str) -> None:
        self.assertTrue(health.get("ready"), f"{label}: daemon not ready: {health}")
        self.assertEqual(int(health.get("quarantined_pages", 0)), 0, f"{label}: quarantined_pages={health}")
        self.assertEqual(int(health.get("quarantined_bytes", 0)), 0, f"{label}: quarantined_bytes={health}")
        self.assertEqual(int(health.get("held_references", 0)), 0, f"{label}: held_references={health}")

    def test_local_3tier_cpu_to_ssd_format_conversion_byte_exact(self):
        accel = self._require_accel()
        devs4 = _assign_devices(accel.ordinals, 4)
        devs2 = _assign_devices(accel.ordinals, 2)
        dev1 = [accel.ordinals[0]]

        async def scenario():
            with tempfile.TemporaryDirectory(prefix="omni-tier3-fmt-") as tmp:
                with _DaemonFixture(Path(tmp), "tier3_fmt", accel, accel.ordinals, cpu_gb=4) as fx:
                    layers = [f"l{i}" for i in range(16)]
                    all_heads = [f"h{i}" for i in range(8)]
                    tp4_heads = [["h0", "h1"], ["h2", "h3"], ["h4", "h5"], ["h6", "h7"]]
                    tp4_ids = [[0, 1], [2, 3], [4, 5], [6, 7]]
                    tp2_perm_heads = [["h7", "h0", "h5", "h2"], ["h3", "h4", "h1", "h6"]]
                    tp2_perm_ids = [[7, 0, 5, 2], [3, 4, 1, 6]]
                    tp1_rev_heads = [list(reversed(all_heads))]
                    tp1_rev_ids = [list(reversed(range(8)))]
                    page_tokens, head_dim = 64, 128

                    m4, h4, man4, t4, cfg4, meta4 = await _register_tp_model(
                        fx.client, accel, "m_tp4", "kv_fmt", "tp4", layers, all_heads, tp4_heads,
                        devs4, page_tokens, head_dim, 16, fx.ssd_dir, with_tiers=True,
                    )
                    m2, h2, man2, t2, cfg2, meta2 = await _register_tp_model(
                        fx.client, accel, "m_tp2", "kv_fmt", "tp2_perm", layers, all_heads, tp2_perm_heads,
                        devs2, page_tokens, head_dim, 16, fx.ssd_dir, with_tiers=True,
                    )
                    m1, h1, _man1, t1, cfg1, meta1 = await _register_tp_model(
                        fx.client, accel, "m_tp1", "kv_fmt", "tp1_rev", layers, all_heads, tp1_rev_heads,
                        dev1, page_tokens, head_dim, 16, fx.ssd_dir, with_tiers=False,
                    )

                    # Forward: TP=4 -> L2 Host -> L3 PackedFileVolume SSD -> evict L1+L2 -> TP=2 permuted & TP=1 reversed
                    snap_before = await _rpc(fx.client, "tier_cost_snapshot", parameter="kv_fmt")
                    local_file_before = snap_before.get("tiers", {}).get("LocalFile", {}).get("samples", 0)
                    pids_fwd = [101, 102, 103, 104]
                    await _publish_pages(fx.client, accel, cfg4, h4, t4, meta4, tp4_ids, devs4, page_tokens, head_dim, pids_fwd, "pub-tp4")
                    await _wait_tier_ready(fx.client, man4, h4, pids_fwd, tier_index=1)
                    await _evict_pools(fx.client, man4, h4, pids_fwd, evict_l1=True, evict_l2_host=True, verify_remaining_tier=1)

                    await _restore_and_verify(fx.client, accel, cfg2, h2, t2, meta2, tp2_perm_ids, devs2, page_tokens, head_dim, pids_fwd, "ssd-to-tp2-perm")
                    await _evict_pools(fx.client, man2, h2, pids_fwd, evict_l1=True, evict_l2_host=True)
                    await _restore_and_verify(fx.client, accel, cfg1, h1, t1, meta1, tp1_rev_ids, dev1, page_tokens, head_dim, pids_fwd, "ssd-to-tp1-rev")

                    # Reverse: TP=2 permuted -> L2 Host -> L3 SSD -> evict L1+L2 -> TP=4
                    pids_rev = [201, 202, 203, 204]
                    await _publish_pages(fx.client, accel, cfg2, h2, t2, meta2, tp2_perm_ids, devs2, page_tokens, head_dim, pids_rev, "pub-tp2-perm")
                    await _wait_tier_ready(fx.client, man2, h2, pids_rev, tier_index=1)
                    await _evict_pools(fx.client, man2, h2, pids_rev, evict_l1=True, evict_l2_host=True, verify_remaining_tier=1)
                    await _restore_and_verify(fx.client, accel, cfg4, h4, t4, meta4, tp4_ids, devs4, page_tokens, head_dim, pids_rev, "ssd-to-tp4")

                    snap = await _rpc(fx.client, "tier_cost_snapshot", parameter="kv_fmt")
                    local_file_after = snap.get("tiers", {}).get("LocalFile", {}).get("samples", 0)
                    self.assertGreater(
                        local_file_after,
                        local_file_before,
                        f"expected LocalFile transfer samples to increase beyond probe ({local_file_before} -> {local_file_after})",
                    )
                    self.assertLessEqual(fx.ssd_fds(), 4)

                    await _close_models(m1, h1, t1)
                    await _close_models(m2, h2, t2)
                    await _close_models(m4, h4, t4)
                    self._assert_clean_health(await _rpc(fx.client, "health"), "tier3_fmt")

        asyncio.run(asyncio.wait_for(scenario(), 180))

    def test_pp2_tp2_to_pp1_tp1_and_macro_page_3tier_ssd_conversion(self):
        accel = self._require_accel()
        devs4 = _assign_devices(accel.ordinals, 4)
        devs2 = _assign_devices(accel.ordinals, 2)
        dev1 = [accel.ordinals[0]]

        async def scenario():
            with tempfile.TemporaryDirectory(prefix="omni-pp-macro-") as tmp:
                root = Path(tmp)
                # Part 1: PP=2 x TP=2 -> L2 Host -> L3 SSD -> PP=1 x TP=1 reversed heads
                with _DaemonFixture(root, "pp_merge", accel, accel.ordinals, cpu_gb=4) as fx:
                    layers = [f"l{i}" for i in range(16)]
                    stage0 = layers[:8]
                    stage1 = layers[8:]
                    all_heads = ["h0", "h1", "h2", "h3"]
                    tp2_heads = [["h0", "h1"], ["h2", "h3"]]
                    tp2_ids = [[0, 1], [2, 3]]
                    page_tokens, head_dim = 64, 128

                    ms0, hs0, mans0, ts0, cfgs0, metas0 = await _register_tp_model(
                        fx.client, accel, "pp2_tp2_s0", "kv_pp", "pp2_tp2_s0", stage0, all_heads, tp2_heads,
                        devs4[:2], page_tokens, head_dim, 16, fx.ssd_dir, with_tiers=True,
                    )
                    ms1, hs1, mans1, ts1, cfgs1, metas1 = await _register_tp_model(
                        fx.client, accel, "pp2_tp2_s1", "kv_pp", "pp2_tp2_s1", stage1, all_heads, tp2_heads,
                        devs4[2:4], page_tokens, head_dim, 16, fx.ssd_dir, with_tiers=True,
                    )
                    md, hd, _mand, td, cfgd, metad = await _register_tp_model(
                        fx.client, accel, "pp1_tp1", "kv_pp", "pp1_tp1_rev", layers, all_heads, [["h3", "h2", "h1", "h0"]],
                        dev1, page_tokens, head_dim, 16, fx.ssd_dir, with_tiers=False,
                    )
                    snap_pp_before = await _rpc(fx.client, "tier_cost_snapshot", parameter="kv_pp")
                    lf_pp_before = snap_pp_before.get("tiers", {}).get("LocalFile", {}).get("samples", 0)
                    pids = [301, 302, 303, 304]
                    await _publish_pages(fx.client, accel, cfgs0, hs0, ts0, metas0, tp2_ids, devs4[:2], page_tokens, head_dim, pids, "pub-pp2-s0")
                    await _publish_pages(fx.client, accel, cfgs1, hs1, ts1, metas1, tp2_ids, devs4[2:4], page_tokens, head_dim, pids, "pub-pp2-s1")
                    await _wait_tier_ready(fx.client, mans0, hs0, pids, tier_index=1)
                    await _wait_tier_ready(fx.client, mans1, hs1, pids, tier_index=1)
                    await _evict_pools(fx.client, mans0, hs0, pids, evict_l1=True, evict_l2_host=True, verify_remaining_tier=1)
                    await _evict_pools(fx.client, mans1, hs1, pids, evict_l1=True, evict_l2_host=True, verify_remaining_tier=1)
                    await _restore_and_verify(fx.client, accel, cfgd, hd, td, metad, [[3, 2, 1, 0]], dev1, page_tokens, head_dim, pids, "ssd-pp1-rev")
                    snap_pp_after = await _rpc(fx.client, "tier_cost_snapshot", parameter="kv_pp")
                    self.assertGreater(
                        snap_pp_after.get("tiers", {}).get("LocalFile", {}).get("samples", 0),
                        lf_pp_before,
                    )

                    await _close_models(md, hd, td)
                    await _close_models(ms1, hs1, ts1)
                    await _close_models(ms0, hs0, ts0)
                    self._assert_clean_health(await _rpc(fx.client, "health"), "pp_merge")

                # Part 2: macro_pages=4 + 3-tier SSD + TP=2 -> TP=1 permuted heads
                with _DaemonFixture(root, "macro_tier3", accel, accel.ordinals, cpu_gb=4, macro_pages=4) as fx:
                    layers = [f"l{i}" for i in range(8)]
                    all_heads = ["h0", "h1", "h2", "h3"]
                    page_tokens, head_dim = 64, 128
                    mw, hw, manw, tw, cfgw, metaw = await _register_tp_model(
                        fx.client, accel, "mac_tp2", "kv_mac", "tp2", layers, all_heads, [["h0", "h1"], ["h2", "h3"]],
                        devs2, page_tokens, head_dim, 16, fx.ssd_dir, with_tiers=True,
                    )
                    mr, hr, _manr, tr, cfgr, metar = await _register_tp_model(
                        fx.client, accel, "mac_tp1", "kv_mac", "tp1_perm", layers, all_heads, [["h2", "h0", "h3", "h1"]],
                        dev1, page_tokens, head_dim, 16, fx.ssd_dir, with_tiers=False,
                    )
                    snap_mac_before = await _rpc(fx.client, "tier_cost_snapshot", parameter="kv_mac")
                    lf_mac_before = snap_mac_before.get("tiers", {}).get("LocalFile", {}).get("samples", 0)
                    pids = [401, 402, 403, 404]
                    await _publish_pages(fx.client, accel, cfgw, hw, tw, metaw, [[0, 1], [2, 3]], devs2, page_tokens, head_dim, pids, "pub-mac")
                    await _wait_tier_ready(fx.client, manw, hw, pids, tier_index=1)
                    await _evict_pools(fx.client, manw, hw, pids, evict_l1=True, evict_l2_host=True, verify_remaining_tier=1)
                    await _restore_and_verify(fx.client, accel, cfgr, hr, tr, metar, [[2, 0, 3, 1]], dev1, page_tokens, head_dim, pids, "ssd-mac-tp1")
                    snap_mac_after = await _rpc(fx.client, "tier_cost_snapshot", parameter="kv_mac")
                    self.assertGreater(
                        snap_mac_after.get("tiers", {}).get("LocalFile", {}).get("samples", 0),
                        lf_mac_before,
                    )

                    await _close_models(mr, hr, tr)
                    await _close_models(mw, hw, tw)
                    self._assert_clean_health(await _rpc(fx.client, "health"), "macro_tier3")

        asyncio.run(asyncio.wait_for(scenario(), 180))

    def test_remote_rdma_all_tiers_format_conversion_with_blake3_and_layout_integrity(self):
        accel = self._require_accel()
        redis_bin = self._require_redis()
        host_ip = _detect_host_ip()
        protocol = _detect_remote_protocol()
        peer_ip = host_ip if protocol == "rdma" else "127.0.0.1"
        devs2 = _assign_devices(accel.ordinals, 2)
        dev1 = [accel.ordinals[-1]]

        async def scenario():
            with tempfile.TemporaryDirectory(prefix="omni-rdma-fmt-") as tmp:
                root = Path(tmp)
                with _RedisFixture(root, redis_bin) as rds:
                    with _DaemonFixture(
                        root, "prefill", accel, accel.ordinals,
                        protocol=protocol, host_ip=host_ip, redis_url=rds.url, peers=[peer_ip],
                        cpu_gb=4, verify_remote_bytes=True,
                    ) as prefill, _DaemonFixture(
                        root, "decode", accel, accel.ordinals,
                        protocol=protocol, host_ip=host_ip, redis_url=rds.url, peers=[peer_ip],
                        cpu_gb=4, verify_remote_bytes=True,
                    ) as decode:
                        layers = [f"l{i}" for i in range(12)]
                        all_heads = [f"h{i}" for i in range(8)]
                        p_heads = [["h0", "h1", "h2", "h3"], ["h4", "h5", "h6", "h7"]]
                        p_ids = [[0, 1, 2, 3], [4, 5, 6, 7]]
                        d2_perm_heads = [["h7", "h0", "h5", "h2"], ["h3", "h4", "h1", "h6"]]
                        d2_perm_ids = [[7, 0, 5, 2], [3, 4, 1, 6]]
                        d1_rev_heads = [list(reversed(all_heads))]
                        d1_rev_ids = [list(reversed(range(8)))]
                        page_tokens, head_dim = 64, 128

                        mp, hp, manp, tp, cfgp, metap = await _register_tp_model(
                            prefill.client, accel, "p_tp2", "kv_rdma_fmt", "tp2", layers, all_heads, p_heads,
                            devs2, page_tokens, head_dim, 24, prefill.ssd_dir, with_tiers=True, watermark_batch=8,
                        )
                        md2, hd2, mand2, td2, cfgd2, metad2 = await _register_tp_model(
                            decode.client, accel, "d_tp2_perm", "kv_rdma_fmt", "tp2_perm", layers, all_heads, d2_perm_heads,
                            devs2, page_tokens, head_dim, 24, decode.ssd_dir, with_tiers=False,
                        )
                        md1, hd1, mand1, td1, cfgd1, metad1 = await _register_tp_model(
                            decode.client, accel, "d_tp1_rev", "kv_rdma_fmt", "tp1_rev", layers, all_heads, d1_rev_heads,
                            dev1, page_tokens, head_dim, 24, decode.ssd_dir, with_tiers=False,
                        )

                        # R1: RemoteDevice -> Decode TP=2 permuted & TP=1 reversed
                        pids_dev = [501, 502, 503, 504]
                        await _publish_pages(prefill.client, accel, cfgp, hp, tp, metap, p_ids, devs2, page_tokens, head_dim, pids_dev, "pub-rdev")
                        await asyncio.sleep(0.25)
                        await _restore_and_verify(decode.client, accel, cfgd2, hd2, td2, metad2, d2_perm_ids, devs2, page_tokens, head_dim, pids_dev, "rdev-to-tp2-perm")
                        await _evict_pools(decode.client, mand2, hd2, pids_dev, evict_l1=True)
                        await _restore_and_verify(decode.client, accel, cfgd1, hd1, td1, metad1, d1_rev_ids, dev1, page_tokens, head_dim, pids_dev, "rdev-to-tp1-rev")
                        await _evict_pools(decode.client, mand1, hd1, pids_dev, evict_l1=True)

                        # R2: RemoteHost (CPU only on Prefill) -> Decode TP=2 permuted (sender/receiver permute) & TP=1 reversed
                        pids_host = [511, 512, 513, 514]
                        await _publish_pages(prefill.client, accel, cfgp, hp, tp, metap, p_ids, devs2, page_tokens, head_dim, pids_host, "pub-rhost")
                        await _wait_tier_ready(prefill.client, manp, hp, pids_host, tier_index=0)
                        await _evict_pools(prefill.client, manp, hp, pids_host, evict_l1=True, evict_l2_host=False, verify_remaining_tier=0)
                        await asyncio.sleep(0.25)
                        await _restore_and_verify(decode.client, accel, cfgd2, hd2, td2, metad2, d2_perm_ids, devs2, page_tokens, head_dim, pids_host, "rhost-to-tp2-perm")
                        await _evict_pools(decode.client, mand2, hd2, pids_host, evict_l1=True)
                        await _restore_and_verify(decode.client, accel, cfgd1, hd1, td1, metad1, d1_rev_ids, dev1, page_tokens, head_dim, pids_host, "rhost-to-tp1-rev")
                        await _evict_pools(decode.client, mand1, hd1, pids_host, evict_l1=True)

                        # R3: RemoteFile (Prefill CPU->SSD, L1+L2 evicted so ONLY SSD exists) -> Decode TP=2 permuted & TP=1 reversed
                        pids_ssd = [521, 522, 523, 524]
                        await _publish_pages(prefill.client, accel, cfgp, hp, tp, metap, p_ids, devs2, page_tokens, head_dim, pids_ssd, "pub-rssd")
                        await _wait_tier_ready(prefill.client, manp, hp, pids_ssd, tier_index=1)
                        await _evict_pools(prefill.client, manp, hp, pids_ssd, evict_l1=True, evict_l2_host=True, verify_remaining_tier=1)
                        await asyncio.sleep(0.25)
                        await _restore_and_verify(decode.client, accel, cfgd2, hd2, td2, metad2, d2_perm_ids, devs2, page_tokens, head_dim, pids_ssd, "rssd-to-tp2-perm")
                        await _evict_pools(decode.client, mand2, hd2, pids_ssd, evict_l1=True)
                        await _restore_and_verify(decode.client, accel, cfgd1, hd1, td1, metad1, d1_rev_ids, dev1, page_tokens, head_dim, pids_ssd, "rssd-to-tp1-rev")

                        snap = await _rpc(decode.client, "tier_cost_snapshot", parameter="kv_rdma_fmt")
                        tiers_obs = {
                            tier_name: info.get("samples", 0)
                            for tier_name, info in snap.get("tiers", {}).items()
                        }
                        self.assertGreater(tiers_obs.get("RemoteDevice", 0), 0, f"missing RemoteDevice samples: {tiers_obs}")
                        self.assertGreater(tiers_obs.get("RemoteHost", 0), 0, f"missing RemoteHost samples: {tiers_obs}")
                        self.assertGreater(tiers_obs.get("RemoteFile", 0), 0, f"missing RemoteFile samples: {tiers_obs}")

                        diags = _parse_transfer_diag_lines(prefill.read_log() + "\n" + decode.read_log())
                        blake3_hits = [rec for rec in diags if rec.get("integrity") == "blake3"]
                        layout_hits = [rec for rec in diags if rec.get("event") == "omni_flow.layout_integrity" and rec.get("status") == "success"]
                        permute_hits = [rec for rec in diags if rec.get("placement") in ("receiver_permute", "sender_permute")]
                        self.assertGreaterEqual(len(blake3_hits), 6, f"expected BLAKE3 receipts, got {len(blake3_hits)}")
                        self.assertGreaterEqual(len(layout_hits), 4, f"expected Host-ref layout_integrity receipts, got {len(layout_hits)}")
                        self.assertGreaterEqual(len(permute_hits), 4, f"expected remote permute receipts, got {len(permute_hits)}")

                        await _close_models(md1, hd1, td1)
                        await _close_models(md2, hd2, td2)
                        await _close_models(mp, hp, tp)
                        self._assert_clean_health(await _rpc(prefill.client, "health"), "prefill")
                        self._assert_clean_health(await _rpc(decode.client, "health"), "decode")

        asyncio.run(asyncio.wait_for(scenario(), 240))

    def test_layerwise_staged_preload_with_format_conversion_and_abort_atomicity(self):
        accel = self._require_accel()
        redis_bin = self._require_redis()
        host_ip = _detect_host_ip()
        protocol = _detect_remote_protocol()
        peer_ip = host_ip if protocol == "rdma" else "127.0.0.1"
        dev_p = [accel.ordinals[0]]
        dev_d = [accel.ordinals[-1]]

        async def scenario():
            with tempfile.TemporaryDirectory(prefix="omni-lw-staged-") as tmp:
                root = Path(tmp)
                with _RedisFixture(root, redis_bin) as rds:
                    with _DaemonFixture(
                        root, "lw_prefill", accel, accel.ordinals,
                        protocol=protocol, host_ip=host_ip, redis_url=rds.url, peers=[peer_ip],
                        cpu_gb=4, verify_remote_bytes=True,
                    ) as prefill, _DaemonFixture(
                        root, "lw_decode", accel, accel.ordinals,
                        protocol=protocol, host_ip=host_ip, redis_url=rds.url, peers=[peer_ip],
                        cpu_gb=4, verify_remote_bytes=True,
                    ) as decode:
                        layers = [f"l{i}" for i in range(16)]
                        all_heads = ["h0", "h1", "h2", "h3"]
                        d_perm_heads = [["h3", "h1", "h2", "h0"]]
                        d_perm_ids = [[3, 1, 2, 0]]
                        page_tokens, head_dim = 64, 128

                        mp, hp, _manp, tp, cfgp, metap = await _register_tp_model(
                            prefill.client, accel, "lw_p", "kv_lw", "tp1_canon", layers, all_heads, [all_heads],
                            dev_p, page_tokens, head_dim, 16, prefill.ssd_dir, with_tiers=False,
                        )
                        md, hd, mand, td, cfgd, metad = await _register_tp_model(
                            decode.client, accel, "lw_d", "kv_lw", "tp1_perm", layers, all_heads, d_perm_heads,
                            dev_d, page_tokens, head_dim, 16, decode.ssd_dir, with_tiers=True, watermark_batch=4,
                        )

                        # L1 + L2: 4-stage incremental Layerwise Staged Preload + remote head-order format conversion
                        pids_ok = [601, 602, 603, 604]
                        res_ok = await _publish_pages_layerwise_staged(
                            prefill.client, accel, cfgp, hp, tp, metap, [[0, 1, 2, 3]], dev_p,
                            page_tokens, head_dim, pids_ok, "lw-stream-ok",
                            param="kv_lw", target_endpoint=decode.endpoint, total_stages=4, stream_id=101,
                            decode_client=decode.client, decode_manifests=mand, decode_handles=hd,
                        )
                        self.assertGreater(res_ok["delivered_waves"], 0)
                        await _restore_and_verify(
                            decode.client, accel, cfgd, hd, td, metad, d_perm_ids, dev_d,
                            page_tokens, head_dim, pids_ok, "lw-adopt-verify",
                        )

                        # L3: Mid-stream Layerwise abort after stage 1 (8/16 layers) must release cleanly without leaks
                        pids_abort = [611, 612]
                        res_abort = await _publish_pages_layerwise_staged(
                            prefill.client, accel, cfgp, hp, tp, metap, [[0, 1, 2, 3]], dev_p,
                            page_tokens, head_dim, pids_abort, "lw-stream-abort",
                            param="kv_lw", target_endpoint=decode.endpoint, total_stages=4,
                            abort_after_stage=1, stream_id=102,
                        )
                        self.assertEqual(res_abort["aborted"], 1)
                        await asyncio.sleep(0.3)
                        req_chk = await _invoke(decode.client, "begin_request", name="lw-abort-chk", session="lw-abort-chk")
                        matched_abort = await _invoke(
                            decode.client, "kv_static_prepare", config_json=json.dumps(cfgd[0]), request=req_chk,
                            intent_json=json.dumps({"read_page_ids": pids_abort, "cow_source_page_id": None, "private_pages": 0}),
                            page_size=page_tokens, allow_prefix_miss=True,
                        )
                        self.assertEqual(int(json.loads(matched_abort.summary_json)["kv_hit_len"]), 0)
                        del matched_abort
                        await _invoke(decode.client, "end_request_named", name="lw-abort-chk", session="lw-abort-chk")

                        # L4: Layerwise-adopted pages spill Decode GPU -> CPU -> SSD, then re-upload from cold SSD byte-exact
                        snap_lw_before = await _rpc(decode.client, "tier_cost_snapshot", parameter="kv_lw")
                        lf_lw_before = snap_lw_before.get("tiers", {}).get("LocalFile", {}).get("samples", 0)
                        await _wait_tier_ready(decode.client, mand, hd, pids_ok, tier_index=1)
                        await _evict_pools(decode.client, mand, hd, pids_ok, evict_l1=True, evict_l2_host=True, verify_remaining_tier=1)
                        # Also evict Prefill L1 so Decode MUST restore from its own cold SSD!
                        await _evict_pools(prefill.client, _manp, hp, pids_ok, evict_l1=True)
                        await _restore_and_verify(
                            decode.client, accel, cfgd, hd, td, metad, d_perm_ids, dev_d,
                            page_tokens, head_dim, pids_ok, "lw-post-ssd-reupload",
                        )

                        plog = prefill.read_log()
                        dlog = decode.read_log()
                        self.assertIn("ttft.v2.preload.staged_wave", plog)
                        self.assertTrue(
                            "ttft.v2.preload.staged_commit" in dlog or "ttft.v2.preload.staged_adopt" in dlog,
                            "expected staged_commit or staged_adopt in decode log",
                        )
                        snap = await _rpc(decode.client, "tier_cost_snapshot", parameter="kv_lw")
                        self.assertGreater(
                            snap.get("tiers", {}).get("LocalFile", {}).get("samples", 0),
                            lf_lw_before,
                        )

                        await _close_models(md, hd, td)
                        await _close_models(mp, hp, tp)
                        self._assert_clean_health(await _rpc(prefill.client, "health"), "lw_prefill")
                        self._assert_clean_health(await _rpc(decode.client, "health"), "lw_decode")

        asyncio.run(asyncio.wait_for(scenario(), 240))

    def test_sustained_3tier_format_conversion_remote_and_layerwise_soak(self):
        duration_s = float(os.environ.get("OMNI_FLOW_SOAK_SECONDS", "0").strip() or "0")
        if duration_s <= 0:
            self.skipTest("opt-in sustained soak; set OMNI_FLOW_SOAK_SECONDS>0 to run")
        accel = self._require_accel()
        redis_bin = self._require_redis()
        host_ip = _detect_host_ip()
        protocol = _detect_remote_protocol()
        peer_ip = host_ip if protocol == "rdma" else "127.0.0.1"
        devs2 = _assign_devices(accel.ordinals, 2)
        dev0 = [accel.ordinals[0]]
        dev1 = [accel.ordinals[-1]]
        report: dict = {
            "device_kind": accel.kind,
            "devices": accel.ordinals,
            "protocol": protocol,
            "duration_s_per_phase": duration_s,
        }

        async def scenario():
            with tempfile.TemporaryDirectory(prefix="omni-dist-soak-") as tmp:
                root = Path(tmp)

                # Phase A: Saturated 3-tier Device -> Host CPU -> PackedFileVolume SSD (SyncData)
                # with concurrent TP=2 writer, forced cold-SSD TP=1 permuted reader, TP=2 interleaved
                # reader, and periodic write/read cancellations.
                with _DaemonFixture(root, "soak_a", accel, accel.ordinals, cpu_gb=4) as fx:
                    layers = [f"l{i}" for i in range(16)]
                    heads = ["h0", "h1", "h2", "h3"]
                    tp2_heads = [["h0", "h1"], ["h2", "h3"]]
                    tp2_ids = [[0, 1], [2, 3]]
                    tp1_perm_heads = [["h3", "h1", "h2", "h0"]]
                    tp1_perm_ids = [[3, 1, 2, 0]]
                    tp2_perm_heads = [["h3", "h0"], ["h1", "h2"]]
                    tp2_perm_ids = [[3, 0], [1, 2]]
                    page_tokens, head_dim = 64, 128

                    mw, hw, manw, tw, cfgw, metaw = await _register_tp_model(
                        fx.client, accel, "sa_tp2_w", "sa_kv", "tp2", layers, heads, tp2_heads,
                        devs2, page_tokens, head_dim, 16, fx.ssd_dir,
                        with_tiers=True, host_ratio=1.0, host_high=35, host_low=10,
                        ssd_ratio=2.0, ssd_high=35, ssd_low=10,
                    )
                    m1, h1, man1, t1, cfg1, meta1 = await _register_tp_model(
                        fx.client, accel, "sa_tp1_r", "sa_kv", "tp1_perm", layers, heads, tp1_perm_heads,
                        dev1, page_tokens, head_dim, 12, fx.ssd_dir, with_tiers=False,
                    )
                    m2, h2, man2, t2, cfg2, meta2 = await _register_tp_model(
                        fx.client, accel, "sa_tp2_r", "sa_kv", "tp2_perm", layers, heads, tp2_perm_heads,
                        devs2, page_tokens, head_dim, 12, fx.ssd_dir, with_tiers=False,
                    )
                    ramps = {
                        dev: torch.arange(page_tokens, dtype=torch.uint8).to(accel.torch_device(dev)).view(page_tokens, 1, 1)
                        for dev in set(accel.ordinals)
                    }
                    ssd_pools = manw[0]["cold_tiers"][1]["targets"]
                    sample_comp = hw[0][0].component
                    stats_a = {
                        "pub_pages": 0, "tp1_cold_ssd_batches": 0, "tp2_perm_batches": 0,
                        "write_cancels": 0, "read_cancels": 0, "verified_pages": 0,
                        "mismatches": 0, "errors": [],
                    }
                    ring_a: list[int] = []
                    next_pid_a = 1000
                    for seed_idx in range(5):
                        pids = list(range(next_pid_a, next_pid_a + 4))
                        next_pid_a += 4
                        await _publish_pages(fx.client, accel, cfgw, hw, tw, metaw, tp2_ids, devs2, page_tokens, head_dim, pids, f"sa-seed-{seed_idx}")
                        ring_a.extend(pids)
                    await asyncio.sleep(0.8)
                    rss0, fds0, sfds0 = _proc_stats(fx.proc.pid, fx.ssd_dir)
                    snap_a0 = await _rpc(fx.client, "tier_cost_snapshot", parameter="sa_kv")
                    lf_a0 = snap_a0.get("tiers", {}).get("LocalFile", {}).get("samples", 0)
                    stop_a = time.monotonic() + duration_s

                    async def phase_a_writer():
                        nonlocal next_pid_a
                        seq = 0
                        while time.monotonic() < stop_a:
                            seq += 1
                            pids = list(range(next_pid_a, next_pid_a + 4))
                            next_pid_a += 4
                            rname = f"sa-w-{seq}"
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
                                        [handle.pool for handle in hw[0]], rank=0, ordinal=devs2[0], host=False,
                                        sequence_has_history=False, import_lease=True,
                                    )
                                    await _invoke(wrk, "prepare")
                                    accel.set_device(devs2[0])
                                    tw[0][0][slots[0] * page_tokens : (slots[0] + 1) * page_tokens].fill_(252)
                                    wrk.record_completion(accel.stream_ptr(devs2[0]))
                                    await _invoke(wrk, "wait_completion")
                                    await _invoke(wrk, "close")
                                    await _invoke(prod, "close", cancel=True)
                                    await _invoke(lease, "close")
                                    await _invoke(fx.client, "end_request_named", name=rname, session=rname, cancel=True)
                                    stats_a["write_cancels"] += 1
                                else:
                                    await _publish_pages(fx.client, accel, cfgw, hw, tw, metaw, tp2_ids, devs2, page_tokens, head_dim, pids, rname)
                                    stats_a["pub_pages"] += len(pids)
                                    ring_a.extend(pids)
                                    if len(ring_a) > 64:
                                        del ring_a[: len(ring_a) - 64]
                            except Exception as exc:
                                stats_a["errors"].append(f"writer({rname}): {exc!r}")
                            await asyncio.sleep(0.02)

                    async def phase_a_cold_ssd_reader():
                        seq = 0
                        while time.monotonic() < stop_a:
                            seq += 1
                            await asyncio.sleep(0.05)
                            if len(ring_a) < 16:
                                continue
                            ssd_hits = []
                            for pid in list(ring_a[:8]):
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
                            rname = f"sa-ssd-{seq}"
                            try:
                                await _evict_pools(fx.client, manw, hw, ssd_hits, evict_l1=True, evict_l2_host=True)
                                await _evict_pools(fx.client, man1, h1, ssd_hits, evict_l1=True)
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
                                    stats_a["read_cancels"] += 1
                                    continue
                                if hit_len > 0:
                                    lease = await _invoke(matched, "finish_alloc", prefix_len=hit_len)
                                    accel.set_device(dev1[0])
                                    accel.synchronize(dev1[0])
                                    slots = json.loads(lease.pool_slots_json)[h1[0][0].pool]
                                    n_hit = hit_len // page_tokens
                                    for comp_idx, (layer_idx, kv_idx) in enumerate(meta1[0]):
                                        tensor = t1[0][comp_idx]
                                        for page_idx in range(n_hit):
                                            view = tensor[slots[page_idx] * page_tokens : (slots[page_idx] + 1) * page_tokens].view(page_tokens, 4, head_dim)
                                            exp = _expected_slice(ssd_hits[page_idx], layer_idx, kv_idx, tp1_perm_ids[0], ramps[dev1[0]]).expand_as(view)
                                            if bool((view != exp).any().item()):
                                                stats_a["mismatches"] += 1
                                    stats_a["tp1_cold_ssd_batches"] += 1
                                    stats_a["verified_pages"] += n_hit
                                    await _invoke(lease, "close")
                                else:
                                    del matched
                                await _invoke(fx.client, "end_request_named", name=rname, session=rname)
                            except Exception as exc:
                                stats_a["errors"].append(f"cold_ssd({rname}): {exc!r}")
                                try:
                                    await _invoke(fx.client, "end_request_named", name=rname, session=rname, cancel=True)
                                except Exception:
                                    pass

                    async def phase_a_tp2_perm_reader():
                        seq = 0
                        while time.monotonic() < stop_a:
                            seq += 1
                            await asyncio.sleep(0.06)
                            if len(ring_a) < 16:
                                continue
                            pids = list(ring_a[-8:-4])
                            rname = f"sa-tp2p-{seq}"
                            try:
                                await _evict_pools(fx.client, man2, h2, pids, evict_l1=True)
                                req = await _invoke(fx.client, "begin_request", name=rname, session=rname)
                                for rank, dev in enumerate(devs2):
                                    matched = await _invoke(
                                        fx.client, "kv_static_prepare", config_json=json.dumps(cfg2[rank]), request=req,
                                        intent_json=json.dumps({"read_page_ids": pids, "cow_source_page_id": None, "private_pages": 0}),
                                        page_size=page_tokens, allow_prefix_miss=True,
                                    )
                                    hit_len = int(json.loads(matched.summary_json)["kv_hit_len"])
                                    if hit_len > 0:
                                        lease = await _invoke(matched, "finish_alloc", prefix_len=hit_len)
                                        accel.set_device(dev)
                                        accel.synchronize(dev)
                                        slots = json.loads(lease.pool_slots_json)[h2[rank][0].pool]
                                        n_hit = hit_len // page_tokens
                                        for comp_idx, (layer_idx, kv_idx) in enumerate(meta2[rank]):
                                            tensor = t2[rank][comp_idx]
                                            for page_idx in range(n_hit):
                                                view = tensor[slots[page_idx] * page_tokens : (slots[page_idx] + 1) * page_tokens].view(page_tokens, 2, head_dim)
                                                exp = _expected_slice(pids[page_idx], layer_idx, kv_idx, tp2_perm_ids[rank], ramps[dev]).expand_as(view)
                                                if bool((view != exp).any().item()):
                                                    stats_a["mismatches"] += 1
                                        stats_a["verified_pages"] += n_hit
                                        await _invoke(lease, "close")
                                    else:
                                        del matched
                                stats_a["tp2_perm_batches"] += 1
                                await _invoke(fx.client, "end_request_named", name=rname, session=rname)
                            except Exception as exc:
                                stats_a["errors"].append(f"tp2_perm({rname}): {exc!r}")
                                try:
                                    await _invoke(fx.client, "end_request_named", name=rname, session=rname, cancel=True)
                                except Exception:
                                    pass

                    async def phase_a_progress():
                        t_start = time.monotonic()
                        while time.monotonic() < stop_a:
                            await asyncio.sleep(min(30.0, max(0.5, stop_a - time.monotonic())))
                            print(
                                f"[SOAK-A] t={time.monotonic() - t_start:.0f}s pub={stats_a['pub_pages']} "
                                f"ssd_batches={stats_a['tp1_cold_ssd_batches']} tp2_batches={stats_a['tp2_perm_batches']} "
                                f"verified={stats_a['verified_pages']} mismatches={stats_a['mismatches']} "
                                f"errs={len(stats_a['errors'])}",
                                flush=True,
                            )

                    tasks_a = [
                        asyncio.create_task(phase_a_writer()),
                        asyncio.create_task(phase_a_cold_ssd_reader()),
                        asyncio.create_task(phase_a_tp2_perm_reader()),
                        asyncio.create_task(phase_a_progress()),
                    ]
                    try:
                        await asyncio.gather(*tasks_a)
                    finally:
                        for task in tasks_a:
                            if not task.done():
                                task.cancel()
                        await asyncio.gather(*tasks_a, return_exceptions=True)
                    snap_a = await _rpc(fx.client, "tier_cost_snapshot", parameter="sa_kv")
                    rss1, fds1, sfds1 = _proc_stats(fx.proc.pid, fx.ssd_dir)
                    await _close_models(m2, h2, t2)
                    await _close_models(m1, h1, t1)
                    await _close_models(mw, hw, tw)
                    self._assert_clean_health(await _rpc(fx.client, "health"), "soak_phase_a")
                    self.assertEqual(stats_a["mismatches"], 0)
                    self.assertEqual(stats_a["errors"], [])
                    self.assertEqual(sfds1, sfds0)
                    self.assertGreater(stats_a["tp1_cold_ssd_batches"], 0)
                    self.assertGreater(stats_a["verified_pages"], 0)
                    self.assertGreater(
                        snap_a.get("tiers", {}).get("LocalFile", {}).get("samples", 0),
                        lf_a0,
                    )
                    report["phase_a"] = {
                        **{k: v for k, v in stats_a.items() if k != "errors"},
                        "active_tiers": {k: v.get("samples") for k, v in snap_a.get("tiers", {}).items() if v.get("samples", 0) > 0},
                        "rss_mib_start": round(rss0, 1),
                        "rss_mib_end": round(rss1, 1),
                        "fds_start": fds0,
                        "fds_end": fds1,
                        "ssd_fds": sfds1,
                    }

                # Phase B: Dual-daemon RDMA/TCP PD continuous soak with OMNI_FLOW_VERIFY_REMOTE_BYTES=1,
                # exercising RemoteDevice + RemoteHost + RemoteFile format conversion AND continuous
                # 4-stage Layerwise Staged Preload with periodic aborts and read cancellations.
                with _RedisFixture(root, redis_bin) as rds:
                    with _DaemonFixture(
                        root, "soak_b_prefill", accel, accel.ordinals,
                        protocol=protocol, host_ip=host_ip, redis_url=rds.url, peers=[peer_ip],
                        cpu_gb=4, verify_remote_bytes=True,
                    ) as prefill, _DaemonFixture(
                        root, "soak_b_decode", accel, accel.ordinals,
                        protocol=protocol, host_ip=host_ip, redis_url=rds.url, peers=[peer_ip],
                        cpu_gb=4, verify_remote_bytes=True,
                    ) as decode:
                        layers = [f"l{i}" for i in range(16)]
                        heads = ["h0", "h1", "h2", "h3"]
                        tp2_heads = [["h0", "h1"], ["h2", "h3"]]
                        tp2_ids = [[0, 1], [2, 3]]
                        tp2_perm_heads = [["h3", "h0"], ["h1", "h2"]]
                        tp2_perm_ids = [[3, 0], [1, 2]]
                        tp1_perm_heads = [["h3", "h1", "h2", "h0"]]
                        tp1_perm_ids = [[3, 1, 2, 0]]
                        page_tokens, head_dim = 64, 128

                        mp, hp, manp, tp, cfgp, metap = await _register_tp_model(
                            prefill.client, accel, "sb_p_tp2", "sb_kv", "tp2", layers, heads, tp2_heads,
                            devs2, page_tokens, head_dim, 20, prefill.ssd_dir, with_tiers=True, watermark_batch=8,
                        )
                        md2, hd2, mand2, td2, cfgd2, metad2 = await _register_tp_model(
                            decode.client, accel, "sb_d_tp2p", "sb_kv", "tp2_perm", layers, heads, tp2_perm_heads,
                            devs2, page_tokens, head_dim, 20, decode.ssd_dir, with_tiers=False,
                        )
                        md1, hd1, mand1, td1, cfgd1, metad1 = await _register_tp_model(
                            decode.client, accel, "sb_d_tp1p", "sb_kv", "tp1_perm", layers, heads, tp1_perm_heads,
                            dev1, page_tokens, head_dim, 20, decode.ssd_dir, with_tiers=False,
                        )
                        mlwp, hlwp, _manlwp, tlwp, cfglwp, metalwp = await _register_tp_model(
                            prefill.client, accel, "sb_lwp", "sb_lw_kv", "tp1_canon", layers, heads, [heads],
                            dev0, page_tokens, head_dim, 16, prefill.ssd_dir, with_tiers=False,
                        )
                        mlwd, hlwd, manlwd, tlwd, cfglwd, metalwd = await _register_tp_model(
                            decode.client, accel, "sb_lwd", "sb_lw_kv", "tp1_perm", layers, heads, tp1_perm_heads,
                            dev1, page_tokens, head_dim, 16, decode.ssd_dir, with_tiers=True,
                        )

                        next_pid_b = 8000
                        next_lw_pid = 90000
                        ring_b: list[int] = []
                        for seed_idx in range(4):
                            pids = list(range(next_pid_b, next_pid_b + 4))
                            next_pid_b += 4
                            await _publish_pages(prefill.client, accel, cfgp, hp, tp, metap, tp2_ids, devs2, page_tokens, head_dim, pids, f"sb-seed-{seed_idx}")
                            ring_b.extend(pids)
                        await asyncio.sleep(0.8)

                        stop_b = time.monotonic() + duration_s
                        t_start_b = time.monotonic()
                        next_log_b = t_start_b + 30.0
                        sb_comp0 = hp[0][0].component
                        sb_res0 = manp[0]["resource"]["name"]
                        sb_host_pool = manp[0]["cold_tiers"][0]["targets"][sb_comp0]
                        sb_ssd_pool = manp[0]["cold_tiers"][1]["targets"][sb_comp0]
                        stats_b = {
                            "iters": 0, "rdev_perm_hits": 0, "rhost_perm_hits": 0, "rssd_perm_hits": 0,
                            "lw_staged_commits": 0, "lw_staged_aborts": 0, "read_cancels": 0,
                            "verified_pages": 0, "mismatches": 0, "errors": [],
                        }
                        prss0, pfds0, psfds0 = _proc_stats(prefill.proc.pid, prefill.ssd_dir)
                        drss0, dfds0, dsfds0 = _proc_stats(decode.proc.pid, decode.ssd_dir)
                        while time.monotonic() < stop_b:
                            stats_b["iters"] += 1
                            seq = stats_b["iters"]
                            new_pids = list(range(next_pid_b, next_pid_b + 4))
                            next_pid_b += 4
                            try:
                                # 1. Publish fresh TP=2 batch on Prefill -> hot RemoteDevice TP=2->TP=2 permuted read
                                await _publish_pages(prefill.client, accel, cfgp, hp, tp, metap, tp2_ids, devs2, page_tokens, head_dim, new_pids, f"sb-w-{seq}")
                                ring_b.extend(new_pids)
                                if len(ring_b) > 256:
                                    del ring_b[: len(ring_b) - 256]
                                await _evict_pools(decode.client, mand2, hd2, new_pids, evict_l1=True)
                                if seq % 9 == 0:
                                    req_c = await _invoke(decode.client, "begin_request", name=f"sb-c-{seq}", session=f"sb-c-{seq}")
                                    matched_c = await _invoke(
                                        decode.client, "kv_static_prepare", config_json=json.dumps(cfgd2[0]), request=req_c,
                                        intent_json=json.dumps({"read_page_ids": new_pids, "cow_source_page_id": None, "private_pages": 0}),
                                        page_size=page_tokens, allow_prefix_miss=True,
                                    )
                                    del matched_c
                                    await _invoke(decode.client, "end_request_named", name=f"sb-c-{seq}", session=f"sb-c-{seq}", cancel=True)
                                    stats_b["read_cancels"] += 1
                                else:
                                    stats_b["verified_pages"] += await _restore_and_verify(
                                        decode.client, accel, cfgd2, hd2, td2, metad2, tp2_perm_ids, devs2,
                                        page_tokens, head_dim, new_pids, f"sb-rdev-{seq}",
                                    )
                                    stats_b["rdev_perm_hits"] += 1

                                # 2. Alternate RemoteHost (evict Prefill L1 only) & RemoteFile (evict Prefill L1+L2)
                                if seq % 2 == 0:
                                    host_pids: list[int] = []
                                    for cand in reversed(ring_b):
                                        try:
                                            snap = await _rpc(prefill.client, "snapshot", resource=sb_res0, component=sb_comp0, page_id=cand)
                                        except nv.NativeNotFound:
                                            continue
                                        if any(row["phase"] == "ready" and row["key"]["location"]["pool"] == sb_host_pool for row in snap):
                                            host_pids.append(cand)
                                            if len(host_pids) >= 2:
                                                break
                                    if host_pids:
                                        host_pids.reverse()
                                        await _evict_pools(prefill.client, manp, hp, host_pids, evict_l1=True, evict_l2_host=False)
                                        await _evict_pools(decode.client, mand1, hd1, host_pids, evict_l1=True)
                                        stats_b["verified_pages"] += await _restore_and_verify(
                                            decode.client, accel, cfgd1, hd1, td1, metad1, tp1_perm_ids, dev1,
                                            page_tokens, head_dim, host_pids, f"sb-rhost-{seq}",
                                        )
                                        stats_b["rhost_perm_hits"] += 1
                                else:
                                    ssd_pids: list[int] = []
                                    for cand in ring_b:
                                        try:
                                            snap = await _rpc(prefill.client, "snapshot", resource=sb_res0, component=sb_comp0, page_id=cand)
                                        except nv.NativeNotFound:
                                            continue
                                        if any(row["phase"] == "ready" and row["key"]["location"]["pool"] == sb_ssd_pool for row in snap):
                                            ssd_pids.append(cand)
                                            if len(ssd_pids) >= 2:
                                                break
                                    if ssd_pids:
                                        ring_b[:] = [p for p in ring_b if p not in ssd_pids]
                                        await _evict_pools(prefill.client, manp, hp, ssd_pids, evict_l1=True, evict_l2_host=True)
                                        await _evict_pools(decode.client, mand1, hd1, ssd_pids, evict_l1=True)
                                        stats_b["verified_pages"] += await _restore_and_verify(
                                            decode.client, accel, cfgd1, hd1, td1, metad1, tp1_perm_ids, dev1,
                                            page_tokens, head_dim, ssd_pids, f"sb-rssd-{seq}",
                                        )
                                        stats_b["rssd_perm_hits"] += 1

                                # 3. Continuous 4-stage Layerwise Staged Preload + format conversion + periodic abort
                                lw_pids = [next_lw_pid, next_lw_pid + 1]
                                next_lw_pid += 2
                                if seq % 5 == 0:
                                    await _publish_pages_layerwise_staged(
                                        prefill.client, accel, cfglwp, hlwp, tlwp, metalwp, [[0, 1, 2, 3]], dev0,
                                        page_tokens, head_dim, lw_pids, f"sb-lwa-{seq}",
                                        param="sb_lw_kv", target_endpoint=decode.endpoint,
                                        total_stages=4, abort_after_stage=1, stream_id=5000 + seq,
                                    )
                                    stats_b["lw_staged_aborts"] += 1
                                else:
                                    await _publish_pages_layerwise_staged(
                                        prefill.client, accel, cfglwp, hlwp, tlwp, metalwp, [[0, 1, 2, 3]], dev0,
                                        page_tokens, head_dim, lw_pids, f"sb-lw-{seq}",
                                        param="sb_lw_kv", target_endpoint=decode.endpoint,
                                        total_stages=4, stream_id=5000 + seq,
                                        decode_client=decode.client, decode_manifests=manlwd, decode_handles=hlwd,
                                    )
                                    stats_b["verified_pages"] += await _restore_and_verify(
                                        decode.client, accel, cfglwd, hlwd, tlwd, metalwd, tp1_perm_ids, dev1,
                                        page_tokens, head_dim, lw_pids, f"sb-lwv-{seq}",
                                    )
                                    await _evict_pools(decode.client, manlwd, hlwd, lw_pids, evict_l1=True)
                                    stats_b["lw_staged_commits"] += 1
                            except Exception as exc:
                                if len(stats_b["errors"]) < 5:
                                    print(f"[SOAK-B-ERR] seq={seq}: {exc!r}", flush=True)
                                stats_b["errors"].append(f"pd_iter_{seq}: {exc!r}")
                            now_b = time.monotonic()
                            if now_b >= next_log_b:
                                next_log_b = now_b + 30.0
                                print(
                                    f"[SOAK-B] t={now_b - t_start_b:.0f}s iters={stats_b['iters']} "
                                    f"rdev={stats_b['rdev_perm_hits']} rhost={stats_b['rhost_perm_hits']} "
                                    f"rssd={stats_b['rssd_perm_hits']} lw_ok={stats_b['lw_staged_commits']} "
                                    f"lw_abort={stats_b['lw_staged_aborts']} verified={stats_b['verified_pages']} "
                                    f"errs={len(stats_b['errors'])}",
                                    flush=True,
                                )

                        snap_b = await _rpc(decode.client, "tier_cost_snapshot", parameter="sb_kv")
                        plog_b = prefill.read_log()
                        dlog_b = decode.read_log()
                        diags_b = _parse_transfer_diag_lines(plog_b + "\n" + dlog_b)
                        prss1, pfds1, psfds1 = _proc_stats(prefill.proc.pid, prefill.ssd_dir)
                        drss1, dfds1, dsfds1 = _proc_stats(decode.proc.pid, decode.ssd_dir)
                        await _close_models(mlwd, hlwd, tlwd)
                        await _close_models(mlwp, hlwp, tlwp)
                        await _close_models(md1, hd1, td1)
                        await _close_models(md2, hd2, td2)
                        await _close_models(mp, hp, tp)
                        self._assert_clean_health(await _rpc(prefill.client, "health"), "soak_b_prefill")
                        self._assert_clean_health(await _rpc(decode.client, "health"), "soak_b_decode")

                        self.assertEqual(stats_b["mismatches"], 0)
                        self.assertEqual(stats_b["errors"], [])
                        self.assertGreater(stats_b["rdev_perm_hits"], 0)
                        self.assertGreater(stats_b["rhost_perm_hits"], 0)
                        self.assertGreater(stats_b["rssd_perm_hits"], 0)
                        self.assertGreater(stats_b["lw_staged_commits"], 0)
                        self.assertGreater(snap_b.get("tiers", {}).get("RemoteDevice", {}).get("samples", 0), 0)
                        self.assertGreater(snap_b.get("tiers", {}).get("RemoteHost", {}).get("samples", 0), 0)
                        self.assertGreater(snap_b.get("tiers", {}).get("RemoteFile", {}).get("samples", 0), 0)
                        blake3_b = sum(1 for rec in diags_b if rec.get("integrity") == "blake3")
                        layout_b = sum(1 for rec in diags_b if rec.get("event") == "omni_flow.layout_integrity" and rec.get("status") == "success")
                        staged_waves_b = plog_b.count("ttft.v2.preload.staged_wave")
                        staged_commits_b = dlog_b.count("ttft.v2.preload.staged_commit")
                        staged_adopts_b = dlog_b.count("ttft.v2.preload.staged_adopt")
                        self.assertGreater(blake3_b, 0)
                        self.assertGreater(layout_b, 0)
                        self.assertGreater(staged_waves_b, 0)
                        self.assertGreater(staged_commits_b + staged_adopts_b, 0)
                        report["phase_b"] = {
                            **{k: v for k, v in stats_b.items() if k != "errors"},
                            "blake3_receipts": blake3_b,
                            "layout_integrity_receipts": layout_b,
                            "staged_wave_events": staged_waves_b,
                            "staged_commit_events": staged_commits_b,
                            "staged_adopt_events": staged_adopts_b,
                            "active_tiers": {k: v.get("samples") for k, v in snap_b.get("tiers", {}).items() if v.get("samples", 0) > 0},
                            "prefill_rss_mib": [round(prss0, 1), round(prss1, 1)],
                            "decode_rss_mib": [round(drss0, 1), round(drss1, 1)],
                            "prefill_ssd_fds": [psfds0, psfds1],
                            "decode_ssd_fds": [dsfds0, dsfds1],
                        }

                report_path = os.environ.get("OMNI_FLOW_SOAK_REPORT", "").strip()
                if report_path:
                    Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(f"[SOAK-REPORT] {json.dumps(report)}", flush=True)

        asyncio.run(asyncio.wait_for(scenario(), max(300.0, duration_s * 3.0 + 180.0)))


class _DaemonFixture:
    def __init__(
        self,
        root: Path,
        name: str,
        accel: _Accel,
        devices: list[int],
        *,
        protocol: str = "tcp",
        host_ip: str = "127.0.0.1",
        redis_url: str | None = None,
        peers: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
        macro_pages: int = 1,
        cpu_gb: int = 4,
        verify_remote_bytes: bool = False,
        matching_cfg: dict | None = None,
    ):
        self.root = root / name
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        self.ssd_dir = self.root / "ssd"
        self.ssd_dir.mkdir(exist_ok=True)
        os.chmod(self.ssd_dir, 0o700)
        self.name = name
        self.accel = accel
        self.devices = sorted(set(devices))
        self.protocol = protocol
        self.host_ip = host_ip
        self.redis_url = redis_url
        self.peers = peers or []
        self.extra_env = extra_env or {}
        self.macro_pages = macro_pages
        self.cpu_gb = cpu_gb
        self.verify_remote_bytes = verify_remote_bytes
        self.matching_cfg = matching_cfg if matching_cfg is not None else {}
        self.proc = None
        self.client = None
        self.log_fp = None
        self.endpoint = ""

    def __enter__(self):
        daemon = (
            os.environ.get("OMNI_FLOW_V2_TEST_DAEMON")
            or os.environ.get("OMNI_FLOW_V2_DAEMON")
            or shutil.which("omni-data-flow-v2")
        )
        if not daemon or not Path(daemon).is_file():
            raise RuntimeError("omni-data-flow-v2 binary missing; set OMNI_FLOW_V2_DAEMON")
        gid_index = _detect_roce_gid_index()
        mm_cfg = {
            "accelerator_kind": self.accel.accelerator_kind,
            "native_transfer_protocol": self.protocol,
            "cpu_capacity_gb": self.cpu_gb,
            "native_max_host_gb": 128,
            "native_weight_capacity_gb": 1,
            "native_device_tmp_gb": 1,
            "disaggregation_gid_index": gid_index,
            "global_params_namespace": f"dist-soak-{self.root.parent.name}",
            "global_params_model_path": f"dist-soak-{self.root.parent.name}",
            "metadata_mode": "redis" if self.redis_url else "local",
            "_native_revision": "dist-tiered-lw-v1",
            "_native_peer_token": _PEER_TOKEN,
        }
        if self.accel.kind == "npu":
            mm_cfg["enable_npu_device_pools"] = True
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
        self.endpoint = str(cfg["endpoint"])
        cfg_path = self.root / "daemon.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        env = dict(
            os.environ,
            OMNI_FLOW_V2_PEER_TOKEN=_PEER_TOKEN,
            OMNI_FLOW_TRANSFER_DIAGNOSTICS="1",
            OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS="1",
            MC_GID_INDEX=str(gid_index),
        )
        if self.verify_remote_bytes:
            env["OMNI_FLOW_VERIFY_REMOTE_BYTES"] = "1"
        else:
            env.pop("OMNI_FLOW_VERIFY_REMOTE_BYTES", None)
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

    def read_log(self) -> str:
        if self.log_fp is not None:
            self.log_fp.flush()
        return (self.root / "daemon.log").read_text(encoding="utf-8", errors="ignore")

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


if __name__ == "__main__":
    unittest.main()
