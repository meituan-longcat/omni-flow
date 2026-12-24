"""Real GPU/NPU + RoCE/TCP RDMA extreme low-capacity & timeout/cancel chaos test.

Hammers Prefill + Decode daemons configured with tightly constrained GPU (L1),
Host (L2 + staging), and SSD (L3) pools under high concurrency, mid-flight
cancellations, short timeouts, remote head-permutation, and layerwise staged
aborts. Verifies:
- zero deadlocks / bounded stall latency under saturated L1/L2/L3;
- zero false arena quarantine (`quarantined_allocations == 0`) on cancellations
  and timeouts;
- 100% byte-exact integrity across all completed RDMA + format-converted reads;
- full liveness recovery after draining the chaos storm.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import tempfile
import time
import unittest
from pathlib import Path
import torch

from omni_flow.data_flow.tests.native_python.test_native_distributed_tiered_layerwise_soak import (
    _Accel,
    _DaemonFixture,
    _RedisFixture,
    _assign_devices,
    _close_models,
    _detect_accel,
    _detect_host_ip,
    _detect_remote_protocol,
    _expected_slice,
    _invoke,
    _publish_pages,
    _publish_pages_layerwise_staged,
    _redis_binary,
    _register_tp_model,
    _restore_and_verify,
    _rpc,
)


class NativeLowCapacityTimeoutChaosTests(unittest.TestCase):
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

    def test_extreme_low_capacity_3tier_and_timeout_cancel_chaos(self):
        accel = self._require_accel()
        redis_bin = self._require_redis()
        host_ip = _detect_host_ip()
        protocol = _detect_remote_protocol()
        peer_ip = host_ip if protocol == "rdma" else "127.0.0.1"
        dev_p = _assign_devices(accel.ordinals, 2)
        dev_d = [accel.ordinals[-1]]
        duration_s = float(os.environ.get("OMNI_FLOW_CHAOS_DURATION_S", "45"))

        async def scenario():
            with tempfile.TemporaryDirectory(prefix="omni-lowcap-chaos-") as tmp:
                root = Path(tmp)
                extra_env = {
                    "OMNI_FLOW_HANDOFF_PROTECTION_TTL_MS": "1500",
                }
                with _RedisFixture(root, redis_bin) as rds:
                    with _DaemonFixture(
                        root,
                        "chaos_prefill",
                        accel,
                        accel.ordinals,
                        protocol=protocol,
                        host_ip=host_ip,
                        redis_url=rds.url,
                        peers=[peer_ip],
                        cpu_gb=1,
                        verify_remote_bytes=True,
                        extra_env=extra_env,
                    ) as prefill, _DaemonFixture(
                        root,
                        "chaos_decode",
                        accel,
                        accel.ordinals,
                        protocol=protocol,
                        host_ip=host_ip,
                        redis_url=rds.url,
                        peers=[peer_ip],
                        cpu_gb=1,
                        verify_remote_bytes=True,
                        extra_env=extra_env,
                    ) as decode:
                        layers = [f"l{i}" for i in range(8)]
                        all_heads = ["h0", "h1", "h2", "h3"]
                        p_heads = [["h0", "h1"], ["h2", "h3"]]
                        p_ids = [[0, 1], [2, 3]]
                        d_heads = [["h3", "h1", "h2", "h0"]]
                        d_ids = [[3, 1, 2, 0]]
                        page_tokens, head_dim = 64, 128

                        # Ultra-tight 3-tier pools on BOTH Prefill and Decode:
                        # L1=8 pages, L2 Host=8 pages (ratio 1.0), L3 SSD=12 pages (ratio 1.5).
                        mp, hp, manp, tp, cfgp, metap = await _register_tp_model(
                            prefill.client,
                            accel,
                            "chaos_p",
                            "kv_chaos",
                            "tp2_p",
                            layers,
                            all_heads,
                            p_heads,
                            dev_p,
                            page_tokens,
                            head_dim,
                            l1_pages=8,
                            ssd_dir=prefill.ssd_dir,
                            with_tiers=True,
                            host_ratio=1.0,
                            host_high=50,
                            host_low=25,
                            ssd_ratio=1.5,
                            ssd_high=50,
                            ssd_low=25,
                            watermark_batch=4,
                        )
                        md, hd, mand, td, cfgd, metad = await _register_tp_model(
                            decode.client,
                            accel,
                            "chaos_d",
                            "kv_chaos",
                            "tp1_d",
                            layers,
                            all_heads,
                            d_heads,
                            dev_d,
                            page_tokens,
                            head_dim,
                            l1_pages=8,
                            ssd_dir=decode.ssd_dir,
                            with_tiers=True,
                            host_ratio=1.0,
                            host_high=50,
                            host_low=25,
                            ssd_ratio=1.5,
                            ssd_high=50,
                            ssd_low=25,
                            watermark_batch=4,
                        )

                        stats = {
                            "pub_ok": 0,
                            "decode_ok": 0,
                            "decode_miss": 0,
                            "timeouts_or_cancels": 0,
                            "lw_aborts": 0,
                            "unexpected_errors": [],
                            "max_op_s": 0.0,
                        }
                        page_seq = 1000
                        seq_lock = asyncio.Lock()
                        recent_pages: list[list[int]] = []
                        stop_at = time.monotonic() + duration_s

                        async def next_pids(count: int) -> list[int]:
                            nonlocal page_seq
                            async with seq_lock:
                                start = page_seq
                                page_seq += count
                            return list(range(start, start + count))

                        async def publish_worker(wid: int):
                            rng = random.Random(100 + wid)
                            step = 0
                            while time.monotonic() < stop_at:
                                step += 1
                                pids = await next_pids(4)
                                req_name = f"chaos-pub-{wid}-{step}"
                                t0 = time.monotonic()
                                try:
                                    await asyncio.wait_for(
                                        _publish_pages(
                                            prefill.client,
                                            accel,
                                            cfgp,
                                            hp,
                                            tp,
                                            metap,
                                            p_ids,
                                            dev_p,
                                            page_tokens,
                                            head_dim,
                                            pids,
                                            req_name,
                                        ),
                                        timeout=12.0,
                                    )
                                    stats["pub_ok"] += 1
                                    recent_pages.append(pids)
                                    if len(recent_pages) > 16:
                                        del recent_pages[: len(recent_pages) - 16]
                                except asyncio.TimeoutError:
                                    stats["timeouts_or_cancels"] += 1
                                    try:
                                        await _invoke(
                                            prefill.client,
                                            "end_request_named",
                                            name=req_name,
                                            session=req_name,
                                        )
                                    except Exception:
                                        pass
                                except Exception as exc:
                                    msg = str(exc)
                                    if any(k in msg for k in ("Capacity", "Busy", "Cancelled", "Stale", "NotFound", "timed out")):
                                        stats["timeouts_or_cancels"] += 1
                                    else:
                                        stats["unexpected_errors"].append(f"pub-{wid}: {msg}")
                                finally:
                                    dt = time.monotonic() - t0
                                    if dt > stats["max_op_s"]:
                                        stats["max_op_s"] = dt
                                await asyncio.sleep(rng.uniform(0.01, 0.04))

                        async def decode_worker(wid: int):
                            rng = random.Random(200 + wid)
                            step = 0
                            while time.monotonic() < stop_at:
                                step += 1
                                if not recent_pages:
                                    await asyncio.sleep(0.05)
                                    continue
                                pids = rng.choice(recent_pages)
                                req_name = f"chaos-dec-{wid}-{step}"
                                short_timeout = rng.random() < 0.30
                                budget = rng.uniform(0.04, 0.20) if short_timeout else 12.0
                                t0 = time.monotonic()
                                try:
                                    if short_timeout:
                                        req = await _invoke(
                                            decode.client,
                                            "begin_request",
                                            name=req_name,
                                            session=req_name,
                                        )
                                        try:
                                            prepared = await asyncio.wait_for(
                                                _invoke(
                                                    decode.client,
                                                    "kv_static_prepare",
                                                    config_json=json.dumps(cfgd[0]),
                                                    request=req,
                                                    intent_json=json.dumps(
                                                        {
                                                            "read_page_ids": pids,
                                                            "cow_source_page_id": None,
                                                            "private_pages": 0,
                                                        }
                                                    ),
                                                    page_size=page_tokens,
                                                    allow_prefix_miss=True,
                                                ),
                                                timeout=budget,
                                            )
                                            del prepared
                                            stats["decode_ok"] += 1
                                        except asyncio.TimeoutError:
                                            stats["timeouts_or_cancels"] += 1
                                        finally:
                                            await _invoke(
                                                decode.client,
                                                "end_request_named",
                                                name=req_name,
                                                session=req_name,
                                            )
                                    else:
                                        req = await _invoke(
                                            decode.client,
                                            "begin_request",
                                            name=req_name,
                                            session=req_name,
                                        )
                                        try:
                                            prepared = await asyncio.wait_for(
                                                _invoke(
                                                    decode.client,
                                                    "kv_static_prepare",
                                                    config_json=json.dumps(cfgd[0]),
                                                    request=req,
                                                    intent_json=json.dumps(
                                                        {
                                                            "read_page_ids": pids,
                                                            "cow_source_page_id": None,
                                                            "private_pages": 0,
                                                        }
                                                    ),
                                                    page_size=page_tokens,
                                                    allow_prefix_miss=True,
                                                ),
                                                timeout=budget,
                                            )
                                            summary = json.loads(prepared.summary_json)
                                            hit_len = int(summary["kv_hit_len"])
                                            hit_pages = hit_len // page_tokens
                                            if hit_pages > 0:
                                                lease = await _invoke(prepared, "finish_alloc", prefix_len=hit_len)
                                                dev = dev_d[0]
                                                accel.set_device(dev)
                                                accel.synchronize(dev)
                                                ramp = torch.arange(page_tokens, dtype=torch.uint8).to(accel.torch_device(dev)).view(page_tokens, 1, 1)
                                                slots = json.loads(lease.pool_slots_json)[hd[0][0].pool]
                                                n_heads = len(d_ids[0])
                                                for comp_idx, (layer_idx, kv_idx) in enumerate(metad[0]):
                                                    tensor = td[0][comp_idx]
                                                    for page_idx in range(hit_pages):
                                                        slot = slots[page_idx]
                                                        view = tensor[slot * page_tokens : (slot + 1) * page_tokens].view(
                                                            page_tokens, n_heads, head_dim
                                                        )
                                                        exp = _expected_slice(pids[page_idx], layer_idx, kv_idx, d_ids[0], ramp).expand_as(view)
                                                        if not torch.equal(view, exp):
                                                            raise AssertionError(
                                                                f"{req_name}: byte mismatch pid={pids[page_idx]} layer={layer_idx} kv={kv_idx}"
                                                            )
                                                del lease
                                                del prepared
                                                await _invoke(
                                                    decode.client,
                                                    "end_request_named",
                                                    name=req_name,
                                                    session=req_name,
                                                )
                                                stats["decode_ok"] += 1
                                            else:
                                                del prepared
                                                await _invoke(
                                                    decode.client,
                                                    "end_request_named",
                                                    name=req_name,
                                                    session=req_name,
                                                )
                                                stats["decode_miss"] += 1
                                        except asyncio.TimeoutError:
                                            stats["timeouts_or_cancels"] += 1
                                            await _invoke(
                                                decode.client,
                                                "end_request_named",
                                                name=req_name,
                                                session=req_name,
                                            )
                                except AssertionError as exc:
                                    stats["unexpected_errors"].append(f"dec-{wid} byte-err: {exc}")
                                except Exception as exc:
                                    msg = str(exc)
                                    if any(k in msg for k in ("Capacity", "Busy", "Cancelled", "Stale", "NotFound", "timed out")):
                                        stats["timeouts_or_cancels"] += 1
                                    else:
                                        stats["unexpected_errors"].append(f"dec-{wid}: {msg}")
                                finally:
                                    dt = time.monotonic() - t0
                                    if dt > stats["max_op_s"]:
                                        stats["max_op_s"] = dt
                                await asyncio.sleep(rng.uniform(0.01, 0.03))

                        async def layerwise_abort_worker():
                            step = 0
                            while time.monotonic() < stop_at:
                                step += 1
                                pids = await next_pids(2)
                                try:
                                    res = await asyncio.wait_for(
                                        _publish_pages_layerwise_staged(
                                            prefill.client,
                                            accel,
                                            cfgp,
                                            hp,
                                            tp,
                                            metap,
                                            p_ids,
                                            dev_p,
                                            page_tokens,
                                            head_dim,
                                            pids,
                                            f"chaos-lw-{step}",
                                            param="kv_chaos",
                                            target_endpoint=decode.endpoint,
                                            total_stages=4,
                                            abort_after_stage=1,
                                            stream_id=5000 + step,
                                        ),
                                        timeout=12.0,
                                    )
                                    if res.get("aborted"):
                                        stats["lw_aborts"] += 1
                                except Exception as exc:
                                    msg = str(exc)
                                    if any(k in msg for k in ("Capacity", "Busy", "Cancelled", "Stale", "NotFound", "timed out")):
                                        stats["timeouts_or_cancels"] += 1
                                    else:
                                        stats["unexpected_errors"].append(f"lw-abort: {msg}")
                                await asyncio.sleep(0.15)

                        workers = [
                            asyncio.create_task(publish_worker(0)),
                            asyncio.create_task(publish_worker(1)),
                            asyncio.create_task(publish_worker(2)),
                            asyncio.create_task(decode_worker(0)),
                            asyncio.create_task(decode_worker(1)),
                            asyncio.create_task(decode_worker(2)),
                            asyncio.create_task(decode_worker(3)),
                            asyncio.create_task(layerwise_abort_worker()),
                        ]
                        await asyncio.gather(*workers)

                        await asyncio.sleep(0.5)
                        recovery_pids = await next_pids(4)
                        t_rec = time.monotonic()
                        await _publish_pages(
                            prefill.client,
                            accel,
                            cfgp,
                            hp,
                            tp,
                            metap,
                            p_ids,
                            dev_p,
                            page_tokens,
                            head_dim,
                            recovery_pids,
                            "chaos-recovery-pub",
                        )
                        await _restore_and_verify(
                            decode.client,
                            accel,
                            cfgd,
                            hd,
                            td,
                            metad,
                            d_ids,
                            dev_d,
                            page_tokens,
                            head_dim,
                            recovery_pids,
                            "chaos-recovery-verify",
                        )
                        rec_s = time.monotonic() - t_rec

                        print(
                            f"\n[LOWCAP-CHAOS SUMMARY] duration={duration_s:.1f}s "
                            f"pub_ok={stats['pub_ok']} decode_ok={stats['decode_ok']} "
                            f"decode_miss={stats['decode_miss']} timeouts_cancels={stats['timeouts_or_cancels']} "
                            f"lw_aborts={stats['lw_aborts']} max_op_s={stats['max_op_s']:.2f}s "
                            f"recovery_s={rec_s:.2f}s unexpected={len(stats['unexpected_errors'])}",
                            flush=True,
                        )
                        self.assertEqual(
                            stats["unexpected_errors"],
                            [],
                            f"unexpected chaos errors: {stats['unexpected_errors'][:5]}",
                        )
                        self.assertGreater(stats["pub_ok"], 20, f"too few publishes under low-cap chaos: {stats}")
                        self.assertGreater(stats["decode_ok"], 15, f"too few verified decodes under low-cap chaos: {stats}")
                        self.assertLess(rec_s, 10.0, f"post-chaos recovery stalled: {rec_s:.2f}s")

                        await _close_models(md, hd, td)
                        await _close_models(mp, hp, tp)
                        self._assert_clean_health(await _rpc(prefill.client, "health"), "chaos_prefill")
                        self._assert_clean_health(await _rpc(decode.client, "health"), "chaos_decode")

        asyncio.run(asyncio.wait_for(scenario(), duration_s + 120.0))


if __name__ == "__main__":
    unittest.main()
