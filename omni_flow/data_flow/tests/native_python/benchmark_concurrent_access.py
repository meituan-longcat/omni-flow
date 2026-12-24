"""Real private MM access curves; no model or GPU throughput claims.

Use an optimized, frozen extension/daemon pair. Every sample includes request
admission and confirmed retirement; access_ms separately measures the named
operation (including JSON conversion, RPC queueing and owner-loop resumption).
Cache miss means absent content, not cold OS page cache. Host bytes use the
diagnostic byte protocol, not DLPack/DMA. No profiler is enabled.
"""
import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import time
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import test_native_client as harness
from omni_flow.utils.native_runtime.asyncio import call_native


def summary(values):
    ordered = sorted(values)
    return dict(mean=statistics.mean(values), p50=ordered[int((len(ordered)-1)*.50)],
                p95=ordered[int((len(ordered)-1)*.95)], p99=ordered[int((len(ordered)-1)*.99)],
                maximum=ordered[-1])


async def measure(client, args):
    native = harness.native
    epoch, owner_id = client.owner
    owner = dict(epoch=epoch, id=owner_id)
    serial = 0
    payload = list(bytes(range(256)) * (args.bytes // 256))

    async def rpc(method, **fields):
        return json.loads(await call_native(client.call_json_async,
            native.NativeCompletionPort, json.dumps(dict(method=method, **fields))))

    async def begin(name):
        return await call_native(client.begin_request_async, native.NativeCompletionPort, name)

    async def finish(name):
        receipt = json.loads(await call_native(client.finish_request_named_async,
            native.NativeCompletionPort, name))
        assert receipt.get("released") is True or receipt.get("already_closed") is True, receipt

    seed = await begin("cache-seed")
    await rpc("tmp", request=dict(operation="publish", owner=owner, request=seed,
                                  outputs=[dict(name="seed", bytes=payload)]))
    await rpc("tmp", request=dict(operation="publish_cache", owner=owner,
                                  items=[dict(name="seed", key="hot", aux=None)]))
    await finish("cache-seed")
    for kind, pool in (("global_host_read", "cpu"), ("global_file_read", "file")):
        if kind in args.workloads:
            await rpc("initialize", resource="state", component="data", page_id=1 if pool == "cpu" else 2,
                      pool=pool, bytes=payload)
    results = []
    baseline_health = await rpc("health")

    async def batch(kind, concurrency, count, repeat, warmup=False):
        nonlocal serial
        samples = []
        active = peak = 0
        next_sample = 0
        errors = []
        start = time.perf_counter_ns()

        async def worker():
            nonlocal serial, active, peak, next_sample
            while next_sample < count:
                next_sample += 1
                serial += 1
                name = f"access-{serial}"
                active += 1
                peak = max(peak, active)
                started = time.perf_counter_ns()
                admitted = False
                try:
                    request = await begin(name)
                    admitted = True
                    if kind.startswith("global_"):
                        pool = "file" if kind == "global_file_read" else "cpu"
                        items = [dict(resource="state", component="data", page_id=1 if pool == "cpu" else 2, pool=pool)]
                        await rpc("global", request=dict(operation="acquire", owner=owner, request=request, items=items))
                    access = time.perf_counter_ns()
                    if kind == "health":
                        assert (await rpc("health"))["ready"]
                    elif kind in {"cache_hit", "cache_miss"}:
                        hit = kind == "cache_hit"
                        reply = await rpc("tmp", request=dict(operation="query_cache", owner=owner,
                            request=request, items=[dict(name=name, key="hot" if hit else "absent")]))
                        assert reply["outputs"][0]["hit"] is hit, reply
                    elif kind == "host_roundtrip":
                        await rpc("tmp", request=dict(operation="publish", owner=owner, request=request,
                                                      outputs=[dict(name=name, bytes=payload)]))
                        reply = await rpc("tmp", request=dict(operation="read", owner=owner, name=name))
                        assert reply["bytes"] == payload
                    elif kind.startswith("global_"):
                        reply = await rpc("global", request=dict(operation="read", owner=owner, request=request, items=items))
                        assert reply["pages"] == [payload]
                    elif kind != "lifecycle":
                        raise ValueError(kind)
                    accessed = time.perf_counter_ns()
                    await finish(name)
                    admitted = False
                    ended = time.perf_counter_ns()
                    samples.append(dict(total_ms=(ended-started)/1e6,
                                        access_ms=(accessed-access)/1e6))
                except Exception as error:
                    errors.append(f"{type(error).__name__}: {error}")
                    if admitted:
                        await finish(name)
                finally:
                    active -= 1

        await asyncio.wait_for(asyncio.gather(*(worker() for _ in range(concurrency))), args.timeout)
        elapsed = (time.perf_counter_ns()-start)/1e9
        result = dict(workload=kind, concurrency=concurrency, peak_inflight=peak, repeat=repeat,
                      requests=count, successes=len(samples), errors=errors, elapsed_s=elapsed,
                      throughput_rps=len(samples)/elapsed, samples=samples)
        if samples:
            result.update(total_ms=summary([s["total_ms"] for s in samples]),
                          access_ms=summary([s["access_ms"] for s in samples]))
        if not warmup:
            results.append(result)
            print(json.dumps({k:v for k,v in result.items() if k != "samples"}), flush=True)
        if errors:
            raise RuntimeError(errors)

    for repeat in range(args.repeats):
        levels = args.concurrency if repeat % 2 == 0 else list(reversed(args.concurrency))
        for concurrency in levels:
            for kind in args.workloads:
                await batch(kind, concurrency, args.warmup, repeat, True)
                await batch(kind, concurrency, args.requests, repeat)
    await rpc("tmp", request=dict(operation="clear_cache"))
    final_health = await rpc("health")
    assert final_health["tmp_used_bytes"] == 0, final_health
    return dict(results=results, baseline_health=baseline_health, final_health=final_health)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--daemon", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32, 64])
    parser.add_argument("--workloads", nargs="+", choices=["health", "lifecycle", "cache_hit", "cache_miss", "host_roundtrip", "global_host_read", "global_file_read"],
                        default=["lifecycle", "cache_hit", "cache_miss", "host_roundtrip"])
    parser.add_argument("--requests", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--bytes", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    if (not args.concurrency or min(args.concurrency) < 1 or max(args.concurrency) > 128
            or args.requests < max(args.concurrency) or args.warmup < 1 or args.repeats < 1
            or args.bytes < 256 or args.bytes > 65536 or args.bytes % 256):
        parser.error("invalid concurrency/sample/byte bounds")
    harness.native = harness.load_extension(args.library.resolve())
    harness.daemon_binary = args.daemon.resolve()

    storage = tempfile.TemporaryDirectory(prefix="dfv2-access-file-")

    def configure(config):
        if any(kind.startswith("global_") for kind in args.workloads):
            config["pools"][0]["page_bytes"] = args.bytes
        if "global_file_read" in args.workloads:
            config["pools"].append(dict(name="file", slots=16, page_bytes=args.bytes,
                storage=dict(medium="file", directory=storage.name, volume="access", durability="buffered")))
        config["tmp"]["max_cache_entries"] = 16
        config["tmp"]["max_outputs_per_owner"] = 256

    with storage, harness.fixture(configure=configure) as (client, config):
        report = asyncio.run(measure(client, args))
    report.update(config=config, arguments={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                  binaries={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (args.library, args.daemon)})
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
