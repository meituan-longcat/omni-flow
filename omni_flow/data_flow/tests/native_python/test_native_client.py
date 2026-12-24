"""Real extension + private MM/Redis integration; never replace an install.

python test_native_client.py --library /abs/libomni_flow_data_flow_v2_native.so \
    --daemon /abs/omni-data-flow-v2 [--cuda]
"""
import argparse
from contextlib import contextmanager
import gc
import importlib.util
import ipaddress
import json
import os
from pathlib import Path
import socket
import secrets
import subprocess
import sys
import tempfile
import time
import unittest

native = None
daemon_binary = None
cuda = False


def load_extension(path=None):
    if path is None:
        # Installed wheels may wrap an ABI-tagged extension in a package.
        # Resolve that binding instead of assuming a flat untagged .so file.
        package = importlib.import_module("omni_flow_data_flow_v2_native")
        return getattr(package, "omni_flow_data_flow_v2_native", package)
    spec = importlib.util.spec_from_file_location("omni_flow_data_flow_v2_native", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[spec.name] = module
    return module


# Static CI supplies this explicit binding when importing standalone probes.
# Preserve the actual extension filename for spawned workers, not __init__.py.
if os.environ.get("OMNI_FLOW_V2_DAEMON"):
    import importlib
    _package = importlib.import_module("omni_flow_data_flow_v2_native")
    native = getattr(_package, "omni_flow_data_flow_v2_native", _package)
    daemon_binary = Path(os.environ["OMNI_FLOW_V2_DAEMON"]).resolve(strict=True)


def fixture_redis_url(config):
    """Authenticated endpoint shared only within this disposable fixture."""
    return Path(config["socket"]).with_name("redis-url").read_text()


@contextmanager
def fixture(*, device=False, configure=None, redis_url=None, client_options=None, metadata_mode=None):
    """Private MM; explicit local metadata starts no Redis process."""
    if metadata_mode not in (None, "local", "redis", "auto"):
        raise ValueError("invalid fixture metadata mode")
    with tempfile.TemporaryDirectory(prefix="dfv2-native-sdk-") as directory:
        root = Path(directory)
        redis_socket = root / "redis.sock"
        redis_binary = os.environ.get("REDIS_SERVER_BIN", "/opt/omni-flow/redis/usr/bin/redis-server")
        if not Path(redis_binary).is_file():
            redis_binary = "redis-server"
        with (root / "redis.log").open("w+") as redis_log, (root / "mm.log").open("w+") as mm_log:
            redis = None
            private_redis_url = None
            if metadata_mode != "local":
                redis_host = os.environ.get("OMNI_FLOW_TEST_REDIS_HOST") or socket.gethostbyname(socket.gethostname())
                address = ipaddress.ip_address(redis_host)
                if address.version != 4 or address.is_loopback or address.is_unspecified:
                    raise ValueError("OMNI_FLOW_TEST_REDIS_HOST must be a real local IPv4 address")
                with socket.socket() as listener:
                    listener.bind((redis_host, 0))
                    redis_port = listener.getsockname()[1]
                password = secrets.token_hex(24)
                redis_config = root / "redis.conf"
                redis_config.write_text(f"requirepass {password}\n")
                redis_config.chmod(0o600)
                private_redis_url = f"redis://:{password}@{redis_host}:{redis_port}/"
                redis = subprocess.Popen([redis_binary, str(redis_config), "--bind", redis_host, "--port", str(redis_port),
                    "--save", "", "--appendonly", "no", "--unixsocket", str(redis_socket)],
                    stdout=redis_log, stderr=redis_log)
            daemon = None
            client = None
            try:
                deadline = time.monotonic() + 10
                while redis is not None and not redis_socket.exists():
                    if redis.poll() is not None or time.monotonic() >= deadline:
                        redis_log.flush()
                        redis_log.seek(0)
                        detail = redis_log.read()
                        raise RuntimeError(f"private Redis did not start (exit={redis.poll()}): {detail}")
                    time.sleep(0.01)
                config = json.loads((Path(__file__).resolve().parents[2] / "config/service.example.json").read_text())
                config.update(socket=str(root / "mm.sock"), io_timeout_ms=1000)
                config["pools"] = [{"name": "cpu", "slots": 16, "page_bytes": 32, "storage": {"medium": "host"}}]
                config["registration"] = dict(max_resources=8, max_pools=8, max_slots=4096, max_device_bytes=32 * 1024**2, max_file_bytes=32 * 1024**2)
                if device:
                    config["pools"].append(dict(name="gpu", slots=16, page_bytes=32, storage=dict(medium="device", ordinal=0)))
                if configure:
                    configure(config)
                if metadata_mode is not None:
                    config["metadata_mode"] = metadata_mode
                path = root / "config.json"
                path.write_text(json.dumps(config))
                selected_redis_url = redis_url or private_redis_url or ""
                if metadata_mode != "local":
                    (root / "redis-url").write_text(selected_redis_url)
                    (root / "redis-url").chmod(0o600)
                env = dict(os.environ, **{config["redis_url_env"]: selected_redis_url})
                if metadata_mode == "local":
                    env.pop(config["redis_url_env"], None)
                daemon = subprocess.Popen([str(daemon_binary), str(path)], env=env, stdout=mm_log, stderr=mm_log)
                deadline = time.monotonic() + 20
                while True:
                    if daemon.poll() is not None:
                        mm_log.seek(0)
                        raise RuntimeError(f"MM exited: {mm_log.read()}")
                    try:
                        client = native.Client(config["socket"], **(client_options or {}))
                        if json.loads(client.call_json('{"method":"health"}'))["ready"]:
                            break
                        client.close()
                    except (RuntimeError, OSError):
                        pass
                    if time.monotonic() >= deadline:
                        raise RuntimeError("MM readiness deadline")
                    time.sleep(0.01)
                yield client, config
            except BaseException:
                mm_log.flush()
                mm_log.seek(0)
                status = {name: None if process is None else dict(pid=process.pid, returncode=process.poll())
                          for name, process in (("daemon", daemon), ("redis", redis))}
                print("MM fixture failure process status: " + json.dumps(status), file=sys.stderr)
                print("MM fixture failure diagnostics:\n" + mm_log.read()[-24000:], file=sys.stderr)
                raise
            finally:
                if client is not None:
                    client.close()
                for process in (daemon, redis):
                    if process is not None:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=5)



@contextmanager
def rpc_barrier_proxy(socket_path, before_request, *, reply_override=None, after_response=None, control=False, observe=False, data_and_control=False):
    """Intercept metadata or control RPCs, leaving FD/grant sockets untouched.

    Returning False from after_response drops an already executed RPC's reply.
    Returning a dict replaces that reply to exercise response validation.
    """
    import socketserver
    import threading
    from contextlib import ExitStack

    active = set()
    lock = threading.Lock()
    errors = []
    stopping = threading.Event()

    class Relay(socketserver.StreamRequestHandler):
        def observe(self, upstream):
            # Test-only interception of the native multiplex envelope. Forward
            # both directions independently so a waiting observation cannot
            # prevent later subscriptions or out-of-order terminal replies.
            import struct
            header = struct.Struct('!4sHHQI')
            pending = {}
            pending_lock = threading.Lock()
            writes = threading.Lock()
            finished = threading.Event()

            def read_frame(reader):
                raw = reader.read(header.size)
                if not raw:
                    return None
                if len(raw) != header.size:
                    raise RuntimeError('truncated native observation header')
                magic, version, flags, correlation, size = header.unpack(raw)
                if (magic, version, flags) != (b'OMUX', 1, 0) or not correlation or size > 16 * 1024 * 1024:
                    raise RuntimeError('invalid native observation envelope')
                payload = reader.read(size)
                if len(payload) != size:
                    raise RuntimeError('truncated native observation payload')
                return correlation, raw + payload, json.loads(payload)

            def write_reply(correlation, value):
                payload = json.dumps(value).encode()
                with writes:
                    self.wfile.write(header.pack(b'OMUX', 1, 0, correlation, len(payload)) + payload)

            def receive():
                try:
                    with upstream.makefile('rb') as reader:
                        while frame := read_frame(reader):
                            correlation, wire, value = frame
                            with pending_lock:
                                request = pending.pop(correlation)
                            changed = after_response(request, value) if after_response else None
                            if changed is False:
                                return
                            if isinstance(changed, dict):
                                write_reply(correlation, changed)
                            else:
                                with writes:
                                    self.wfile.write(wire)
                except BaseException as error:
                    if not finished.is_set() and not stopping.is_set():
                        errors.append(error)
                finally:
                    finished.set()
                    try:
                        self.request.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

            receiver = threading.Thread(target=receive)
            receiver.start()
            try:
                while frame := read_frame(self.rfile):
                    correlation, wire, request = frame
                    before_request(request)
                    override = reply_override(request) if reply_override else None
                    if override is not None:
                        write_reply(correlation, override)
                        continue
                    with pending_lock:
                        if correlation in pending:
                            raise RuntimeError('duplicate observation correlation')
                        pending[correlation] = request
                    upstream.sendall(wire)
            finally:
                finished.set()
                try:
                    upstream.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                receiver.join(5)
                if receiver.is_alive():
                    raise RuntimeError('observation proxy did not drain')

        def handle(self):
            with lock:
                active.add(self.request)
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream:
                    suffix = ".observe" if self.server.server_address.endswith('.observe') else (".control" if self.server.server_address.endswith('.control') else "")
                    upstream.connect(socket_path + suffix)
                    if suffix == ".observe":
                        self.observe(upstream)
                        return
                    with upstream.makefile("rb") as replies:
                        while line := self.rfile.readline():
                            request = json.loads(line)
                            before_request(request)
                            override = reply_override(request) if reply_override else None
                            if override is not None:
                                self.wfile.write(json.dumps(override).encode() + b"\n")
                                continue
                            upstream.sendall(line)
                            reply = replies.readline()
                            if not reply:
                                raise RuntimeError("proxy upstream closed before reply")
                            if after_response is not None:
                                changed = after_response(request, json.loads(reply))
                                if changed is False:
                                    return
                                if isinstance(changed, dict):
                                    reply = json.dumps(changed).encode() + b"\n"
                            self.wfile.write(reply)
            except OSError as error:
                if not stopping.is_set():
                    errors.append(error)
            except BaseException as error:
                errors.append(error)
            finally:
                with lock:
                    active.discard(self.request)

    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True

    proxy_path = str(Path(socket_path).with_name("rpc-proxy.sock"))
    intercepted = ("", ".control", ".observe") if data_and_control else ((".control", ".observe") if control else (("", ".observe") if observe else ("",)))
    for suffix in ("", ".owner", ".control", ".producer", ".observe"):
        if suffix not in intercepted:
            Path(proxy_path + suffix).symlink_to(socket_path + suffix)
    with ExitStack() as stack:
        servers = [stack.enter_context(Server(proxy_path + suffix, Relay)) for suffix in intercepted]
        threads = [threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}) for server in servers]
        for thread in threads:
            thread.start()
        try:
            yield proxy_path
        finally:
            stopping.set()
            for server in servers:
                server.shutdown()
            with lock:
                for connection in active:
                    try:
                        connection.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
            for thread in threads:
                thread.join(5)
    if errors:
        raise ExceptionGroup("native RPC proxy failed", errors)


@contextmanager
def kv_fixture(*, configure=None, **kwargs):
    """The shared state pool represents recomputable KV in sequence tests."""
    def configure_kv(config):
        for resource in config["resources"]:
            if resource["name"] == "state":
                pass
        if configure:
            configure(config)
    with fixture(configure=configure_kv, **kwargs) as result:
        yield result


def call(client, method, **values):
    return json.loads(client.call_json(json.dumps(dict(method=method, **values))))


def owner(client):
    epoch, identity = client.owner
    return dict(epoch=epoch, id=identity)


class NativeClientTest(unittest.TestCase):
    def test_pipeline_bindings_keep_independent_service_masters(self):
        self._pipeline_service_masters(shared_resource=False)

    def test_same_resource_roles_keep_independent_service_masters(self):
        self._pipeline_service_masters(shared_resource=True)

    def _pipeline_service_masters(self, shared_resource):
        """C32: retiring one stage must not retire another stage's next segment."""
        import asyncio
        from types import SimpleNamespace
        from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        from omni_flow.utils.native_runtime.calls import run_async

        with fixture() as (first, config):
            second = native.Client(config["socket"])
            managers = []
            try:
                providers = [DataFlowV2Sequence(SimpleNamespace(
                    _native_client=client,
                    parameter_name=lambda name, binding=binding: binding + ":" + name), {})
                    for client, binding in [(first, "resource-a"), (second, "resource-b")]]
                if shared_resource:
                    from omni_flow.data_flow.client.manager import NativeDataFlowManager
                    # Same canonical resource, distinct logical stages. The
                    # normal constructor must bind the server routing identity.
                    geometry = dict(resource="state", page_size=32, kv_page_size=32,
                        max_rows=64, input_field="data", hash_field="data",
                        fields=[dict(stream="data", component="data", pool="cpu", dtype="u8", post_shape=[1])],
                        kv=None, participants=[], mode="autoregressive", role=None, ipc=None)
                    client_config = dict(socket=config["socket"], model="resource",
                                         revision="v1", devices={"cpu": dict(tmp="cpu", weight="cpu")}, sequence=geometry)
                    managers = [NativeDataFlowManager(config=client_config,
                        http_server=SimpleNamespace(role_name=role)) for role in ("stage-a", "stage-b")]
                    self.assertEqual(client_config["sequence"]["role"], None, "caller configuration was mutated")
                    self.assertNotIn("host_service_group", client_config["sequence"])
                    second.close()
                    first, second = [manager._native_client for manager in managers]
                    providers = [manager.sequence_provider for manager in managers]
                requests = [PrepareRequest(session_id=f"session-{index}",
                    request_id=f"graph-{index}", kv=False, history=False, input_ids=(1,))
                    for index in range(32)]
                first_ids = [first.begin_request(r.request_id, r.session_id) for r in requests]
                second_ids = [second.begin_request(r.request_id, r.session_id) for r in requests]
                async def activate(provider, ids):
                    from omni_flow.utils.native_runtime.asyncio import call_native
                    await asyncio.gather(*(call_native(provider.manager._native_client.activate_session_async,
                        native.NativeCompletionPort, request=numeric, session=request.session_id,
                        service_id=provider._service_id(request)) for numeric, request in zip(ids, requests)))
                asyncio.run(activate(providers[0], first_ids))
                asyncio.run(activate(providers[1], second_ids))
                for request in requests:
                    first.end_request_named(request.request_id, request.session_id)
                import redis
                registry = redis.Redis.from_url(fixture_redis_url(config))
                domain = config.get("metadata_domain") or "__mm_registry"
                prefix = "dfv2:{" + json.dumps([config["namespace"], domain], separators=(",", ":")).encode().hex() + "}"
                deadline = time.monotonic() + 10
                while True:
                    members = [registry.hkeys(prefix + ":subscribers:" + r.session_id.encode().hex()) for r in requests]
                    if all(not any(int(json.loads(h)["owner"]) == first.owner[1] for h in row)
                           for row in members):
                        break
                    self.assertLess(time.monotonic(), deadline, "old stage subscription did not retire")
                    time.sleep(0.01)
                # Re-entering the same live stage is permitted across segments.
                asyncio.run(activate(providers[1], second_ids))
                rows = [json.loads(second.session_service(r.session_id)) for r in requests]
                for request, numeric, row in zip(requests, second_ids, rows):
                    with self.assertRaisesRegex(Exception, "retired service cannot rejoin"):
                        second.activate_session(numeric, request.session_id, providers[0]._service_id(request))
                    self.assertEqual(row["service"]["state"], "active")
                    self.assertEqual(int(row["service"]["master"]["owner"]), second.owner[1])
                    second.end_request_named(request.request_id, request.session_id)
            finally:
                for manager in managers:
                    manager.stop()
                second.close()

    def test_c32_operation_observers_use_native_readiness_and_keep_cached_receipt(self):
        import asyncio
        from omni_flow.utils.native_runtime.asyncio import call_native
        with fixture() as (client, _):
            request = client.begin_request("operation-observers", "session")
            mapping = client.map_pool(request, 1, "cpu")
            completion = client.operation(request, 1)
            async def run():
                with self.assertRaises(TimeoutError):
                    await call_native(completion.result_async, native.NativeCompletionPort, timeout=0.01)
                tasks = [asyncio.create_task(call_native(completion.result_async,
                    native.NativeCompletionPort)) for _ in range(32)]
                await asyncio.sleep(0)
                tasks[0].cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await tasks[0]
                self.assertFalse(completion.done(), "abandoning an observer must not close a pool")
                mapping.close()
                values = await asyncio.wait_for(asyncio.gather(*tasks[1:]), 5)
                self.assertTrue(all(json.loads(value)["state"] == "pool_closed" for value in values))
                self.assertEqual(await call_native(completion.result_async,
                    native.NativeCompletionPort, timeout=0), values[0])
            asyncio.run(run())
            client.end_request_named("operation-observers", "session")
            self.assertEqual(json.loads(completion.result(0))["state"], "pool_closed")

    def test_selected_poll_returns_only_original_operation(self):
        with fixture() as (client, config):
            first = client.map_pool(1, 1, "cpu")
            second = client.map_pool(1, 2, "cpu")
            request = dict(operation="poll_request", owner=owner(client), request=1)
            reports = call(client, "transfer", request=request)["operations"]
            self.assertEqual({row["operation"] for row in reports}, {1, 2})
            selected = call(client, "transfer", request=dict(request, operation_id=2))["operations"]
            self.assertEqual(selected, [row for row in reports if row["operation"] == 2])
            self.assertEqual(call(client, "transfer", request=dict(request, operation_ids=[2, 1, 2, 3]))["operations"], reports)
            self.assertEqual(call(client, "transfer", request=dict(request, operation_ids=[]))["operations"], [])
            with self.assertRaisesRegex(ValueError, "selection bound"):
                call(client, "transfer", request=dict(request, operation_ids=[1] * 257))
            with self.assertRaisesRegex(ValueError, "conflicting"):
                call(client, "transfer", request=dict(request, operation_id=1, operation_ids=[2]))
            self.assertEqual(call(client, "transfer", request=dict(request, operation_id=3))["operations"], [])
            first.close()
            second.close()
            self.assertEqual(json.loads(client.operation(1, 2).result(5))["state"], "pool_closed")
            client.release_request(1)
            with self.assertRaises(RuntimeError):
                call(client, "transfer", request=dict(request, operation_id=2))

    def test_real_host_dlpack_strides_lifetime_and_native_future(self):
        import torch
        with fixture() as (client, config):
            pool = client.map_pool(1, 1, "cpu")
            future = client.operation(1, 1)
            self.assertFalse(future.done())
            call(client, "initialize", resource="state", component="data", page_id=1, pool="cpu", bytes=list(range(32)))
            call(client, "global", request=dict(operation="acquire", owner=owner(client), request=1, items=[dict(resource="state", component="data", page_id=1, pool="cpu")]))
            spec = json.dumps(dict(dtype="u8", shape=[2, 3], strides=[4, 1], offset=1))
            tensor = torch.utils.dlpack.from_dlpack(pool.dlpack(spec))
            self.assertEqual(tensor.tolist(), [[1, 2, 3], [5, 6, 7]])
            alias = tensor[:, 1:]
            del tensor
            gc.collect()
            self.assertEqual(pool.live_views, 1)
            with self.assertRaisesRegex(RuntimeError, "views are still alive"):
                pool.close()
            del alias
            gc.collect()
            self.assertEqual(pool.live_views, 0)
            with self.assertRaises(ValueError):
                pool.dlpack('{"dtype":"float8_e4m3fn","shape":[32]}')
            self.assertEqual(pool.live_views, 0)
            capsule = pool.dlpack(spec)
            self.assertEqual(pool.live_views, 1)
            del capsule
            gc.collect()
            self.assertEqual(pool.live_views, 0)
            pool.close()
            self.assertEqual(json.loads(future.result(5))["state"], "pool_closed")
            self.assertTrue(future.done())
            client.release_request(1)

    def test_idle_connection_is_replaced_before_write_without_replaying_mutation(self):
        with fixture() as (client, config):
            self.assertTrue(call(client, "health")["ready"])
            time.sleep(1.15)
            self.assertTrue(call(client, "health")["ready"])

    def test_fork_child_cannot_close_parent_owner(self):
        with fixture() as (client, config):
            pid = os.fork()
            if pid == 0:
                try:
                    client.close()
                    try:
                        client.call_json('{"method":"health"}')
                    except RuntimeError:
                        os._exit(0)
                    os._exit(2)
                except BaseException:
                    os._exit(3)
            _, status = os.waitpid(pid, 0)
            self.assertEqual(os.waitstatus_to_exitcode(status), 0)
            self.assertTrue(call(client, "health")["ready"])
            self.assertGreater(client.owner[1], 0)

    def test_cuda_pool_dlpack_and_final_real_fence(self):
        if not cuda:
            self.skipTest("explicit --cuda required")
        import torch
        with fixture(device=True) as (client, config):
            pool = client.map_pool(1, 1, "gpu")
            call(client, "initialize", resource="state", component="data", page_id=1, pool="gpu", bytes=list(range(32)))
            call(client, "global", request=dict(operation="acquire", owner=owner(client), request=1, items=[dict(resource="state", component="data", page_id=1, pool="gpu")]))
            tensor = torch.utils.dlpack.from_dlpack(pool.dlpack(json.dumps(dict(dtype="u8", shape=[32]))))
            self.assertEqual(tensor.device.type, "cuda")
            self.assertEqual(tensor.tolist(), list(range(32)))
            del tensor
            gc.collect()
            pool.close()
            self.assertEqual(json.loads(client.operation(1, 1).result(5))["state"], "pool_closed")
            client.release_request(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--daemon", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    native = load_extension(args.library.resolve(strict=True))
    daemon_binary = args.daemon.resolve(strict=True)
    cuda = args.cuda
    unittest.main(argv=[__file__], verbosity=2)


def initialization_streams(*, force_cuda=False):
    import torch
    return json.dumps({i: torch.cuda.current_stream(i).cuda_stream
                       for i in range(torch.cuda.device_count())} if force_cuda or torch.cuda.is_initialized() else {})


def seal_model(model, *args, **kwargs):
    """Fixture with no deferred initializer: explicitly register, fence, activate."""
    manifest = model.seal(*args, **kwargs)
    model.activate(streams_json=initialization_streams(force_cuda=any(
        component.get('device') is not None for component in json.loads(manifest)['components'])))
    return manifest


def decode_identity_rows(value):
    """Test-only protocol inspection; runtime decoding belongs to Rust."""
    import base64
    data = base64.b64decode(value, validate=True)
    width = data[0]
    assert width in (1, 2, 4, 8, 16) and (len(data) - 1) % width == 0
    return [str(int.from_bytes(data[i:i + width], "little", signed=True))
            for i in range(1, len(data), width)]


def decode_sequence_summary(raw):
    value = json.loads(raw)
    for name in ("input_ids", "hash_tail"):
        if name in value:
            value[name] = decode_identity_rows(value[name])
    return value
