"""Real daemon tests use isolated loopback IPs/ports, never existing services."""
import importlib.util
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("redis_service", Path(__file__).parents[1] / "deployment.py")
service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(service)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class ConfigTest(unittest.TestCase):
    def test_explicit_mode_wins_and_sentinel_is_not_local(self):
        self.assertEqual(service.mode_for(None, "127.0.0.1"), "local")
        self.assertEqual(service.mode_for(None, "localhost"), "local")
        self.assertEqual(service.mode_for(None, "::1"), "local")
        self.assertEqual(service.mode_for(None, "10.1.1.1"), "remote")
        self.assertEqual(service.mode_for("remote", "127.0.0.1"), "remote")
        self.assertEqual(service.mode_for(None, "127.0.0.1", ["a:26379"]), "remote")
        with self.assertRaises(ValueError):
            service.mode_for(None, "0.0.0.0")
        with self.assertRaises(ValueError):
            service.mode_for("local", "10.1.1.1")

    def test_shared_service_and_credentials(self):
        value = json.loads(service.connection_config("unused", 6379, 2, "p@ss", ["10.1.1.1:26379"], "shared"))
        self.assertEqual(value["service"], "shared")
        self.assertEqual(value["endpoints"], ["redis://:p%40ss@10.1.1.1:26379/0"])
        self.assertEqual(value["db"], 2)
        with self.assertRaises(ValueError):
            service.connection_config("unused", 6379, 0, None, ["a:1"], "../bad")

    def test_resolve_connection_config_precedence(self):
        self.assertEqual(
            service.resolve_connection_config(
                {"OMNI_FLOW_REDIS_CONNECTION": "redis://env:6379/0", "CUSTOM": "redis://override:6379/1"},
                override_key="CUSTOM",
            ),
            "redis://override:6379/1",
        )
        self.assertEqual(
            service.resolve_connection_config({"OMNI_FLOW_REDIS_CONNECTION": "redis://env:6379/0"}),
            "redis://env:6379/0",
        )
        self.assertEqual(
            service.resolve_connection_config({}, host="::1", port=6380, db=2, password="p@s"),
            "redis://:p%40s@[::1]:6380/2",
        )
        with self.assertRaises(ValueError):
            service.resolve_connection_config({"CUSTOM": "   "}, override_key="CUSTOM")

    def test_resource_join_allows_sentinel_seeds_without_master_ip(self):
        calls = []
        instances = [({}, SimpleNamespace(
            bundles=[SimpleNamespace(node_id="c")],
            node_hosts={"c": "10.0.0.3"},
        ), 0)]
        with patch.object(service, "wait_for_members", side_effect=lambda seeds, *a, **kw: seeds):
            connection = service.prepare(
                instances, mode="resource", host="127.0.0.1", port=6379, db=0,
                password="secret", master_ip=None, service="shared-application",
                sentinels=["10.0.0.2:26379"],
                remote_executor=lambda target_host, kwargs: calls.append(kwargs),
            )
        self.assertEqual([row["host"] for row in calls], ["10.0.0.3"])
        self.assertIsNone(calls[0]["master_ip"])
        config = json.loads(connection)
        self.assertEqual(
            config["endpoints"],
            ["redis://:secret@10.0.0.2:26379/0", "redis://:secret@10.0.0.3:26379/0"],
        )

    def test_resource_membership_uses_only_assigned_nodes_and_shared_service(self):
        calls = []
        instances = [({}, SimpleNamespace(
            bundles=[SimpleNamespace(node_id="b")],
            node_hosts={"a": "10.0.0.1", "b": "10.0.0.2", "unrelated": "10.0.0.99"},
        ), 0)]
        with patch.object(service, "wait_for_members", side_effect=lambda seeds, *a, **kw: seeds):
            connection = service.prepare(instances, mode="resource", host="127.0.0.1", port=6379,
                db=0,password="secret",master_ip="10.0.0.1",service="shared-application",
                remote_executor=lambda target_host, kwargs: calls.append(kwargs))
        self.assertEqual([row["host"] for row in calls], ["10.0.0.2"])
        self.assertEqual(calls[0]["service"], "shared-application")
        config = json.loads(connection)
        self.assertEqual(config["service"], "shared-application")
        self.assertEqual(len(config["endpoints"]), 2)

    def test_resource_mode_reuses_host_and_infers_sentinel_port_and_csv_seeds(self):
        calls = []
        instances = [({}, SimpleNamespace(
            bundles=[SimpleNamespace(node_id="b")],
            node_hosts={"b": "10.0.0.2"},
        ), 0)]
        with patch.object(service, "wait_for_members", side_effect=lambda seeds, *a, **kw: seeds):
            connection = service.prepare(
                instances, mode="resource", host="10.0.0.1", port=6379, db=0,
                password="secret", service="shared-application",
                sentinels=["10.0.0.1:26400,10.0.0.3:26400"],
                remote_executor=lambda target_host, kwargs: calls.append(kwargs),
            )
        self.assertEqual(calls[0]["master_ip"], "10.0.0.1")
        self.assertEqual(calls[0]["sentinel_port"], 26400)
        config = json.loads(connection)
        self.assertEqual(
            config["endpoints"],
            [
                "redis://:secret@10.0.0.1:26400/0",
                "redis://:secret@10.0.0.3:26400/0",
                "redis://:secret@10.0.0.2:26400/0",
            ],
        )

    def test_local_rejects_multi_node_resources(self):
        import sys
        fake_ray = SimpleNamespace(nodes=lambda: [
            {"NodeID":n, "NodeManagerAddress":ip, "Alive":True}
            for n,ip in [("a","10.0.0.1"),("b","10.0.0.2")]])
        instances=[({},SimpleNamespace(bundles=[SimpleNamespace(node_id="a"),SimpleNamespace(node_id="b")]),0)]
        with patch.dict(sys.modules, {"ray":fake_ray,"ray.util.scheduling_strategies":SimpleNamespace(NodeAffinitySchedulingStrategy=None)}):
            with self.assertRaisesRegex(ValueError,"multiple machines"):
                service.prepare(instances,mode="local",host="127.0.0.1",port=6379,db=0,password=None)

    def test_restarting_former_master_reconciles_replicaof_before_starting(self):
        import redis
        with tempfile.TemporaryDirectory(prefix="omni-restart-test-") as tmp:
            root = Path(tmp) / "shared" / "6379"
            root.mkdir(parents=True)
            (root / "owner.json").write_text(json.dumps(dict(
                service="shared", host="10.0.0.1", port=6379, mode="resource", sentinel_port=26379
            )))
            (root / "initialized").write_text("initialized\n")
            (root / "redis.conf").write_text("bind 10.0.0.1\nport 6379\nappendonly yes\n")
            (root / "sentinel.conf").write_text("bind 10.0.0.1\nport 26379\n")
            observed_conf_at_start = []

            class FakeClient:
                def __init__(self, host, port, password):
                    self.port = port
                def ping(self):
                    raise redis.ConnectionError("down")
                def role(self):
                    return ["slave"]
                def close(self):
                    pass

            def fake_start_redis(config_path, _client):
                observed_conf_at_start.append(config_path.read_text(encoding="utf-8"))

            with patch.object(service, "_client", side_effect=FakeClient), \
                    patch.object(service, "_discover", return_value=("10.0.0.2", 6379)), \
                    patch.object(service, "_start_redis", side_effect=fake_start_redis), \
                    patch.object(service, "_start"):
                service.ensure_node(
                    mode="resource", host="10.0.0.1", port=6379, password="secret",
                    service="shared", master_ip="10.0.0.1", sentinel_port=26379,
                    sentinels=["redis://:secret@10.0.0.2:26379/0"], state_dir=tmp,
                )
            self.assertEqual(len(observed_conf_at_start), 1)
            self.assertIn("replicaof 10.0.0.2 6379", observed_conf_at_start[0])

    def test_all_member_restart_preserves_persisted_role_when_no_primary_live(self):
        import redis
        with tempfile.TemporaryDirectory(prefix="omni-allrestart-test-") as tmp:
            root = Path(tmp) / "shared" / "6379"
            root.mkdir(parents=True)
            (root / "owner.json").write_text(json.dumps(dict(
                service="shared", host="10.0.0.1", port=6379, mode="resource", sentinel_port=26379
            )))
            (root / "initialized").write_text("initialized\n")
            (root / "redis.conf").write_text("bind 10.0.0.1\nport 6379\nappendonly yes\n")
            (root / "sentinel.conf").write_text("bind 10.0.0.1\nport 26379\n")
            started_configs = []
            discover_calls = [None, ("10.0.0.1", 6379)]

            class FakeClient:
                def __init__(self, host, port, password):
                    self.port = port
                def ping(self):
                    raise redis.ConnectionError("down")
                def role(self):
                    return ["master"]
                def close(self):
                    pass

            def fake_start_redis(config_path, _client):
                started_configs.append(config_path.read_text(encoding="utf-8"))

            with patch.object(service, "_client", side_effect=FakeClient), \
                    patch.object(service, "_discover", side_effect=discover_calls), \
                    patch.object(service, "_start_redis", side_effect=fake_start_redis), \
                    patch.object(service, "_start"):
                service.ensure_node(
                    mode="resource", host="10.0.0.1", port=6379, password="secret",
                    service="shared", master_ip="10.0.0.1", sentinel_port=26379,
                    sentinels=["redis://:secret@10.0.0.1:26379/0"], state_dir=tmp,
                )
            self.assertEqual(len(started_configs), 1)
            self.assertNotIn("replicaof", started_configs[0])

    def test_local_ip_addresses_includes_secondary_interfaces_and_host_ip(self):
        with patch.dict(os.environ, {"OMNI_FLOW_HOST_IP": "33.33.138.236"}):
            with patch.object(
                service,
                "_interface_ip_addresses",
                return_value={"10.20.30.40", "fe80::1"},
            ):
                local_ips = service._local_ip_addresses()
        self.assertIn("127.0.0.1", local_ips)
        self.assertIn("33.33.138.236", local_ips)
        self.assertIn("10.20.30.40", local_ips)
        self.assertIn("fe80::1", local_ips)


@unittest.skipUnless(os.environ.get("OMNI_FLOW_TEST_REDIS_BIN"), "set OMNI_FLOW_TEST_REDIS_BIN to the directory containing redis-server")
class DaemonTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-sentinel-test-")
        self.path = Path(self.temp.name)
        self.port, self.sentinel_port = free_port(), free_port()
        self.env = patch.dict(os.environ, PATH=os.environ["OMNI_FLOW_TEST_REDIS_BIN"] + os.pathsep + os.environ.get("PATH", ""))
        self.env.start()
        self.probe = None

    def tearDown(self):
        if self.probe is not None and self.probe.poll() is None:
            self.probe.terminate()
            self.probe.wait(timeout=5)
        for pidfile in self.path.rglob("*.pid"):
            try:
                pid = int(pidfile.read_text())
                # Restrict cleanup to the exact processes started in this test's directory.
                cwd = Path(f"/proc/{pid}/cwd").resolve()
                if self.path in cwd.parents:
                    os.kill(pid, signal.SIGTERM)
            except (FileNotFoundError, ProcessLookupError):
                pass
        time.sleep(.2)
        self.env.stop()
        self.temp.cleanup()

    def client(self, host):
        return service._client(host, self.port, "test-password")

    def start(self, host, bootstrap=False, seeds=None):
        service.ensure_node(mode="resource", host=host, port=self.port, password="test-password",
            service="shared", master_ip="127.0.0.1", sentinel_port=self.sentinel_port,
            sentinels=seeds or [service.connection_config("127.0.0.1", self.sentinel_port, 0, "test-password")],
            state_dir=str(self.path / host), bootstrap=bootstrap)

    def wait_for(self, predicate, timeout=30):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                result = predicate()
                if result:
                    return result
            except Exception:
                pass
            time.sleep(.1)
        for log in self.path.rglob("*.log"):
            print(log, "\n", "\n".join(log.read_text().splitlines()[-18:]))
        self.fail("condition did not become true before timeout")

    def test_two_members_ready_without_claiming_three_node_ha(self):
        import sys
        class Task:
            def options(self, **kwargs): return self
            def remote(self, **kwargs):
                kwargs["state_dir"] = str(Path(kwargs["state_dir"]) / kwargs["host"])
                return service.ensure_node(**kwargs)
        hosts = ("127.0.0.1", "127.0.0.2")
        fake_ray = SimpleNamespace(nodes=lambda: [
            {"NodeID": host, "NodeManagerAddress": host, "Alive": True} for host in hosts],
            remote=lambda **kw: lambda fn: Task(), get=lambda result, **kw: result)
        strategy = SimpleNamespace(NodeAffinitySchedulingStrategy=lambda *a, **kw: None)
        instances = [({}, SimpleNamespace(bundles=[SimpleNamespace(node_id=host)]), 0)
                     for host in hosts]
        with patch.dict(sys.modules, {"ray": fake_ray, "ray.util.scheduling_strategies": strategy}):
            connection = service.prepare(instances, mode="resource", host=hosts[0],
                port=self.port, db=0, password="test-password", master_ip=hosts[0],
                service="shared", sentinel_port=self.sentinel_port,
                state_dir=str(self.path / "assigned"), bootstrap=True)
        self.assertEqual(json.loads(connection)["topology"], "sentinel")
        seeds = [service.connection_config(host, self.sentinel_port, 0, "test-password")
                 for host in ("127.0.0.1", "127.0.0.2")]
        members = [(host, self.port) for host in ("127.0.0.1", "127.0.0.2")]
        self.assertEqual(service.wait_for_members(seeds, "shared", "test-password", members), seeds)
        unavailable = service.connection_config("127.0.0.9", self.sentinel_port, 0, "test-password")
        learned = service.wait_for_members([unavailable, seeds[0]], "shared", "test-password", members)
        self.assertIn(seeds[1], learned)
        with self.assertRaisesRegex(RuntimeError, "three independent nodes"):
            service.wait_for_ha(seeds, "shared", "test-password", timeout=.5)
        # A missing assigned node must fail even if the other node still answers.
        with self.client("127.0.0.2") as replica:
            replica.shutdown(nosave=True)
        with self.assertRaisesRegex(RuntimeError, "members are not ready"):
            service.wait_for_members(seeds, "shared", "test-password", members, timeout=1)
        service.ensure_node(mode="resource", host="127.0.0.2", port=self.port,
            password="test-password", service="shared", master_ip="127.0.0.1",
            sentinel_port=self.sentinel_port, sentinels=seeds,
            state_dir=str(self.path / "assigned" / "127.0.0.2"))
        self.assertEqual(service.wait_for_members(seeds, "shared", "test-password", members), seeds)

    def test_two_members_primary_process_loss_preserves_replica_write_gate(self):
        from redis.exceptions import ResponseError

        hosts = ["127.0.0.1", "127.0.0.2"]
        self.start(hosts[0], bootstrap=True)
        self.start(hosts[1])
        seeds = [service.connection_config(host, self.sentinel_port, 0, "test-password")
                 for host in hosts]
        for host in hosts:
            sentinel = service._client(host, self.sentinel_port, "test-password")
            try:
                self.wait_for(lambda: len(sentinel.sentinel_sentinels("shared")) == 1)
                # Peer discovery alone does not mean this voter has observed a
                # healthy promotion candidate. Wait for actual replica INFO.
                def replica_ready():
                    rows = sentinel.sentinel_slaves("shared")
                    return (len(rows) == 1 and rows[0].get("master-link-status") == "ok"
                            and not any(flag in rows[0].get("flags", "")
                                        for flag in ("s_down", "o_down", "disconnected")))
                self.wait_for(replica_ready)
            finally:
                sentinel.close()
        self.wait_for(lambda: self.client(hosts[0]).set("shared-key", "value"))
        self.wait_for(lambda: self.client(hosts[1]).get("shared-key") == "value")
        if os.environ.get("OMNI_FLOW_TEST_REDIS_PROBE"):
            config_path = self.path / "connection.json"
            config_path.write_text(service.connection_config("unused", self.port, 0,
                "test-password", [seeds[0]], "shared"))
            ready_path = self.path / "probe.ready"
            self.probe = subprocess.Popen([os.environ["OMNI_FLOW_TEST_REDIS_PROBE"],
                                          str(config_path), str(ready_path)])
            self.wait_for(ready_path.exists)
        # Keep both Sentinel voters alive; only kill the owned primary Redis.
        pidfiles = list((self.path / hosts[0]).rglob("redis.pid"))
        self.assertEqual(len(pidfiles), 1)
        pid = int(pidfiles[0].read_text())
        self.assertIn(self.path, Path(f"/proc/{pid}/cwd").resolve().parents)
        os.kill(pid, signal.SIGKILL)
        self.wait_for(lambda: service._discover(seeds, "shared") == (hosts[1], self.port), 40)
        self.assertEqual(self.client(hosts[1]).get("shared-key"), "value")
        with self.assertRaisesRegex(ResponseError, "NOREPLICAS"):
            self.client(hosts[1]).set("unsafe-single-replica-write", "must-not-commit")
        self.start(hosts[0], seeds=seeds)
        self.wait_for(lambda: self.client(hosts[0]).info("replication")["role"] == "slave")
        self.wait_for(lambda: self.client(hosts[1]).set("after-failover", "ok"))
        if self.probe is not None:
            self.assertEqual(self.probe.wait(timeout=40), 0)
        self.wait_for(lambda: self.client(hosts[0]).get("after-failover") == "ok")
        self.assertIsNone(self.client(hosts[1]).get("unsafe-single-replica-write"))

    def test_independent_groups_join_failover_and_old_master_rejoin(self):
        with ThreadPoolExecutor(max_workers=1) as executor:
            joining = executor.submit(self.start, "127.0.0.2")
            time.sleep(.3)
            self.start("127.0.0.1", bootstrap=True)
            joining.result(timeout=25)
        self.wait_for(lambda: service._discover([service.connection_config("127.0.0.1", self.sentinel_port, 0, "test-password")], "shared"))
        self.start("127.0.0.3")
        with self.assertRaisesRegex(RuntimeError, "writable primary"):
            service.ensure_node(mode="local", host="127.0.0.2", port=self.port,
                password="test-password", service="local", state_dir=str(self.path / "reuse"))
        self.wait_for(lambda: self.client("127.0.0.1").info("replication")["connected_slaves"] == 2)
        for host in ["127.0.0.1", "127.0.0.2", "127.0.0.3"]:
            sentinel = service._client(host, self.sentinel_port, "test-password")
            self.wait_for(lambda: len(sentinel.sentinel_sentinels("shared")) == 2 and len(sentinel.sentinel_slaves("shared")) == 2)
        seeds = service.wait_for_ha([service.connection_config("127.0.0.1", self.sentinel_port, 0, "test-password")], "shared", "test-password", timeout=10)
        self.assertEqual(len(seeds), 3)
        self.wait_for(lambda: self.client("127.0.0.1").set("shared-key", "value"))
        self.wait_for(lambda: self.client("127.0.0.2").get("shared-key") == "value" and self.client("127.0.0.3").get("shared-key") == "value")
        # The Rust connector starts with only the original seed. Peer discovery
        # must make it survive the loss of that seed without changing its config.
        if os.environ.get("OMNI_FLOW_TEST_REDIS_PROBE"):
            config_path = self.path / "connection.json"
            config_path.write_text(service.connection_config("unused", self.port, 0, "test-password",
                [service.connection_config("127.0.0.1", self.sentinel_port, 0, "test-password")], "shared"))
            ready_path = self.path / "probe.ready"
            self.probe = subprocess.Popen([os.environ["OMNI_FLOW_TEST_REDIS_PROBE"], str(config_path), str(ready_path)])
            self.wait_for(ready_path.exists)
        # Simulate loss of the original seed machine: both Redis and Sentinel.
        for pidfile in (self.path / "127.0.0.1").rglob("*.pid"):
            os.kill(int(pidfile.read_text()), signal.SIGKILL)
        live = [service.connection_config(ip, self.sentinel_port, 0, "test-password") for ip in ["127.0.0.2", "127.0.0.3"]]
        def new_master():
            master = service._discover(live, "shared")
            return master if master and master[0] != "127.0.0.1" else None
        master = self.wait_for(new_master, 40)
        self.wait_for(lambda: self.client(master[0]).set("after-failover", "ok"))
        if self.probe is not None:
            self.assertEqual(self.probe.wait(timeout=40), 0)
        # A new, independently started group joins using a surviving seed.
        service.ensure_node(mode="resource", host="127.0.0.4", port=self.port, password="test-password",
            service="shared", master_ip=None, sentinel_port=self.sentinel_port,
            sentinels=live, state_dir=str(self.path / "127.0.0.4"), bootstrap=False)
        self.wait_for(lambda: self.client("127.0.0.4").get("after-failover") == "ok")
        self.start("127.0.0.1", seeds=live)
        old_conf = (self.path / "127.0.0.1" / "shared" / str(self.port) / "redis.conf").read_text()
        self.assertIn(f"replicaof {master[0]} {master[1]}", old_conf)
        self.wait_for(lambda: self.client("127.0.0.1").info("replication")["role"] == "slave")
        self.assertEqual(self.client(master[0]).get("shared-key"), "value")
        # Every owned member can recover from persisted state even when there
        # is initially no live primary for Sentinel discovery to validate.
        hosts = [f"127.0.0.{n}" for n in range(1, 5)]
        for host in hosts:
            self.wait_for(lambda host=host: self.client(host).get("after-failover") == "ok")
        for pidfile in self.path.rglob("*.pid"):
            pid = int(pidfile.read_text())
            if self.path in Path(f"/proc/{pid}/cwd").resolve().parents:
                os.kill(pid, signal.SIGKILL)
        time.sleep(.2)
        with ThreadPoolExecutor(max_workers=4) as executor:
            restarted = [executor.submit(self.start, host) for host in hosts]
            for task in restarted:
                task.result(timeout=30)
        service.wait_for_ha(live, "shared", "test-password", timeout=30)
        recovered = service._discover(live, "shared")
        self.assertIsNotNone(recovered)
        self.assertEqual(self.client(recovered[0]).get("after-failover"), "ok")

    def test_remote_has_no_lifecycle_side_effect(self):
        service.ensure_node(mode="remote", host="127.0.0.1", port=self.port,
                            password=None, service="shared", state_dir=str(self.path))
        self.assertEqual(list(self.path.iterdir()), [])

    def test_default_local_is_standalone_and_idempotent(self):
        mode = service.mode_for(None, "127.0.0.1")
        options = dict(mode=mode, host="127.0.0.1", port=self.port,
                       password="test-password", service="local", state_dir=str(self.path))
        service.ensure_node(**options)
        client = self.client("127.0.0.1")
        pid = client.info("server")["process_id"]
        self.assertTrue(client.set("local-key", "value"))
        service.ensure_node(**options)
        self.assertEqual(client.info("server")["process_id"], pid)
        self.assertEqual(client.get("local-key"), "value")
        self.assertEqual(client.role()[0], "master")
        self.assertEqual(list(self.path.rglob("sentinel.conf")), [])
        client.close()

    def test_join_does_not_bootstrap_without_live_seed(self):
        with self.assertRaisesRegex(RuntimeError, "No Sentinel seed"):
            self.start("127.0.0.2")
        self.assertEqual(list(self.path.rglob("redis.conf")), [])

    def test_max_memory_config_and_safe_gpage_budget(self):
        self.assertEqual(service.parse_redis_memory_bytes("1gib"), 1024**3)
        self.assertEqual(service.parse_redis_memory_bytes("256mb"), 256_000_000)
        self.assertIsNone(service.parse_redis_memory_bytes("0"))
        with self.assertRaises(ValueError):
            service.parse_redis_memory_bytes("not-a-size")

        budget = service.estimate_safe_gpage_capacity(1024**3, avg_replicas=4, headroom_ratio=0.65)
        self.assertEqual(budget["bytes_per_page"], 258 + 32 * 4)
        self.assertEqual(budget["safe_logical_pages"], int((1024**3) * 0.65) // (258 + 32 * 4))
        with self.assertLogs(service.logger, level="WARNING") as logs:
            overflow = service.check_cluster_kv_budget(
                budget["max_memory_bytes"],
                declared_cluster_kv_pages=budget["safe_logical_pages"] + 10,
            )
        self.assertFalse(overflow["within_budget"])
        self.assertTrue(any("exceeds budget" in line for line in logs.output))

        service.ensure_node(
            mode="local",
            host="127.0.0.1",
            port=self.port,
            password="test-password",
            service="local-capped",
            state_dir=str(self.path),
            max_memory="256mib",
        )
        conf_text = (self.path / "local-capped" / str(self.port) / "redis.conf").read_text()
        self.assertIn(f"maxmemory {256 * 1024 * 1024}", conf_text)
        self.assertIn("maxmemory-policy noeviction", conf_text)
        client = self.client("127.0.0.1")
        try:
            self.assertEqual(int(client.config_get("maxmemory")["maxmemory"]), 256 * 1024 * 1024)
            self.assertEqual(client.config_get("maxmemory-policy")["maxmemory-policy"], "noeviction")
        finally:
            client.close()

    def test_bucketed_budget_and_optional_no_appendonly(self):
        self.assertEqual(service.parse_gpage_buckets(None), 0)
        self.assertEqual(service.parse_gpage_buckets("65536"), 65536)
        with self.assertRaises(ValueError):
            service.parse_gpage_buckets(1000)
        self.assertTrue(service.parse_redis_appendonly(None))
        self.assertFalse(service.parse_redis_appendonly("no"))
        self.assertEqual(service.recommend_gpage_buckets(10_000_000), 65536)

        bucketed = service.estimate_safe_gpage_capacity(
            10 * 1024**3, avg_replicas=4, bucketed=True, appendonly=False
        )
        self.assertEqual(bucketed["bytes_per_page"], 16 + 8 * 4)
        self.assertEqual(bucketed["headroom_ratio"], 0.80)
        self.assertEqual(bucketed["safe_logical_pages"], int(10 * 1024**3 * 0.80) // 48)

        service.ensure_node(
            mode="local",
            host="127.0.0.1",
            port=self.port,
            password="test-password",
            service="local-volatile",
            state_dir=str(self.path),
            max_memory="256mib",
            appendonly=False,
        )
        conf_text = (self.path / "local-volatile" / str(self.port) / "redis.conf").read_text()
        self.assertIn("appendonly no", conf_text)
        self.assertIn('save ""', conf_text)
        client = self.client("127.0.0.1")
        try:
            self.assertEqual(client.config_get("appendonly")["appendonly"], "no")
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
