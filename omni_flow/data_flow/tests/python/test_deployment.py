"""Deployment translation and real Host-only native manager acceptance.

Pure translation tests need no daemon. Pass --library, --daemon and --tcp to
run isolated Redis/MM processes with the exact generated deployment config.
"""
import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "omni_flow/data_flow/tests/native_python"))
import test_native_client as harness

# Load the deployment-only helper without importing the Ray launch entrypoint.
spec = importlib.util.spec_from_file_location("dfv2_launch_config", ROOT / "omni_flow/data_flow/deployment.py")
deployment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deployment)
TRANSFER_LIBRARY = None
RUN_TCP = False


def mm_config(library, **changes):
    value = dict(global_params_model_path="actual-checkpoint", global_params_namespace="deployment-test",
                 _native_revision="checkpoint-revision", native_transfer_library=str(library),
                 native_transfer_protocol="tcp", cpu_capacity_gb=2 / 1024,
                 native_cpu_weight_gb=2 / 1024, native_weight_capacity_gb=2 / 1024,
                 native_device_tmp_gb=2 / 1024, native_max_host_gb=0.125,
                 native_tmp_cache_entries=8, native_preload_metadata_mb=0)
    value.update(changes)
    return value


class DeploymentConfigTest(unittest.TestCase):
    def test_named_output_budget_is_independent_of_byte_pools(self):
        from omni_flow.deploy.launch.config import MemoryManagerConfig
        with tempfile.TemporaryDirectory() as directory:
            library=Path(directory)/"library.so";library.touch()
            args=dict(directory=directory,name="mm",host="127.0.0.1",peers=[],visible_devices=[0])
            with patch.object(deployment,"_port",return_value=18080):
                baseline,_=deployment.build_native_config(mm_config(library),**args)
                for limit in [4096,16384,65536]:
                    parsed=MemoryManagerConfig(global_params_namespace="output-budget-test",native_max_outputs_per_owner=limit)
                    config,_=deployment.build_native_config(mm_config(library,native_max_outputs_per_owner=parsed.native_max_outputs_per_owner),**args)
                    self.assertEqual(config["tmp"]["max_outputs_per_owner"],limit)
                    self.assertEqual(config["tmp"]["capacity_bytes"],baseline["tmp"]["capacity_bytes"])
                for invalid in [True,0,-1,65537,4.5,"16384"]:
                    with self.assertRaises(ValueError):MemoryManagerConfig(global_params_namespace="output-budget-test",native_max_outputs_per_owner=invalid)
                    with self.assertRaises(ValueError):deployment.build_native_config(mm_config(library,native_max_outputs_per_owner=invalid),**args)

    def test_peer_inventory_includes_actual_routes_from_all_live_nodes(self):
        nodes = [
            {"host_ip": "192.0.2.1"},
            {"host_ip": "192.0.2.2"},
            "192.0.2.3",
        ]
        with patch.object(deployment, "_route_source_address", return_value="192.0.2.22"):
            self.assertEqual(
                deployment.discover_remote_peers(nodes, "192.0.2.1"),
                ["192.0.2.1", "192.0.2.2", "192.0.2.22", "192.0.2.3"],
            )

    def test_peer_inventory_handles_empty_or_bracketed_ipv6_nodes(self):
        nodes = [{"host_ip": "[2001:db8::2]"}, {"host_ip": ""}, ""]
        with patch.object(deployment, "_route_source_address", return_value="2001:db8::1"):
            self.assertEqual(
                deployment.discover_remote_peers(nodes, "2001:db8::1"),
                ["2001:db8::1", "2001:db8::2"],
            )

    def test_route_probe_handles_ipv4_and_ipv6_without_sending_payload(self):
        for destination, source, family in [("192.0.2.1", "192.0.2.22", deployment.socket.AF_INET),
                                             ("2001:db8::1", "2001:db8::2", deployment.socket.AF_INET6)]:
            with patch.object(deployment.socket, "socket") as factory:
                probe = factory.return_value.__enter__.return_value
                probe.getsockname.return_value = (source, 1234)
                self.assertEqual(deployment._route_source_address(destination), source)
                factory.assert_called_once_with(family, deployment.socket.SOCK_DGRAM)
                probe.connect.assert_called_once_with((destination, 9))
                probe.send.assert_not_called()
                probe.sendto.assert_not_called()

    def test_checkpoint_capacity_aggregates_components_without_counting_indexed_shards_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            body = root / "body"
            body.mkdir()
            (body / "diffusion_pytorch_model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 1234}}))
            (body / "weights.safetensors").write_bytes(b"x" * 1500)
            encoder = root / "encoder"
            encoder.mkdir()
            (encoder / "weights.safetensors").write_bytes(b"x" * 500)
            (root / "tokenizer").mkdir()
            (root / "body-alias").symlink_to(body, target_is_directory=True)
            (encoder / "cycle").symlink_to(root, target_is_directory=True)
            self.assertEqual(deployment._checkpoint_bytes(root), 1734)
            self.assertEqual(deployment._checkpoint_bytes(body), 1234)
            self.assertEqual(deployment._checkpoint_bytes(root / "tokenizer"), deployment.GIB)
            self.assertEqual(deployment._checkpoint_bytes(root / "absent"), deployment.GIB)

    def test_metadata_endpoint_is_explicit_and_does_not_change_control_endpoint(self):
        from omni_flow.data_flow.client import environment
        key = "OMNI_FLOW_V2_METADATA_REDIS_URL"
        self.assertEqual(deployment.metadata_redis_url({}, "control", 6379, 2, "a@b"),
                         "redis://:a%40b@control:6379/2")
        with patch.dict(os.environ, {key: "redis://metadata:6380/0"}):
            self.assertNotIn(key, environment())
            forwarded = environment(metadata=True)
            self.assertEqual(forwarded[key], "redis://metadata:6380/0")
            self.assertEqual(deployment.metadata_redis_url(forwarded, "control", 6379, 2, None),
                             "redis://metadata:6380/0")
        with patch.dict(os.environ, {key: " "}):
            with self.assertRaisesRegex(ValueError, "must not be empty"):
                environment(metadata=True)
            with self.assertRaisesRegex(ValueError, "must not be empty"):
                deployment.metadata_redis_url(os.environ, "control", 6379, 0, None)

    def test_parameter_tiers_are_independent_and_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "library.so"
            library.touch()
            args = dict(directory=directory, name="mm", host="127.0.0.1", peers=[], visible_devices=[0])
            policies = {"kv_cache": [], "history_info": [{"storage": {"medium": "file", "directory": directory,
                "volume": "history", "durability": "sync_data"}, "ratio": 4}]}
            with patch.object(deployment, "_port", return_value=18080):
                _, client = deployment.build_native_config(mm_config(library, global_params_cpu_radio=2,
                    global_param_tiers=policies), **args)
                self.assertEqual(client["global_param_tiers"], policies)
                self.assertEqual(client["tiers"][0]["ratio"], 2)
                for ratio in (True, 0, -1, 65, float("nan"), float("inf")):
                    with self.subTest(ratio=ratio), self.assertRaisesRegex(ValueError, "ratio"):
                        deployment.build_native_config(mm_config(library, global_param_tiers={"any_parameter":
                            [{"storage": {"medium": "host"}, "ratio": ratio}]}), **args)
                _, client_gb = deployment.build_native_config(
                    mm_config(
                        library,
                        global_params_cpu_capacity_gb=12.5,
                        global_params_ssd_capacity_gb=64,
                        global_params_ssd_path=directory,
                        global_param_tiers={
                            "kv_cache": [
                                {"storage": {"medium": "host"}, "capacity_gb": 8.0},
                                {"storage": {"medium": "file", "directory": directory, "volume": "kv", "durability": "buffered"}, "capacity_bytes": 16 * deployment.GIB},
                            ]
                        },
                    ),
                    **args,
                )
                self.assertEqual(client_gb["tiers"][0]["capacity_bytes"], int(round(12.5 * deployment.GIB)))
                self.assertNotIn("ratio", client_gb["tiers"][0])
                self.assertEqual(client_gb["tiers"][1]["capacity_bytes"], 64 * deployment.GIB)
                self.assertEqual(client_gb["global_param_tiers"]["kv_cache"][0]["capacity_bytes"], 8 * deployment.GIB)
                self.assertEqual(client_gb["global_param_tiers"]["kv_cache"][1]["capacity_bytes"], 16 * deployment.GIB)
                with self.assertRaisesRegex(ValueError, "cannot set both"):
                    deployment.build_native_config(
                        mm_config(library, global_params_cpu_radio=1.0, global_params_cpu_capacity_gb=8.0),
                        **args,
                    )
                with self.assertRaisesRegex(ValueError, "cannot set both"):
                    deployment.build_native_config(
                        mm_config(library, global_params_ssd_radio=1.0, global_params_ssd_capacity_gb=8.0, global_params_ssd_path=directory),
                        **args,
                    )
                _, client_ratio = deployment.build_native_config(
                    mm_config(
                        library,
                        global_params_cpu_ratio=1.5,
                        global_params_ssd_ratio=3.0,
                        global_params_ssd_path=directory,
                    ),
                    **args,
                )
                self.assertEqual(client_ratio["tiers"][0]["ratio"], 1.5)
                self.assertEqual(client_ratio["tiers"][1]["ratio"], 3.0)
                with self.assertRaisesRegex(ValueError, "conflicting"):
                    deployment.build_native_config(
                        mm_config(library, global_params_cpu_ratio=1.5, global_params_cpu_radio=2.0),
                        **args,
                    )
                with self.assertRaisesRegex(ValueError, "cannot set both"):
                    deployment.build_native_config(
                        mm_config(library, global_params_cpu_ratio=1.5, global_params_cpu_capacity_gb=8.0),
                        **args,
                    )
                for bad_tier in (
                    {"storage": {"medium": "host"}},
                    {"storage": {"medium": "host"}, "ratio": 1.0, "capacity_gb": 4.0},
                    {"storage": {"medium": "host"}, "capacity_gb": 0},
                    {"storage": {"medium": "host"}, "capacity_gb": -2.0},
                    {"storage": {"medium": "host"}, "capacity_gb": True},
                    {"storage": {"medium": "host"}, "capacity_bytes": 0},
                ):
                    with self.subTest(bad_tier=bad_tier), self.assertRaises(ValueError):
                        deployment.build_native_config(
                            mm_config(library, global_param_tiers={"kv_cache": [bad_tier]}),
                            **args,
                        )

    def test_zero_device_tmp_keeps_weight_pools_without_allocating_tmp(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "library.so"
            library.touch()
            args = dict(directory=directory, name="mm", host="127.0.0.1",
                        peers=[], visible_devices=[7, 4])
            with patch.object(deployment, "_port", return_value=18080):
                config, client = deployment.build_native_config(
                    mm_config(library, native_device_tmp_gb=0), **args)
                assert all(not value["tmp"] for key, value in client["devices"].items() if key != "cpu")
                assert not any(p["name"] in {"gpu-7-tmp", "gpu-4-tmp"} for p in config["pools"])
                assert {"gpu-7-weight", "gpu-4-weight"} <= {p["name"] for p in config["pools"]}
                for capacity in (-1, float("nan"), float("inf")):
                    with self.assertRaisesRegex(ValueError, "native_device_tmp_gb"):
                        deployment.build_native_config(mm_config(library, native_device_tmp_gb=capacity), **args)

    def test_npu_accelerator_kind_uses_host_pools_without_cuda_arenas(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "library.so"
            library.touch()
            args = dict(directory=directory, name="mm", host="127.0.0.1",
                        peers=[], visible_devices=[0, 1])
            with patch.object(deployment, "_port", return_value=18080):
                config, client = deployment.build_native_config(
                    mm_config(library, accelerator_kind="NPU"), **args)
                self.assertEqual(set(client["devices"].keys()), {"cpu"})
                self.assertEqual(client["visible_devices"], [])
                self.assertEqual(client["accelerator_kind"], "NPU")
                self.assertTrue(all(pool["storage"]["medium"] == "host" for pool in config["pools"]))
                self.assertEqual(
                    config["tmp"]["capacity_bytes"],
                    int(mm_config(library)["cpu_capacity_gb"] * deployment.GIB),
                )

    def test_npu_opt_in_device_pools_emit_explicit_npu_storage_and_device_kind(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "library.so"
            library.touch()
            args = dict(directory=directory, name="mm", host="127.0.0.1",
                        peers=[], visible_devices=[3, 5])
            with patch.object(deployment, "_port", return_value=18080):
                config, client = deployment.build_native_config(
                    mm_config(library, accelerator_kind="NPU", enable_npu_device_pools=True), **args)
                self.assertEqual(config["device_kind"], "npu")
                self.assertEqual(set(client["devices"].keys()), {"cpu", "npu:0", "npu:1"})
                self.assertEqual(client["visible_devices"], [3, 5])
                npu_pools = [pool for pool in config["pools"] if pool["storage"]["medium"] == "device"]
                self.assertEqual(len(npu_pools), 4)
                self.assertTrue(all(pool["storage"]["kind"] == "npu" for pool in npu_pools))

    def test_tmp_capacity_is_fixed_while_global_tier_ratio_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "library.so"
            library.touch()
            args = dict(directory=directory, name="mm", host="127.0.0.1",
                        peers=[], visible_devices=[0])
            with patch.object(deployment, "_port", return_value=18080):
                for ratio in (0.25, 2, 16):
                    config, client = deployment.build_native_config(
                        mm_config(library, cpu_capacity_gb=3 / 1024,
                                  native_device_tmp_gb=5 / 1024,
                                  global_params_cpu_radio=ratio), **args)
                    pools = {pool["name"]: pool for pool in config["pools"]}
                    for name, capacity in (("cpu-tmp", 3), ("gpu-0-tmp", 5)):
                        pool = pools[name]
                        self.assertEqual(pool["slots"] * pool["page_bytes"], capacity * 1024**2)
                    self.assertEqual(config["tmp"]["capacity_bytes"], 8 * 1024**2)
                    self.assertEqual(client["tiers"][0]["ratio"], ratio)

    def test_watermark_controls_reach_native_model_client(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "library.so"
            library.touch()
            arguments = dict(directory=directory, name="mm", host="127.0.0.1", peers=[], visible_devices=[0])
            with patch.object(deployment, "_port", return_value=18080):
                _, client = deployment.build_native_config(mm_config(library,
                    global_params_cpu_radio=0.25, watermark_offload_enabled=False,
                    watermark_max_slots_per_task=7), **arguments)
                self.assertEqual(len(client["tiers"]), 1)
                self.assertFalse(client["watermark_enabled"])
                self.assertEqual(client["watermark_batch_pages"], 7)
                _, implicit = deployment.build_native_config(mm_config(library, watermark_offload_enabled=None), **arguments)
                self.assertTrue(implicit["watermark_enabled"])
                for invalid in (0, 129, True, 1.5):
                    with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "watermark_max_slots_per_task"):
                        deployment.build_native_config(mm_config(library, watermark_max_slots_per_task=invalid), **arguments)
                cfg_default, _ = deployment.build_native_config(mm_config(library), **arguments)
                self.assertNotIn("offload_timeout_ms", cfg_default["tiering"])
                for valid in (0, 2000, 600_000):
                    cfg_valid, _ = deployment.build_native_config(mm_config(library, offload_timeout_ms=valid), **arguments)
                    self.assertEqual(cfg_valid["tiering"]["offload_timeout_ms"], valid)
                for invalid in (-1, 600_001, True, 1.5, "2000"):
                    with self.subTest(offload_timeout_ms=invalid), self.assertRaisesRegex(ValueError, "offload_timeout_ms"):
                        deployment.build_native_config(mm_config(library, offload_timeout_ms=invalid), **arguments)

    def test_v1_only_memory_knobs_do_not_change_native_service_config(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "library.so"
            library.touch()
            arguments = dict(directory=directory, name="mm", host="127.0.0.1", peers=[], visible_devices=[0])
            with patch.object(deployment, "_port", return_value=18080):
                baseline, _ = deployment.build_native_config(mm_config(library), **arguments)
                changed, _ = deployment.build_native_config(mm_config(library,
                    hbm_capacity_gb=[32], offload_timeout_s=30,
                    transfer_engine_chunk_size_limit_gb=4,
                    preload_max_concurrency=32, preload_mailbox_max_pages=8192), **arguments)
            self.assertEqual(changed, baseline)

    def test_multihomed_peer_keeps_exact_address_allowlist(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "library.so"
            library.touch()
            args = dict(directory=directory, name="mm", host="127.0.0.1",
                        peers=["10.238.145.50"], visible_devices=[])
            config, _ = deployment.build_native_config(mm_config(library,
                native_remote_peer_ips=["10.238.145.78", "10.238.145.50"]), **args)
            self.assertEqual(config["metadata_domain"], config["namespace"])
            self.assertEqual(config["redis_timeout_ms"], 5000)
            self.assertEqual(config["remote"]["allowed_peers"],
                             ["10.238.145.50", "10.238.145.78", "127.0.0.1"])
            for invalid in ("10.238.145.78", ["*"], ["10.238.145.0/24"], ["peer-host"], [123]):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "exact IP"):
                    deployment.build_native_config(mm_config(library,
                        native_remote_peer_ips=invalid), **args)

    def test_preload_metadata_budget_defaults_and_explicit_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "library.so"
            library.touch()
            mm = mm_config(library)
            del mm["native_preload_metadata_mb"]
            arguments = dict(directory=directory, name="mm", host="127.0.0.1", peers=[], visible_devices=[])
            config, _ = deployment.build_native_config(mm, **arguments)
            self.assertEqual(config["remote"]["preload_max_metadata_bytes"], 32*1024**2)
            self.assertEqual(config["preload_feedback_tier"], "l2")
            for metadata_mb in (0, 8, 32, 64):
                explicit, _ = deployment.build_native_config(dict(mm, native_preload_metadata_mb=metadata_mb), **arguments)
                self.assertEqual(explicit["remote"]["preload_max_metadata_bytes"], metadata_mb*1024**2)
            configured, _ = deployment.build_native_config(dict(mm, preload_feedback_tier="l3"), **arguments)
            self.assertEqual(configured["preload_feedback_tier"], "l3")
            for invalid in ("l1", "auto", 3, None):
                with self.assertRaisesRegex(ValueError, "preload_feedback_tier"):
                    deployment.build_native_config(dict(mm, preload_feedback_tier=invalid), **arguments)
            for invalid in (-1, 65):
                with self.assertRaisesRegex(ValueError, "native_preload_metadata_mb"):
                    deployment.build_native_config(dict(mm, native_preload_metadata_mb=invalid), **arguments)

    def test_session_checkpoint_budget_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "library.so"
            library.touch()
            arguments = dict(directory=directory, name="mm", host="127.0.0.1", peers=[], visible_devices=[])
            defaults, _ = deployment.build_native_config(mm_config(library), **arguments)
            self.assertNotIn("sessions", defaults)
            config, _ = deployment.build_native_config(
                mm_config(library, native_session_retained_mb=128), **arguments)
            self.assertEqual(config["sessions"]["max_retained_bytes"], 128*1024**2)
            self.assertEqual(config["sessions"]["max_retained_pages"], 262144)
            configured, _ = deployment.build_native_config(
                mm_config(library, native_session_retained_mb=128,
                          native_session_retained_pages=1048576), **arguments)
            self.assertEqual(configured["sessions"]["max_retained_pages"], 1048576)
            self.assertEqual(configured["sessions"]["max_retained_bytes"], 128*1024**2)
            pages_only, _ = deployment.build_native_config(
                mm_config(library, native_session_retained_pages=65536), **arguments)
            self.assertEqual(pages_only["sessions"]["max_retained_bytes"], 1024*1024**2)
            for invalid in (65535, 16777217):
                with self.assertRaisesRegex(ValueError, "native_session_retained_pages"):
                    deployment.build_native_config(
                        mm_config(library, native_session_retained_pages=invalid), **arguments)
            expanded, _ = deployment.build_native_config(
                mm_config(library, native_session_retained_mb=1024,
                          native_session_max_pages=524288,
                          native_session_retained_pages=8388608), **arguments)
            self.assertEqual(expanded["sessions"]["max_pages_per_session"], 524288)
            self.assertEqual(expanded["sessions"]["max_publication_pages"], 8388608)
            self.assertEqual(configured["sessions"]["max_pages_per_session"], 65536)
            self.assertEqual(configured["sessions"]["max_publication_pages"], 65536)
            for invalid in (0, 1048577, 524288):
                with self.assertRaisesRegex(ValueError, "native_session_max_pages"):
                    deployment.build_native_config(
                        mm_config(library, native_session_max_pages=invalid), **arguments)
            for invalid in (7, 4097):
                with self.assertRaisesRegex(ValueError, "native_session_retained_mb"):
                    deployment.build_native_config(
                        mm_config(library, native_session_retained_mb=invalid), **arguments)

    def test_domains_capacities_and_physical_device_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "library.so"
            library.touch()
            config, client = deployment.build_native_config(mm_config(library), directory=directory,
                name="mm", host="127.0.0.1", peers=["127.0.0.2", "127.0.0.1"], visible_devices=[3, 7])
            pools = {pool["name"]: pool for pool in config["pools"]}
            self.assertEqual(config["resources"], [])
            self.assertEqual(config["remote"]["bind"], config["endpoint"])
            self.assertEqual(config["remote"]["namespace"], config["namespace"])
            self.assertEqual(config["remote"]["preload_max_metadata_bytes"], 0)
            self.assertEqual(config["remote"]["staging_pool"], client["devices"]["cpu"]["tmp"])
            self.assertEqual(config["remote"]["allowed_peers"], ["127.0.0.1", "127.0.0.2"])
            self.assertEqual(client["model"], "actual-checkpoint")
            self.assertEqual(client["revision"], "checkpoint-revision")
            self.assertEqual(client["devices"]["cuda:0"]["tmp"], "gpu-3-tmp")
            self.assertEqual(pools["gpu-7-weight"]["storage"], {"medium": "device", "ordinal": 1})
            self.assertEqual(config["pool_domains"]["gpu-3-tmp"], "tmp")
            self.assertEqual(config["pool_domains"]["gpu-7-weight"], "weight")
            self.assertEqual(config["tmp"]["capacity_bytes"], 6 * 1024**2)
            self.assertEqual(config["weights"]["capacity_bytes"], 6 * 1024**2)
            self.assertTrue(all(pool["slots"] == 2 and pool["page_bytes"] == 1024**2 for pool in pools.values()))

    def test_missing_library_and_relative_ssd_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            arguments = dict(directory=directory, name="mm", host="127.0.0.1", peers=[], visible_devices=[])
            with self.assertRaisesRegex(RuntimeError, "library missing"):
                deployment.build_native_config(mm_config(Path(directory) / "absent.so"), **arguments)
            library = Path(directory) / "library.so"
            library.touch()
            with self.assertRaisesRegex(ValueError, "absolute"):
                deployment.build_native_config(mm_config(library, global_params_ssd_radio=0.5,
                    global_params_ssd_path="relative-ssd"), **arguments)

    def test_external_kv_config_with_sub_path_ttl_and_capacity(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "library.so"
            library.touch()
            root = Path(directory) / "3fs_mount"
            args = dict(directory=directory, name="mm", host="127.0.0.1", peers=[], visible_devices=[])
            config, _ = deployment.build_native_config(
                mm_config(
                    library,
                    global_params_external_kv=dict(
                        root_path=str(root),
                        sub_path="models/qwen3",
                        driver="three_fs",
                        ttl_secs=3600,
                        max_capacity_gb=10.0,
                        high_percent=85,
                        low_percent=70,
                        gc_interval_s=30,
                    ),
                ),
                **args,
            )
            ext = config["external_kv"]
            self.assertEqual(ext["root_path"], str(root))
            self.assertEqual(ext["sub_path"], "models/qwen3")
            self.assertEqual(ext["driver"], "three_fs")
            self.assertEqual(ext["ttl_secs"], 3600)
            self.assertEqual(ext["max_capacity_bytes"], 10 * 1024**3)
            self.assertEqual(ext["high_percent"], 85)
            self.assertEqual(ext["low_percent"], 70)
            self.assertEqual(ext["gc_interval_ms"], 30000)
            self.assertTrue((root / "models/qwen3").is_dir())

            # Omitting sub_path defaults to model namespace isolation.
            default_cfg, _ = deployment.build_native_config(
                mm_config(library, global_params_external_kv=dict(root_path=str(root))),
                **args,
            )
            self.assertEqual(default_cfg["external_kv"]["sub_path"], default_cfg["namespace"])

            for bad_sub in ("../escape", "/abs", ""):
                with self.assertRaisesRegex(ValueError, "sub_path"):
                    deployment.build_native_config(
                        mm_config(library, global_params_external_kv=dict(root_path=str(root), sub_path=bad_sub)),
                        **args,
                    )

            kvcache_lib = Path(directory) / "libomni_hf3fs_kvcache_c.so"
            kvcache_lib.touch()
            launcher_cfg = Path(directory) / "kvcache_launcher.toml"
            launcher_cfg.touch()
            direct_cfg, _ = deployment.build_native_config(
                mm_config(
                    library,
                    global_params_external_kv=dict(
                        root_path=str(root),
                        driver="three_fs_kvcache",
                        kvcache_library=str(kvcache_lib),
                        kvcache_launcher_config=str(launcher_cfg),
                        kvcache_table="ds_v41_kv",
                        storage_mode="segment",
                        segment_mb=128,
                        write_policy="on_decode_finish",
                        direct_device_passthrough=True,
                        passthrough_slab_mb=32,
                        passthrough_slab_count=4,
                        touch_on_read=False,
                        dedup_cache_entries=65536,
                    ),
                ),
                **args,
            )
            dext = direct_cfg["external_kv"]
            self.assertEqual(dext["driver"], "three_fs_kvcache")
            self.assertEqual(dext["write_policy"], "on_request_finish")
            self.assertEqual(dext["storage_mode"], "segment")
            self.assertEqual(dext["segment_bytes"], 128 * 1024**2)
            self.assertTrue(dext["direct_device_passthrough"])
            self.assertEqual(dext["passthrough_slab_bytes"], 32 * 1024**2)
            self.assertEqual(dext["passthrough_slab_count"], 4)
            self.assertEqual(dext["kvcache_table"], "ds_v41_kv")
            self.assertFalse(dext["touch_on_read"])
            self.assertEqual(dext["dedup_cache_entries"], 65536)

            with self.assertRaisesRegex(ValueError, "kvcache_library"):
                deployment.build_native_config(
                    mm_config(library, global_params_external_kv=dict(root_path=str(root), driver="three_fs_kvcache")),
                    **args,
                )


class NativeDeploymentHostTest(unittest.TestCase):
    def setUp(self):
        if not RUN_TCP:
            self.skipTest("explicit native library/daemon and --tcp required")
        self.environment = patch.dict(os.environ, {
            "OMNI_FLOW_V2_PEER_TOKEN": "deployment-test-peer-credential-000000000000000000",
            "CUDA_VISIBLE_DEVICES": "", "MC_FORCE_TCP": "1", "OMNI_FLOW_V2_TRANSFER_PROTOCOL": "tcp"})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.client_config = None

    def configure(self, previous):
        config, self.client_config = deployment.build_native_config(
            mm_config(TRANSFER_LIBRARY, native_session_retained_mb=8),
            directory=Path(previous["socket"]).parent, name="host-test",
            host=os.environ.get("OMNI_FLOW_V2_TEST_HOST", "127.0.0.1"), peers=[], visible_devices=[])
        previous.clear()
        previous.update(config)

    def test_default_control_frame_carries_large_request_and_rejects_oversize(self):
        import asyncio
        from omni_flow.utils.native_runtime.asyncio import call_native

        async def check(observer):
            async def exchange(**request):
                return json.loads(await call_native(observer.call_json_async,
                    harness.native.NativeCompletionPort, request=json.dumps(request)))

            limits = await exchange(method="transport_limits")
            self.assertEqual(limits["max_frame_bytes"], 32*1024**2)
            # Management queries use the general frame budget. Health/cancel
            # retain their separate, intentionally small reserved lane.
            result = await exchange(method="describe_models", parameter="absent",
                                    revision="x"*(24*1024**2))
            self.assertEqual(result, {"models": []})
            with self.assertRaisesRegex(ValueError, "native request frame bound"):
                await exchange(method="describe_models", parameter="absent",
                               revision="x"*(32*1024**2))
            self.assertEqual(await exchange(method="describe_models", parameter="absent",
                                            revision="next"), {"models": []})
            self.assertEqual((await exchange(method="health"))["tmp_used_bytes"], 0)

        with harness.fixture(configure=self.configure) as (observer, _):
            asyncio.run(check(observer))

    def test_named_cancel_retains_cleanup_id_until_real_grant_close(self):
        import torch
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        with harness.fixture(configure=self.configure) as (observer, _):
            self.assertEqual(harness.call(observer, "transport_limits")["max_frame_bytes"], 32*1024**2)
            manager = NativeDataFlowManager(config=self.client_config)
            request = manager.begin_request("request", "session")
            tensor = manager.create_output("output", "request", (8,), torch.int32, "cpu", session_id="session")
            tensor.fill_(17)
            self.assertEqual(harness.call(observer, "health")["tmp_used_bytes"], 1024**2)
            manager.cancel_resource_waiters("request", "session")
            self.assertEqual(manager._native_client.cleanup_request_id("request", "session"), request)
            with self.assertRaises(RuntimeError):
                manager.resolve_request("request", "session")
            with self.assertRaises(RuntimeError):
                manager.create_output("late", "request", (1,), torch.int32, "cpu", session_id="session")
            with self.assertRaisesRegex(RuntimeError, "live views"):
                manager.release_tmp_cache("request", "session")
            del tensor
            gc.collect()
            manager.release_tmp_cache("request", "session")
            manager.finish_request("request", "session", cancel=True)
            self.assertIsNone(manager._native_client.cleanup_request_id("request", "session"))
            manager.release_tmp_cache("request", "session")  # idempotent cleanup, never admission
            self.assertEqual(harness.call(observer, "health")["tmp_used_bytes"], 0)
            manager.stop()

    def test_owner_eof_cancels_unexposed_native_producer_and_reclaims_capacity(self):
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        with harness.fixture(configure=self.configure) as (observer, _):
            manager = NativeDataFlowManager(config=self.client_config)
            request = manager.begin_request("abandoned")
            operation = manager._native_client.next_id()
            harness.call(manager._native_client, "tmp", request=dict(operation="submit_tensor",
                owner=harness.owner(manager._native_client), request=request, operation_id=operation,
                pool="cpu-tmp", names=["not-imported"], specs=[dict(dtype="i32", shape=[8], offset=0)]))
            self.assertEqual(harness.call(observer, "health")["tmp_used_bytes"], 1024**2)
            manager._native_client.close()
            deadline = time.monotonic() + 10
            while harness.call(observer, "health")["tmp_used_bytes"]:
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.001)
            self.assertEqual(harness.call(observer, "health")["transfer_quarantined_bytes"], 0)

    def test_liveness_rpc_returns_lightweight_healthy_state(self):
        with harness.fixture(configure=self.configure) as (observer, _):
            live = harness.call(observer, "liveness")
            self.assertTrue(live["healthy"])
            self.assertTrue(live["ready"])
            self.assertIn(live["state"], ("idle", "busy"))
            self.assertEqual(live["inflight_transfers"], 0)


class NativeMemoryManagerActorPingTest(unittest.TestCase):
    def test_native_mm_actor_ping_detects_hang_and_uses_ttl_cache(self):
        from unittest import mock
        from omni_flow.data_flow.deployment import NativeMemoryManagerActor

        # Verify NativeMemoryManagerActor.ping() caches healthy liveness and catches hangs.
        actor = NativeMemoryManagerActor.__new__(NativeMemoryManagerActor)
        actor._proc = mock.MagicMock()
        actor._proc.poll.return_value = None
        actor._client_config = {"socket": "/tmp/fake-mm-ping.sock"}
        actor._ready_observed = False
        actor._last_ping_ok_ts = 0.0
        actor._ping_cache_ttl_s = 2.0

        with mock.patch("omni_flow.deploy.launch.node_agent.probe_mm_socket_liveness") as probe:
            # Before ready: fast process check only, no socket probe.
            self.assertTrue(actor.ping())
            probe.assert_not_called()

            # After ready: probes socket and caches success for TTL.
            actor._ready_observed = True
            probe.return_value = (True, "idle")
            self.assertTrue(actor.ping())
            self.assertTrue(actor.ping())
            self.assertEqual(probe.call_count, 1)

            # After TTL expires and socket hangs -> returns False (no false cache).
            actor._last_ping_ok_ts = 0.0
            probe.return_value = (False, "mm health RPC timed out")
            self.assertFalse(actor.ping())
            self.assertFalse(actor.ping())
            self.assertEqual(probe.call_count, 3)

            # Dead subprocess still raises RuntimeError.
            actor._proc.poll.return_value = -9
            with self.assertRaises(RuntimeError):
                actor.ping()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--daemon", type=Path)
    parser.add_argument("--transfer-library", type=Path)
    parser.add_argument("--tcp", action="store_true")
    args = parser.parse_args()
    if args.tcp:
        if not all((args.library, args.daemon, args.transfer_library)):
            parser.error("--tcp requires --library, --daemon and --transfer-library")
        harness.native = harness.load_extension(args.library.resolve(strict=True))
        harness.daemon_binary = args.daemon.resolve(strict=True)
        TRANSFER_LIBRARY = args.transfer_library.resolve(strict=True)
        RUN_TCP = True
    unittest.main(argv=[__file__], verbosity=2)
