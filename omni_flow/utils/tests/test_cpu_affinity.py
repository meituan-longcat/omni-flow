import os
import unittest
from unittest import mock

from omni_flow.utils.cpu_affinity import (
    CpuConsumer,
    PhysicalCore,
    apply_cpu_affinity,
    apply_cpu_affinity_from_env,
    format_cpu_list,
    parse_cpu_list,
    plan_cpu_affinities,
    discover_gpu_numa_nodes,
)


class TestCpuAffinity(unittest.TestCase):
    def test_parse_and_format_cpu_list(self):
        cpus = parse_cpu_list("4-6,8,100-102")
        self.assertEqual(cpus, {4, 5, 6, 8, 100, 101, 102})
        self.assertEqual(format_cpu_list(cpus), "4-6,8,100-102")

    def test_parse_rejects_invalid_values(self):
        for spec in ("", "1,,2", "4-2", "-1", "a", "1-2-3"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                parse_cpu_list(spec)

    @mock.patch("omni_flow.utils.cpu_affinity._read_text")
    @mock.patch("omni_flow.utils.cpu_affinity.subprocess.run")
    def test_gpu_numa_uses_gpu_index_and_pci_bus_not_device_minor(self, run, read_text):
        run.return_value.stdout = "0, 00000000:3A:00.0\n1, 00000000:4B:00.0\n"
        read_text.side_effect = ["0", "1"]
        self.assertEqual(discover_gpu_numa_nodes([0, 1]), {0: 0, 1: 1})
        paths = [call.args[0] for call in read_text.call_args_list]
        self.assertEqual(paths[0].parent.name, "0000:3a:00.0")
        self.assertEqual(paths[1].parent.name, "0000:4b:00.0")

    @mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "4,5"}, clear=False)
    @mock.patch("omni_flow.utils.cpu_affinity._read_text")
    @mock.patch("omni_flow.utils.cpu_affinity.subprocess.run")
    def test_gpu_numa_ignores_cuda_visible_devices_and_preserves_pci_domain(self, run, read_text):
        run.return_value.stdout = "4, 00010000:3A:00.0\n"
        read_text.return_value = "1"
        self.assertEqual(discover_gpu_numa_nodes([4]), {4: 1})
        self.assertNotIn("CUDA_VISIBLE_DEVICES", run.call_args.kwargs["env"])
        self.assertEqual(read_text.call_args.args[0].parent.name, "10000:3a:00.0")

    def test_idle_core_reclaim_preserves_priority_consumer_numa_locality(self):
        cores = [PhysicalCore(0, i, 0 if i < 4 else 1, (i,)) for i in range(6)]
        consumers = [
            CpuConsumer("mm", 1, (0,), priority=1, require_local_gpu_cores=False),
            CpuConsumer("gpu0", 1, (0,), require_local_gpu_cores=True),
            CpuConsumer("gpu1", 1, (1,), require_local_gpu_cores=True),
        ]
        plan = plan_cpu_affinities(cores, consumers, {0: 0, 1: 1}, reserve_cores=0)
        self.assertTrue(parse_cpu_list(plan["mm"]) <= {0, 1, 2, 3})
        self.assertTrue(parse_cpu_list(plan["gpu0"]) <= {0, 1, 2, 3})
        self.assertTrue(parse_cpu_list(plan["gpu1"]) <= {4, 5})

    def test_zero_weight_gpu_consumer_is_skipped_cleanly(self):
        cores = [PhysicalCore(0, i, 0, (i,)) for i in range(4)]
        consumers = [
            CpuConsumer("active", 1, (0,), require_local_gpu_cores=True),
            CpuConsumer("inactive", 0, (0,), require_local_gpu_cores=True),
        ]
        plan = plan_cpu_affinities(cores, consumers, {0: 0}, reserve_cores=0)
        self.assertEqual(parse_cpu_list(plan["active"]), {0, 1, 2, 3})
        self.assertEqual(plan["inactive"], "")

    @mock.patch("omni_flow.utils.cpu_affinity.os.listdir", return_value=["123"])
    @mock.patch("omni_flow.utils.cpu_affinity.os.sched_setaffinity")
    @mock.patch("omni_flow.utils.cpu_affinity.os.sched_getaffinity")
    def test_apply_can_expand_ray_narrowed_mask(self, get_affinity, set_affinity, _listdir):
        get_affinity.side_effect = [{4, 100}, {4, 5, 6, 100, 101, 102}]
        result = apply_cpu_affinity("4-6,100-102", component="test")
        set_affinity.assert_called_once_with(123, {4, 5, 6, 100, 101, 102})
        self.assertEqual(result, {4, 5, 6, 100, 101, 102})

    @mock.patch("omni_flow.utils.cpu_affinity.os.listdir", return_value=["123"])
    @mock.patch("omni_flow.utils.cpu_affinity.os.sched_setaffinity")
    @mock.patch("omni_flow.utils.cpu_affinity.os.sched_getaffinity")
    def test_apply_non_strict_accepts_kernel_clamped_mask(self, get_affinity, set_affinity, _listdir):
        get_affinity.side_effect = [{4, 100}, {4, 100}]
        result = apply_cpu_affinity("4-6,100-102", component="test", strict=False)
        set_affinity.assert_called_once_with(123, {4, 5, 6, 100, 101, 102})
        self.assertEqual(result, {4, 100})

    @mock.patch("omni_flow.utils.cpu_affinity.os.listdir", return_value=["123"])
    @mock.patch("omni_flow.utils.cpu_affinity.os.sched_setaffinity")
    @mock.patch("omni_flow.utils.cpu_affinity.os.sched_getaffinity")
    def test_apply_strict_rejects_kernel_clamped_mask(self, get_affinity, _set_affinity, _listdir):
        get_affinity.side_effect = [{4, 100}, {4, 100}]
        with self.assertRaisesRegex(RuntimeError, "clamped by the kernel/cgroup"):
            apply_cpu_affinity("4-6,100-102", component="test")

    def test_plan_preserves_default_ratio_and_smt_siblings(self):
        cores = [
            PhysicalCore(0, i, 0, (i, i + 18))
            for i in range(18)
        ]
        plan = plan_cpu_affinities(
            cores,
            [
                CpuConsumer("llm", 8, (0,)),
                CpuConsumer("mm", 5, (0,)),
                CpuConsumer("entry", 2),
            ],
            {0: 0},
            reserve_cores=3,
        )
        self.assertEqual(len(parse_cpu_list(plan["llm"])), 16)
        self.assertEqual(len(parse_cpu_list(plan["mm"])), 10)
        self.assertEqual(len(parse_cpu_list(plan["entry"])), 4)
        for affinity in plan.values():
            cpus = parse_cpu_list(affinity)
            for cpu in list(cpus):
                sibling = cpu + 18 if cpu < 18 else cpu - 18
                self.assertIn(sibling, cpus)

    def test_plan_prefers_gpu_local_numa_and_is_disjoint(self):
        cores = [
            PhysicalCore(0, i, 0 if i < 4 else 1, (i,))
            for i in range(8)
        ]
        plan = plan_cpu_affinities(
            cores,
            [CpuConsumer("gpu0", 1, (0,)), CpuConsumer("gpu1", 1, (1,))],
            {0: 0, 1: 1},
            reserve_cores=0,
        )
        gpu0 = parse_cpu_list(plan["gpu0"])
        gpu1 = parse_cpu_list(plan["gpu1"])
        self.assertEqual(gpu0, {0, 1, 2, 3})
        self.assertEqual(gpu1, {4, 5, 6, 7})
        self.assertFalse(gpu0 & gpu1)

    def test_mm_spreads_across_each_gpu_numa_before_gpu_roles(self):
        cores = [PhysicalCore(0, i, 0 if i < 4 else 1, (i,))
                 for i in range(8)]
        plan = plan_cpu_affinities(
            cores,
            [CpuConsumer("role0", 2, (0,)),
             CpuConsumer("role1", 2, (1,)),
             CpuConsumer("mm", 4, (0, 1), priority=1)],
            {0: 0, 1: 1}, reserve_cores=0,
        )
        mm = parse_cpu_list(plan["mm"])
        self.assertEqual(len(mm & set(range(4))), 2)
        self.assertEqual(len(mm & set(range(4, 8))), 2)
        self.assertFalse(parse_cpu_list(plan["role0"]) & mm)
        self.assertFalse(parse_cpu_list(plan["role1"]) & mm)

    def test_mm_reserves_at_least_one_core_for_each_gpu(self):
        cores = [PhysicalCore(0, i, 0 if i < 6 else 1, (i,))
                 for i in range(8)]
        mm = CpuConsumer("mm", 1, (0, 1, 2, 3), priority=1)
        with self.assertRaisesRegex(RuntimeError, "GPU NUMA node"):
            plan_cpu_affinities(cores[:3], [mm], {0: 0, 1: 0, 2: 0, 3: 1},
                                reserve_cores=0)
        plan = plan_cpu_affinities(cores, [mm],
                                   {0: 0, 1: 0, 2: 0, 3: 1}, reserve_cores=4)
        selected = parse_cpu_list(plan["mm"])
        self.assertEqual(len(selected & set(range(6))), 3)
        self.assertEqual(len(selected & set(range(6, 8))), 1)

    def test_multi_gpu_role_covers_each_gpu_numa(self):
        cores = [PhysicalCore(0, i, 0 if i < 4 else 1, (i,))
                 for i in range(8)]
        role = CpuConsumer("tp", 1, (0, 1), require_local_gpu_cores=True)
        plan = plan_cpu_affinities(cores, [role], {0: 0, 1: 1}, reserve_cores=6)
        selected = parse_cpu_list(plan["tp"])
        self.assertEqual(len(selected & set(range(4))), 1)
        self.assertEqual(len(selected & set(range(4, 8))), 1)
        with self.assertRaisesRegex(RuntimeError, "GPU NUMA node"):
            plan_cpu_affinities(cores, [role], {0: 0, 1: 1}, reserve_cores=7)
        with self.assertRaisesRegex(RuntimeError, "no NUMA topology"):
            plan_cpu_affinities(cores, [role], {0: 0}, reserve_cores=6)

    def test_missing_gpu_topology_uses_only_available_numa_node(self):
        cores = [PhysicalCore(0, i, 0, (i,)) for i in range(8)]
        plan = plan_cpu_affinities(
            cores,
            [CpuConsumer("tp", 1, (0, 1), require_local_gpu_cores=True)],
            {}, reserve_cores=2,
        )
        self.assertEqual(len(parse_cpu_list(plan["tp"])), 6)

    def test_remote_fallback_preserves_available_local_cores_and_cpuset(self):
        cores = [PhysicalCore(1, i, 1, (60 + i, 172 + i)) for i in range(8)]
        consumers = [CpuConsumer('worker', 4, (0, 1), require_local_gpu_cores=True),
                     CpuConsumer('mm', 2, (0, 1), priority=1,
                                 require_local_gpu_cores=True)]
        with self.assertRaisesRegex(RuntimeError, 'GPU NUMA node 0'):
            plan_cpu_affinities(cores, consumers, {0: 0, 1: 1}, reserve_cores=2)
        plan = plan_cpu_affinities(
            cores, consumers, {0: 0, 1: 1}, reserve_cores=2,
            reuse_factor=2, allow_remote_gpu_cores=True,
        )
        masks = [parse_cpu_list(value) for value in plan.values()]
        allowed = {cpu for core in cores for cpu in core.logical_cpus}
        self.assertTrue(all(mask and mask <= allowed for mask in masks))
        self.assertEqual(len(set.union(*masks)), 12)
        self.assertTrue(all(cpu + 112 in mask for mask in masks for cpu in mask if cpu < 112))

    def test_quota_rounding_preserves_per_gpu_minima_when_budget_allows(self):
        cores = [PhysicalCore(0, i, 0, (i,)) for i in range(10)]
        consumers = [
            CpuConsumer("role", 4, (0, 1, 2, 3), require_local_gpu_cores=True),
            CpuConsumer("mm", 2, (0, 1, 2, 3), priority=1,
                        require_local_gpu_cores=True),
            CpuConsumer("entry", 2),
        ]
        plan = plan_cpu_affinities(cores, consumers,
                                   {i: 0 for i in range(4)}, reserve_cores=0)
        self.assertGreaterEqual(len(parse_cpu_list(plan["role"])), 4)
        self.assertGreaterEqual(len(parse_cpu_list(plan["mm"])), 4)
        self.assertGreaterEqual(len(parse_cpu_list(plan["entry"])), 1)

    def test_shortage_reuses_fewest_cores_and_spare_goes_to_smallest(self):
        cores = [PhysicalCore(0, i, 0, (i,)) for i in range(3)]
        consumers = [CpuConsumer(str(i), 1, (0,)) for i in range(4)]
        plan = plan_cpu_affinities(cores, consumers, {0: 0}, reserve_cores=0)
        masks = [parse_cpu_list(plan[str(i)]) for i in range(4)]
        self.assertEqual([len(mask) for mask in masks], [1] * 4)
        self.assertEqual(len(set.union(*masks)), 3)
        self.assertEqual(sum(map(len, masks)), 4)

    def test_reuse_factor_respects_numa_and_reserved_cores(self):
        cores = [PhysicalCore(0, i, 0 if i < 4 else 1, (i,))
                 for i in range(8)]
        consumers = [CpuConsumer('gpu0', 1, (0,), require_local_gpu_cores=True),
                     CpuConsumer('gpu1', 1, (1,), require_local_gpu_cores=True),
                     CpuConsumer('entry', 1)]
        plan = plan_cpu_affinities(cores, consumers, {0: 0, 1: 1},
                                   reserve_cores=2, reuse_factor=2)
        masks = {key: parse_cpu_list(value) for key, value in plan.items()}
        self.assertTrue(masks['gpu0'] <= set(range(4)))
        self.assertTrue(masks['gpu1'] <= set(range(4, 8)))
        self.assertEqual(len(set.union(*masks.values())), 6)
        self.assertLessEqual(max(sum(cpu in mask for mask in masks.values())
                                 for cpu in range(8)), 2)

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_unset_environment_is_noop(self):
        self.assertIsNone(apply_cpu_affinity_from_env())


class TestRemoteGpuCoreBudget(unittest.TestCase):
    def test_remote_fallback_preserves_distinct_per_gpu_minimum(self):
        for priority, require_local in ((0, True), (1, False)):
            for reuse in (1, 2):
                for count, reserve in ((1, 0), (8, 7)):
                    for topology in ({0: 0, 1: 1}, {0: 0, 1: 0}, {}):
                        with self.subTest(priority=priority, reuse=reuse,
                                          count=count, reserve=reserve, topology=topology):
                            cores = [PhysicalCore(0, i, 0, (i, i + 112))
                                     for i in range(count)]
                            consumer = CpuConsumer('tp', 1, (0, 1), priority=priority,
                                                   require_local_gpu_cores=require_local)
                            with self.assertRaisesRegex(RuntimeError, 'distinct physical CPU cores'):
                                plan_cpu_affinities(cores, [consumer], topology,
                                    reserve_cores=reserve, reuse_factor=reuse,
                                    allow_remote_gpu_cores=True)

    def test_remote_fallback_keeps_cross_consumer_shortage_sharing(self):
        cores = [PhysicalCore(0, i, 0, (i, i + 112)) for i in range(2)]
        consumers = [CpuConsumer(str(i), 1, (i % 2,), require_local_gpu_cores=True)
                     for i in range(3)]
        plan = plan_cpu_affinities(cores, consumers, {0: 0, 1: 1},
                                   reserve_cores=0, allow_remote_gpu_cores=True)
        masks = [parse_cpu_list(plan[str(i)]) for i in range(3)]
        self.assertEqual([len(mask) for mask in masks], [2, 2, 2])
        self.assertEqual(len(set.union(*masks)), 4)

    def test_remote_fallback_real_cpuset_retains_budget_smt_reserve_and_mm_priority(self):
        cores = [PhysicalCore(0, i, 0, (i, i + 112)) for i in range(14, 35)]
        consumers = [CpuConsumer('worker', 8, (0, 1), require_local_gpu_cores=True),
                     CpuConsumer('entry', 1),
                     CpuConsumer('mm', 4, (0, 1), priority=1, require_local_gpu_cores=True)]
        plan = plan_cpu_affinities(cores, consumers, {0: 0, 1: 1},
                                   reserve_cores=4, reuse_factor=2,
                                   allow_remote_gpu_cores=True)
        masks = {name: parse_cpu_list(mask) for name, mask in plan.items()}
        allowed = {cpu for core in cores for cpu in core.logical_cpus}
        self.assertTrue(all(mask <= allowed for mask in masks.values()))
        self.assertEqual(len(set.union(*masks.values())), 34)
        self.assertTrue({14, 126} <= masks['mm'])
        for name, mask in masks.items():
            self.assertTrue(all(cpu + 112 in mask for cpu in mask if cpu < 112))
            self.assertGreaterEqual(len(mask) // 2, 2 if name != 'entry' else 1)
        self.assertLessEqual(max(sum(cpu in mask for mask in masks.values())
                                 for cpu in allowed), 2)


if __name__ == "__main__":
    unittest.main()
