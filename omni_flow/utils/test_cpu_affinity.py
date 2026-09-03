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

    @mock.patch.dict(os.environ, {}, clear=True)
    def test_unset_environment_is_noop(self):
        self.assertIsNone(apply_cpu_affinity_from_env())


if __name__ == "__main__":
    unittest.main()
