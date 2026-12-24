"""Test a just-built extension explicitly, without replacing a running install.

Usage: python test_native_kernels.py /absolute/path/libomni_flow_data_flow_v2_native.so
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import sys
import unittest
import test_native_client as harness

native = harness.native


class NativeKernelsTest(unittest.TestCase):
    def test_compute_imports_v2_without_legacy_bridge(self):
        path = Path(__file__).resolve().parents[3] / "data_flow/client/sequence/identity.py"
        spec = importlib.util.spec_from_file_location("compute_page_ids", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.gen_page_ids([1,2,3], 2), native.derive_page_ids([1,2,3], 2))
        self.assertEqual(module.gen_page_ids((1,2,3), 2), module.gen_page_ids([1,2,3], 2))
        self.assertEqual(module.gen_page_id(None, [1,2]), native.derive_page_ids([1,2], 2)[0])
        self.assertNotIn("omni_flow_data_flow_rust", sys.modules)
    def test_allocation_contract_is_native_v2(self):
        self.assertEqual(native.plan_contiguous_pages([1,2],4,None,True),([1],2,2))
        self.assertEqual(native.plan_contiguous_pages([1],3,2,False),([1],2,1))
        self.assertEqual(native.bind_allocation(1,True,1,[7,8],[9]),([7],8,[9]))
        for args in [([1],1,2,True),([1,2],1,None,False),([],1,None,True)]:
            with self.assertRaises(ValueError):
                native.plan_contiguous_pages(*args)
        for args in [(1,True,1,[7],[9]),(1,True,1,[7,8],[]),(1,True,1,[7,8],[7]),
                     (1,True,1,[7,7],[8]),(0,False,2,[],[9,9])]:
            with self.assertRaises(ValueError):
                native.bind_allocation(*args)
    def test_binary_identity(self):
        self.assertEqual(native.derive_page_ids([-(1 << 127), -1, 0, (1 << 127) - 1, 15, 22], 2),
                         [17012247924398529526, 7068968295970819821, 10713408165512115119])
        self.assertEqual(native.derive_page_ids([1, 2, 3], 2, 0),
                         [10287056804752401172, 10728117068832241661])
        self.assertEqual(native.derive_page_ids([], 64), [])

    def test_invalid_arguments(self):
        with self.assertRaisesRegex(ValueError, "page_size must be positive"):
            native.derive_page_ids([], 0)
        for rows, size, previous in [([1 << 127], 1, None), ([-(1 << 127) - 1], 1, None),
                                     ([], -1, None), ([], 1, -1), ([], 1, 1 << 64)]:
            with self.subTest(rows=rows, size=size, previous=previous):
                with self.assertRaises(OverflowError):
                    native.derive_page_ids(rows, size, previous)

    def test_concurrent_calls_and_boundary_continuation(self):
        def run(seed):
            rows = [seed + i for i in range(16_384)]
            full = native.derive_page_ids(rows, 64)
            self.assertEqual(native.derive_page_ids(rows[128:], 64, full[1]), full[2:])
            return full
        expected = [run(seed) for seed in range(64)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(list(pool.map(run, range(64))), expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    library = args.library.resolve(strict=True)
    spec = importlib.util.spec_from_file_location("omni_flow_data_flow_v2_native", library)
    if spec is None or spec.loader is None:
        parser.error("library must be a Python native extension")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    sys.modules["omni_flow_data_flow_v2_native"] = native
    print(f"Testing native extension: {library}", flush=True)
    unittest.main(argv=[__file__], verbosity=2)
