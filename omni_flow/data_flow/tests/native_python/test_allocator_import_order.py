"""Exercise late native allocator loading against real PyZMQ C++ lifetimes.

Set OMNI_FLOW_NATIVE_LIBRARY to the freshly built client extension. Each
subprocess must exit normally without relying on a process-wide LD_PRELOAD.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROBE = r"""
import importlib.util
import sys

def native():
    spec = importlib.util.spec_from_file_location('omni_flow_data_flow_v2_native', sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[spec.name] = module

order = sys.argv[2]
if order == 'native-first':
    native()
import zmq
existing = None
if order == 'existing-context':
    existing = zmq.Context()
    socket = existing.socket(zmq.DEALER)
if order != 'native-first':
    native()
context = zmq.Context()
first = context.socket(zmq.DEALER)
second = context.socket(zmq.DEALER)
first.bind('inproc://allocator-lifetime')
second.connect('inproc://allocator-lifetime')
second.send(b'owned foreign allocation')
assert first.poll(5000)
assert first.recv() == b'owned foreign allocation'
first.close(linger=0)
second.close(linger=0)
context.term()
if existing is not None:
    socket.close(linger=0)
    existing.term()
print('allocator-lifetime-ok', flush=True)
"""


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux ELF allocator binding")
class AllocatorImportOrderTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("RUSTC"), "explicit Rust compiler required")
    def test_pure_rust_cdylib_retains_cpp_owner_under_as_needed(self):
        allocator = Path(__file__).resolve().parents[3] / "utils/native_runtime/src/allocator.rs"
        self.assertTrue(allocator.is_file(), allocator)
        with tempfile.TemporaryDirectory(prefix="allocator-cdylib-") as directory:
            root = Path(directory)
            source, library = root / "probe.rs", root / "liballocator_probe.so"
            source.write_text(
                '#[path=' + json.dumps(str(allocator), ensure_ascii=False) + '] mod allocator;\n'
                '#[no_mangle] pub extern "C" fn allocate() -> *mut u8 { Box::into_raw(Box::new(17u8)) }\n'
                '#[no_mangle] pub unsafe extern "C" fn release(p:*mut u8) { drop(Box::from_raw(p)); }\n'
            )
            result = subprocess.run(
                [os.environ["RUSTC"], "--edition=2021", "--crate-type=cdylib",
                 "--crate-name=allocator_probe", "-C", "opt-level=3", "-C", "lto=thin",
                 "-C", "codegen-units=1", "-l", "dylib=stdc++", "-l", "dylib=tcmalloc_minimal",
                 str(source), "-o", str(library)],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            env = dict(os.environ)
            env.pop("LD_PRELOAD", None)
            result = subprocess.run(
                [sys.executable, "-c", r'''
import ctypes, sys
lib = ctypes.CDLL(sys.argv[1])
lib.allocate.restype = ctypes.c_void_p
lib.release.argtypes = [ctypes.c_void_p]
ptr = lib.allocate()
assert ctypes.c_ubyte.from_address(ptr).value == 17
import zmq
context = zmq.Context()
socket = context.socket(zmq.DEALER)
socket.close(linger=0)
context.term()
lib.release(ptr)
print('pure-rust-lifetime-ok')
''', str(library)],
                env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("pure-rust-lifetime-ok", result.stdout)

    @unittest.skipUnless(os.environ.get("OMNI_FLOW_NATIVE_LIBRARY"), "explicit native build required")
    def test_cpp_allocations_survive_each_native_import_order(self):
        library = Path(os.environ["OMNI_FLOW_NATIVE_LIBRARY"]).resolve(strict=True)
        env = dict(os.environ)
        env.pop("LD_PRELOAD", None)
        for order in ("native-first", "zmq-first", "existing-context"):
            with self.subTest(order=order):
                result = subprocess.run(
                    [sys.executable, "-c", PROBE, str(library), order],
                    env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stdout)
                self.assertIn("allocator-lifetime-ok", result.stdout)


if __name__ == "__main__":
    unittest.main()
