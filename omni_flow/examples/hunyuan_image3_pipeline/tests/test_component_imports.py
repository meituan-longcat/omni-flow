"""Independent request callbacks must not enter a package import cycle."""
import subprocess
import sys


def test_cold_parallel_processor_and_tokenizer_imports():
    script = r'''
import concurrent.futures
import importlib
import sys
import threading
package = "omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf"
names = ["tokenization_hunyuan_image_3", "image_processor"] * 4
barrier = threading.Barrier(len(names))
def load(name):
    barrier.wait(timeout=20)
    return importlib.import_module(package + "." + name)
with concurrent.futures.ThreadPoolExecutor(len(names)) as pool:
    modules = list(pool.map(load, names))
assert all(module is not None for module in modules)
assert package + ".modeling_hunyuan_image_3" not in sys.modules
assert package + ".autoencoder_kl_3d" not in sys.modules
'''
    result = subprocess.run([sys.executable, "-c", script], text=True,
                            capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
