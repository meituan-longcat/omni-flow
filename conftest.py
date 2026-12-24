"""
项目级 pytest 配置（根目录，对所有测试生效）。

serial mark：
  标记持有多线程资源（如 RealFlowRunner）的测试类，确保它们在所有其他测试完成后
  才开始运行，避免跨类的线程状态污染导致的 flaky。

  用法：在测试类上加 @pytest.mark.serial，无需其他配置。
"""

from pathlib import Path
import os

import pytest

from omni_flow.compute_flow.llm.backends.sglang.runtime import prepend_import_path


# Test collection imports model modules in an order that is intentionally not
# coupled to role startup.  Select the repository's patched SGLang before any
# test can import a system installation; this mirrors production bootstrap and
# prevents one pytest process from mixing two incompatible runtimes.
# Frozen validation trees may symlink unchanged files to an older snapshot.
# Resolve the explicitly selected logical source root, not this backing file.
_REPOSITORY_ROOT = Path(os.environ.get("OMNI_FLOW_SOURCE_DIR", Path(__file__).absolute().parent))
_BUNDLED_SGLANG = _REPOSITORY_ROOT / "sglang" / "python"
if not (_BUNDLED_SGLANG / "sglang").is_dir():
    raise RuntimeError(f"bundled SGLang test runtime is missing: {_BUNDLED_SGLANG}")
prepend_import_path(str(_REPOSITORY_ROOT))
prepend_import_path(str(_BUNDLED_SGLANG))


def pytest_configure(config):
    """注册自定义 mark，避免 PytestUnknownMarkWarning。"""
    config.addinivalue_line(
        "markers",
        "serial: mark test class to run after all other tests (avoids multi-thread state pollution)",
    )
    config.addinivalue_line(
        "markers",
        "redis_integration: opt-in tests requiring OMNI_FLOW_TEST_REDIS_URL",
    )


def pytest_collection_modifyitems(items):
    """将 @pytest.mark.serial 的测试移到最后，确保它们在其他测试完成后串行运行。"""
    serial_items = [item for item in items if item.get_closest_marker("serial")]
    non_serial_items = [item for item in items if not item.get_closest_marker("serial")]
    items[:] = non_serial_items + serial_items

# Archived backend snapshots are not supported test suites.
collect_ignore = ["_disabled"]
