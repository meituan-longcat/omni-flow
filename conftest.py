"""
项目级 pytest 配置（根目录，对所有测试生效）。

serial mark：
  标记持有多线程资源（如 RealFlowRunner）的测试类，确保它们在所有其他测试完成后
  才开始运行，避免跨类的线程状态污染导致的 flaky。

  用法：在测试类上加 @pytest.mark.serial，无需其他配置。
"""

import pytest


def pytest_configure(config):
    """注册自定义 mark，避免 PytestUnknownMarkWarning。"""
    config.addinivalue_line(
        "markers",
        "serial: mark test class to run after all other tests (avoids multi-thread state pollution)",
    )


def pytest_collection_modifyitems(items):
    """将 @pytest.mark.serial 的测试移到最后，确保它们在其他测试完成后串行运行。"""
    serial_items = [item for item in items if item.get_closest_marker("serial")]
    non_serial_items = [item for item in items if not item.get_closest_marker("serial")]
    items[:] = non_serial_items + serial_items
