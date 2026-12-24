"""Every shipped application service declares its admission budget."""
from pathlib import Path

import pytest
import yaml


EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
CONFIGS = sorted(path for path in EXAMPLES.rglob("config*.yaml")
                 if not {"runs", "runtime"}.intersection(path.relative_to(EXAMPLES).parts))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: str(path.relative_to(EXAMPLES)))
def test_example_services_have_running_limits_without_capacity_timeouts(path):
    config = yaml.safe_load(path.read_text())
    for name, service in config.items():
        if name in {"timeline", "backpressure"}:
            continue
        limit = service["max_running_requests"]
        assert limit == "auto" or (isinstance(limit, int) and limit > 0) or (
            isinstance(limit, str) and limit.startswith("${")
        ), (path, name)
        backend = service.get("backend_params", {})
        assert "kv_allocation_timeout" not in backend
        assert "kv_pages_ready_timeout" not in backend
        assert backend.get("watchdog_timeout") != 9999999
