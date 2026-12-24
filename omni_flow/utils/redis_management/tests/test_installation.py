"""Static Redis provisioning contracts; do not install packages."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]

def test_local_redis_defaults_are_not_network_exposed():
    source = (ROOT / "omni_flow/utils/redis_management/start_standalone.sh").read_text()
    assert 'REDIS_BIND="${REDIS_BIND:-127.0.0.1}"' in source
    assert "bind ${REDIS_BIND}" in source
    assert "protected-mode yes" in source
    assert "bind 0.0.0.0" not in source
