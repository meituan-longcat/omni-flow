import json
from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_start_script_uses_ci_owned_runtime_and_redis_contract():
    source = (ROOT / "start.sh").read_text(encoding="utf-8")

    # An explicit runtime directory remains authoritative. Otherwise the CI
    # harness's run-owned shm directory also owns tmp/model adapter files.
    assert (
        ': "${OMNI_FLOW_RUNTIME_DIR:=${OMNI_FLOW_SHM_PREFIX:-/dev/shm/'
        'omni-flow-$(id -u)}}"'
    ) in source
    assert 'export TMPDIR="${RAY_TMPDIR}/personaplex-tmp"' in source
    assert 'export TMPDIR="${OMNI_FLOW_RUNTIME_DIR}/tmp"' in source

    # The harness supplies a dynamically owned Redis endpoint; never silently
    # reconnect this example to another user's conventional ports.
    assert '--redis-host "${REDIS_HOST:-127.0.0.1}"' in source
    assert '--redis-port "${REDIS_PORT:-6379}"' in source


def test_runtime_hf_adapter_config_is_checked_in_and_valid():
    config = json.loads((ROOT / "model_config.json").read_text(encoding="utf-8"))

    assert config["architectures"] == ["LlamaForCausalLM"]
    assert config["model_type"] == "llama"
    assert config["hidden_size"] == 4096
