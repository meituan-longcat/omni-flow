from __future__ import annotations

import os
import subprocess
import sys


def test_fish_config_registration_is_explicit_and_idempotent():
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from omni_flow.examples.fish_speech_s2_pro.compat import (
        register_fish_speech_hf_configs,
    )

    register_fish_speech_hf_configs()
    register_fish_speech_hf_configs()

    assert CONFIG_MAPPING["fish_qwen3"].__name__ == "FishQwen3Config"
    assert CONFIG_MAPPING["fish_qwen3_omni"].__name__ == "FishQwen3OmniConfig"


def test_spawn_sitecustomize_registers_fish_before_auto_config(
    monkeypatch, tmp_path
):
    from omni_flow.examples.fish_speech_s2_pro.compat import (
        configure_fish_speech_spawn_compat,
    )

    # Record the original value so pytest restores it even though the helper
    # mutates os.environ directly.
    monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    directory = configure_fish_speech_spawn_compat()
    env = dict(os.environ)
    # Match the scheduler spawn environment: only the sitecustomize directory
    # is guaranteed to be present, and cwd is unrelated to the repository.
    env["PYTHONPATH"] = directory
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from transformers.models.auto.configuration_auto import "
                "CONFIG_MAPPING; "
                "assert CONFIG_MAPPING['fish_qwen3_omni'].__name__ == "
                "'FishQwen3OmniConfig'"
            ),
        ],
        check=True,
        env=env,
        cwd=tmp_path,
    )
