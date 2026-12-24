"""Small process-spawn helpers shared by model-specific TTS adapters."""

from __future__ import annotations

import os
from pathlib import Path


def configure_spawn_sitecustomize(package_file: str) -> str:
    """Prepend a model package's ``spawn_compat`` directory to PYTHONPATH.

    Transformers registrations are process-local. Model packages keep their
    own ``sitecustomize.py`` because registration code is model-specific; this
    helper only provides the common, idempotent environment setup.
    """
    directory = str(Path(package_file).resolve().with_name("spawn_compat"))
    if not Path(directory, "sitecustomize.py").is_file():
        raise FileNotFoundError(f"missing spawn compatibility hook: {directory}")
    entries = [
        item
        for item in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if item and os.path.abspath(item) != directory
    ]
    os.environ["PYTHONPATH"] = os.pathsep.join([directory, *entries])
    return directory


__all__ = ["configure_spawn_sitecustomize"]
