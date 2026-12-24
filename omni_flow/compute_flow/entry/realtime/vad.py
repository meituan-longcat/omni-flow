"""Startup-only native VAD provider registration and shared profile policy.

Numerical Python oracles live under deploy/realtime_media/tools; production
requests have no Python detector factory or segmentation fallback.
"""
from __future__ import annotations
from typing import Any, Mapping
from omni_flow.deploy.realtime_media.assets import NativeVadProvider

_VAD_NATIVE_COMPUTE: dict[str, NativeVadProvider] = {}

# These user-facing presets are shared by every server-VAD realtime model.
# Entries may still override a preset under ``vad.profiles`` when a model has
# a measured need for different segmentation, but the phone default stays
# consistent across models.
SERVER_VAD_PROFILE_OPTIONS: dict[str, dict[str, Any]] = {
    "standard": {},
    "noise_resistant": {
        "threshold": 0.62,
        "negative_threshold": 0.42,
        "min_speech_ms": 192,
        "min_silence_ms": 1120,
    },
}
SERVER_VAD_PROFILE_NAMES = frozenset({"auto", *SERVER_VAD_PROFILE_OPTIONS})


def resolve_server_vad_options(
    config: Mapping[str, Any],
    *,
    client_profile: str = "desktop",
    requested_profile: str = "auto",
) -> tuple[dict[str, Any], str]:
    """Resolve one safe VAD preset without accepting raw client thresholds."""

    client = str(client_profile or "desktop").strip().lower()
    if client not in {"desktop", "mobile"}:
        raise ValueError(f"unsupported realtime client profile {client!r}")
    requested = str(requested_profile or "auto").strip().lower().replace("-", "_")
    if requested not in SERVER_VAD_PROFILE_NAMES:
        raise ValueError(f"unsupported server VAD profile {requested!r}")
    resolved = (
        "noise_resistant" if client == "mobile" else "standard"
    ) if requested == "auto" else requested

    options = dict(config.get("options") or {})
    for key in (
        "threshold",
        "negative_threshold",
        "min_speech_ms",
        "min_silence_ms",
        "pre_roll_ms",
        "max_segment_ms",
        "onnx",
    ):
        if key in config:
            options[key] = config[key]
    options.update(SERVER_VAD_PROFILE_OPTIONS[resolved])
    profiles = config.get("profiles") or {}
    if not isinstance(profiles, Mapping):
        raise TypeError("entry.realtime.vad.profiles must be a mapping")
    override = profiles.get(resolved) or {}
    if not isinstance(override, Mapping):
        raise TypeError(f"entry.realtime.vad.profiles.{resolved} must be a mapping")
    nested = override.get("options", override)
    if not isinstance(nested, Mapping):
        raise TypeError(
            f"entry.realtime.vad.profiles.{resolved}.options must be a mapping"
        )
    options.update(nested)
    return options, resolved



def register_vad_provider(name: str, provider: NativeVadProvider, *, overwrite: bool = False) -> None:
    key = str(name).strip().lower()
    if not key:
        raise ValueError("VAD provider name cannot be empty")
    if not isinstance(provider, NativeVadProvider):
        raise TypeError("realtime providers require a typed native asset binding, not a Python factory")
    if key in _VAD_NATIVE_COMPUTE and not overwrite:
        raise ValueError(f"VAD provider {key!r} is already registered")
    _VAD_NATIVE_COMPUTE[key] = provider


def native_compute_factory(name):
    key = str(name).strip().lower()
    if key not in _VAD_NATIVE_COMPUTE:
        raise TypeError(f"VAD provider {key!r} requires an explicit native compute binding")
    return _VAD_NATIVE_COMPUTE[key]


for _name, _provider in (("silero", "silero"), ("ten_vad", "ten_vad"),
                          ("ten-vad", "ten_vad"), ("auto", "auto")):
    register_vad_provider(_name, NativeVadProvider(_provider))
del _name, _provider
