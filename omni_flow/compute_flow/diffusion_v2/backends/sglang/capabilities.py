# SPDX-License-Identifier: Apache-2.0
"""Explicit SGLang foundation capability probe results.

No runtime is imported or introspected here.  The startup owner supplies a
version-pinned probe after validating its external ABI.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...capabilities import CapabilityManifest, CapabilityResult


@dataclass(frozen=True, slots=True)
class SglangFoundationProbe:
    version: str
    installed: bool
    forward_abi_version: str | None = None
    operators: tuple[str, ...] = ()
    quantization_profiles: tuple[str, ...] = ()
    loader_frontend: bool = False
    group_bridge: bool = False
    tp: bool = False
    sp: bool = False
    ep: bool = False
    moe: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("SGLang probe version must be non-empty")
        if self.version.lower() in {"latest", "main", "master", "head"}:
            raise ValueError("SGLang probe version must be pinned")
        if not isinstance(self.installed, bool):
            raise TypeError("installed must be a bool")
        if self.forward_abi_version is not None and (
            not isinstance(self.forward_abi_version, str)
            or not self.forward_abi_version
        ):
            raise ValueError("forward_abi_version must be non-empty")
        for name in (
            "loader_frontend",
            "group_bridge",
            "tp",
            "sp",
            "ep",
            "moe",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        for name in ("operators", "quantization_profiles"):
            raw_values = tuple(getattr(self, name))
            if not all(isinstance(item, str) and item for item in raw_values):
                raise ValueError(f"{name} entries must be non-empty strings")
            values = tuple(value.lower() for value in raw_values)
            if len(set(values)) != len(values):
                raise ValueError(f"{name} contains duplicates")
            object.__setattr__(self, name, tuple(sorted(values)))
        if not self.installed and any(
            (
                self.forward_abi_version is not None,
                self.operators,
                self.quantization_profiles,
                self.loader_frontend,
                self.group_bridge,
                self.tp,
                self.sp,
                self.ep,
                self.moe,
            )
        ):
            raise ValueError("uninstalled SGLang probe cannot advertise capabilities")


def build_sglang_capability_manifest(
    probe: SglangFoundationProbe,
) -> CapabilityManifest:
    if not isinstance(probe, SglangFoundationProbe):
        raise TypeError("probe must be SglangFoundationProbe")
    unavailable = "SGLang foundation is not installed"

    def result(enabled: bool, reason: str) -> CapabilityResult:
        if not probe.installed:
            return CapabilityResult.unsupported(unavailable)
        if enabled:
            return CapabilityResult.supported()
        return CapabilityResult.unsupported(reason)

    capabilities: dict[str, CapabilityResult] = {
        "forward": result(
            probe.forward_abi_version is not None,
            "pinned SGLang external-forward seam is unavailable",
        ),
        "loader.sglang": result(
            probe.loader_frontend,
            "audited SGLang loader frontend is unavailable",
        ),
        "groups.read_only_bridge": result(
            probe.group_bridge,
            "SGLang process groups were not injected by the startup owner",
        ),
        "parallel.tp": result(probe.tp, "SGLang TP bridge is unavailable"),
        "parallel.sp": result(probe.sp, "SGLang SP bridge is unavailable"),
        "parallel.ep": result(probe.ep, "SGLang EP bridge is unavailable"),
        "operator.moe": result(
            probe.moe and "fused_moe" in probe.operators,
            "audited SGLang fused MoE operator bridge is unavailable",
        ),
        "dtype.float16": result(probe.installed, "float16 is unavailable"),
        "dtype.bfloat16": result(probe.installed, "bfloat16 is unavailable"),
        "dtype.float32": result(probe.installed, "float32 is unavailable"),
    }
    for operator in probe.operators:
        capabilities[f"operator.{operator}"] = CapabilityResult.supported()
    for profile in probe.quantization_profiles:
        capabilities[f"quant.weight.{profile}"] = CapabilityResult.supported()
    return CapabilityManifest(
        f"sglang.foundation.{probe.version}", tuple(capabilities.items())
    )


__all__ = (
    "SglangFoundationProbe",
    "build_sglang_capability_manifest",
)
