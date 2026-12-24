"""Host-local RDMA device selection, shared by launchers and transports.

Only devices visible through libibverbs, openable by this process, and with
an ACTIVE port are candidates. Sysfs alone can expose inaccessible host NICs
inside containers. Selection does not establish connectivity to a peer.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import ipaddress
import os
from pathlib import Path

INFINIBAND_SYSFS = Path("/sys/class/infiniband")


def available_ib_devices() -> list[str]:
    library = ctypes.util.find_library("ibverbs")
    if not library:
        return []
    verbs = ctypes.CDLL(library, use_errno=True)
    ptr = ctypes.c_void_p
    verbs.ibv_get_device_list.argtypes = [ctypes.POINTER(ctypes.c_int)]
    verbs.ibv_get_device_list.restype = ctypes.POINTER(ptr)
    verbs.ibv_free_device_list.argtypes = [ctypes.POINTER(ptr)]
    verbs.ibv_free_device_list.restype = None
    verbs.ibv_get_device_name.argtypes = [ptr]
    verbs.ibv_get_device_name.restype = ctypes.c_char_p
    verbs.ibv_open_device.argtypes = [ptr]
    verbs.ibv_open_device.restype = ptr
    verbs.ibv_close_device.argtypes = [ptr]
    verbs.ibv_close_device.restype = ctypes.c_int
    count = ctypes.c_int()
    devices = verbs.ibv_get_device_list(ctypes.byref(count))
    if not devices:
        return []
    available = []
    try:
        for index in range(count.value):
            device = devices[index]
            name = verbs.ibv_get_device_name(device).decode()
            ports = INFINIBAND_SYSFS / name / "ports"
            try:
                active = any(
                    state.read_text().strip().startswith("4:")
                    for state in ports.glob("*/state")
                )
            except OSError:
                continue
            if not active:
                continue
            context = verbs.ibv_open_device(device)
            if context:
                verbs.ibv_close_device(context)
                available.append(name)
    finally:
        verbs.ibv_free_device_list(devices)
    return sorted(available)


def resolve_ib_device(
    device: str | None = None, hostname: str | None = None,
) -> str:
    """Preserve overrides; otherwise select the HCA routed by the data IP."""
    value = device or os.environ.get("OMNI_FLOW_IB_DEVICE") or "auto"
    if value.lower() != "auto":
        return value
    available = available_ib_devices()
    if not available:
        raise RuntimeError(
            "No accessible ACTIVE RDMA device: check libibverbs, container "
            "/dev/infiniband access and NIC port state"
        )
    if hostname:
        for candidate in available:
            try:
                resolve_gid_index(candidate, hostname)
            except RuntimeError:
                continue
            return candidate
        raise RuntimeError(
            f"No accessible ACTIVE RDMA device has a RoCE v2 GID for {hostname}"
        )
    return available[0]


def resolve_gid_index(device: str, hostname: str) -> int:
    """Select the RoCE v2 GID whose IPv4-mapped address matches hostname."""
    address = ipaddress.ip_address(hostname)
    if address.version != 4:
        raise RuntimeError(f"GID auto-selection requires an IPv4 address: {hostname}")
    port_root = INFINIBAND_SYSFS / device / "ports"
    candidates: list[int] = []
    for port in sorted(port_root.glob("*")):
        for gid_path in sorted((port / "gids").glob("*"), key=lambda item: int(item.name)):
            try:
                gid = ipaddress.ip_address(gid_path.read_text().strip())
                gid_type = (port / "gid_attrs/types" / gid_path.name).read_text().strip()
            except (OSError, ValueError):
                continue
            if gid.ipv4_mapped == address and gid_type == "RoCE v2":
                candidates.append(int(gid_path.name))
    if not candidates:
        raise RuntimeError(
            f"No RoCE v2 GID on {device} matches data address {hostname}"
        )
    return min(candidates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None)
    parser.add_argument("--gid-index", action="store_true")
    parser.add_argument("--hostname")
    args = parser.parse_args()
    try:
        device = resolve_ib_device(args.device, args.hostname)
        if args.gid_index:
            if not args.hostname:
                parser.error("--gid-index requires --hostname")
            print(resolve_gid_index(device, args.hostname))
        else:
            print(device)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"RDMA device selection failed: {error}\n")


if __name__ == "__main__":
    main()
