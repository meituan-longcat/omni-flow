#!/usr/bin/env python3
"""
build_kernels.py  –  Standalone build script for tensor_kernels.so
===================================================================

Compiles the shared CUDA layout-conversion kernels for the Rust Data Flow runtime.

Two build modes
---------------
1. **CUDA build** (default): requires ``nvcc`` in PATH.
   Produces a real GPU-accelerated shared library.
   Targets **multiple SM architectures** in a single ``.so`` by default
   (A100/A30/L40/H100/B100, filtered by the installed ``nvcc``) plus PTX for
   forward compatibility, and supports explicit ``--arch`` overrides or
   ``--auto`` (detects local GPUs and merges with the portable SM set, or
   automatically selects NPU/stub mode when no CUDA toolkit/GPU is present).

2. **NPU / Stub build** (``--backend npu`` / ``--stub``): requires only ``gcc`` / ``cc``.
   Produces a shared library whose kernels abort() if called, but the
   runtime detects ``is_stub_build() == True`` cleanly without requiring
   CUDA/nvcc. Used on Ascend NPU hosts and CPU-only CI.

Quick start
-----------
  # Default multi-SM portable build (filtered by installed nvcc):
  python build_kernels.py

  # Multiple architectures in one .so (A100 + H100):
  python build_kernels.py --arch 80 90
  python build_kernels.py --arch "80;86;89;90"

  # Auto-detect accelerator backend (CUDA multi-SM or Ascend NPU / stub):
  python build_kernels.py --auto

  # Explicit Ascend NPU or stub build (no nvcc needed):
  python build_kernels.py --backend npu
  python build_kernels.py --stub

  # Custom output directory:
  python build_kernels.py --arch 80 90 --output-dir /tmp/kvbm_kernels

After a successful build the shared library ``tensor_kernels.so`` is
written to this shared kernels directory (or the directory
specified by ``--output-dir``).

The next import of ``layout_kernels`` will automatically pick it up via
``_KernelLib`` lazy loading.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from typing import List, Optional

DEFAULT_CUDA_ARCHS = ("80", "86", "89", "90", "100")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CU_SRC   = os.path.join(_THIS_DIR, "tensor_kernels.cu")
_STUB_SRC = os.path.join(_THIS_DIR, "stubs.c")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(cmd: List[str], *, verbose: bool, label: str) -> None:
    """Execute *cmd*, raising RuntimeError on non-zero exit."""
    if verbose:
        print(f"[build_kernels] {label}: {' '.join(cmd)}", flush=True)
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if verbose or result.returncode != 0:
        # Print regardless so the user always sees compiler errors
        print(result.stdout, end="", flush=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"[build_kernels] {label} failed (exit {result.returncode}).\n"
            f"Command  : {' '.join(cmd)}\n"
            f"Output   :\n{result.stdout}"
        )


def _detect_cuda_home(nvcc_path: str) -> Optional[str]:
    """
    Attempt to find CUDA_HOME from the location of the *nvcc* binary
    or well-known system directories.
    """
    nvcc_dir  = os.path.dirname(os.path.abspath(nvcc_path))
    candidate = os.path.dirname(nvcc_dir)  # typically <cuda_home>/bin/nvcc
    if os.path.isdir(os.path.join(candidate, "include")):
        return candidate
    for p in [
        os.environ.get("CUDA_HOME", ""),
        os.environ.get("CUDA_ROOT", ""),
        "/usr/local/cuda",
        "/usr/cuda",
    ]:
        if p and os.path.isdir(os.path.join(p, "include")):
            return p
    return None


# ---------------------------------------------------------------------------
# Build functions
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# GPU auto-detection
# ---------------------------------------------------------------------------

def _detect_gpu_archs() -> List[str]:
    """
    Query ``nvidia-smi`` (or ``torch.cuda`` if available) to discover the SM
    architecture of every GPU installed in the current machine.

    Returns a deduplicated, sorted list of SM codes such as ``["80", "90"]``.
    Falls back to an empty list if no GPU can be detected.
    """
    archs: list = []

    # --- Try torch.cuda first (most reliable when torch is installed) ---
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                major, minor = torch.cuda.get_device_capability(i)
                archs.append(f"{major}{minor}")
    except Exception:
        pass

    if archs:
        return sorted(set(archs))

    # --- Fallback: parse nvidia-smi output ---
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        for line in result.stdout.splitlines():
            line = line.strip().replace(".", "")  # "8.0" -> "80"
            if line.isdigit():
                archs.append(line)
    except Exception:
        pass

    return sorted(set(archs))


def _detect_npu_environment() -> bool:
    """Return True when the host looks like an Ascend NPU environment."""
    if shutil.which("npu-smi") is not None:
        return True
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH", "ASCEND_RT_VISIBLE_DEVICES"):
        if os.environ.get(env_key):
            return True
    try:
        import torch_npu  # noqa: F401
        return True
    except Exception:
        return False


def _parse_arch_tokens(raw_archs: Optional[List[str]]) -> List[str]:
    """Split space/comma/semicolon-separated SM specs and normalise to digits."""
    if not raw_archs:
        return list(DEFAULT_CUDA_ARCHS)
    parsed: List[str] = []
    for entry in raw_archs:
        for token in re.split(r"[\s,;]+", str(entry).strip()):
            if not token:
                continue
            cleaned = token.lower()
            for prefix in ("sm_", "compute_"):
                if cleaned.startswith(prefix):
                    cleaned = cleaned[len(prefix):]
            cleaned = cleaned.rstrip("af")
            cleaned = cleaned.replace(".", "").lstrip("0")
            if not cleaned.isdigit():
                raise ValueError(f"invalid CUDA SM architecture specifier: {token!r}")
            parsed.append(cleaned)
    if not parsed:
        return list(DEFAULT_CUDA_ARCHS)
    return sorted(set(parsed), key=int)


def _detect_nvcc_supported_archs(nvcc_path: str) -> Optional[List[str]]:
    """Query ``nvcc --list-gpu-arch`` to determine supported SM targets."""
    try:
        result = subprocess.run(
            [nvcc_path, "--list-gpu-arch"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    supported: List[str] = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if line.startswith("compute_"):
            code = line[len("compute_"):].rstrip("af")
            if code.isdigit():
                supported.append(code)
    return sorted(set(supported), key=int) if supported else None


def _resolve_cuda_archs(
    requested: Optional[List[str]],
    supported: Optional[List[str]],
    *,
    explicit: bool,
) -> List[str]:
    """Filter default multi-SM archs to toolkit support; validate explicit requests."""
    archs = _parse_arch_tokens(requested)
    if not supported:
        return archs
    supported_set = set(supported)
    compatible = [arch for arch in archs if arch in supported_set]
    if compatible:
        if len(compatible) < len(archs):
            dropped = [arch for arch in archs if arch not in supported_set]
            print(
                f"[build_kernels] Skipping SM arch(s) unsupported by installed nvcc: "
                f"{', '.join('sm_' + a for a in dropped)}",
                flush=True,
            )
        return compatible
    if explicit:
        raise RuntimeError(
            f"None of the requested CUDA architectures ({', '.join(archs)}) are "
            f"supported by nvcc (supported: {', '.join(supported)})."
        )
    return [supported[-1]]


# ---------------------------------------------------------------------------
# Build functions
# ---------------------------------------------------------------------------

def build_cuda(
    output_dir: str,
    cuda_archs: Optional[List[str]] = None,
    extra_cflags: Optional[List[str]] = None,
    verbose: bool = False,
    *,
    explicit_archs: bool = False,
) -> str:
    """
    Compile ``tensor_kernels.cu`` with nvcc, targeting one or more SM architectures.

    When multiple architectures are specified nvcc embeds separate cubin images
    for each SM in the same ``.so``, so the binary runs optimally on all of them
    without recompilation.

    Parameters
    ----------
    output_dir : str
        Directory where ``tensor_kernels.so`` is written.
    cuda_archs : list[str] | None
        One or more SM architecture numbers,
        e.g. ``["80"]`` for A100 only, or ``["80", "86", "90"]`` for a
        portable build covering A100/A30/L40/H100/B100.
        Defaults to ``DEFAULT_CUDA_ARCHS`` filtered by nvcc support when ``None``.
    extra_cflags : list[str] | None
        Additional flags forwarded directly to nvcc.
    verbose : bool
        Whether to print the compiler command and output.

    Returns
    -------
    str
        Absolute path to the compiled shared library.
    """
    if not os.path.isfile(_CU_SRC):
        raise FileNotFoundError(
            f"tensor_kernels.cu not found at {_CU_SRC}.\n"
            "Make sure you run this script from the omni-flow repository."
        )

    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc not found in PATH.\n"
            "Please install the CUDA toolkit (https://developer.nvidia.com/cuda-downloads)\n"
            "or use --backend npu / --stub to build without CUDA support."
        )

    supported_archs = _detect_nvcc_supported_archs(nvcc)
    cuda_archs = _resolve_cuda_archs(
        cuda_archs, supported_archs, explicit=explicit_archs
    )

    cuda_home    = _detect_cuda_home(nvcc)
    cuda_include = os.path.join(cuda_home, "include") if cuda_home else None

    os.makedirs(output_dir, exist_ok=True)
    out_so = os.path.join(output_dir, "tensor_kernels.so")

    # When multiple archs are requested we cannot use -arch=sm_XX (that flag
    # accepts only a single value and overrides gencode).  Instead we use
    # -gencode for each target and set the virtual arch to the lowest SM so
    # PTX is available as a universal fallback for future GPUs.
    lowest = min(cuda_archs, key=lambda x: int(x))

    cmd: List[str] = [
        nvcc,
        # Virtual architecture (PTX) for forward-compatibility JIT compilation
        f"-arch=compute_{lowest}",
        # Shared library
        "--shared",
        # Position-independent code (required for .so)
        "--compiler-options", "-fPIC",
        # Optimisation
        "-O3",
        "--expt-relaxed-constexpr",
        # Strip debug in release
        "-DNDEBUG",
        # Line-info for profiler (optional but costs nothing)
        "--generate-line-info",
    ]

    # One -gencode pair per target architecture (real cubin + PTX fallback)
    for arch in cuda_archs:
        cmd += [
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ]
    # Also embed PTX for the highest target so future GPUs can JIT-compile
    highest = max(cuda_archs, key=lambda x: int(x))
    cmd += [f"-gencode=arch=compute_{highest},code=compute_{highest}"]

    if cuda_include and os.path.isdir(cuda_include):
        cmd += ["-I", cuda_include]

    if extra_cflags:
        cmd.extend(extra_cflags)

    cmd += [_CU_SRC, "-o", out_so]

    arch_str = ", ".join(f"sm_{a}" for a in cuda_archs)
    _run(cmd, verbose=verbose, label=f"CUDA build ({arch_str})")
    print(f"[build_kernels] CUDA library written → {out_so}", flush=True)
    return out_so


def build_stub(
    output_dir: str,
    verbose: bool = False,
    *,
    reason: str = "stub",
) -> str:
    """
    Compile ``stubs.c`` with gcc into a stub shared library.

    The stub library can be loaded by ``_KernelLib`` and satisfies ctypes
    symbol resolution; however, all kernel entry-points abort() when called.
    ``kvbm_kernels_is_stub_build()`` returns *true* so the Python wrapper
    automatically falls back to pure-PyTorch implementations.

    Parameters
    ----------
    output_dir : str
        Directory where ``tensor_kernels.so`` is written.
    verbose : bool
        Whether to print the compiler command and output.

    Returns
    -------
    str
        Absolute path to the compiled stub shared library.
    """
    if not os.path.isfile(_STUB_SRC):
        raise FileNotFoundError(
            f"stubs.c not found at {_STUB_SRC}.\n"
            "Make sure you run this script from the omni-flow repository."
        )

    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        raise RuntimeError(
            "Neither 'gcc' nor 'cc' found in PATH.\n"
            "Please install a C compiler (e.g. 'apt install gcc' or 'yum install gcc')."
        )

    os.makedirs(output_dir, exist_ok=True)
    out_so = os.path.join(output_dir, "tensor_kernels.so")

    cmd: List[str] = [
        cc,
        "-O2",
        "-fPIC",
        "-shared",
        *(["-DOMNI_FLOW_KERNELS_BACKEND_NPU_STUB=1"] if reason == "NPU stub" else []),
        _STUB_SRC,
        "-o", out_so,
    ]

    _run(cmd, verbose=verbose, label=f"{reason} build")
    print(f"[build_kernels] {reason} library written → {out_so}", flush=True)
    return out_so


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="build_kernels",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--stub",
        action="store_true",
        default=False,
        help=(
            "Build the stub-only shared library (no nvcc required). "
            "The library satisfies ctypes imports but GPU kernels fall back "
            "to pure-PyTorch at runtime."
        ),
    )
    mode.add_argument(
        "--auto",
        action="store_true",
        default=False,
        help=(
            "Auto-detect accelerator backend. On CUDA hosts, merges detected "
            "GPU SM(s) with the portable multi-SM set (filtered by nvcc). On "
            "Ascend NPU or CPU-only hosts without nvcc, builds the explicit "
            "non-CUDA stub library."
        ),
    )

    parser.add_argument(
        "--backend",
        choices=("auto", "cuda", "npu", "stub"),
        default=None,
        help=(
            "Explicit accelerator backend selection: 'cuda' requires nvcc, "
            "'npu' or 'stub' builds the non-CUDA stub library without nvcc, "
            "and 'auto' selects based on host hardware/toolchain."
        ),
    )

    parser.add_argument(
        "--arch",
        dest="archs",
        nargs="+",
        default=None,
        metavar="SM",
        help=(
            "One or more NVIDIA SM architecture numbers for the CUDA build. "
            "Accepts space-, comma-, or semicolon-separated lists, e.g. "
            "--arch 80 86 89 90 or --arch '80;90'. "
            "Common values: 70 (V100), 80 (A100), 86 (A10/A30), 89 (L40), "
            "90 (H100), 100 (B100). Default: portable multi-SM set "
            f"({', '.join(DEFAULT_CUDA_ARCHS)}) filtered by installed nvcc."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        metavar="DIR",
        help=(
            "Directory where tensor_kernels.so is written. "
            "Defaults to the shared data_flow/kernels directory."
        ),
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=False,
        help="Print compiler commands and output.",
    )
    parser.add_argument(
        "--nvcc-flag",
        dest="nvcc_flags",
        action="append",
        default=[],
        metavar="FLAG",
        help=(
            "Extra flag(s) forwarded verbatim to nvcc "
            "(can be repeated, e.g. --nvcc-flag -lineinfo)."
        ),
    )

    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)

    output_dir = args.output_dir or _THIS_DIR

    try:
        backend = args.backend
        if args.stub:
            if backend not in (None, "stub"):
                raise ValueError("--stub cannot be combined with --backend " + backend)
            backend = "stub"
        elif args.auto and backend is None:
            backend = "auto"
        elif backend is None:
            backend = "cuda"

        if backend in ("stub", "npu"):
            reason = "NPU stub" if backend == "npu" else "stub"
            so_path = build_stub(output_dir=output_dir, verbose=args.verbose, reason=reason)
        else:
            detected_archs: List[str] = []
            if backend == "auto":
                archs = _detect_gpu_archs()
                has_nvcc = shutil.which("nvcc") is not None
                if not archs and _detect_npu_environment():
                    print(
                        "[build_kernels] Detected Ascend NPU environment (no CUDA GPU); "
                        "building NPU stub library.",
                        flush=True,
                    )
                    so_path = build_stub(
                        output_dir=output_dir, verbose=args.verbose, reason="NPU stub"
                    )
                    print(f"\nSuccess!  Shared library: {so_path}")
                    return 0
                if not has_nvcc:
                    print(
                        "[build_kernels] nvcc not found under --auto; building stub library.",
                        file=sys.stderr,
                    )
                    so_path = build_stub(
                        output_dir=output_dir, verbose=args.verbose, reason="stub"
                    )
                    print(f"\nSuccess!  Shared library: {so_path}")
                    return 0
                detected_archs = archs
                if detected_archs:
                    print(
                        f"[build_kernels] Auto-detected GPU SM architectures: "
                        f"{', '.join('sm_' + a for a in detected_archs)}",
                        flush=True,
                    )

            explicit = bool(args.archs)
            if explicit:
                archs = _parse_arch_tokens(args.archs)
            else:
                archs = sorted(set(DEFAULT_CUDA_ARCHS).union(detected_archs), key=int)

            so_path = build_cuda(
                output_dir=output_dir,
                cuda_archs=archs,
                extra_cflags=args.nvcc_flags or None,
                verbose=args.verbose,
                explicit_archs=explicit,
            )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"\nSuccess!  Shared library: {so_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
