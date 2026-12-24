"""Build the canonical image with persistent BuildKit Rust caches.

The canonical Dockerfile remains usable by Kaniko. This frontend changes only
cache storage, retaining the same source, build commands and acceptance checks.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent.parent


def cached_recipe(source: str) -> str:
    common = (
        "--mount=type=cache,id=omni-cargo-registry,target=/root/.cargo/registry,sharing=locked "
        "--mount=type=cache,id=omni-cargo-git,target=/root/.cargo/git,sharing=locked "
    )
    replacements = {
        "FROM ${BASE_IMAGE}\n": "FROM ${BASE_IMAGE}\nARG TARGETARCH\n",
        "RUN <<'BUILD_SGLANG'": "RUN " + common
        + "--mount=type=cache,id=omni-sglang-rust-${TARGETARCH}-${RUST_VERSION}-py${PYTHON_VERSION},target=/workspace/sglang/rust/target,sharing=locked "
        + "--mount=type=cache,id=omni-sglang-tree-${TARGETARCH}-${RUST_VERSION}-py${PYTHON_VERSION},target=/workspace/sglang/rust/sglang-radix-tree/target,sharing=locked "
        + "<<'BUILD_SGLANG'",
        "RUN <<'BUILD_OMNI'": "RUN " + common
        + "--mount=type=cache,id=omni-native-rust-${TARGETARCH}-${RUST_VERSION}-py${PYTHON_VERSION},target=/tmp/omni-flow-native-build,sharing=locked "
        + "<<'BUILD_OMNI'",
        'rm -rf "$CARGO_TARGET_DIR" /opt/omni-flow-wheels':
        'rm -rf /opt/omni-flow-wheels # target is an external BuildKit cache',
    }
    for original, replacement in replacements.items():
        if source.count(original) != 1:
            raise ValueError(f"Expected one canonical build boundary: {original}")
        source = source.replace(original, replacement)
    return source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print", action="store_true", dest="print_recipe")
    parser.add_argument("build_args", nargs=argparse.REMAINDER,
                        help="docker buildx build options after --; context is the repository")
    args = parser.parse_args()
    recipe = cached_recipe((ROOT / "docker/Dockerfile").read_text())
    if args.print_recipe:
        print(recipe, end="")
        return 0
    options = args.build_args
    if options[:1] == ["--"]:
        options = options[1:]
    with tempfile.TemporaryDirectory(prefix="omni-cached-image-") as directory:
        dockerfile = Path(directory) / "Dockerfile"
        dockerfile.write_text(recipe)
        return subprocess.call(["docker", "buildx", "build", "-f", str(dockerfile),
                                *options, str(ROOT)])


if __name__ == "__main__":
    raise SystemExit(main())
