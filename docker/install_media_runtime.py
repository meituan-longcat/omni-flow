#!/usr/bin/env python3
"""Install the pinned TEN C++ runtime into an explicit, isolated prefix."""
import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

PACKAGES = {
    "libcxx-14.0.6-hf52228f_0.tar.bz2": "9938b49e4622d9dbf99448c979df6cc4619ba4aeb60de33e7da8737d928b3f51",
    "libcxxabi-14.0.6-ha770c72_0.tar.bz2": "6b5392b654b24cbc2343baafb30be35c82f1306a630fd4d3810eb8e077ecb63f",
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    args.prefix.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    receipts = []
    for name, expected in PACKAGES.items():
        archive = args.cache / name
        url = "https://conda.anaconda.org/conda-forge/linux-64/" + name
        if not archive.exists():
            with urllib.request.urlopen(url, timeout=120) as response:
                archive.write_bytes(response.read())
        actual = hashlib.sha256(archive.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA256 mismatch for {archive}: {actual}")
        with tarfile.open(archive) as source:
            source.extractall(args.prefix, filter="data")
        receipts.append(dict(url=url, sha256=actual))
    (args.prefix / "sources.json").write_text(json.dumps(receipts, indent=2) + "\n")

if __name__ == "__main__":
    main()
