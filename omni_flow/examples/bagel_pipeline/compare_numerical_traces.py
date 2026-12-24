"""Compare two owned numerical tensor snapshots without executing model code.

Usage: python -m omni_flow.examples.bagel_pipeline.compare_numerical_traces A.pt B.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def compare(left_path: str | Path, right_path: str | Path) -> dict:
    import torch

    left = torch.load(left_path, map_location="cpu", weights_only=True)
    right = torch.load(right_path, map_location="cpu", weights_only=True)
    result = {"left": str(left_path), "right": str(right_path),
              "left_only": sorted(left.keys() - right.keys()),
              "right_only": sorted(right.keys() - left.keys()), "tensors": {}}
    for name in sorted(left.keys() & right.keys()):
        a, b = left[name], right[name]
        item = {"left_shape": list(a.shape), "right_shape": list(b.shape),
                "left_dtype": str(a.dtype), "right_dtype": str(b.dtype)}
        result["tensors"][name] = item
        if a.shape != b.shape:
            item["comparable"] = False
            continue
        equal = a.dtype == b.dtype and bool(torch.equal(a, b))
        a, b = a.double(), b.double()
        item.update(comparable=True, equal=equal,
                    finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()))
        if not item["finite"] or not a.numel():
            continue
        difference = (a - b).abs()
        item.update(mae=float(difference.mean()), max_abs=float(difference.max()),
                    rmse=float((difference.square().mean()).sqrt()),
                    relative_l2=float(torch.linalg.vector_norm(a - b) /
                                      torch.linalg.vector_norm(a).clamp_min(1e-30)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    encoded = json.dumps(compare(args.left, args.right), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
