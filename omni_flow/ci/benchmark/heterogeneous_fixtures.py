#!/usr/bin/env python3
"""Create deterministic, visually distinct request-owned VLA fixtures."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


COLORS = (
    ((28, 78, 145), (232, 168, 52)),
    ((126, 45, 84), (55, 182, 121)),
    ((38, 126, 105), (225, 91, 62)),
    ((117, 87, 35), (79, 105, 210)),
    ((146, 38, 32), (68, 176, 214)),
    ((43, 54, 128), (241, 196, 83)),
    ((84, 132, 45), (190, 72, 154)),
    ((154, 68, 29), (87, 190, 171)),
    ((67, 39, 106), (218, 151, 70)),
    ((29, 116, 137), (225, 103, 128)),
    ((135, 48, 91), (101, 196, 74)),
    ((48, 96, 61), (214, 119, 46)),
    ((91, 72, 153), (184, 197, 61)),
    ((35, 129, 92), (211, 76, 117)),
    ((162, 95, 41), (75, 143, 215)),
    ((52, 83, 119), (229, 137, 66)),
)


def create_fixtures(output_dir: Path, *, count: int, size: int) -> list[Path]:
    if count < 1 or count > len(COLORS):
        raise ValueError(f"count must be between 1 and {len(COLORS)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, (background, foreground) in enumerate(COLORS[:count]):
        image = Image.new("RGB", (size, size), background)
        draw = ImageDraw.Draw(image)
        # Preserve the original first-four fixtures byte-for-byte while
        # allowing larger catalogs to repeat the geometry with new colors.
        # Clamp small test images so the rectangle always remains valid.
        margin = min(20 + (index % 4) * 8, max(2, size // 2 - 4))
        draw.rectangle(
            (margin, margin, size - margin, size - margin),
            fill=foreground,
            outline=(255, 255, 255),
            width=4,
        )
        draw.ellipse(
            (size // 3, size // 3, 2 * size // 3, 2 * size // 3),
            fill=background,
        )
        path = output_dir / f"image-{index}.png"
        image.save(path)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()
    create_fixtures(args.output_dir, count=args.count, size=args.size)


if __name__ == "__main__":
    main()
