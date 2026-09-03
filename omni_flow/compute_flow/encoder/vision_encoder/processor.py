"""Generic vision preprocessing utilities.

Reusable, model-agnostic building blocks for vision Roles:

- ``_rgba_to_rgb``: flatten an RGBA image onto a solid background.
- ``Resolution`` / ``ResolutionGroup``: discretized aspect-ratio buckets —
  given a base size, enumerate ``(H, W)`` rectangles covering a range of
  ratios and snap an input image to the closest bucket.

Model-specific processors (e.g. HunyuanImage3's understanding-mode ViT
processor) live next to their Role implementation and import these helpers.
"""

from typing import List, Tuple

import numpy as np
from PIL import Image


def _rgba_to_rgb(image: Image.Image, background=(255, 255, 255)) -> Image.Image:
    if image.mode != "RGBA":
        return image
    bg = Image.new("RGB", image.size, background)
    bg.paste(image, mask=image.split()[3])
    return bg


class Resolution:
    def __init__(self, size, *args):
        if isinstance(size, str):
            if "x" in size:
                size = size.split("x")
                size = (int(size[0]), int(size[1]))
            else:
                size = int(size)
        if len(args) > 0:
            size = (size, args[0])
        if isinstance(size, int):
            size = (size, size)
        self.h = self.height = size[0]
        self.w = self.width = size[1]
        self.r = self.ratio = self.height / self.width

    def __getitem__(self, idx):
        return [self.h, self.w][idx]


class ResolutionGroup:
    """Discretized aspect-ratio buckets for a base size.

    For ``base_size=B`` enumerates rectangles ``(H, W)`` such that
    ``H*W ≈ B*B`` and ``H/W`` covers a range of ratios. Image preprocessing
    snaps the input image to the closest bucket; the bucket index is
    ``ratio_index`` and feeds the prompt template's ``<img_ratio_*>`` token.
    """

    def __init__(self, base_size: int, step: int = None, align: int = 1):
        self.align = align
        self.base_size = base_size
        if step is None:
            step = base_size // 16
        self.step = step
        self.data = self._calc()
        self.ratio = np.array([x.ratio for x in self.data])

    def _calc(self) -> List[Resolution]:
        min_h = min_w = self.base_size // 2
        max_h = max_w = self.base_size * 2
        out = [Resolution(self.base_size, self.base_size)]
        ch, cw = self.base_size, self.base_size
        while not (ch >= max_h and cw <= min_w):
            ch = min(ch + self.step, max_h)
            cw = max(cw - self.step, min_w)
            out.append(Resolution(ch // self.align * self.align, cw // self.align * self.align))
        ch, cw = self.base_size, self.base_size
        while not (ch <= min_h and cw >= max_w):
            ch = max(ch - self.step, min_h)
            cw = min(cw + self.step, max_w)
            out.append(Resolution(ch // self.align * self.align, cw // self.align * self.align))
        return sorted(out, key=lambda x: x.ratio)

    def get_target_size(self, width: int, height: int) -> Tuple[int, int]:
        idx = int(np.argmin(np.abs(self.ratio - height / width)))
        reso = self.data[idx]
        return reso.w, reso.h

    def get_base_size_and_ratio_index(self, width: int, height: int) -> Tuple[int, int]:
        idx = int(np.argmin(np.abs(self.ratio - height / width)))
        return self.base_size, idx
