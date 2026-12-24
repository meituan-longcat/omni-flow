"""Differential contract for the framework join, before model finalization."""
import random

import pytest

from omni_flow_data_flow_v2_native import assemble_modality_input


def reference(template, segments):
    # Frozen pre-migration arithmetic from PreprocessMixin._join_input_steps.
    ids, hashes, ranges = [], [], []
    cursor = 0
    order = sorted(range(len(segments)), key=lambda index: segments[index][0])
    for index in order:
        offset, length, rows, model, content = segments[index]
        ids.extend(template[cursor:offset])
        hashes.extend(template[cursor:offset])
        start = len(ids)
        if isinstance(model, list):
            ids.extend(model)
            hashes.extend(content)
        else:
            ids.extend([model] * rows)
            hashes.extend((content ^ (i * 2654435761)) & 0x7FFFFFFF for i in range(rows))
        ranges.append((start, start + rows))
        cursor = offset + length
    ids.extend(template[cursor:])
    hashes.extend(template[cursor:])
    return ids, hashes, ranges, order


def test_join_matches_original_arithmetic_and_facet_associations():
    rng = random.Random(20261108)
    for _ in range(500):
        template, segments = [], []
        for _ in range(rng.randrange(12)):
            template.extend(rng.randrange(1000) for _ in range(rng.randrange(5)))
            offset = len(template)
            length, rows = rng.randrange(1, 6), rng.randrange(12)
            pad = rng.randrange(1000)
            template.extend([pad] * length)
            if rng.randrange(2):
                model = [rng.randrange(1000) for _ in range(rows)]
                content = [rng.randrange(-(1 << 63), 1 << 64) for _ in range(rows)]
            else:
                model, content = pad, rng.randrange(-(1 << 63), 1 << 64)
            segments.append((offset, length, rows, model, content))
        template.extend([2, 3])
        rng.shuffle(segments)
        assert assemble_modality_input(template, segments, len(segments)) == reference(template, segments)


@pytest.mark.parametrize("template,segments,count,match", [
    ([1], [(0, 1, 1, 2, 3)], 1, "source span contains token other"),
    ([1], [(0, 0, 1, 1, 3)], 1, "invalid/overlapping"),
    ([1], [(0, 2, 1, 1, 3)], 1, "exceeds"),
    ([1], [(0, 1, 1, 1, 3), (0, 1, 1, 1, 3)], 2, "invalid/overlapping"),
    ([1], [(0, 1, 2, [4], [5, 6])], 1, "aligned token length"),
    ([1], [(0, 1, 1, [4], 5)], 1, "layouts differ"),
    ([1], [], 1, "modality count mismatch"),
    ([1], [], -1, "modality count mismatch"),
    ([1], [(-1, 1, 1, 1, 3)], 1, "invalid/overlapping"),
    ([1], [(0, -1, 1, 1, 3)], 1, "invalid/overlapping"),
])
def test_invalid_join_rejected_before_any_tensor_or_mm_work(template, segments, count, match):
    with pytest.raises(ValueError, match=match):
        assemble_modality_input(template, segments, count)
