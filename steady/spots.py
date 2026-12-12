"""Show E8.1/E8.2 changes under the frozen phone colour-spot rule."""
from __future__ import annotations

import numpy as np

from nightburst.sensor import develop, offsets
from refine.real import _check
from steady.phone import _component_spots, _spot_counts


def _mask(image, wb, full, eligible, expected):
    mask = np.zeros_like(full)
    n = int(eligible.sum())
    if n:
        r, gr, gb, b = np.moveaxis(image * wb, -1, 0)
        green = (gr + gb) / 2
        rg = _component_spots(r - green, eligible)
        bg = _component_spots(b - green, eligible)
        mask[1:-1, 1:-1][eligible] = rg | bg
        measured = _spot_counts(int(full.sum()), n, int(rg.sum()), int(bg.sum()), int((rg & bg).sum()))
    else:
        measured = _spot_counts(int(full.sum()), 0, 0, 0, 0)
    _check(measured == expected, "archived colour spot statistics")
    return mask


def _nearest(mask, gr):
    # Twice the displacement in cell units. np.nonzero and argmin break ties by row, column.
    h, w = mask.shape
    rows, cols = np.nonzero(mask)
    i = np.argmin((2*rows + 1 - h)**2 + (2*cols + 1 - w)**2)
    return [int(2*cols[i] + gr[1]), int(2*rows[i] + gr[0])]


def compare(meta, results, record):
    """Return an RGB overlay, counts and optional nearest Gr coordinates in RAW pixels."""
    invalid = results["E7"]["invalid"]
    full = ~invalid.any(axis=-1)
    if min(full.shape) < 3:
        eligible = np.zeros((0, 0), bool)
    else:
        eligible = np.lib.stride_tricks.sliding_window_view(full, (3, 3)).all(axis=(-2, -1))
    wb = np.asarray(meta["wb"], dtype=np.float64)
    if wb.size == 3:
        wb = wb[[0, 1, 1, 2]]
    masks = {}
    for name in ("E8F", "E8G"):
        _check(np.array_equal(results[name]["invalid"], invalid), "different reference masks")
        expected = record["spots"][name]
        masks[name] = _mask(results[name]["image"], wb, full, eligible, expected)
        if "metrics" in record:
            _check(all(record["metrics"][name][k] == expected[k] for k in ("spot_count", "spot_rate")),
                   "inconsistent colour spot summary")
    old, new = masks["E8F"], masks["E8G"]
    cfa, origin = meta["cfa"], meta["origin_row_col"]
    rgb = develop(results["E8G"]["image"], cfa, origin, meta["wb"], meta["ccm"])
    overlay = np.rint(rgb * .4).astype(np.uint8)
    gr = offsets(cfa, origin)[1]
    stats, points = {}, {}
    for name, mask, color in (("added", new & ~old, (255, 148, 69)),
                              ("removed", old & ~new, (88, 240, 204))):
        stats[name] = int(mask.sum())
        if stats[name]:
            overlay[mask.repeat(2, axis=0).repeat(2, axis=1)] = color
            points[name] = _nearest(mask, gr)
    stats["shared"] = int((old & new).sum())
    return overlay, stats, points
