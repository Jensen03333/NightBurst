"""Synthetic only. No real-data replay or learned model is needed for this overlay."""
import numpy as np
import pytest

from nightburst.sensor import develop
from steady import phone, spots


def _case(cfa="RGGB", origin=(0, 0), wb=(1., 1., 1.)):
    meta = dict(cfa=cfa, origin_row_col=origin, wb=wb, ccm=np.eye(3).tolist())
    shape = (11, 13, 4)
    data = {m: dict(image=np.full(shape, .1, "f4"), invalid=np.zeros(shape, bool))
            for m in phone.METHODS}
    return meta, data


def _record(meta, data):
    return {"spots": {m: phone._spots(r["image"], r["invalid"], meta["wb"])
                      for m, r in data.items()}}


def _dim(meta, data):
    rgb = develop(data["E8G"]["image"], **dict(cfa=meta["cfa"], origin=meta["origin_row_col"],
                                                wb=meta["wb"], ccm=meta["ccm"]))
    return ((rgb.astype("u2")*2 + 2)//5).astype("u1")


@pytest.mark.parametrize("cfa", ["RGGB", "BGGR", "GRBG", "GBRG"])
@pytest.mark.parametrize("origin", [(0, 0), (1, 1), (1, 0), (0, 1)])
def test_symmetric_ties_and_gr_location(cfa, origin):
    meta, data = _case(cfa, origin, (1.7, 1., 1.1, 2.))
    old, new = data["E8F"]["image"], data["E8G"]["image"]
    # The same cell switches from an R excursion to a B excursion. It stays shared.
    old[2, 2, 0] += .2
    new[2, 2, 3] += .2
    old[5, [3, 9], 1] += .2  # Both chroma components at each removed cell.
    new[[2, 8], 6, 0] += .2
    record = _record(meta, data)
    assert record["spots"]["E8F"]["both_count"] == 2
    overlay, stats, points = spots.compare(meta, data, record)
    assert stats == {"added": 2, "removed": 2, "shared": 1}
    assert overlay.dtype == np.uint8 and overlay.shape == (22, 26, 3)
    expected = _dim(meta, data)
    for y, x in ((5, 3), (5, 9)):
        expected[2*y:2*y+2, 2*x:2*x+2] = [88, 240, 204]
    for y, x in ((2, 6), (8, 6)):
        expected[2*y:2*y+2, 2*x:2*x+2] = [255, 148, 69]
    assert np.array_equal(overlay, expected)
    y, x = divmod(cfa.index("R"), 2)
    dy, dx = (y-origin[0]) % 2, (1-x-origin[1]) % 2
    assert points == {"removed": [6+dx, 10+dy], "added": [12+dx, 4+dy]}


def test_no_category_and_masked_neighbour():
    meta, data = _case()
    data["E8G"]["image"][4, 4, 0] += .3
    for result in data.values():
        result["invalid"][4, 3, 2] = True
    image, stats, points = spots.compare(meta, data, _record(meta, data))
    assert stats == {"shared": 0, "added": 0, "removed": 0} and points == {}
    assert np.array_equal(image, _dim(meta, data))
    data["E8G"]["image"][8, 10, 3] -= .05
    _, stats, points = spots.compare(meta, data, _record(meta, data))
    assert stats == {"shared": 0, "added": 1, "removed": 0} and points == {"added": [21, 16]}


def test_nearest_uses_cell_center_before_row_order():
    mask = np.zeros((8, 12), bool)
    mask[0, 0] = mask[4, 6] = mask[5, 0] = True
    assert spots._nearest(mask, (1, 0)) == [12, 9]


@pytest.mark.parametrize("method", ["E8F", "E8G"])
@pytest.mark.parametrize("key", ["spot_count", "spot_rate", "rg_count", "both_count", "eligible_cells"])
def test_modified_counts_rejected(method, key):
    meta, data = _case()
    record = _record(meta, data)
    record["spots"][method][key] += 1
    with pytest.raises(ValueError, match="archived colour spot"):
        spots.compare(meta, data, record)


def test_changed_mask_and_empty_support():
    meta, data = _case()
    for result in data.values():
        result["invalid"][:] = True
    record = _record(meta, data)
    image, stats, points = spots.compare(meta, data, record)
    assert np.array_equal(image, _dim(meta, data)) and not points and not any(stats.values())
    data["E8F"]["invalid"][3, 2, 1] = False
    with pytest.raises(ValueError, match="reference masks"):
        spots.compare(meta, data, record)


def test_reject_inconsistent_secondary_metric():
    meta, data = _case()
    record = _record(meta, data)
    record["metrics"] = {m: dict(q) for m, q in record["spots"].items()}
    record["metrics"]["E8G"]["spot_count"] = 44
    with pytest.raises(ValueError, match="inconsistent colour spot"):
        spots.compare(meta, data, record)
