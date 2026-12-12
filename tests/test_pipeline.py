import numpy as np
import pytest

from nightburst.pipeline import Capture, calibrate, frame_ids, Pipeline


def test_nested_time_windows():
    assert [frame_ids(8, 3, n) for n in (1, 2, 4, 8)] == [[3], [3, 4], [2, 3, 4, 5], list(range(8))]
    assert frame_ids(5, 4, 3) == [2, 3, 4]
    with pytest.raises(ValueError):
        frame_ids(5, 1, 8)


def test_negative_gain_squared_saturation_and_bad():
    dn = np.full((2, 16, 16), 60, np.uint16)
    dn[1, 0, 0] = 4095
    bad = np.zeros_like(dn, bool)
    bad[0, 1, 1] = True
    c = Capture(dn, 0, bad=bad)
    x, v, m = calibrate(c)
    assert np.all(x[0] < 0) and not m[1, 0, 0, 0] and not m[0, 0, 0, 3]
    c.gains = np.array([2, 3, 3, 1], np.float32)
    y, vv, mm = calibrate(c)
    np.testing.assert_allclose(y, x * c.gains)
    np.testing.assert_allclose(vv, v * c.gains ** 2)
    np.testing.assert_array_equal(m, mm)


def test_per_frame_sensor_levels():
    c = Capture(np.full((2, 8, 8), 72, np.uint16), 0, black=[[64]*4, [72]*4])
    x, _, _ = calibrate(c)
    assert np.all(x[1] == 0) and np.all(x[0] > 0)
    c.white = 0
    with pytest.raises(ValueError):
        calibrate(c)


def test_shared_geometry_and_no_truth_required():
    p = Pipeline(Capture(np.full((2, 96, 120), 500, np.uint16), 0))
    assert p.geometry("E4") is p.geometry("E7") is p.geometry("IV")
    result = p.result("E7", count=1)
    np.testing.assert_array_equal(result["image"], p.inputs[0][0])
    assert np.all(result["neff"] == 1)
