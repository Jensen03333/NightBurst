import numpy as np
import pytest
from nightburst.metrics import Repeated, edge_width, ssim_y, matched_curves


def test_mean_and_unbiased_sample_std():
    r = Repeated((2, 2))
    r.add_raw(np.ones((2, 2)))
    with pytest.raises(ValueError):
        r.std()
    r.add_raw(np.full((2, 2), 3))
    np.testing.assert_allclose(r.mean, 2)
    np.testing.assert_allclose(r.std(), np.sqrt(2))


def test_ssim_and_edge():
    img = np.zeros((24, 36), np.float32)
    img[:, 18:] = 1
    assert ssim_y(255 * img, 255 * img) == pytest.approx(1)
    assert ssim_y(255 * img, 255 * (1-img)) < 0.1
    assert edge_width(img, np.ones_like(img, bool)) == pytest.approx(0.8)


def test_noise_matching_refuses_extrapolation():
    rows = [dict(method=m, count=8, wall_sigma=x, motion_mae=x*x, sign_contrast=1, edge_px=1)
            for m, s in (("E6", [1, 2]), ("E7", [3, 4])) for x in s]
    assert matched_curves(rows, ("E6", "E7")) is None
    rows[2]["wall_sigma"] = 1.5
    result = matched_curves(rows, ("E6", "E7"))
    assert result["sigma"] == 1.75
    assert result["interpolated"]["E6"]["motion_mae"] == 3.25
