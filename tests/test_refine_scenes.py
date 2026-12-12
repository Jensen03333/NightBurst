"""Independent geometry checks for the two untrained, noiseless probe scenes."""
import cv2
import numpy as np
import pytest

from nightburst.metrics import edge_width, sign_contrast
from nightburst.sensor import pack
from refine.scenes import make_holdout


@pytest.fixture(scope="module", params=("tram", "rain"))
def holdout(request):
    return make_holdout(request.param)


def test_physical_signal_and_shape(holdout):
    scene = holdout
    clean, raw = scene["clean"], scene["signal"]
    assert scene["cfa"] == "RGGB" and scene["ref"] == 3
    assert clean.shape == raw.shape == (8, 192, 320)
    assert clean.dtype == raw.dtype == np.float32
    assert np.isfinite(raw).all() and 0 <= raw.min() < 1 < raw.max()
    np.testing.assert_array_equal(clean, np.minimum(raw, 1.))
    assert scene["flow"].shape == raw.shape + (2,)
    assert scene["visible"].shape == raw.shape and scene["visible"].dtype == bool
    assert not scene["flow"][3].any() and scene["visible"][3].all()
    assert np.array_equal(scene["flow"] * 4, np.round(scene["flow"] * 4))


def test_mask_support_and_landmarks(holdout):
    s = holdout
    m = s["masks"]
    assert all(v.shape == (192,320) and v.dtype == bool and v.any() for v in m.values())
    assert not (m["moving_edge"] & m["moving_dark"]).any()
    assert not (m["moving_dark"] & (~m["person"] | m["mixed"])).any()
    assert m["moving_dark"].sum() >= 1000 and m["moving_edge"].sum() >= 1000
    assert s["clean"][3, m["moving_dark"]].max() < .065
    np.testing.assert_array_equal(m["motion"], m["occluded"] | m["revealed"])
    for name in ("wall", "edge", "sign", "flat"):
        assert not (m[name] & m["swept"]).any()
        assert s["visible"][:,m[name]].all()
    for name, (x, y) in s["points"].items():
        assert m[name][y,x]
        if name == "motion":
            assert m["occluded"][y,x] and not m["mixed"][y,x]
            hidden = np.flatnonzero(~s["visible"][:,y,x])
            np.testing.assert_array_equal(hidden, [0,1,2] if s["variant"] == "tram" else [5,6,7])
    assert 1 < edge_width(s["clean"][3],m["edge"]) < 2
    assert sign_contrast(s["clean"][3],m["sign"]) > .75


def test_travel_visibility_and_dark_material(holdout):
    s = holdout
    m = s["masks"]
    expected = np.array([13.75,0.] if s["variant"] == "tram" else [-7.25,-.25])
    np.testing.assert_array_equal(s["travel"], (np.arange(8)-3)[:,None] * expected)
    moving = m["person"] & ~m["mixed"]
    assert s["visible"][:,moving].all()
    assert not s["visible"][np.arange(8) != 3][:,m["mixed"]].any()
    np.testing.assert_array_equal(s["flow"][:,12,154,:], s["shake"])
    predicted = s["shake"] + s["travel"]
    np.testing.assert_array_equal(s["flow"][:,moving], np.broadcast_to(
        predicted[:,None], s["flow"][:,moving].shape))
    # A dark window / coat interior should stay dark at its *forward* projection.
    # Rounded coordinates may land half a RAW pixel away from the sample centre.
    interior = cv2.erode(m["moving_dark"].astype(np.uint8), np.ones((3,3),np.uint8))
    yy, xx = np.nonzero(interior)
    assert yy.size > 500
    for i, (dx, dy) in enumerate(np.rint(predicted).astype(int)):
        assert np.max(s["clean"][i,yy+dy,xx+dx]) < .08


def test_shift_direction_in_signal_and_cfa_plateaus(holdout):
    s = holdout
    m = s["masks"]
    # The area under a dark-to-light step falls as its location moves to the right.
    y, x = np.nonzero(m["edge"])
    patch = s["clean"][:,y.min():y.max()+1,x.min():x.max()+1]
    shift = (patch[3] - patch).sum(axis=2).mean(axis=1) / (.28-.025)
    slope = .16 if s["variant"] == "tram" else -.12
    expected = s["shake"][:,0] - slope*s["shake"][:,1]
    np.testing.assert_allclose(shift, expected, atol=.002)
    for k, level in enumerate((.009, .035, .10, .25, .55)):
        np.testing.assert_allclose(s["clean"][:,m[f"gray_{k}"]], level, atol=1e-6)
    planes = pack(s["clean"])
    for k, level in enumerate((.012,.021,.021,.032)):
        np.testing.assert_allclose(planes[..., k][:,pack(m["wall"])[..., k]], level, atol=1e-6)


def test_regeneration_is_exact(holdout):
    repeat = make_holdout(holdout["variant"])
    for key in ("clean","signal","flow","visible"):
        np.testing.assert_array_equal(holdout[key], repeat[key])
    for label, expected in holdout["masks"].items():
        np.testing.assert_array_equal(expected, repeat["masks"][label])


def test_unknown_holdout_fails():
    with pytest.raises(ValueError):
        make_holdout("other")
