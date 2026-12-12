"""Check the physical holdout labels without running any alignment or fusion methods."""
import numpy as np
import pytest

from contour.scenes import _translate, make_holdout
from nightburst.metrics import edge_width, sign_contrast
from nightburst.sensor import pack


@pytest.fixture(scope="module", params=("ferry", "market"))
def scene(request):
    return make_holdout(request.param)


def test_scene_contract(scene):
    signal = scene["signal"]
    assert signal.shape == (8,192,320) and signal.dtype == np.float32
    assert scene["ref"] == 3 and scene["cfa"] == "RGGB"
    assert np.isfinite(signal).all() and 0 <= signal.min() < 1 < signal.max()
    np.testing.assert_array_equal(scene["clean"], np.minimum(signal,1.))
    assert scene["flow"].shape == (*signal.shape,2)
    assert scene["flow"].dtype == np.float32
    assert scene["visible"].shape == signal.shape
    assert scene["visible"].dtype == bool
    assert scene["visible"][3].all() and not scene["flow"][3].any()
    assert all(m.shape == signal.shape[1:] and m.dtype == bool and m.any()
               for m in scene["masks"].values())
    for label, (x,y) in scene["points"].items():
        assert scene["masks"][label][y,x]


def _windows(mask):
    return np.lib.stride_tricks.sliding_window_view(np.pad(mask,2), (5,5))


def test_edge_and_dark_definitions(scene):
    m = scene["masks"]
    blocks = _windows(m["person"])
    interior = blocks.all(axis=(-1,-2))
    band = blocks.any(axis=(-1,-2)) & ~interior
    np.testing.assert_array_equal(band,m["moving_edge"])
    assert not np.any(m["moving_dark"] & (~interior | m["mixed"]))
    assert scene["signal"][3,m["moving_dark"]].max() < .065
    assert m["moving_dark"].sum() > 2000 and band.sum() > 3000
    np.testing.assert_array_equal(m["motion"],m["occluded"] | m["revealed"])


def test_relative_motion_and_visibility(scene):
    m = scene["masks"]
    ferry = scene["variant"] == "ferry"
    step = np.array([8.5,0.] if ferry else [-10.25,1.5])
    relative = (np.arange(8)-3)[:,None]*step
    np.testing.assert_array_equal(scene["travel"],relative)
    np.testing.assert_array_equal(scene["walk"],relative[:,0])
    np.testing.assert_array_equal(scene["flow"][:,4,201],scene["shake"])
    inside = m["person"] & ~m["mixed"]
    combined = scene["shake"]+relative
    np.testing.assert_array_equal(scene["flow"][:,inside],np.broadcast_to(
        combined[:,None], scene["flow"][:,inside].shape))
    assert scene["visible"][:,inside].all()
    assert not scene["visible"][np.arange(8) != 3][:,m["mixed"]].any()
    x,y = scene["points"]["motion"]
    assert m["occluded"][y,x] and not m["mixed"][y,x]
    hidden = np.flatnonzero(~scene["visible"][:,y,x])
    np.testing.assert_array_equal(hidden,[4,5,6,7] if ferry else [5,6,7])
    # Rounded forward projections of a safe interior sample stay on the dark material.
    yy,xx = np.nonzero(_windows(m["moving_dark"]).all(axis=(-1,-2)))
    assert yy.size > 1000
    for i,(dx,dy) in enumerate(np.rint(combined).astype(int)):
        assert scene["signal"][i,yy+dy,xx+dx].max() < .065


def test_targets_are_unoccluded_and_in_the_correct_phase(scene):
    m = scene["masks"]
    for key in ("wall","edge","sign","flat"):
        assert not (m[key]&m["swept"]).any()
        assert scene["visible"][:,m[key]].all()
    planes = pack(scene["clean"])
    for k, level in enumerate((.012,.021,.021,.032)):
        np.testing.assert_allclose(planes[...,k][:,pack(m["wall"])[...,k]],level,atol=1e-6)
    for k, level in enumerate((.009,.035,.10,.25,.55)):
        np.testing.assert_allclose(scene["signal"][:,m[f"gray_{k}"]],level,atol=1e-6)
    assert sign_contrast(scene["clean"][3],m["sign"]) > .75


def test_camera_direction_measured_from_integrated_step(scene):
    region = scene["masks"]["edge"]
    assert 1 < edge_width(scene["clean"][3],region) < 2
    y,x = np.where(region)
    patch = scene["signal"][:,y.min():y.max()+1,x.min():x.max()+1]
    # The area under a dark-to-light edge decreases by its rightward shift times contrast.
    measured = (patch[3] - patch).sum(axis=2).mean(axis=1) / (.28-.025)
    slope = .19 if scene["variant"] == "ferry" else -.21
    predicted = scene["shake"][:,0]-slope*scene["shake"][:,1]
    np.testing.assert_allclose(measured,predicted,atol=.002)


def test_exact_regeneration(scene):
    again = make_holdout(scene["variant"])
    for key in ("signal","flow","visible"):
        np.testing.assert_array_equal(again[key],scene[key])
    for key,expected in scene["masks"].items():
        np.testing.assert_array_equal(again["masks"][key],expected)


@pytest.mark.parametrize("delta", [(0,0),(2,0),(-1,3),(1,-1),(-2,-2)])
def test_integer_translation_has_no_wraparound(delta):
    a = np.arange(1,43).reshape(7,6)
    target = np.zeros_like(a)
    dx,dy = delta
    for y,x in np.ndindex(a.shape):
        if 0 <= x+dx < a.shape[1] and 0 <= y+dy < a.shape[0]:
            target[y+dy,x+dx] = a[y,x]
    np.testing.assert_array_equal(_translate(a,delta),target)


def test_no_unknown_scene_fallback():
    with pytest.raises(ValueError):
        make_holdout("rain")
