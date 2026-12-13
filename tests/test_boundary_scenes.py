"""Independent support, sample-integration and motion checks. No noisy input or estimator."""
import numpy as np
import pytest

from boundary.scenes import _busker, _rover, make_scene
from contour.benchmark import _points
from learn.benchmark import REGIONS
from nightburst.metrics import edge_width, sign_contrast
from nightburst.sensor import pack


@pytest.fixture(scope="module", params=["busker", "rover"])
def study(request):
    name = request.param
    maker, speed = (_busker, (-10.25, -3.50)) if name == "busker" else (_rover, (9.25, 3.75))
    b, a, _ = maker()
    expected = (np.arange(8)-3)[:, None]*np.array(speed)
    return make_scene(name), np.asarray(b.img), np.asarray(a.img), expected


def _coverage(alpha, delta):
    """Accumulate actual subpixel samples by destination, without resampling images."""
    y, x = np.nonzero(alpha)
    dx, dy = delta*4
    assert int(dx) == dx and int(dy) == dy
    u, v = (x+int(dx))//4, (y+int(dy))//4
    assert u.min() > 0 and u.max() < 319 and v.min() > 0 and v.max() < 191
    return np.bincount(v*320+u, weights=alpha[y, x], minlength=192*320).reshape(192, 320)/(255.*16)


def _linear_table():
    t = np.arange(256)/255.
    values = np.where(t <= .04045, t/12.92, ((t+.055)/1.055)**2.4)
    values[-1] = 1.28
    return values


def test_burst_fields_and_reference(study):
    s, _, _, expected = study
    assert s["ref"] == 3 and s["cfa"] == "RGGB"
    assert s["signal"].shape == s["clean"].shape == s["visible"].shape == (8, 192, 320)
    assert s["flow"].shape == (8, 192, 320, 2)
    assert s["visible"].dtype == bool and s["visible"][3].all()
    assert not s["flow"][3].any() and not s["shake"][3].any()
    for key in ("signal", "clean", "flow", "shake", "travel", "walk", "flicker"):
        assert s[key].dtype == np.float32 and np.isfinite(s[key]).all()
    np.testing.assert_array_equal(s["travel"], expected)
    np.testing.assert_array_equal(s["walk"], expected[:, 0])
    np.testing.assert_array_equal(s["flicker"], np.ones(8))
    np.testing.assert_array_equal(s["clean"], s["signal"].clip(max=1.))
    assert 0. <= s["signal"].min() < 1. < s["signal"].max()
    for region in s["masks"].values():
        assert region.shape == (192, 320) and region.dtype == bool and region.any()


def test_occupancy_occlusion_and_camera_convention(study):
    s, _, a, expected = study
    stack = np.stack([_coverage(a[..., 3], shift) for shift in expected])
    present = stack >= .5
    subject = present[3]
    partial = (stack[3] > 0.) & (stack[3] < 1.)
    m = s["masks"]
    for key, truth in dict(person=subject, mixed=partial, swept=present.any(0),
                           motion=(present != subject).any(0), occluded=~subject & present.any(0),
                           revealed=subject & ~present.all(0)).items():
        np.testing.assert_array_equal(m[key], truth)
    x0, y0 = s["points"]["motion"]
    assert m["occluded"][y0, x0] and not partial[y0, x0]
    np.testing.assert_array_equal(np.flatnonzero(~s["visible"][:, y0, x0]), [4, 5, 6, 7])
    y, x = np.indices(subject.shape)
    for i, (shake, travel) in enumerate(zip(s["shake"], expected, strict=True)):
        target = np.stack([x, y], -1) + shake + subject[..., None]*travel
        np.testing.assert_array_equal(s["flow"][i], target-np.stack([x, y], -1))
        inside = ((target >= 0) & (target <= (319, 191))).all(-1)
        if i != 3:
            pure = inside & ~partial & (subject | (stack[i] == 0.))
            np.testing.assert_array_equal(s["visible"][i], pure)
            np.testing.assert_array_equal(pure & subject, subject & ~partial)


def test_large_small_subjects_and_boundary_support(study):
    s, _, a, _ = study
    m = s["masks"]
    large = s["variant"] == "busker"
    if large:
        assert .09 <= m["person"].mean() <= .20
    else:
        assert .009 <= m["person"].mean() <= .02
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(m["person"], 2), (5, 5))
    core, outer = windows.all((-2, -1)), windows.any((-2, -1))
    np.testing.assert_array_equal(m["moving_edge"], outer ^ core)
    pure = m["person"] & ~m["mixed"]
    assert (pure & m["moving_edge"]).sum() > (1000 if large else 200)
    assert pack(pure).all(-1).sum() > (1000 if large else 120)
    assert not (core & m["mixed"]).any()
    y, x = np.where(core)
    dy, dx = np.indices((4, 4))
    samples = a[4*y[:, None, None]+dy, 4*x[:, None, None]+dx, :3]
    mean = _linear_table()[samples].mean((1, 2))
    dark = np.zeros_like(core)
    dark[y, x] = (mean < .065).all(-1)
    np.testing.assert_array_equal(m["moving_dark"], dark)
    assert dark.sum() > (2000 if large else 100)


def test_cfa_samples_and_calibration_clearance(study):
    s, b, a, steps = study
    lut = _linear_table()
    m = s["masks"]
    targets = np.logical_or.reduce([m[k] for k in ("sign", "edge", "wall", "flat")])
    guard = np.lib.stride_tricks.sliding_window_view(np.pad(targets, 3), (7, 7)).any((-2, -1))
    dy, dx = np.indices((4, 4))
    assert not (guard & m["swept"]).any()
    for i, (shake, offset) in enumerate(zip(s["shake"], steps, strict=True)):
        occ = _coverage(a[..., 3], shake+offset)
        assert not ((occ > 0.) & guard).any()
        # Evaluate every cell straddling an edge plus a sample of the opaque interior.
        ix = np.r_[np.flatnonzero((occ > 0.) & (occ < 1.)), np.flatnonzero(occ == 1.)[::7]]
        y, x = np.unravel_index(ix, (192, 320))
        phase = (y % 2+x % 2)[:, None, None]
        sy, sx = y[:, None, None]*4+dy, x[:, None, None]*4+dx
        ax, ay = ((shake+offset)*4).astype(int)
        bx, by = (shake*4).astype(int)
        fg = lut[a[sy-ay, sx-ax, phase]]
        bg = lut[b[sy-by, sx-bx, phase]]
        alpha = a[sy-ay, sx-ax, 3]/255.
        raw = (alpha*fg + (1.-alpha)*bg).mean((1, 2))
        np.testing.assert_allclose(s["signal"][i, y, x], raw, atol=2.e-7, rtol=1.e-6)


def test_static_targets_and_truth_selected_points(study):
    s, _, _, _ = study
    m, v = s["masks"], s["signal"]
    for k in ("wall", "flat", "edge", "sign"):
        assert s["visible"][:, m[k]].all()
    for j, level in enumerate([.009, .035, .10, .25, .55]):
        np.testing.assert_allclose(v[:, m[f"gray_{j}"]], level, atol=1.e-6)
    y, x = np.nonzero(m["wall"])
    wall = np.array([[.012, .021], [.021, .032]])[y % 2, x % 2]
    np.testing.assert_allclose(v[:, y, x], np.broadcast_to(wall, (8, len(x))), atol=1.e-6)
    assert 1. < edge_width(s["clean"][3], m["edge"]) < 2.
    assert sign_contrast(s["clean"][3], m["sign"]) > .8
    valid = v[3] < 1.
    assert all((valid & m[k]).any() for k in REGIONS)
    points = _points(s, valid)
    assert set(points) == {"motion", "sign", "wall", "dark", "contour"}
    for key, (x, y) in points.items():
        mask = dict(dark="moving_dark", contour="moving_edge").get(key, key)
        assert valid[y, x] and m[mask][y, x]


def test_generation_reproducible(study):
    s, _, _, _ = study
    other = make_scene(s["variant"])
    for k in ("signal", "visible", "flow", "shake"):
        np.testing.assert_array_equal(other[k], s[k])
    for k, m in s["masks"].items():
        np.testing.assert_array_equal(other["masks"][k], m)


@pytest.mark.parametrize("name", ["courier", "balloon", "mini", ""])
def test_unknown_name_rejected(name):
    with pytest.raises(ValueError):
        make_scene(name)
