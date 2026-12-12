"""Independent kernel arithmetic, boundary cases and a two-plane translation."""
from types import SimpleNamespace

import numpy as np
import pytest

from nightburst.align import _resample_plane
from nightburst.pipeline import Capture, Pipeline
from subpixel import geometry as geo, motion


def sample(value, mix=.25, bad=None, shift=(.25, .5)):
    variance = (np.arange(value.size).reshape(value.shape)+1).astype(np.float32) / 100
    valid = np.ones_like(value, bool)
    if bad is not None:
        valid[bad] = False
    dx, dy = (np.full_like(value, t) for t in shift)
    outputs = np.empty_like(value), np.empty_like(value), np.empty_like(valid)
    _resample_plane(value, variance, valid, dx, dy, *outputs)
    original = [a.copy() for a in outputs]
    geo._upgrade(value, variance, valid, dx, dy, np.full_like(value, mix), *outputs)
    assert np.array_equal(outputs[2], original[2])
    return variance, original, outputs


@pytest.mark.parametrize("t", [0., .125, .25, .5, .9, 1.])
def test_keys_constant_and_linear_reproduction(t):
    for row in geo._weights(np.array(t)):
        assert sum(row) == pytest.approx(1.)
        assert np.dot(row, [-1, 0, 1, 2]) == pytest.approx(t)


@pytest.mark.parametrize("mix", [0., .125, .25, .5, 1.])
def test_variance_includes_shared_taps(mix):
    y, x = np.indices((7, 7), dtype=np.float32)
    value = x*x+3*y
    variance, linear, (u, v, valid) = sample(value, mix)
    # Explicit Keys weights at 1/4 and 1/2, independent of _weights.
    cubic = np.outer(np.array([-1, 9, 9, -1])/16., np.array([-9, 111, 29, -3])/128.)
    bilinear = np.outer([0, .5, .5, 0], [0, .75, .25, 0])
    taps = mix*cubic+(1.-mix)*bilinear
    assert valid[2, 2]
    assert u[2, 2] == pytest.approx((taps*value[1:5, 1:5]).sum(), rel=2.e-6)
    assert v[2, 2] == pytest.approx((taps*taps*variance[1:5, 1:5]).sum(), rel=2.e-6)
    assert u[0, 0] == linear[0][0, 0] and not valid[-1, -1]


@pytest.mark.parametrize("bad", [(1, 1), (2, 2), (3, 4)])
def test_bad_taps_never_rehabilitated(bad):
    value = np.arange(49, dtype=np.float32).reshape(7, 7)
    value[bad] = 1000.
    _, linear, actual = sample(value, bad=bad)
    assert all(a[2, 2] == b[2, 2] for a, b in zip(linear, actual, strict=True))
    assert actual[2][2, 2] == (bad != (2, 2))


def test_ringing_reverts_to_linear_variance_too():
    value = np.zeros((7, 7), np.float32)
    value[2:4, 2:4] = 1.
    _, linear, actual = sample(value)
    assert all(a[2, 2] == b[2, 2] for a, b in zip(linear, actual, strict=True))


@pytest.mark.parametrize("size", [(2, 4), (8, 8), (54, 70), (64, 96)])
@pytest.mark.parametrize("cfa", ["RGGB", "BGGR", "GBRG", "GRBG"])
def test_single_motion_fallback_and_reference(size, cfa):
    dn = np.full((2, *size), 250, np.uint16)
    dn[:, ::2, ::2] = 711
    dn[:, 1::2, 1::2] = 972
    c = Capture(dn, 1, cfa=cfa, origin=(1, 0))
    pipe = Pipeline(c)
    gs = geo.variants(pipe)
    assert not gs["E8H"]["layered"].any()
    for key, a in gs["E8G"].items():
        assert all(np.array_equal(a, g[key]) for g in gs.values())
    assert geo.project(pipe, motion=False, resample=False) is gs["E8G"]


def test_pairwise_layer_recovery_and_ablations():
    rng = np.random.default_rng(47)
    bg = rng.integers(100, 2400, size=(80, 104), dtype=np.uint16)
    fg = rng.integers(1100, 3700, size=(44, 44), dtype=np.uint16)
    images = []
    for x, y in [(0, 0), (8, -5), (-7, 6)]:
        a = bg.copy()
        a[18+y:62+y, 25+x:69+x] = fg
        images.append(np.repeat(np.repeat(a, 2, 0), 2, 1))
    cap = Capture(np.stack(images), 0)
    pipe = Pipeline(cap)
    untouched = {k: v.copy() for k, v in pipe.geometry("E7").items()}
    gs = geo.variants(pipe)
    assert np.array_equal(gs["FLOW"]["layered"], [False, True, True])
    for index, delta in [(1, (16, -10)), (2, (-14, 12))]:
        field = gs["E8H"]["flow"][index]
        assert np.linalg.norm(np.median(field[25:55, 32:62], axis=(0, 1))-delta) < .25
        assert np.linalg.norm(np.median(field[:, :12], axis=(0, 1))) < .25
    assert all(np.array_equal(untouched[k], v) for k, v in gs["E8G"].items())
    for key, flags in zip(gs, [(False, False), (True, False), (False, True), (True, True)], strict=True):
        single = geo.project(pipe, motion=flags[0], resample=flags[1])
        assert all(np.array_equal(single[k], a) for k, a in gs[key].items())
        assert all(np.array_equal(gs[key][k][0], untouched[k][0]) for k in ("values", "variance", "valid"))
    two = geo.project(Pipeline(Capture(cap.dn[:2], 0)))
    assert all(np.array_equal(two[k], v[:2]) for k, v in gs["E8H"].items())


def test_epe_truth_domain_ignores_predicted_validity_and_occlusion():
    left = np.indices((4, 4))[1] < 2
    cap = SimpleNamespace(cfa="RGGB", origin=(0, 0), ref=0)
    visible = np.ones((2, 4, 4), bool)
    visible[1, 0, 0] = False
    mixed = np.zeros_like(left)
    mixed[1, 0] = True
    truth = np.zeros((2, 4, 4, 2), np.float32)
    truth[1, :2, 0] = 789
    truth[1, 2, 1] = (3, 4)
    scene = dict(visible=visible, flow=truth, masks=dict(person=left, mixed=mixed, moving_edge=left))
    g = dict(flow=np.zeros((2, 2, 2, 2), np.float32), valid=np.zeros((2, 2, 2, 4), bool))
    result = motion.measure(scene, {"E8G": g, "FLOW": g}, cap)
    assert result["FLOW"] == result["E8G"] == {"moving": 5/6, "static": 0., "subject": 5/6}
    scene["visible"][:] = False
    with pytest.raises(ValueError):
        motion.measure(scene, {"E8G": g, "FLOW": g}, cap)
