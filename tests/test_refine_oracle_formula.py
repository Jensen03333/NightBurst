"""Scalar checks of REFINE_METHOD.md, independent of the vector implementation."""
from math import fsum, isfinite, sqrt
from statistics import median

import numpy as np
import pytest

from refine.fusion import fuse


def _scalar(data, ref, method, tau, enabled):
    """Enumerate observations and clipped rings one CFA site at a time, in double precision."""
    u = data["values"]
    shape = u.shape[1:]
    weights = np.zeros(u.shape)
    blend, image, neff = (np.zeros(shape) for _ in range(3))
    invalid, fallback = (np.zeros(shape, bool) for _ in range(2))
    sites = {}
    for pos in np.ndindex(shape):
        y, x, _ = pos
        clipped = bool(data["saturated"][(ref, *pos)])
        readings = {}
        for i in enabled:
            idx = (i, *pos)
            a, v = float(u[idx]), float(data["variance"][idx])
            if not (data["valid"][idx] and isfinite(a) and isfinite(v) and v >= 0):
                continue
            if i == ref and clipped:
                continue
            c = 1. if i == ref else float(data["consistency"][i, y, x])
            readings[i] = a, v, c
        # Invalid-reference branches are evaluated separately from the gates.
        if ref not in readings:
            invalid[pos] = True
            if not clipped:
                for i, (_, v, c) in readings.items():
                    weights[(i, *pos)] = c / max(v, 1e-10)
            continue
        r, vr, _ = readings[ref]
        m = median(a for a, v, c in readings.values() if c >= .25)
        z, zm, precision = {}, {}, {}
        for i, (a, v, c) in readings.items():
            sd = sqrt(v + vr + 1e-12)
            z[i], zm[i] = abs(a-r)/sd, abs(a-m)/sd
            precision[i] = c / max(v, 1e-10)
        k = sum(i != ref and readings[i][2] >= .25 and zm[i] <= 2. for i in readings)
        sites[pos] = (abs(m-r)/sqrt(vr+1e-12), k, z, zm, precision)

    def ring(values):
        capped = [min(v*v, 16.) for v in values]
        return fsum(capped)/len(capped) if capped else 0.

    def ramp(a, lo, hi):
        return 1. if a <= lo else 0. if a >= hi else (hi-a)/(hi-lo)

    def gate(distance):
        return 1. / (1. + (distance/tau)**2)

    for pos, (d, k, z, zm, precision) in sites.items():
        y, x, colour = pos
        neighbours = [sites[(yy, xx, colour)] for yy in range(y-1, y+2)
                      for xx in range(x-1, x+2)
                      if (yy, xx) != (y, x) and (yy, xx, colour) in sites]
        if method == "R1":
            local = ring(entry[0] for entry in neighbours if entry[1] > 0)
            support = 0. if k < 2 else .5 if k == 2 else 1.
            alpha = support * ramp(local, 1.8, 4.5) * ramp(d, 2.75, 4.25)
        else:
            alpha = float(method == "CTR")
        blend[pos] = alpha
        for i, p in precision.items():
            g = 1.
            if i != ref and method != "CTR":
                b = ring(entry[2][i] for entry in neighbours if i in entry[2])
                g /= sqrt(1. + (max(b-1.6, 0.)/2.5)**2)
                g /= sqrt(1. + (min(z[i], 100.)/4.)**4)
            weights[(i, *pos)] = p * g * ((1.-alpha)*gate(z[i]) + alpha*gate(zm[i]))

    for pos in np.ndindex(shape):
        w = weights[(slice(None), *pos)]
        total = fsum(w)
        image[pos] = u[(ref, *pos)]
        if total > 0:
            w /= total
            image[pos] = fsum(float(u[(i, *pos)])*w[i] for i in enabled if w[i] > 0)
            neff[pos] = 1. / fsum(p*p for p in w)
        fallback[pos] = not invalid[pos] and not any(w[i] > 0 for i in enabled if i != ref)
    return dict(weights=weights, blend=blend, image=image, neff=neff, invalid=invalid,
                fallback=fallback)


def _compare(data, ref, method, tau, enabled):
    expected = _scalar(data, ref, method, tau, enabled)
    actual = fuse(data, ref, method=method, tau=tau, indices=enabled)
    for name, a in expected.items():
        if a.dtype == bool:
            np.testing.assert_array_equal(actual[name], a, err_msg=name)
        else:
            np.testing.assert_allclose(actual[name], a, rtol=6e-6, atol=5e-7, err_msg=name)
    return actual


def _blank(n, h, w):
    shape = (n, h, w, 4)
    return dict(values=np.zeros(shape, "f4"), variance=np.full(shape, 1/64, "f4"),
                consistency=np.ones(shape[:3], "f4"), valid=np.ones(shape, bool),
                saturated=np.zeros(shape, bool))


@pytest.mark.parametrize("method", ["CTR", "GUARD", "R1"])
@pytest.mark.parametrize("seed,tau,enabled", [
    (712, .5, (0, 1, 2, 3, 4, 5, 6)), (718, 1., (6, 0, 4, 2)),
    (725, 2.5, (1, 2)), (727, 6., (2,))])
def test_every_sample_against_scalar_rules(method, seed, tau, enabled):
    rng = np.random.default_rng(seed)
    d = _blank(7, 4, 5)
    shape = d["values"].shape
    d["values"][:] = rng.normal(.04, .009, shape)
    d["variance"][:] = np.exp(rng.uniform(-12., -8., shape))
    d["consistency"][:] = rng.choice([0., .12, .249, .25, .47, .83, 1.], shape[:3])
    d["valid"][:] = rng.random(shape) > .16
    d["consistency"][2] = 0.  # The reference always has unit geometric reliability.
    d["valid"][2, 0, 0, :] = True
    d["saturated"][2, 0, 0, 0] = True
    d["values"][2, 0, 0, 0] = 1.
    d["valid"][:, -1, -1, 1] = False
    d["valid"][2, -1, -1, 1] = True
    d["variance"][0, 1, 0, 2] = -1.
    d["values"][6, 1, 1, 0] = np.nan
    out = _compare(d, 2, method, tau, enabled)
    assert out["image"][0, 0, 0] == 1. and not out["weights"][:, 0, 0, 0].any()
    assert out["neff"][0, 0, 0] == 0 and out["invalid"][0, 0, 0]
    assert out["fallback"][-1, -1, 1]
    if len(enabled) == 1:
        np.testing.assert_array_equal(out["image"], d["values"][2])


def test_blend_support_and_distance_ramp_with_an_empty_ring():
    d = _blank(4, 1, 1)
    d["values"][1:, 0, 0] = np.array([1., 2.75, 3.5, 4.25])/8.
    for n, scale in [(4, 1.), (3, .5), (2, 0.)]:
        actual = _compare(d, 0, "R1", 1., tuple(range(n)))
        np.testing.assert_allclose(actual["blend"][0, 0], np.array([1., 1., .5, 0.])*scale,
                                   rtol=0, atol=2e-7)


def test_corner_uses_only_eligible_same_colour_neighbours_and_excludes_itself():
    d = _blank(4, 2, 2)
    # Reference standard deviation 1/8. Three neighbours touch the top-left point.
    d["values"][1:, 0, 0] = 1/8
    d["values"][1:, 0, 1] = np.array([2., 2., 0., 8.])/8
    d["values"][1:, 1, 0] = np.array([2., 1.75, 0., 0.])/8
    d["values"][1:, 1, 1] = 10/8
    d["consistency"][1:, 1, 1] = .125  # k=0 there, excluded from B(d) but included in B(z).
    d["valid"][1:, 0, 1, 2] = False
    d["valid"][0, 1, 0, 2] = False
    actual = _compare(d, 0, "R1", 1., (0, 1, 2, 3))
    want = [(4.5-4.)/2.7, (4.5-(4.+1.75**2)/2)/2.7, 1., 0.]
    np.testing.assert_allclose(actual["blend"][0, 0], want, rtol=0, atol=3e-7)


@pytest.mark.parametrize("method", ["CTR", "GUARD", "R1"])
def test_low_confidence_can_contribute_but_cannot_vote_and_precision_is_bounded(method):
    d = _blank(5, 1, 1)
    d["consistency"][:, 0, 0] = [0., .25, .25, .249, 0.]
    d["values"][:, 0, 0, 0] = [0., .125, .125, .375, .75]
    d["variance"][:, 0, 0, 1] = [0., 1.e-11, 1.e-10, 2.e-10, 1.e-9]
    d["values"][3, 0, 0, 2] = 50.  # z exceeds the local suppression cap.
    out = _compare(d, 0, method, 1., tuple(range(5)))
    assert out["weights"][3, 0, 0, 0] > 0 and not out["weights"][4].any()
    if method == "R1":
        assert out["blend"][0, 0, 0] == .5
    # The capped sample contributes far less than the general absolute tolerance.
    raw = .249 / (1. + 50.**2/(1/32 + 1e-12))
    if method != "CTR":
        raw /= sqrt(1. + (100./4.)**4)
    assert out["weights"][3, 0, 0, 2] == pytest.approx(raw/(1.5+raw), rel=6e-6, abs=1e-14)


def test_support_includes_exactly_two_standard_deviations():
    d = _blank(4, 1, 1)
    # The first three readings are zero. The last has combined sigma 1/4.
    d["variance"][3] = 3/64
    d["values"][3, 0, 0] = [.49, .50, .51, .75]
    out = _compare(d, 0, "R1", 1., (0, 1, 2, 3))
    np.testing.assert_array_equal(out["blend"][0, 0], [1., 1., .5, .5])
