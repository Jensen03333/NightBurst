"""Independent, pointwise float64 audit of guided temporal weights on tiny arrays."""
from math import fsum, isfinite, sqrt

import numpy as np
import pytest

from contour.fusion import fuse


def _scalar(g, ref, tau, indices):
    """Evaluate the normalized likelihood with scalar arithmetic and explicit neighbours."""
    n, h, w, _ = g["values"].shape
    enabled = list(range(n)) if indices is None else indices
    weights = np.zeros((n, h, w, 4), np.float64)
    z = np.zeros_like(weights)
    image = np.zeros((h, w, 4), np.float64)
    neff = np.zeros_like(image)
    invalid = np.zeros_like(image, bool)
    fallback = np.zeros_like(invalid)

    def observation(i, p):
        key = (i, *p)
        u, v = float(g["values"][key]), float(g["variance"][key])
        valid = bool(g["valid"][key]) and isfinite(u) and isfinite(v) and v >= 0
        if i == ref and "saturated" in g and g["saturated"][key]:
            valid = False
        return (u if isfinite(u) else 0.), v, valid

    def confidence(i, p):
        if i == ref or "consistency" not in g:
            return 1.
        c = float(g["consistency"][i, p[0], p[1]])
        return min(1., max(0., c)) if isfinite(c) else 0.

    def residual(i, pos):
        u, v, ok = observation(i, pos)
        r, vr, good = observation(ref, pos)
        if ok and good:
            return abs(u-r) / sqrt(v+vr+1.e-12)
        return None

    for p in np.ndindex(h, w, 4):
        y, x, phase = p
        neighbours = [(row, col, phase)
                      for row in range(max(y-1, 0), min(y+2, h))
                      for col in range(max(x-1, 0), min(x+2, w))
                      if (row, col) != (y, x)]
        r, vr, good = observation(ref, p)
        invalid[p] = not good
        image[p] = r
        if "saturated" in g and g["saturated"][(ref, *p)]:
            continue

        if good:
            # Evaluate a weighted mean directly instead of accumulating a correction.
            support = [(1., r)]
            for q in neighbours:
                neighbour, _, usable = observation(ref, q)
                if usable:
                    d = abs(neighbour-r) / (2.8 * sqrt(vr+1.e-12))
                    support.append((1. / (1. + min(d, 1.e6)**4), neighbour))
            anchor = fsum(a*u for a, u in support) / fsum(a for a, _ in support)

        mass = {}
        for i in enabled:
            u, vi, ok = observation(i, p)
            if not ok:
                continue
            value = confidence(i, p) / max(vi, 1.e-10)
            if good:
                distance = abs(u-anchor) / (tau * sqrt(vi+vr+1.e-12))
                d = min(distance, sqrt(1.e15))
                value /= 1. + .4*d**2 + (d/1.6)**4
                if i != ref:
                    z[(i, *p)] = residual(i, p)
                    ring = [residual(i, q) for q in neighbours]
                    energy = [min(e, 4.)**2 for e in ring if e is not None]
                    if energy:
                        excess = max(0., fsum(energy)/len(energy) - 1.2)
                        value /= 1. + .05*excess**2
            if value > 0.:
                mass[i] = value
        fallback[p] = good and not any(i != ref for i in mass)
        if mass:
            total = fsum(mass.values())
            for i, m in mass.items():
                weights[(i, *p)] = m / total
            neff[p] = 1. / fsum((m/total)**2 for m in mass.values())
            image[p] = fsum(observation(i, p)[0] * (m/total) for i, m in mass.items())
    return dict(weights=weights, image=image, neff=neff, z=z, invalid=invalid, fallback=fallback)


def _compare(g, ref, tau=1., indices=None):
    for a in g.values():
        a.flags.writeable = False
    expected = _scalar(g, ref, tau, indices)
    actual = fuse(g, ref, tau=tau, indices=indices)
    for key in ("invalid", "fallback"):
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
    for key in ("z", "image", "weights", "neff"):
        np.testing.assert_allclose(actual[key], expected[key], atol=1.e-6, rtol=1.e-5, err_msg=key)
    for key in ("weights", "neff", "z"):
        assert np.all(actual[key][expected[key] == 0] == 0), key
    return actual


def _tiny(h=4, w=5):
    rng = np.random.default_rng(531)
    shape = (5, h, w, 4)
    # Distinct colour baselines and nonuniform precision expose accidental phase mixing.
    values = rng.normal([.018, .072, .234, .513], .025, shape).astype(np.float32)
    variance = rng.uniform(.00008, .0005, shape).astype(np.float32)
    return dict(values=values, variance=variance, valid=np.ones(shape, bool))


@pytest.mark.parametrize(("tau", "indices"), [
    (1., None), (.57, [4, 2, 0, 3]), (2.8, [2, 1, 4]), (1.3, [2]),
])
def test_masked_likelihood_and_selected_diagnostics(tau, indices):
    g = _tiny()
    u, v, ok = g["values"], g["variance"], g["valid"]
    saturated = g["saturated"] = np.zeros_like(ok)
    c = g["consistency"] = np.linspace(-.15, 1.15, 100, dtype=np.float32).reshape(5, 4, 5)
    c[2] = np.nan  # The reference has unit confidence, regardless of this field.
    c[0, 2, 4], c[1, 0, 2], c[4, 2, 3] = np.inf, -np.inf, np.nan
    c[:, 3, 4] = 0.
    ok[:, 0, 1, 1] = False
    ok[2, 1, 2, 0] = False
    ok[0, ::2, ::2, 0] = False
    u[2, 0, 0, 0], saturated[2, 0, 0, 0] = 1., True
    u[2, 2, 2, 1], u[0, 0, 3, 2] = np.nan, np.inf
    v[2, 2, 1, 1], v[1, 1, 2, 2] = -1., np.inf
    v[0, 3, 2, 3], v[4, 1, 2, 0] = np.nan, 0.
    actual = _compare(g, 2, tau, indices)
    assert actual["image"][0, 0, 0] == 1.
    assert actual["invalid"][0, 0, 0] and actual["neff"][0, 0, 0] == 0.
    assert actual["fallback"][3, 4].all()
    np.testing.assert_array_equal(actual["image"][3, 4], u[2, 3, 4])


@pytest.mark.parametrize(("height", "width"), [(1, 1), (1, 5), (4, 1), (2, 2), (3, 4)])
def test_truncated_windows_without_optional_inputs(height, width):
    _compare(_tiny(height, width), ref=0, tau=.8)


def test_corner_guard_counts_only_usable_pairs_and_excludes_the_centre():
    u = np.zeros((2, 2, 2, 4), np.float32)
    v = np.full_like(u, .5)
    valid = np.ones_like(u, bool)
    # At the corner there are two valid neighbours. One difference is capped at four,
    # one is zero and the diagonal is unavailable. Mean energy must be 8, not 16/3.
    u[1, 0, 1, 0] = 9.
    u[1, 1, 1, 0] = 8.
    valid[1, 1, 1, 0] = False
    result = _compare(dict(values=u, variance=v, valid=valid), 0)
    np.testing.assert_allclose(result["weights"][1, 0, 0], [1/(2+.05*(8-1.2)**2), .5, .5, .5],
                               rtol=1.e-6)


def test_minimum_tau_does_not_lose_effective_frame_count_to_underflow():
    u = np.full((2, 3, 3, 4), .5, np.float32)
    u[0, 1, 1], u[1, 1, 1] = 0., .95
    g = dict(values=u, variance=np.full_like(u, 1/16), valid=np.ones_like(u, bool))
    result = _compare(g, 0, tau=1.e-6)
    assert result["neff"][1, 1, 0] == pytest.approx(1.783616, abs=1.e-5)
