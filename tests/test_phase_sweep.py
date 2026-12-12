"""Checks for the isolated, exact-geometry two-frame control."""
import numpy as np
import pytest

from tools import phase_sweep as phases
from nightburst.sensor import unpack


def test_analytic_area_and_monotonicity():
    t = np.linspace(-2, 2, 513)
    response = phases.coverage(t)
    assert np.all(np.diff(response) >= 0)
    np.testing.assert_allclose(response + response[::-1], 1)
    np.testing.assert_allclose(phases.coverage([-.5625, -.25, 0., .25, .5625]), [0., .25, .5, .75, 1.])
    assert np.allclose(phases.sample(0)[phases.WALL], phases.LOW)


@pytest.mark.parametrize("dx", [-2, 0, 2])
def test_same_colour_integer_steps_keep_reference(dx):
    reg = phases.pair(dx)
    ok = unpack(reg["valid"][1])
    assert ok[phases.EDGE_ROI].all()
    if dx:
        assert not ok.all()
    for _, image, _ in phases.outputs(reg):
        np.testing.assert_allclose(image[ok], phases.sample(0)[ok], atol=1e-7)


@pytest.mark.parametrize("dx", [.5, 1., 1.5])
def test_variance_and_analytic_bilinear_weights(dx):
    reg = phases.pair(dx)
    phase = dx / 2
    exact = phases.sample(dx)
    warped = unpack(reg["values"][1])
    np.testing.assert_allclose(warped[:, :-2], (1-phase)*exact[:, :-2]+phase*exact[:, 2:], atol=1e-7)
    var_factor = (1-phase)**2 + phase**2
    np.testing.assert_allclose(unpack(reg["variance"][1])[:, :-2], var_factor*phases.SIGMA**2)


def test_half_phase_stroke_loss_and_gate_dependence():
    rows, traces = phases.sweep([1.], draws=8)
    result = {r["method"]: r for r in rows}
    assert len(traces) == len(phases.TRACE_X) * len(phases.METHODS)
    # Each neighbour on either side of the 1.25 px line covers 1/8 of the stroke height.
    for name, ratio in [("warp", 1/8), ("E4", 9/16), ("IV", 5/12)]:
        assert result[name]["stroke_center_ratio"] == pytest.approx(ratio, abs=1e-6)
    assert result["warp"]["edge_width_px"] == pytest.approx(2.6, abs=1e-5)
    assert result["E7"]["edge_width_px"] < result["E4"]["edge_width_px"]
    assert 1 < result["E7"]["edge_neff"] < 1.4
    for row in rows:
        if row["predicted_sigma"] is not None:
            assert row["flat_sigma"] == pytest.approx(row["predicted_sigma"], rel=.04)


def test_phase_mirroring_and_common_reference():
    rows, traces = phases.sweep([.5, 1., 1.5], draws=3)
    e0 = [r for r in rows if r["method"] == "E0"]
    assert len(set(r["flat_sigma"] for r in e0)) == 1
    for name in phases.METHODS:
        at = [r for r in rows if r["method"] == name]
        assert at[0]["edge_width_px"] == pytest.approx(at[2]["edge_width_px"], abs=1e-6)
    page = phases.report(rows, traces)
    assert page.count("<section data-shift=") == 3
    assert page.count("<svg") == 8
    assert '<section data-shift="1" >' in page
    assert "https://" not in page
    with pytest.raises(ValueError):
        phases.sweep([1.], draws=1)
