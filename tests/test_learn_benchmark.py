"""Controlled scalar examples for the learned-method comparison. No E8 call is made."""
from types import SimpleNamespace

import numpy as np
import pytest

from learn import benchmark as b
from nightburst.metrics import luma
from nightburst.sensor import pack, develop


def test_locked_grid_and_deployment_order():
    cfg = b.config()
    keys = list(b.conditions(cfg))
    assert len(set(keys)) == len(keys) == 28
    assert [k for k in keys if b._is_main(k, cfg)] == [
        ("E0", 1, 1.), ("E7", 8, 1.), ("R2", 8, 1.), ("E8", 8, 1.)]
    for method in ("E7", "R2", "E8"):
        assert [tau for m, n, tau in keys if m == method and n == 8] == [.5, .75, 1., 1.5, 2., 3., 4.]
        assert [(n, t) for m, n, t in keys if m == method and n < 8] == [(2, 1.), (4, 1.)]


def test_prepare_once_only_per_enabled_subset(monkeypatch):
    geom = {"values": np.zeros((8, 6, 6, 4), np.float32)}
    prepared = []
    def prepare(g, ref, indices):
        assert g is geom and ref == 3
        prepared.append(indices)
        return SimpleNamespace(result=lambda tau: (len(indices), tau))
    monkeypatch.setattr(b, "_prepare", prepare)
    keys = [k for k in b.conditions(b.config()) if k[0] == "E8"]
    assert [r for r, ids in b._solve(geom, 3, keys)] == [(n, t) for _, n, t in keys]
    assert prepared == [[3, 4], [2, 3, 4, 5], list(range(8))]


def _row(method, sigma, bias, count=8):
    return dict(method=method, count=count, wall_sigma=sigma, edge_mae=bias,
                motion_mae=2*bias, edge_sigma=.5*bias, sign_contrast=1., edge_px=2.)


def test_interpolation_ignores_other_counts_and_does_not_require_monotone_tau():
    rows = [_row("R2", 5, 10), _row("R2", 1, 2), _row("R2", 3, 80, count=4),
            _row("E8", 2, 2), _row("E8", 4, 5), _row("E8", 4, 7), _row("E7", 3, 999)]
    match = b.matched(rows)
    assert (match["low"], match["sigma"], match["high"]) == (2, 3, 4)
    assert match["interpolated"]["R2"]["edge_mae"] == 6.
    assert match["interpolated"]["E8"]["edge_mae"] == 4.
    assert match["interpolated"]["E8"]["motion_mae"] == 8.
    assert match["ratio"] == pytest.approx(2/3) and match["delta"] == -2.
    assert match == b.matched(rows[::-1])


def test_disjoint_curves_never_extrapolate_and_touching_endpoint_is_allowed():
    rows = [_row("R2", 1, 2), _row("R2", 4, 7)]
    assert b.matched(rows) is None
    assert b.matched(rows + [_row("E8", 4.001, 8)]) is None
    hit = b.matched(rows + [_row("E8", 4, 5)])
    assert hit["sigma"] == 4 and hit["ratio"] == pytest.approx(5/7)
    assert b.matched([_row("R2", 4, 0), _row("E8", 4, 1)])["ratio"] is None


def test_jackknife_matches_direct_deletions_of_shared_observations():
    rng = np.random.default_rng(111)
    shape = (8, 9)
    truth = rng.uniform(.01, .2, shape)
    x = truth + rng.normal(.01, .03, (4, 12, *shape))
    data = dict(truth=truth, outputs=x)
    for k in ("wall", "moving_edge", "moving_dark", "motion", "valid"):
        data[k] = rng.random(shape) > .33
    result = b.paired(data)
    for key, region in (("edge_sigma", "moving_edge"), ("edge_mae", "moving_edge"),
                        ("motion_mae", "motion"), ("dark_sigma", "moving_dark"), ("wall_sigma", "wall")):
        use = data["valid"] & data[region]
        def stat(images):
            y = images[:, use]
            if key.endswith("sigma"):
                return y.std(axis=0, ddof=1).mean()
            return abs(y.mean(axis=0) - truth[use]).mean()
        a, c = stat(x[2]), stat(x[3])
        assert result[key]["ratio"] == pytest.approx(c / a)
        assert result[key]["delta"] == pytest.approx(c - a)
        deleted = []
        for j in range(12):
            base, estimate = (stat(np.delete(images, j, axis=0)) for images in x[2:])
            deleted.append([estimate / base, estimate - base])
        for col, name in enumerate(("ratio_se", "delta_se")):
            leave = np.asarray(deleted)[:, col]
            se = np.sqrt(11/12 * ((leave-leave.mean())**2).sum())
            assert result[key][name] == pytest.approx(se)


def test_flat_phase_signed_drift_and_per_seed_psnr():
    h, w = 20, 24
    y, x = np.indices((h, w))
    truth = np.where(x < w//2, .125, .625).astype(np.float32)
    valid = y > 0
    data = dict(truth=truth, valid=valid, wall=x < 7, motion=y > 2, moving_edge=abs(x-12) < 2,
                moving_dark=x < 5, flat=y < 8, edge=y > 7, sign=y > 10)
    shift = np.array([1., -2., 3., -4.]) / 1024
    bias = shift[(y % 2)*2 + (x % 2)]
    draws = truth + bias + np.array([-1., 0., 1.])[:, None, None] / 1024
    draws[:, ~valid] = 1.
    draws = draws.astype(np.float32)[None]
    values = dict(outputs=draws, neff=np.full_like(draws, 4.), ref_weight=np.full_like(draws, .25),
                  fallback=np.zeros_like(draws, bool))
    row, records = b._summarize(data, values, 0, "mini", ("E8", 8, 1.),
                                luma(develop(pack(truth))), [44, 45, 46])
    assert [row[k] for k in ("shift_r", "shift_gr", "shift_gb", "shift_b")] == list(shift)
    assert row["edge_sigma"] == pytest.approx(1/1024)
    assert row["edge_mae"] == pytest.approx(abs(bias[valid & data["moving_edge"]]).mean())
    scores = [-10*np.log10(np.square(image[valid].astype(float)-truth[valid]).mean()) for image in draws[0]]
    assert [d["psnr_db"] for d in records] == pytest.approx(scores)
    assert row["psnr_db"] == pytest.approx(np.mean(scores))


def test_motion_reference_threshold_inclusive_and_identity_rate_separate():
    x = np.zeros((4, 1, 1, 6), np.float32)
    x[-1, 0, 0] = [0., .25, .125, 0., .9, .9]
    data = dict(outputs=x, ref_weight=np.ones_like(x),
                valid=np.array([[1, 1, 1, 1, 0, 1]], bool),
                motion=np.array([[1, 1, 1, 1, 1, 0]], bool))
    data["ref_weight"][-1, 0, 0] = [.5, .95, .94, .99, 1., 1.]
    row = dict(motion_neff=2., edge_neff=1.5, edge_ref_weight=.3, fallback_rate=.12)
    result = b.collapse(data, row)
    assert result["ref_only_rate"] == .5
    assert result["motion_ref_ge_95_rate"] == .5
    assert result["motion_ref_weight"] == pytest.approx(.845)
    assert result["mean_abs_change"] == .375 / 4
    assert result["max_abs_change"] == .25
