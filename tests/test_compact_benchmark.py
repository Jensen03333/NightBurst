"""Miniature synthetic arrays only. Neither learned model nor any evaluation scene is used."""
import numpy as np
import pytest

from compact import benchmark as b


def test_archive_condition_indices_and_defaults():
    cfg = b.config()
    keys = b.conditions(cfg)
    assert keys == [("E0", 1, 1.)] + [(m, n, 1.) for m in ("E7", "R2", "E8", "E8F")
                                    for n in (2, 4, 8)]
    assert [i for i, k in enumerate(keys) if b.prior._is_main(k, cfg)] == [0, 3, 6, 9, 12]
    with pytest.raises(ValueError):
        b.conditions(dict(cfg, counts=[4, 2, 8]))


def test_paired_comparisons_target_different_full_burst_baselines():
    use = np.ones((2, 4), bool)
    stack = np.full((13, 5, 2, 4), .75)
    signal = np.array([1., 9., 5., 4., 2.])[:, None, None] / 128.
    stack[6], stack[9], stack[12] = signal, 2*signal, .5*signal
    data = dict(outputs=stack, truth=np.zeros_like(use, float), valid=use, wall=use,
                moving_dark=use, moving_edge=use, motion=use)
    main = dict(E0=0, E7=3, R2=6, E8=9, E8F=12)
    for base, factor in (("R2", 1.), ("E8", 2.)):
        pairs = b._paired(data, main, base)
        assert len(pairs) == 5
        for field, result in pairs.items():
            metric = signal.mean() if field.endswith("_mae") else signal.std(ddof=1)
            assert result["ratio"] == pytest.approx(.5/factor)
            assert result["delta"] == pytest.approx((.5-factor)*metric)
            assert result["ratio_se"] == pytest.approx(0.)
            assert result["delta_se"] > 0.


def _input():
    rng = np.random.default_rng(518)
    u = rng.uniform(.1, .125, (8, 4, 6, 4)).astype(np.float32)
    ok = np.ones_like(u, bool)
    ok[3, 0, 0, 0] = False
    u[3, 0, 0, 0] = 1.
    ok[0, 2, 1, 3] = False
    c = np.ones(u.shape[:-1], np.float32)
    c[4, 2, 1] = 0.
    return dict(values=u, valid=ok, saturated=~ok, variance=np.full_like(u, .00005), consistency=c)


def test_one_immutable_projection_and_correct_enabled_frames(monkeypatch):
    projection, calls = _input(), []
    def stand_in(g, ref, method, tau, indices):
        assert g is projection and all(not a.flags.writeable for a in g.values())
        calls.append((method, ref, tau, indices))
        result = b.prior.r2(g, ref, tau=tau, indices=indices)
        if len(indices) < 8:
            # Only the eight-frame diagnostic is compared to E7.
            result["z"][0] = 123.
        return result
    monkeypatch.setattr(b, "_learned", stand_in)
    data = b.prior._allocate(13, 1, (8, 12))
    error = b._draw(projection, 3, b.conditions(b.config()), data, 0)
    assert error < 2.e-6
    assert calls == [(m, 3, 1., selected) for m in ("E8", "E8F")
                     for selected in ([3, 4], [2, 3, 4, 5], list(range(8)))]
    for key in ("outputs", "neff", "ref_weight", "fallback"):
        assert np.array_equal(data[key][4:7], data[key][10:13])
    assert not data["ref_weight"][:, 0, 0, 0].any()


@pytest.mark.parametrize("error,pattern", [("z", "residual mismatch"), ("disabled", "Disabled"),
                                           ("confidence", "Zero-confidence"), ("invalid", "invalid contribution")])
def test_bad_full_residual_and_illegal_contributions_fail(monkeypatch, error, pattern):
    def broken(g, ref, method, tau, indices):
        result = b.prior.r2(g, ref, tau=tau, indices=indices)
        if method == "E8F":
            if error == "z":
                result["z"][0, 1, 1, 3] += 1.
            elif error == "disabled" and len(indices) == 2:
                result["weights"][7, 1, 1, 3] = .125
            elif error == "confidence":
                result["weights"][4, 2, 1, 3] = .125
            elif error == "invalid" and len(indices) == 8:
                result["weights"][0, 2, 1, 3] = .125
        return result
    monkeypatch.setattr(b, "_learned", broken)
    with pytest.raises(ValueError, match=pattern):
        b._draw(_input(), 3, b.conditions(b.config()), b.prior._allocate(13, 1, (8, 12)), 0)
