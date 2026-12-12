"""Small-array contract tests. No learned model or evaluation artwork is used."""
import numpy as np
import pytest

from steady import benchmark as b


def test_sixteen_conditions_extend_the_archive_without_reordering():
    cfg = b.config()
    keys = b.conditions(cfg)
    assert keys[:13] == b.compact.conditions(dict(cfg, methods=["E0", "E7", "R2", "E8", "E8F"]))
    assert keys[13:] == [("E8G", n, 1.) for n in (2, 4, 8)]
    assert [i for i, (_, n, _) in enumerate(keys) if n in (1, 8)] == [0, 3, 6, 9, 12, 15]
    assert cfg["repeats"] * len(keys) * len(cfg["eval_scenes"]) == 576
    with pytest.raises(ValueError):
        b.conditions(dict(cfg, methods=cfg["methods"][::-1]))


def test_lantern_has_new_role_but_uses_previous_source(monkeypatch):
    setting = b.config()["eval_scenes"][0]
    assert (setting["name"], setting["role"]) == ("lantern", "development")
    sentinel = object()
    monkeypatch.setattr(b, "lantern_scene", lambda name: {"lantern": sentinel}[name])
    assert b.source(setting) is sentinel


def test_pair_direction_and_correct_baseline_for_all_three_comparisons():
    mask = np.ones((3, 2), bool)
    mask[0, 0] = False
    x = np.array([1., 5., 6., 3., 4., 8.])[:, None, None] / 128.
    outputs = np.full((16, len(x), *mask.shape), .75)
    outputs[6], outputs[9], outputs[12], outputs[15] = x, 2*x, 4*x, x/2
    outputs[15, :, 0, 0] = 99.
    data = dict(outputs=outputs, truth=np.zeros_like(mask, float), valid=mask, motion=mask, wall=mask,
                moving_edge=mask, moving_dark=mask)
    index = dict(E0=0, E7=3, R2=6, E8=9, E8F=12, E8G=15)
    pairs = b._paired(data, index)
    for field, scale in (("paired", 1.), ("paired_e8", 2.), ("paired_e8f", 4.)):
        assert len(pairs[field]) == 5
        for key, result in pairs[field].items():
            statistic = x.mean() if key.endswith("_mae") else x.std(ddof=1)
            assert result["ratio"] == pytest.approx(.5 / scale)
            assert result["delta"] == pytest.approx((.5-scale)*statistic)
            assert result["ratio_se"] == pytest.approx(0.)
            assert result["delta_se"] > 0.


@pytest.fixture
def projection(monkeypatch):
    rng = np.random.default_rng(4107)
    shape = (8, 5, 7, 4)
    values = rng.uniform(-.02, .65, shape).astype(np.float32)
    valid = rng.random(shape) > .08
    valid[3] = True
    valid[3, 0, 0, 0] = False
    valid[4, 3, 4, 2] = False
    values[3, 0, 0, 0] = 1.
    conf = rng.uniform(.35, 1., shape[:-1]).astype(np.float32)
    conf[4, 2, 3] = 0.
    def substitute(g, ref, method, tau, indices):
        return b.linear.r2(g, ref, tau=tau, indices=indices)
    monkeypatch.setattr(b.compact, "_learned", substitute)
    return dict(values=values, variance=rng.uniform(.00001, .001, shape).astype(np.float32),
                valid=valid, saturated=~valid, consistency=conf)


def test_candidate_runs_with_exact_enabled_frames_and_shared_projection(projection, monkeypatch):
    calls = []
    def candidate(geom, ref, tau, indices):
        assert geom is projection and all(not v.flags.writeable for v in geom.values())
        calls.append((ref, tau, indices))
        return b.linear.r2(geom, ref, tau=tau, indices=indices)
    monkeypatch.setattr(b, "_candidate", candidate)
    data = b.linear._allocate(16, 1, (10, 14))
    assert b._draw(projection, 3, b.conditions(b.config()), data, 0) < 2.e-6
    assert calls == [(3, 1., ids) for ids in ([3, 4], [2, 3, 4, 5], list(range(8)))]
    for key in b.linear.FIELDS:
        assert np.array_equal(data[key][4:7], data[key][13:16])
    assert np.array_equal(b._residual(projection, 3), b.linear.e7(projection, 3, "E7")["z"])


@pytest.mark.parametrize("issue,reason", [("z", "residual"), ("invalid", "invalid contribution"),
                                            ("inactive", "Disabled"), ("confidence", "Zero-confidence")])
def test_candidate_must_honor_active_observations_and_residual(projection, monkeypatch, issue, reason):
    def bad(g, ref, tau, indices):
        r = b.linear.r2(g, ref, tau=tau, indices=indices)
        if issue == "z" and len(indices) == 8:
            r["z"][1, 2, 3, 1] += 1.
        if issue == "invalid":
            r["weights"][4, 3, 4, 2] = .25
        if issue == "inactive":
            r["weights"][7, 3, 4, 1] = .25
        if issue == "confidence":
            r["weights"][4, 2, 3, 1] = .25
        return r
    monkeypatch.setattr(b, "_candidate", bad)
    with pytest.raises(ValueError, match=reason):
        b._draw(projection, 3, b.conditions(b.config()), b.linear._allocate(16, 1, (10, 14)), 0)
