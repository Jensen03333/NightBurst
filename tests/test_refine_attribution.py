"""Post-hoc geometry controls on small arrays. No benchmark files are required."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from refine import attribution as ab


def test_true_flow_control_keeps_bounds_and_saturation_but_ignores_visibility():
    n, h, w = 3, 4, 6
    shape = (n, h, w, 4)
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)/1000
    var = np.full(shape, .002, np.float32)
    saturated = np.zeros(shape, bool)
    saturated[0, 2, 2, 1] = True
    detected = {"source": "estimated"}
    calls = []
    def measured(method):
        calls.append(method)
        return detected
    pipeline = SimpleNamespace(ref=1, inputs=(values, var, ~saturated), saturated=saturated,
                               geometry=measured)
    flow = np.zeros((n, 2*h, 2*w, 2), np.float32)
    flow[0, ..., 0] = 2.
    visible = np.ones((n, 2*h, 2*w), bool)
    visible[0, 0, 0] = False
    scene = dict(flow=flow, visible=visible, cfa="RGGB")
    estimated, raw_flow, oracle = ab._projections(pipeline, scene)
    assert calls == ["E7"] and estimated is detected
    assert raw_flow["valid"][0,0,0,0] and not oracle["valid"][0,0,0,0]
    assert (raw_flow["valid"] != oracle["valid"]).sum() == 1
    for g in (raw_flow, oracle):
        assert not g["valid"][0, :, -1].any()
        assert not g["valid"][0, 2, 1, 1]
        assert g["saturated"][0, 2, 2, 1]
        assert np.array_equal(g["values"][0,:,:-1], values[0,:,1:])
        assert np.array_equal(g["values"][1], values[1])
        assert (g["consistency"] == 1.).all()


def test_mean_pixel_sample_deviation_bias_and_leave_one_seed_out():
    rng = np.random.default_rng(391)
    truth = rng.normal(size=13)
    values = truth + rng.normal(size=(12, 13))
    sigma, mae, sd_loo, mae_loo = ab._statistics(values, truth)
    assert sigma == pytest.approx(values.std(axis=0, ddof=1).mean())
    assert mae == pytest.approx(abs(values.mean(axis=0) - truth).mean())
    for i in range(12):
        rest = np.delete(values, i, axis=0)
        assert sd_loo[i] == pytest.approx(rest.std(axis=0, ddof=1).mean())
        assert mae_loo[i] == pytest.approx(abs(rest.mean(axis=0)-truth).mean())
    assert ab._se(mae_loo) == pytest.approx(np.sqrt(11/12*((mae_loo-mae_loo.mean())**2).sum()))


def _fixture():
    h, w = 4, 6
    shape = (3, 2, 12, h*w)
    cols = np.indices((h, w))[1]
    data = dict(truth=np.full((h,w), .125, np.float32), valid=np.ones((h,w), bool),
                moving_dark=cols < 2, moving_edge=(cols >= 2) & (cols < 4), motion=cols >= 2,
                seeds=np.arange(44, 56), dark_epe=np.ones((12, 7, 2), np.float32),
                neff=np.full(shape, 4., np.float32), weight=np.full(shape, .25, np.float32),
                blend=np.full((3, 12, h*w), .625, np.float32))
    # Exact binary values. The dark region has half the response amplitude;
    # the motion region has a constant positive shift of 1/32 for R1 only.
    data["response"] = np.full(shape, .125, np.float32)
    dark = data["moving_dark"].ravel()
    for j in range(12):
        data["response"][:,0,j,dark] += (j-5)/256
        data["response"][:,1,j,dark] += (j-5)/512
        data["response"][:,1,j,~dark] += 1/32
    return data


def test_paired_statistics_and_method_fields():
    stats, pairs = ab._measure("toy", _fixture())
    assert len(stats) == 6 and len(pairs) == 3
    for change in pairs:
        assert change["dark_sigma_ratio"] == .5
        assert change["dark_sigma_ratio_se"] == pytest.approx(0.)
        assert change["motion_mae_delta"] == 1/32
        assert change["motion_mae_se"] == pytest.approx(0.)
    for row in stats:
        assert row["dark_neff"] == row["motion_neff"] == 4.
        assert row["dark_ref_weight"] == row["ref_weight"] == .25
        assert row["blend"] == (.625 if row["method"] == "R1" else 0.)


@pytest.fixture
def replay(tmp_path, monkeypatch):
    folder = tmp_path / "reference" / "toy"
    folder.mkdir(parents=True)
    data = _fixture()
    setting = dict(name="toy", seed=44, a=.01, b=.02)
    baseline = {k:data[k] for k in ("truth","valid", *ab.MASKS)}
    for i, method in enumerate(ab.METHODS):
        baseline[method] = data["response"][0,i].reshape(12,4,6)
        baseline[method+"_neff"] = data["neff"][0,i].reshape(12,4,6)
    np.savez_compressed(folder/"evidence.npz", **baseline)
    rows = [dict(row, count=8, tau=1.) for row in ab._measure("toy", data)[0][:2]]
    (folder/"summary.json").write_text(json.dumps(dict(setting, seeds=list(range(44,56)),
                                                       rows=rows)), encoding="utf8")
    monkeypatch.setattr(ab, "BENCHMARK", folder.parent)
    monkeypatch.setattr(ab, "_settings", lambda: [setting])
    monkeypatch.setattr(ab, "_record", lambda s: data)
    out = tmp_path / "diagnostic"
    ab.run(out)
    return out


def test_independent_recomputation(replay):
    assert ab.verify(replay) == {"scenes":1, "rows":6, "paired":3}


@pytest.mark.parametrize("damage", ["estimated", "oracle", "summary", "csv"])
def test_evidence_and_benchmark_tamper_detection(replay, damage):
    if damage in ("estimated", "oracle"):
        path = replay/"toy.npz"
        with np.load(path) as z:
            arrays = {k:z[k] for k in z.files}
        g = ab.GEOMETRIES.index(damage)
        arrays["response"][g, 0, 1, 0] += .032
        np.savez_compressed(path, **arrays)
    elif damage == "summary":
        (replay/"summary.json").write_text("{}", encoding="utf8")
    else:
        (replay/"metrics.csv").write_text("invalid", encoding="utf8")
    with pytest.raises(ValueError):
        ab.verify(replay)
