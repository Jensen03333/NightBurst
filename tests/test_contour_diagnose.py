"""Small independent controls for the stage-three contour diagnosis."""
import json

import numpy as np
import pytest

from contour import diagnose as d
from refine.fusion import Prepared


def test_regions_separate_mixed_coverage_and_respect_common_support():
    mask = dict(moving_edge=np.array([1, 1, 1, 1, 1, 0], bool),
                person=np.array([1, 0, 0, 1, 1, 0], bool),
                mixed=np.array([0, 0, 1, 1, 0, 1], bool))
    r = d._regions(mask, np.array([1, 1, 1, 1, 0, 1], bool))
    assert np.flatnonzero(r["inner"]).tolist() == [0]
    assert np.flatnonzero(r["outer"]).tolist() == [1]
    assert np.flatnonzero(r["mixed"]).tolist() == [2, 3]
    assert np.array_equal(r["inner"] | r["outer"], r["pure"])
    assert np.array_equal(r["pure"] | r["mixed"], r["edge"])
    assert not (r["pure"] & r["mixed"]).any()


def test_mix_removes_only_guard_without_mutating_prepared():
    rng = np.random.default_rng(45)
    shape = (8, 6, 4, 4)
    u = rng.normal(.25, .04, shape).astype(np.float32)
    projected = dict(values=u, variance=np.full(shape, .001, np.float32),
                     valid=rng.random(shape) > .14, consistency=rng.random(shape[:-1]))
    projected["valid"][3] = True
    prep = Prepared(projected, 3)
    guard = prep.guard.copy()
    before = prep.result("R1")
    mix = d._ablate(prep)
    after = prep.result("R1")
    assert np.array_equal(prep.guard, guard)
    assert np.array_equal(before["weights"], after["weights"])
    assert np.array_equal(mix["blend"], before["blend"])
    assert np.any((mix["blend"] > 0.) & (mix["blend"] < 1.))
    assert not np.allclose(mix["weights"], before["weights"])
    raw = mix["weights"] * guard
    np.testing.assert_allclose(raw / raw.sum(axis=0), before["weights"], atol=2e-7)


def _toy():
    # Sparse full-size masks keep the archive contract, with just six recorded sites.
    raw = np.zeros((192, 320), bool)
    raw[0, :3] = raw[7, 4:7] = True
    inner, mixed = raw.copy(), raw.copy()
    inner[7] = False
    mixed[:, 1:6] = False
    masks = dict(moving_edge=raw, person=inner, mixed=mixed)
    truth = np.full(raw.shape, .1, np.float32)
    scene = dict(ref=3, cfa="RGGB", masks=masks, clean=np.broadcast_to(truth, (8, *raw.shape)))
    data = dict(truth=truth, seeds=np.arange(12), **d._regions(masks, np.ones_like(raw)))
    rng = np.random.default_rng(907)
    for key in ("guard", "projection", "precision", "direct", "centred"):
        data[key] = rng.uniform(.1, 1., (12, 8, 6))
    data["guard"][:, 3] = data["direct"][:, 3] = 1.
    data["alpha"] = rng.uniform(.05, .95, (12, 6))
    w = data["direct"] * data["precision"]
    mix = w + data["alpha"][:, None] * (data["precision"] * data["centred"] - w)
    weights = np.stack((w, w * data["guard"], mix, mix * data["guard"]))
    weights /= weights.sum(axis=2, keepdims=True)
    data.update(weights=weights, response=(weights * data["projection"]).sum(axis=2),
                neff=1. / np.square(weights).sum(axis=2))
    return scene, data


def test_paired_statistics_delete_the_same_seed_in_both_methods():
    _, data = _toy()
    rows, pairs = d._measure("toy", data)
    assert len(rows) == 20 and len(pairs) == 25
    for row in rows:
        i = d.METHODS.index(row["method"])
        region = data[row["region"]]
        select = region[data["edge"]]
        values = data["response"][i][:, select]
        assert row["sigma"] == pytest.approx(values.std(axis=0, ddof=1).mean())
        assert row["bias_mae"] == pytest.approx(abs(values.mean(axis=0) - data["truth"][region]).mean())
        assert row["ref_weight"] == pytest.approx(data["weights"][i, :, 3][:, select].mean())
        assert row["neff"] == pytest.approx(data["neff"][i][:, select].mean())
        alpha = data["alpha"][:, select].mean() if i >= 2 else 0.
        assert row["blend"] == pytest.approx(alpha)
    pair, = (p for p in pairs if (p["region"], p["method"], p["baseline"]) == ("edge", "R1", "E7"))
    deleted = []
    for i in range(12):
        x, y = np.delete(data["response"][[0, 3]], i, axis=1)
        sx, sy = (z.std(axis=0, ddof=1).mean() for z in (x, y))
        bx, by = (abs(z.mean(axis=0) - data["truth"][data["edge"]]).mean() for z in (x, y))
        deleted.append([sy - sx, sy / sx, by - bx])
    for col, key in enumerate(("sigma_se", "sigma_ratio_se", "bias_se")):
        leave = np.array(deleted)[:, col]
        assert pair[key] == pytest.approx(np.sqrt(11/12 * ((leave - leave.mean())**2).sum()))


@pytest.fixture
def replay(tmp_path, monkeypatch):
    scene, data = _toy()
    folder = tmp_path / "archive" / "toy"
    folder.mkdir(parents=True)
    setting = dict(name="toy", seed=0, a=.01, b=.001)
    archive = dict(truth=data["truth"], moving_edge=data["edge"], valid=np.ones_like(data["edge"]))
    for i, method in ((0, "E7"), (3, "R1")):
        for key, field in ((method, "response"), (method + "_neff", "neff")):
            archive[key] = np.zeros((12, *data["edge"].shape))
            archive[key][:, data["edge"]] = data[field][i]
    np.savez_compressed(folder / "evidence.npz", **archive)
    old = [dict(method=r["method"], count=8, tau=1., edge_sigma=r["sigma"], edge_mae=r["bias_mae"])
           for r in d._measure("toy", data)[0] if r["method"] != "MIX" and r["region"] == "edge"]
    reference = dict(setting, rows=old, seeds=data["seeds"].tolist())
    (folder / "summary.json").write_text(json.dumps(reference), encoding="utf8")
    monkeypatch.setattr(d, "BENCHMARK", folder.parent)
    monkeypatch.setattr(d, "_settings", lambda: [setting])
    monkeypatch.setattr(d, "make_holdout", lambda name: scene)
    monkeypatch.setattr(d, "_record", lambda *args: data)
    out = tmp_path / "diagnosis"
    d.run(out)
    return out


def test_replay_reconstructs_saved_factors_and_rejects_mismatches(replay):
    assert d.verify(replay) == dict(scenes=1, rows=20, paired=25)
    path = replay / "toy.npz"
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["alpha"][0, 0] = 0.
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="Cannot reconstruct MIX"):
        d.verify(replay)


@pytest.mark.parametrize("name", ["metrics.csv", "paired.csv", "summary.json", "prior"])
def test_replay_checks_export_and_previous_archive(replay, name):
    if name == "prior":
        path = d.BENCHMARK / "toy" / "summary.json"
        old = json.loads(path.read_text(encoding="utf8"))
        old["rows"][0]["edge_sigma"] += .01
        path.write_text(json.dumps(old), encoding="utf8")
    else:
        (replay / name).write_text("{}", encoding="utf8")
    with pytest.raises(ValueError):
        d.verify(replay)
