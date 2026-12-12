"""Conditional perturbation tests. Small repeat count here, never tune on these draws."""
import csv
import json

import numpy as np
import pytest

from refine import causal


def test_intervention_changes_only_reference_and_its_clipping_flags():
    shape = (4, 3, 6, 4)
    base = dict(values=np.ones(shape, np.float32), variance=np.ones(shape, np.float32)*.05,
                valid=np.ones(shape, bool), saturated=np.zeros(shape, bool),
                consistency=np.ones(shape[:3], np.float32), flow=np.zeros((*shape[:3], 2)))
    base["valid"][1, 0] = False
    base["saturated"][1, 0] = True
    sample = np.zeros(shape[1:], np.float32)
    sample[-1] = 1.
    data = causal._intervene(base, 1, sample, sample == 1.)
    assert np.array_equal(data["values"][1], sample)
    assert np.array_equal(data["valid"][1], sample < 1.)
    assert np.array_equal(data["saturated"][1], sample == 1.)
    assert np.all(base["values"] == 1.) and not base["valid"][1, 0].any()
    for key, arr in data.items():
        assert not arr.flags.writeable and base[key].flags.writeable
        assert np.array_equal(arr[[0, 2, 3]], base[key][[0, 2, 3]])
        if key in ("variance", "consistency", "flow"):
            assert np.shares_memory(arr, base[key])
            assert np.array_equal(arr, base[key])


def test_jackknife_deletion_formula_matches_direct_refits():
    x = np.random.default_rng(23).normal(size=(9, 47))
    # Include sites that are unaffected by the reference.
    x[:, :3] = .1
    explicit = [np.delete(x, i, axis=0).std(axis=0, ddof=1).mean() for i in range(len(x))]
    np.testing.assert_allclose(causal._jackknife_sigma(x), explicit, atol=1.e-14)
    with pytest.raises(ValueError):
        causal._jackknife_sigma(x[:2])


def test_known_linear_estimator_sensitivity_is_its_reference_weight():
    n = 7
    r = np.random.default_rng(3).integers(80, 170, (n, 2, 4), dtype=np.uint16)
    valid = np.ones(r.shape[1:], bool)
    scaled = (r.astype("f4") - 64) / 2048
    data = dict(common=valid, support=valid, truth=scaled[0], ref_dn=r,
                ref_std=scaled.std(axis=0, ddof=1, dtype=float), ref_mean=scaled.mean(axis=0, dtype=float))
    data.update({name: valid for name in causal.REGIONS})
    for geometry in causal.GEOMETRIES:
        for method, factor in zip(causal.METHODS, [1., .5, .25], strict=True):
            y = scaled*factor + .125
            fields = dict(response=y.reshape(n, -1), mean=y.mean(axis=0, dtype=float),
                          std=y.std(axis=0, ddof=1, dtype=float),
                          neff=np.full((n, 8), 1./factor), weight=np.full((n, 8), factor),
                          fallback=np.zeros((n, 8), bool))
            data.update({f"{geometry}_{method}_{k}": v for k, v in fields.items()})
    rows, _, pairs = causal._summaries(data, dict(black=64, white=2112, seeds=list(range(n))))
    for row in rows:
        assert row["slope"] == pytest.approx(row["ref_weight"])
        assert row["transmission"] == pytest.approx(row["ref_weight"])
    assert all(row["delta_ref_sigma"] < 0 for row in pairs)


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        path = tmp_path_factory.mktemp("reference_noise")
        patch.setattr(causal, "SEEDS", causal.SEEDS[:4])
        observed = []
        estimate = causal.Pipeline.geometry
        def record(self, name):
            observed.append((self.ref, name))
            return estimate(self, name)
        patch.setattr(causal.Pipeline, "geometry", record)
        summary = causal.run(path)
        assert observed == [(3, "E7")]
        yield path, summary


def test_protocol_and_variance_identity(generated):
    path, summary = generated
    assert summary == json.loads((path/"summary.json").read_text(encoding="utf8"))
    assert causal.verify(path) == dict(rows=30, draws=120, paired=20)
    assert summary["seed"] == 37000 and summary["seeds"] == list(range(37001, 37005))
    assert summary["frozen_sha256"]["frozen"]["flow"] != summary["frozen_sha256"]["oracle"]["flow"]
    with np.load(path/"moments.npz") as z:
        assert not (z["moving_dark"] & z["moving_edge"]).any()
        assert np.all(z["ref_dn"][:, z["common"]] < summary["white"])
        assert np.unique(z["ref_dn"],axis=0).shape[0] == 4
        for row in summary["rows"]:
            region = z[row["region"]]
            assert row["pixels"] == region.sum() > 0
            case = row["geometry"] + "_" + row["method"]
            variance = z[case+"_std"][region]**2
            bias = z[case+"_mean"][region] - z["truth"][region]
            assert (bias**2 + .75*variance).mean() == pytest.approx(row["rmse"]**2)
            assert 0 <= row["ref_weight"] <= 1 and 1 - 1.e-5 <= row["neff"] <= 8
            assert 0 <= row["fallback_rate"] <= 1
    with (path/"draws.csv").open(encoding="utf-8-sig", newline="") as f:
        draws = list(csv.DictReader(f))
    assert len(draws) == 120
    assert all(float(d["mse"]) >= 0 for d in draws)


@pytest.mark.parametrize("name,error", [("summary.json","summary"),("draws.csv","draws")])
def test_recomputation_detects_tampering(generated, name, error):
    path, _ = generated
    source = path / name
    original = source.read_bytes()
    try:
        if name.endswith(".json"):
            data = json.loads(original)
            data["rows"][0]["ref_sigma"] += 1
            source.write_text(json.dumps(data), encoding="utf8")
        else:
            source.write_bytes(original.replace(b"37001", b"37000", 1))
        with pytest.raises(ValueError, match=error):
            causal.verify(path)
    finally:
        source.write_bytes(original)
