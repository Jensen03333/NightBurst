"""Geometry routing and measurement contracts on controlled, non-scene arrays."""
from types import SimpleNamespace

import numpy as np
import pytest

from subpixel import benchmark as b


def test_grid_order_and_umbrella_reuse(monkeypatch):
    cfg = b.config()
    keys = b.conditions(cfg)
    methods = ("R2", "E8G", "FLOW", "CUBIC", "E8H")
    assert keys == [("E0", 1, 1.)] + [(m, n, 1.) for m in methods for n in (2, 4, 8)]
    assert len(keys)*cfg["repeats"]*len(cfg["eval_scenes"]) == 576
    scene = cfg["eval_scenes"][0]
    assert (scene["name"], scene["role"], scene["seed"]) == ("umbrella", "development", 82000)
    token = object()
    monkeypatch.setattr(b, "umbrella_scene", lambda name: {"umbrella": token}[name])
    assert b.source(scene) is token
    with pytest.raises(ValueError):
        b.conditions(dict(cfg, counts=[2, 8, 4]))


def test_paired_ratios_use_final_condition_and_two_distinct_bases():
    mask = np.ones((3, 4), bool)
    mask[0, 0] = False
    x = np.array([1., 9., 3., 5., 7.])[:, None, None]/128.
    values = np.full((16, 5, *mask.shape), .5)
    values[3], values[6], values[15] = x, 2*x, .5*x
    values[15, :, 0, 0] = .85
    data = dict(outputs=values, truth=np.zeros_like(mask, float), valid=mask,
                motion=mask, moving_edge=mask, moving_dark=mask, wall=mask)
    pairs = b._paired(data, dict(E0=0, R2=3, E8G=6, FLOW=9, CUBIC=12, E8H=15))
    for name, scale in (("paired", 1.), ("paired_e8g", 2.)):
        assert len(pairs[name]) == 5
        for measure, row in pairs[name].items():
            stat = x.std(ddof=1) if measure.endswith("_sigma") else x.mean()
            assert row["ratio"] == pytest.approx(.5/scale)
            assert row["delta"] == pytest.approx((.5-scale)*stat)
            assert row["ratio_se"] == pytest.approx(0.)
            assert row["delta_se"] > 0.


@pytest.fixture
def projections(monkeypatch):
    rng = np.random.default_rng(541)
    shape = (8, 5, 7, 4)
    u = rng.uniform(.025, .125, shape).astype(np.float32)
    valid = np.ones(shape, bool)
    valid[3, 0, 0, 0] = False
    u[3, 0, 0, 0] = 1.
    valid[4, 3, 1, 2] = False
    conf = np.ones(shape[:-1], np.float32)
    conf[4, 2, 1] = 0.
    original = dict(values=u, variance=np.full_like(u, .00025), valid=valid, saturated=~valid,
                    flow=np.zeros((*shape[:-1], 2), np.float32), consistency=conf, fb=np.zeros_like(conf))
    pipe = SimpleNamespace(ref=3, geometry=lambda method: {"E7": original}[method])
    variants = {}
    for i, name in enumerate(("E8G", "FLOW", "CUBIC", "E8H")):
        g = {k: v.copy() for k, v in original.items()}
        g["values"][4] += i/64
        g["flow"][4, ..., 0] = i % 2
        if name in ("FLOW", "E8H"):
            g["layered"] = np.arange(len(u)) == 4
        variants[name] = g
    monkeypatch.setattr(b, "_variants", lambda p: variants)
    return pipe, variants


def test_separate_geometry_hashes_immutable_inputs_and_common_fusion(projections, monkeypatch):
    pipe, variants = projections
    geometries, hashes = b._projections(pipe)
    assert hashes["E8G"] == b._projection_hash(pipe.geometry("E7"))
    assert len(set(hashes.values())) == 4
    assert all(not a.flags.writeable for g in geometries.values() for a in g.values())
    calls = []
    def substitute(g, ref, tau, ids):
        name, = [k for k, v in variants.items() if g is v]
        calls.append((name, ref, tau, ids))
        return b.linear.r2(g, ref, tau=tau, indices=ids)
    monkeypatch.setattr(b.previous, "_candidate", substitute)
    data = b.linear._allocate(16, 1, (10, 14))
    assert b._draw(geometries, 3, b.conditions(b.config()), data, 0) < 2.e-6
    assert calls == [(name, 3, 1., ids) for name in b.VARIANTS
                     for ids in ([3,4], [2,3,4,5], list(range(8)))]
    assert np.array_equal(data["outputs"][1:4], data["outputs"][4:7])
    assert not np.array_equal(data["outputs"][6], data["outputs"][15])


@pytest.mark.parametrize("issue", ["missing", "changed_baseline", "changed_reference", "wrong_flow",
                                   "confidence", "layered", "layer_dtype", "layer_reference"])
def test_changed_geometric_factor_rejected(projections, issue):
    pipe, variants = projections
    if issue == "missing":
        del variants["FLOW"]
    elif issue == "changed_baseline":
        variants["E8G"]["values"][2] += .01
    elif issue == "changed_reference":
        variants["CUBIC"]["variance"][3] *= 2.
    elif issue == "confidence":
        variants["CUBIC"]["consistency"][0] *= .5
    elif issue == "layered":
        variants["E8H"]["layered"][4] = False
    elif issue == "layer_dtype":
        variants["FLOW"]["layered"] = variants["FLOW"]["layered"].astype(np.int8)
    elif issue == "layer_reference":
        variants["E8H"]["layered"][3] = True
    else:
        variants["E8H"]["flow"][4, ..., 0] += .25
    with pytest.raises(ValueError):
        b._projections(pipe)


@pytest.mark.parametrize("issue,reason", [("z", "residual"), ("disabled", "Disabled"),
                                           ("confidence", "Zero-confidence"), ("invalid", "invalid contribution")])
def test_every_variant_checked_against_its_own_observations(projections, monkeypatch, issue, reason):
    pipe, variants = projections
    geometries, _ = b._projections(pipe)
    def bad(g, ref, tau, ids):
        result = b.linear.r2(g, ref, tau=tau, indices=ids)
        if g is variants["E8H"]:
            if issue == "z":
                result["z"] = b.previous._residual(variants["E8G"], ref)
            elif issue == "disabled":
                result["weights"][7, 2, 1, 0] = .25
            elif issue == "confidence":
                result["weights"][4, 2, 1, 0] = .25
            else:
                result["weights"][4, 3, 1, 2] = .25
        return result
    monkeypatch.setattr(b.previous, "_candidate", bad)
    with pytest.raises(ValueError, match=reason):
        b._draw(geometries, 3, b.conditions(b.config()), b.linear._allocate(16, 1, (10, 14)), 0)
