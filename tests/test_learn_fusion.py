"""Equivalence, degenerate masks, safe deployment and data separation."""
import copy
import json

import numpy as np
import pytest

from learn import fusion as e8
from learn import train
from nightburst.fusion import fuse as e7


def sample():
    rng = np.random.default_rng(817)
    shape = (5, 7, 9, 4)
    return dict(values=rng.uniform(.05, .12, shape).astype("f"),
                variance=rng.uniform(1.e-5, .0005, shape).astype("f"),
                valid=rng.random(shape) > .08,
                consistency=rng.random(shape[:3]).astype("f"),
                saturated=rng.random(shape) > .97)


@pytest.mark.parametrize("tau", [1.e-6, .5, 1., 4., 1.e6])
def test_convex_and_reference_diagnostic(tau):
    g = sample()
    for x in g.values():
        x.flags.writeable = False
    r = e8.fuse(g, 2, tau)
    assert np.array_equal(r["z"], e7(g, 2)["z"])
    w = r["weights"]
    assert np.isfinite(w).all() and (w >= 0).all()
    assert not w[~g["valid"]].any()
    assert not w[:, g["saturated"][2]].any()
    supported = w.sum(0) > 0
    np.testing.assert_allclose(w.sum(0), supported, atol=4e-7)
    np.testing.assert_allclose((w*g["values"]).sum(0)[supported], r["image"][supported], atol=2e-7)
    np.testing.assert_allclose(1./(w*w).sum(0)[supported], r["neff"][supported], rtol=2e-6)
    assert np.array_equal(r["image"][~supported], g["values"][2][~supported])


def test_bad_reference_and_fail_closed():
    g = sample()
    g["valid"][:] = True
    g["saturated"][:] = False
    g["consistency"][:] = 1.
    g["values"][2, 0, 0, 0] = np.nan
    g["variance"][:, 0, 0, 0] = [0., 0., .001, np.nan, -1.]
    g["consistency"][:, 2] = np.nan
    g["saturated"][2, 1] = True
    r = e8.fuse(g, 2)
    np.testing.assert_array_equal(r["weights"][:,0,0,0], [.5,.5,0,0,0])
    assert r["invalid"][0,0,0]
    assert not r["weights"][:,1].any() and not r["neff"][1].any()
    assert r["fallback"][2].all()
    np.testing.assert_array_equal(r["image"][2], g["values"][2,2])
    assert all(np.isfinite(v).all() for v in r.values())


def test_no_cross_colour_or_unused_observation():
    g = sample()
    a = e8.Prepared(g, 2, [4, 2, 0])
    expected = a.result()
    actual = a.result(2.)
    assert not np.array_equal(expected["weights"], actual["weights"])
    assert not expected["weights"][[1,3]].any()
    g["values"][[1,3]] += .4
    g["values"][..., 0] *= .1
    got = e8.fuse(g, 2, indices=[0,2,4])
    for k in expected:
        np.testing.assert_array_equal(got[k][...,1:], expected[k][...,1:])
    g.pop("saturated")
    g.pop("consistency")
    single = e8.fuse(g, 2, indices=[2])
    np.testing.assert_array_equal(single["image"], g["values"][2])
    assert np.array_equal(single["fallback"], g["valid"][2])


@pytest.mark.parametrize("ids", [[], [0,1], [2,2], [2,5], [-1,2]])
def test_bad_frame_set(ids):
    with pytest.raises(ValueError):
        e8.fuse(sample(), 2, indices=ids)


@pytest.mark.parametrize("tau", [0., np.nan, -1., np.inf])
def test_bad_tau(tau):
    with pytest.raises(ValueError):
        e8.fuse(sample(), 2, tau)


@pytest.mark.parametrize("field", ["variance", "valid", "consistency", "saturated"])
def test_mismatched_input(field):
    g = sample()
    g[field] = g[field][:3]
    with pytest.raises(ValueError):
        e8.fuse(g, 2)


def test_safe_json():
    model = json.loads(e8.MODEL.read_bytes())
    for value in ([1.], [np.nan]*12, [1.e4]*12):
        bad = copy.deepcopy(model)
        bad["state"]["mix.bias"] = value
        with pytest.raises(ValueError):
            e8.load_model(bad)
    model["features"].reverse()
    with pytest.raises(ValueError):
        e8.load_model(model)


def test_no_test_scene_in_training_even_by_accident():
    cfg = json.loads(train.CONFIG.read_bytes())
    plan = train.plan(cfg)
    assert len(plan) == 28 and all(s["name"] not in {"gondola","parade"} for s in plan)
    assert {s["name"] for s in plan if s["split"] == "validation"} == {"market"}
    for name in ("gondola", "parade"):
        with pytest.raises(ValueError):
            train._scene(name, cfg["size"])
    cfg["eval_scenes"][1]["seed"] = plan[0]["seed"]
    with pytest.raises(ValueError):
        train.plan(cfg)
    cfg["training"]["scenes"][0] = "parade"
    with pytest.raises(ValueError):
        train.plan(cfg)


def test_torch_export_gradients_and_full_fusion():
    if not (e8.ROOT/".local/torch-cpu/torch").is_dir():
        pytest.skip("Optional setup-e8.bat required for training parity")
    from learn.network import Gate, torch, objective
    torch.set_num_threads(1)
    g = sample()
    state = e8.load_model()
    net = Gate()
    net.load_state_dict({k: torch.tensor(v) for k,v in state.items()})
    assert sum(p.numel() for p in net.parameters()) == 231
    obs = e8.Observations(g, 2)
    rows = [obs.frame(i) for i in obs.indices]
    def tensor(j):
        return torch.tensor(np.stack([r[j] for r in rows])).movedim(3, 0)
    x, p, v = tensor(3).movedim(-1, 2), tensor(1), tensor(0)
    for tau in (.5, 1., 4.):
        pred, w = net.fuse(x, p, v, 2, tau)
        expected = e8.fuse(g, 2, tau, model=net.export())
        np.testing.assert_allclose(pred.detach().movedim(0,-1), expected["image"], atol=3e-7)
        np.testing.assert_allclose(w.detach().movedim(0,-1), expected["weights"], atol=3e-6)
    target, var = v[:, 2]*.9, torch.ones_like(pred)*.0005
    valid = p[:, 2] > 0.
    loss = objective(pred, target, var, valid)
    loss.backward()
    assert all(q.grad.isfinite().all() and q.grad.abs().max() > 0 for q in net.parameters())
    target[:, 0] += 1000
    assert objective(pred, target, var, valid).item() == loss.item()
