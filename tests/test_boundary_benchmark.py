"""Contracts for the factorial motion study on controlled arrays."""
from types import SimpleNamespace

import numpy as np
import pytest

from boundary import benchmark as b
from steady import benchmark as steady


def test_condition_order_and_development_archive(monkeypatch):
    cfg = b.config()
    methods = ("R2", "E8G", "E8H", "EDGE", "LOCAL", "E9")
    assert b.conditions(cfg) == [("E0", 1, 1.)] + [(m, n, 1.) for m in methods for n in (2, 4, 8)]
    spec = cfg["eval_scenes"][0]
    assert (spec["name"], spec["seed"], spec["role"]) == ("courier", 92000, "development")
    assert len(b.conditions(cfg))*len(cfg["eval_scenes"])*cfg["repeats"] == 684
    marker = object()
    monkeypatch.setattr(b, "courier_scene", lambda name: {"courier": marker}[name])
    assert b.source(spec) is marker
    for bad in (dict(counts=[2, 8, 4]), dict(methods=list(methods)), dict(tau=.9), dict(frames=7)):
        with pytest.raises(ValueError):
            b.conditions(dict(cfg, **bad))


@pytest.fixture
def fake(monkeypatch):
    rng = np.random.default_rng(51)
    u = rng.uniform(.02, .2, (8, 5, 6, 4)).astype(np.float32)
    good = np.ones_like(u, bool)
    good[4, 0, 1, 1] = False
    original = dict(values=u, valid=good, variance=np.full_like(u, .0002), saturated=~good,
                    flow=np.zeros((*u.shape[:-1], 2), np.float32),
                    consistency=np.ones(u.shape[:-1], np.float32), fb=np.zeros(u.shape[:-1], np.float32))
    original["consistency"][4, 1, 3] = 0.
    gs = {}
    for i, key in enumerate(("E8G", "E8H", "EDGE", "LOCAL", "E9")):
        g = {k: v.copy() for k, v in original.items()}
        g["values"][4] += i/128
        if key != "E8G":
            g["layered"] = np.arange(8) == 4
        if key in ("EDGE", "LOCAL", "E9"):
            g["local"] = np.zeros(8, bool)
            g["discrete"] = np.zeros(u.shape[:-1], bool)
            g["discrete"][4] = True
            if key != "EDGE":
                g["local"][5] = g["layered"][5] = True
                g["discrete"][5, 0, :2] = True
        gs[key] = g
    pipe = SimpleNamespace(ref=3, geometry=lambda key: {"E7": original}[key])
    monkeypatch.setattr(b, "_variants", lambda p: gs)
    return pipe, gs


def test_rectangular_flags_keep_original_projection_hash_and_private_residuals(fake, monkeypatch):
    pipe, gs = fake
    geoms, hashes = b._projections(pipe)
    assert hashes["E8G"] == b._projection_hash(pipe.geometry("E7"))
    assert len(set(hashes.values())) == 5
    assert all(not a.flags.writeable for g in geoms.values() for a in g.values())
    flags = b._flags(gs, pipe.ref)
    assert flags["discrete_cells"]["E8G"] == [0]*8
    assert flags["discrete_cells"]["E8H"] == flags["discrete_cells"]["EDGE"] == [0]*4+[30, 0, 0, 0]
    assert flags["discrete_cells"]["LOCAL"] == flags["discrete_cells"]["E9"] == [0]*4+[30, 2, 0, 0]
    assert all(not any(flags["local"][k]) for k in ("E8G", "E8H", "EDGE"))
    assert "layered" not in gs["E8G"] and "local" not in gs["E8H"]
    calls = []
    def candidate(g, ref, tau, ids):
        key, = [m for m, v in gs.items() if v is g]
        calls.append((key, ref, tau, ids))
        return b.linear.r2(g, ref, tau=tau, indices=ids)
    monkeypatch.setattr(steady, "_candidate", candidate)
    data = b.linear._allocate(19, 1, (10, 12))
    assert b.previous._draw(geoms, 3, b.conditions(b.config()), data, 0) < 2.e-6
    assert calls == [(k, 3, 1., ids) for k in b.VARIANTS for ids in ([3, 4], [2, 3, 4, 5], list(range(8)))]
    assert np.array_equal(data["outputs"][1:4], data["outputs"][4:7])
    assert not np.array_equal(data["outputs"][9], data["outputs"][18])


@pytest.mark.parametrize("change", ["missing", "base", "reference", "fb", "shape", "flags", "layered_ref",
                                    "local_ref", "edge_local", "unlayered", "empty", "partial", "dtype"])
def test_missing_or_changed_projection_evidence_fails(fake, change):
    pipe, gs = fake
    if change == "missing":
        del gs["EDGE"]
    elif change == "base":
        gs["E8G"]["values"][0] += .02
    elif change == "reference":
        gs["E8H"]["valid"][3] = False
    elif change == "fb":
        gs["E9"]["fb"][3] += 1.
    elif change == "shape":
        gs["E9"]["discrete"] = np.ones((8, 2, 3), bool)
    elif change == "flags":
        del gs["LOCAL"]["local"]
    elif change == "layered_ref":
        gs["E8H"]["layered"][3] = True
    elif change == "local_ref":
        gs["E9"]["local"][3] = True
    elif change == "edge_local":
        gs["EDGE"]["local"][4] = True
    elif change == "unlayered":
        gs["E9"]["local"][0] = True
    elif change == "empty":
        gs["E9"]["discrete"][5] = False
    elif change == "partial":
        gs["EDGE"]["discrete"][4, 2, 2] = False
    else:
        gs["LOCAL"]["discrete"] = gs["LOCAL"]["discrete"].astype(np.uint8)
    with pytest.raises(ValueError):
        b._projections(pipe)


@pytest.mark.parametrize("change", ["missing", "extra", "negative", "nan"])
def test_full_epe_inventory_required(fake, monkeypatch, change):
    pipe, gs = fake
    scores = {m: dict.fromkeys(b.AREAS, 1.) for m in b.VARIANTS}
    if change == "missing":
        del scores["EDGE"]
    elif change == "extra":
        scores["E9"]["bogus"] = .1
    else:
        scores["LOCAL"]["near"] = -1. if change == "negative" else np.nan
    monkeypatch.setattr(b, "_motion", lambda *args: scores)
    with pytest.raises(ValueError):
        b._input_record({}, pipe, 3, gs, {})


@pytest.mark.parametrize("field", ["values", "variance", "valid", "flow", "fb", "consistency", "saturated"])
def test_local_updates_cannot_change_unclaimed_cells(fake, field):
    pipe, gs = fake
    # One row contains both active and passive cells. A neighbouring unclaimed
    # sample must remain identical to E8H, including the original confidence.
    assert gs["E9"]["discrete"][5, 0, 1] and not gs["E9"]["discrete"][5, 0, 2]
    arr = gs["E9"][field]
    if arr.dtype == bool:
        arr[5, 0, 2] = ~arr[5, 0, 2]
    else:
        arr[5, 0, 2] += .1
    with pytest.raises(ValueError, match=field if field != "saturated" else "saturation"):
        b._projections(pipe)


def test_prior_layer_cannot_be_marked_as_new_local_search(fake):
    pipe, gs = fake
    gs["LOCAL"]["local"][4] = True
    with pytest.raises(ValueError, match="prior activation"):
        b._projections(pipe)
