"""Replay two deterministic toy charts with a nonuniform flow and sparse local changes."""
from __future__ import annotations

import hashlib
import json
import shutil

import numpy as np
import pytest

from boundary import audit, benchmark
from nightburst.experiment import write_csv, write_json


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _geometries(pipe):
    initial = pipe.geometry("E7")
    fields = {}
    for i, key in enumerate(("E8G", "E8H", "EDGE", "LOCAL", "E9")):
        g = {k: a.copy() for k, a in initial.items()}
        g["values"][1] += .004*i
        if key != "E8G":
            g["layered"] = np.arange(8) == 1
            g["flow"][1] += i
        if key in ("EDGE", "LOCAL", "E9"):
            g["local"] = np.zeros(8, bool)
            g["discrete"] = np.zeros(g["flow"].shape[:-1], bool)
            g["discrete"][1] = True
            if key != "EDGE":
                g["layered"][5] = g["local"][5] = True
                g["discrete"][5, 4:7, 5:8] = True
                g["flow"][5, 4:7, 5:8] += 10.*i
        fields[key] = g
    return fields


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    root = tmp_path_factory.mktemp("boundary_replay")
    cfg = benchmark.config()
    cfg.update(size=[32, 24], repeats=4,
               eval_scenes=[dict(name=n, title=n, role=role, seed=seed, a=.0007, b=.000014)
                            for n, role, seed in [("courier", "development", 50), ("chart", "holdout", 260)]])
    (root/"configs").mkdir()
    (root/"models").mkdir()
    write_json(root/"configs/boundary.json", cfg)
    (root/"models/e8f.json").write_bytes(b"test-checkpoint")
    y, x = np.indices((24, 32))
    raw = np.where(x < 16, .045, .35).astype(np.float32)
    raw[:2, :2] = 1.
    actor = (x >= 12) & (x < 20) & (y > 4) & (y < 19)
    masks = dict(flat=(x < 8) & (y > 3), wall=x < 9, sign=y > 10, edge=y >= 5,
                 moving_edge=(abs(x-13) <= 2) & (y > 4), motion=(x > 5) & (x < 26),
                 moving_dark=x < 13, person=actor, mixed=(x == 19))
    visible = np.ones((8, *raw.shape), bool)
    visible[6, :10] = False
    chart = dict(clean=np.stack([raw]*8), ref=3, cfa="RGGB", masks=masks, visible=visible,
                 flow=np.zeros((*visible.shape, 2), np.float32),
                 points=dict(wall=[6, 7], motion=[13, 9], sign=[23, 15]))
    chart["flow"][:, actor] = (.25, -.5)
    with pytest.MonkeyPatch.context() as patch:
        files = ("configs/boundary.json", "models/e8f.json")
        for module in (benchmark, audit):
            patch.setattr(module, "ROOT", root)
            patch.setattr(module, "CONFIG", root/files[0])
            patch.setattr(module, "_variants", _geometries)
        patch.setattr(benchmark, "SOURCES", files)
        patch.setattr(audit, "FILES", files)
        patch.setattr(audit, "PREVIOUS", root/"previous")
        patch.setattr(benchmark, "source", lambda spec: chart)
        patch.setattr(audit, "_scene", lambda name: chart)
        out = root/"experiment"
        summary = benchmark.run(out, jobs=1)
        old = dict(summary["scenes"][0], role="holdout")
        folder = audit.PREVIOUS/"courier"
        folder.mkdir(parents=True)
        archive = folder/"evidence.npz"
        with np.load(out/"courier/evidence.npz", allow_pickle=False) as z:
            saved = {k:z[k] for k in z.files}
        for key in audit.compact.FIELDS:
            old_array = np.zeros_like(saved[key][:16])
            old_array[[0, 1, 2, 3, 4, 5, 6, 13, 14, 15]] = saved[key][:10]
            saved[key] = old_array
        np.savez_compressed(archive, **saved)
        old["archives"] = {archive.name: hashlib.sha256(archive.read_bytes()).hexdigest()}
        write_json(audit.PREVIOUS/"summary.json", dict(scenes=[old]))
        yield out


@pytest.fixture
def replay(mini, tmp_path):
    return shutil.copytree(mini, tmp_path/"copy")


def test_independent_check_of_all_trajectories_and_paired_bases(mini, monkeypatch):
    def no_estimator(*args):
        pytest.fail("audit called scoring or fusion")
    monkeypatch.setattr(benchmark, "_motion", no_estimator)
    monkeypatch.setattr(benchmark.previous, "_draw", no_estimator)
    assert audit.verify(mini) == dict(scenes=2, rows=38, draws=152, reference_draws=8,
                                      archived_draws=40, paired=10, paired_e8h=10)
    saved = _read(mini/"summary.json")
    s = saved["scenes"][0]
    assert s["rows"] == [s["curve"][idx] for idx in (0, 3, 6, 9, 12, 15, 18)]
    for r in s["inputs"]:
        assert len(set(r["projections"].values())) == 5
        assert r["discrete_cells"]["E9"] == [0, 192, 0, 0, 0, 9, 0, 0]
        assert r["epe"]["E9"]["subject"] > r["epe"]["E8H"]["subject"]
    for key, idx in (("paired", 3), ("paired_e8h", 9)):
        assert s[key]["edge_sigma"]["ratio"] == pytest.approx(
            s["curve"][18]["edge_sigma"]/s["curve"][idx]["edge_sigma"])
    with np.load(mini/"chart/evidence.npz", allow_pickle=False) as z:
        for k in audit.compact.FIELDS:
            assert z[k].shape == (19, 4, 24, 32)


def _replace(out, summary):
    write_json(out/"summary.json", summary)
    for scene in summary["scenes"]:
        write_json(out/scene["name"]/"summary.json", scene)
        write_csv(out/scene["name"]/"metrics.csv", scene["curve"])
    write_csv(out/"metrics.csv", [row for s in summary["scenes"] for row in s["curve"]])


@pytest.mark.parametrize("change", ["source", "config", "seeds", "dn", "projection", "warp", "near",
                                    "far", "subject", "wrong_coverage", "missing", "flag", "flag_type",
                                    "cells", "paired", "paired_e8h", "collapse", "order", "row",
                                    "shift_gb", "ssim_y", "psnr_db"])
def test_tampering_rejected_even_when_csv_agrees(replay, change):
    summary = _read(replay/"summary.json")
    s = summary["scenes"][0]
    row = s["inputs"][1]
    if change == "source":
        summary["sources"]["models/e8f.json"] = "a"*64
    elif change == "config":
        summary["config"]["tau"] = 2.
    elif change == "seeds":
        s["seeds"][0] += 1
    elif change in ("dn", "projection"):
        row[change+"_sha256"] = "b"*64
    elif change == "warp":
        row["projections"]["EDGE"] = "c"*64
    elif change in ("near", "far", "subject"):
        row["epe"]["E9"][change] += .001
    elif change == "wrong_coverage":
        row["epe"]["LOCAL"] = row["epe"]["E8H"]
    elif change == "missing":
        del row["epe"]["E8G"]["moving"]
    elif change == "flag":
        row["local"]["LOCAL"][5] = False
    elif change == "flag_type":
        row["layered"]["EDGE"][1] = 1
    elif change == "cells":
        row["discrete_cells"]["E9"][5] += 1
    elif change.startswith("paired"):
        s[change]["edge_sigma"]["ratio_se"] += .03
    elif change == "collapse":
        s[change]["motion_ref_weight"] += .02
    elif change == "order":
        s["curve"][13], s["curve"][14] = s["curve"][14], s["curve"][13]
    elif change == "row":
        s["rows"][-1] = s["curve"][17]
    else:
        s["curve"][17][change] += .005
    _replace(replay, summary)
    with pytest.raises(ValueError):
        audit.verify(replay)


@pytest.mark.parametrize("change", ["valid", "wall", "reference", "old", "candidate", "support",
                                    "weight", "fallback", "shape", "nonfinite", "digest"])
def test_numeric_evidence_recomputed_after_checksum_replacement(replay, change):
    summary = _read(replay/"summary.json")
    path = replay/"courier/evidence.npz"
    with np.load(path, allow_pickle=False) as z:
        arrays = {k:z[k] for k in z.files}
    if change in ("valid", "wall"):
        arrays[change][5, 9] ^= True
    elif change == "reference":
        arrays["outputs"][0, 2, 9, 3] += .06
    elif change == "old":
        arrays["outputs"][9, 0, 0, 0] += .04
    elif change == "candidate":
        arrays["outputs"][18, 0, 8, 15] += .12
    elif change == "support":
        arrays["neff"][16, 1, 7, 6] = 4.
    elif change == "weight":
        arrays["ref_weight"][17, 0, 8, 9] = 1.1
    elif change == "fallback":
        arrays["fallback"][18, 0, 7, 8] = True
        arrays["outputs"][18, 0, 7, 8] += .1
    elif change == "shape":
        arrays["outputs"] = arrays["outputs"][:-1]
    elif change == "nonfinite":
        arrays["outputs"][16, 1, 0, 0] = np.nan
    np.savez(path, **arrays)
    if change != "digest":
        summary["scenes"][0]["archives"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        _replace(replay, summary)
    with pytest.raises(ValueError, match="Previous trajectory" if change == "old" else None):
        audit.verify(replay)


def test_draw_log_checked_even_on_last_scene(replay):
    path = replay/"chart/draws.csv"
    rows = audit.linear._table(path)
    rows[-1]["edge_neff"] = "18"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="edge_neff"):
        audit.verify(replay)
