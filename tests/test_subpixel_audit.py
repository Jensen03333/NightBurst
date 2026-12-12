"""An isolated two-chart replay and an archived baseline, with all learned methods replaced."""
import hashlib
import json
import shutil

import numpy as np
import pytest

from nightburst.experiment import write_csv, write_json
from subpixel import audit, benchmark


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


@pytest.fixture(scope="module")
def miniature(tmp_path_factory):
    root = tmp_path_factory.mktemp("subpixel_replay")
    cfg = benchmark.config()
    specs = [dict(name=name, title=name, role=role, seed=seed, a=.0006, b=.00001)
             for name, role, seed in (("umbrella", "development", 210), ("chart", "holdout", 310))]
    cfg.update(size=[32, 24], repeats=4, eval_scenes=specs)
    (root / "configs").mkdir()
    (root / "models").mkdir()
    write_json(root / "configs/subpixel.json", cfg)
    (root / "models/e8f.json").write_bytes(b"e8f\r\n")
    y, x = np.indices((24, 32))
    raw = np.where(x < 16, .045, .35).astype(np.float32)
    raw[:2, :2] = 1.
    masks = dict(flat=(x < 8) & (y > 3), wall=x < 9, sign=y > 10, edge=y >= 5,
                 moving_edge=abs(x-16) <= 2, motion=(x > 5) & (x < 26), moving_dark=x < 13)
    chart = dict(clean=np.stack([raw]*8), ref=3, cfa="RGGB", masks=masks,
                 points=dict(wall=[6, 7], motion=[13, 9], sign=[23, 15]))

    def projections(pipe):
        old = pipe.geometry("E7")
        results = {}
        for i, label in enumerate(("E8G", "FLOW", "CUBIC", "E8H")):
            g = {k: a.copy() for k, a in old.items()}
            g["flow"][0, ..., 0] += i % 2
            g["values"][0] += .007*i
            if label in ("FLOW", "E8H"):
                g["layered"] = np.arange(len(g["values"])) == 0
            results[label] = g
        return results

    def score(scene, geoms, cap):
        assert scene is chart and len(geoms) == 4
        return {"E8G": dict(moving=.5, static=.25, subject=.2),
                "FLOW": dict(moving=.45, static=.26, subject=.3)}

    with pytest.MonkeyPatch.context() as patch:
        files = ("configs/subpixel.json", "models/e8f.json")
        for module in (benchmark, audit):
            patch.setattr(module, "ROOT", root)
            patch.setattr(module, "CONFIG", root / files[0])
        patch.setattr(benchmark, "SOURCES", files)
        patch.setattr(audit, "FILES", files)
        patch.setattr(audit, "PREVIOUS", root/"previous")
        patch.setattr(benchmark, "source", lambda spec: chart)
        patch.setattr(audit, "_scene", lambda name: chart)
        for module in (audit, benchmark):
            patch.setattr(module, "_variants", projections)
        patch.setattr(benchmark, "_motion", score)
        patch.setattr(benchmark.previous, "_candidate", lambda g, ref, tau, ids:
                      benchmark.linear.r2(g, ref, tau=.7*tau, indices=ids))
        out = root/"experiment"
        summary = benchmark.run(out, jobs=1)
        old = dict(summary["scenes"][0], role="holdout")
        folder = audit.PREVIOUS/"umbrella"
        folder.mkdir(parents=True)
        archive = folder/"evidence.npz"
        with np.load(out/"umbrella/evidence.npz", allow_pickle=False) as z:
            saved = {k: z[k] for k in z.files}
        old["inputs"] = [{k: row[k] for k in ("seed", "dn_sha256", "projection_sha256")} for row in old["inputs"]]
        for key in audit.compact.FIELDS:
            old_array = np.zeros_like(saved[key])
            old_array[[0, 4, 5, 6, 13, 14, 15]] = saved[key][:7]
            saved[key] = old_array
        np.savez_compressed(archive, **saved)
        old["archives"] = {archive.name: hashlib.sha256(archive.read_bytes()).hexdigest()}
        write_json(audit.PREVIOUS/"summary.json", dict(scenes=[old]))
        yield out


@pytest.fixture
def replay(miniature, tmp_path):
    return shutil.copytree(miniature, tmp_path/"copy")


def test_replay_validates_all_conditions_and_selected_archived_indices(miniature):
    assert audit.verify(miniature) == dict(scenes=2, rows=32, draws=128, reference_draws=8,
                                           archived_draws=28, paired=10, paired_e8g=10)
    report = _read(miniature/"summary.json")
    assert set(report["sources"]) == {"models/e8f.json", "nightburst", "configs/subpixel.json"}
    assert report["sources"]["models/e8f.json"] == hashlib.sha256(b"e8f\r\n").hexdigest()
    scene = report["scenes"][0]
    assert scene["rows"] == [scene["curve"][idx] for idx in (0, 3, 6, 9, 12, 15)]
    for item in scene["inputs"]:
        assert item["projections"]["E8G"] == item["projection_sha256"]
        assert len(set(item["projections"].values())) == 4
        assert item["epe"]["FLOW"]["subject"] == .3
    for key, base in (("paired", 3), ("paired_e8g", 6)):
        assert scene[key]["edge_sigma"]["ratio"] == pytest.approx(
            scene["curve"][15]["edge_sigma"]/scene["curve"][base]["edge_sigma"])
    with np.load(miniature/"chart/evidence.npz", allow_pickle=False) as z:
        for k in audit.compact.FIELDS:
            assert z[k].shape == (16, 4, 24, 32)
        assert not np.array_equal(z["outputs"][6], z["outputs"][15])


def _replace(out, report):
    write_json(out/"summary.json", report)
    for scene in report["scenes"]:
        write_json(out/scene["name"]/"summary.json", scene)
        write_csv(out/scene["name"]/"metrics.csv", scene["curve"])
    write_csv(out/"metrics.csv", [r for scene in report["scenes"] for r in scene["curve"]])


@pytest.mark.parametrize("change", ["model", "config", "seeds", "dn", "projection", "order", "default",
                                    "collapse", "paired", "paired_e8g", "shift_gb", "ssim_y", "psnr_db",
                                    "warp", "epe", "missing_epe", "missing_subject", "subject"])
def test_detects_synchronized_csv_and_summary_edits(replay, change):
    report = _read(replay/"summary.json")
    scene = report["scenes"][0]
    if change == "model":
        report["sources"]["models/e8f.json"] = "a"*64
    elif change == "config":
        report["config"]["acceptance"]["edge_sigma_vs_e8g_max"] = 2.
    elif change == "seeds":
        scene["seeds"][0] += 1
    elif change in ("dn", "projection"):
        scene["inputs"][1][change+"_sha256"] = "b"*64
    elif change == "warp":
        scene["inputs"][1]["projections"]["CUBIC"] = "c"*64
    elif change == "epe":
        scene["inputs"][1]["epe"]["FLOW"]["moving"] = -1.
    elif change == "missing_epe":
        del scene["inputs"][1]["epe"]["FLOW"]["static"]
    elif change == "missing_subject":
        del scene["inputs"][2]["epe"]["E8G"]["subject"]
    elif change == "subject":
        scene["inputs"][2]["epe"]["E8G"]["subject"] = "none"
    elif change == "order":
        scene["curve"][13], scene["curve"][14] = scene["curve"][14], scene["curve"][13]
    elif change == "default":
        scene["rows"][-1] = scene["curve"][14]
    elif change == "collapse":
        scene["collapse"]["motion_ref_weight"] += .05
    elif change.startswith("paired"):
        scene[change]["edge_sigma"]["ratio_se"] += .03
    else:
        scene["curve"][14][change] += .005
    _replace(replay, report)
    with pytest.raises(ValueError):
        audit.verify(replay)


@pytest.mark.parametrize("change", ["valid", "wall", "reference", "old", "candidate", "support",
                                    "weight", "fallback", "shape", "nonfinite", "digest"])
def test_numeric_evidence_recomputed_after_checksum_replacement(replay, change):
    report = _read(replay/"summary.json")
    path = replay/"umbrella/evidence.npz"
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if change in ("valid", "wall"):
        arrays[change][5, 9] ^= True
    elif change == "reference":
        arrays["outputs"][0, 2, 9, 3] += .06
    elif change == "old":
        arrays["outputs"][6, 0, 0, 0] += .04  # Off-mask, still covered by archived parity.
    elif change == "candidate":
        arrays["outputs"][15, 0, 8, 15] += .12
    elif change == "support":
        arrays["neff"][13, 1, 7, 6] = 4.
    elif change == "weight":
        arrays["ref_weight"][14, 0, 8, 9] = 1.1
    elif change == "fallback":
        arrays["fallback"][15, 0, 7, 8] = True
        arrays["outputs"][15, 0, 7, 8] += .1
    elif change == "shape":
        arrays["outputs"] = arrays["outputs"][:-1]
    elif change == "nonfinite":
        arrays["outputs"][13, 1, 0, 0] = np.nan
    np.savez(path, **arrays)
    if change != "digest":
        report["scenes"][0]["archives"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        _replace(replay, report)
    with pytest.raises(ValueError, match="Previous trajectory" if change == "old" else None):
        audit.verify(replay)


def test_draw_log_checked_even_on_last_scene(replay):
    path = replay/"chart/draws.csv"
    rows = audit.linear._table(path)
    rows[-1]["edge_neff"] = "18"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="edge_neff"):
        audit.verify(replay)
