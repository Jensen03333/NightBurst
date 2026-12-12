"""A tiny two-level chart and an R2 stand-in. No E8 inference or holdout loading."""
import json
import shutil

import numpy as np
import pytest

from learn import audit, benchmark
from nightburst.experiment import write_csv, write_json


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


@pytest.fixture(scope="module")
def miniature(tmp_path_factory):
    home = tmp_path_factory.mktemp("learn_test")
    cfg = benchmark.config()
    spec = dict(name="chart", title="Chart", role="validation", seed=131, a=.0008, b=.00001)
    cfg.update(size=[32, 24], repeats=4, eval_scenes=[spec])
    y, x = np.indices((24, 32))
    raw = np.where(x < 16, .035, .31).astype(np.float32)
    raw[:2, :2] = 1.
    masks = dict(flat=(x < 10) & (y > 3), wall=x < 9, sign=y >= 12, edge=y >= 6,
                 moving_edge=abs(x-16) <= 2, motion=(x > 5) & (x < 25), moving_dark=x < 12)
    scene = dict(cfa="RGGB", ref=3, clean=np.stack([raw]*8), masks=masks,
                 points={"motion": [12, 8], "wall": [6, 7], "sign": [22, 20]})
    (home / "configs").mkdir()
    (home / "models").mkdir()
    write_json(home / "configs/learn.json", cfg)
    (home / "models/e8.json").write_bytes(b'{"stand_in":"R2"}\r\n')

    class StandIn:
        def __init__(self, geom, ref, indices):
            self.args = geom, ref, indices

        def result(self, tau):
            geom, ref, indices = self.args
            return benchmark.r2(geom, ref, tau=tau, indices=indices)

    # Use the full grid, including mock E8 preparation at 2, 4 and 8 frames.
    with pytest.MonkeyPatch.context() as patch:
        files = ("configs/learn.json", "models/e8.json")
        for module in (benchmark, audit):
            patch.setattr(module, "ROOT", home)
            patch.setattr(module, "CONFIG", home / "configs/learn.json")
        patch.setattr(benchmark, "SOURCES", files)
        patch.setattr(audit, "FILES", files)
        patch.setattr(benchmark, "_prepare", StandIn)
        patch.setattr(benchmark, "source", lambda s: {"chart": scene}[s["name"]])
        patch.setattr(audit, "_scene", lambda name: {"chart": scene}[name])
        folder = home / "report"
        benchmark.run(folder, jobs=1)
        yield folder


@pytest.fixture
def replay(miniature, tmp_path):
    return shutil.copytree(miniature, tmp_path / "copy")


def test_full_grid_draw_replay_and_binary_model_hash(miniature):
    assert audit.verify(miniature) == dict(scenes=1, rows=28, draws=112, paired=5,
                                           reference_draws=4, archived_draws=0, matched=1)
    record = _read(miniature / "summary.json")
    scene = record["scenes"][0]
    assert scene["matched"]["ratio"] == 1.
    assert all(p == dict(ratio=1., delta=0., ratio_se=0., delta_se=0.) for p in scene["paired"].values())
    for name, n in (("evidence.npz", 4), ("sweep.npz", 24)):
        with np.load(miniature / "chart" / name, allow_pickle=False) as z:
            assert z["outputs"].shape == (n, 4, 24, 32)
    import hashlib
    assert record["sources"]["models/e8.json"] == hashlib.sha256(b'{"stand_in":"R2"}\r\n').hexdigest()


def _replace(replay, report):
    scene = report["scenes"][0]
    write_json(replay / "summary.json", report)
    write_json(replay / "chart/summary.json", scene)
    for folder in (replay, replay / "chart"):
        write_csv(folder / "metrics.csv", scene["curve"])


@pytest.mark.parametrize("change", ["model", "config", "seeds", "projection", "paired", "curves",
                                    "collapse", "grid", "main", "shift_gb", "ssim_y", "psnr_db"])
def test_reject_disagreement_even_when_csv_and_local_summary_are_updated(replay, change):
    summary = _read(replay / "summary.json")
    scene = summary["scenes"][0]
    if change == "model":
        summary["sources"]["models/e8.json"] = "a" * 64
    elif change == "config":
        summary["config"]["tau"] = 2.
    elif change == "seeds":
        scene["seeds"][1] += 2
    elif change == "projection":
        scene["inputs"][1]["projection_sha256"] = "a" * 64
    elif change == "paired":
        scene["paired"]["motion_mae"]["ratio_se"] = .001
    elif change == "curves":
        scene["matched"]["sigma"] += .0001
    elif change == "collapse":
        scene["collapse"]["motion_ref_ge_95_rate"] += .1
    elif change == "grid":
        scene["curve"][1], scene["curve"][2] = scene["curve"][2], scene["curve"][1]
    elif change == "main":
        scene["rows"][2]["wall_sigma"] *= .9
    else:
        scene["curve"][-1][change] += .0005
    _replace(replay, summary)
    with pytest.raises(ValueError):
        audit.verify(replay)


@pytest.mark.parametrize("change", ["valid", "flat", "E0", "sweep", "fallback", "weight", "support",
                                    "motion", "hash", "nonfinite"])
def test_check_numeric_evidence_beyond_checksum(replay, change):
    report = _read(replay / "summary.json")
    name = "sweep.npz" if change in ("sweep", "support", "hash") else "evidence.npz"
    path = replay / "chart" / name
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    if change in ("valid", "flat", "motion"):
        a[change][7, 9] ^= True
    elif change == "E0":
        a["outputs"][0, 0, 10, 8] += .03
    elif change == "sweep":
        a["outputs"][2, 0, 10, 8] += .15
    elif change == "support":
        a["neff"][0, 0, 10, 8] = 4.  # First non-default condition has two enabled frames.
    elif change == "fallback":
        a["fallback"][3, 1, 8, 12] = True
        a["outputs"][3, 1, 8, 12] += .1
    elif change == "weight":
        a["ref_weight"][3, 0, 10, 8] = 1.1
    elif change == "nonfinite":
        a["outputs"][3, 0, 0, 0] = np.nan
    np.savez(path, **a)
    if change != "hash":
        report["scenes"][0]["archives"][name] = audit._digest(path)
        _replace(replay, report)
    with pytest.raises(ValueError):
        audit.verify(replay)


def test_draw_level_measurements_checked(replay):
    path = replay / "chart/draws.csv"
    rows = audit._table(path)
    rows[3]["edge_neff"] = "2.75"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="edge_neff"):
        audit.verify(replay)
