"""End-to-end mock archive and tamper tests on a generated 32 x 24 sensor chart."""
import hashlib
import json
import shutil

import numpy as np
import pytest

from compact import audit, benchmark
from nightburst.experiment import write_csv, write_json


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


@pytest.fixture(scope="module")
def miniature(tmp_path_factory):
    home = tmp_path_factory.mktemp("compact_test")
    cfg = benchmark.config()
    cfg.update(size=[32, 24], repeats=4,
               eval_scenes=[dict(name="chart", title="Chart", role="validation", seed=990, a=.0005, b=.00001)])
    y, x = np.indices((24, 32))
    raw = np.where(x < 16, .04, .35).astype(np.float32)
    raw[:2, :2] = 1.
    labels = dict(flat=(x < 9) & (y > 4), wall=x < 9, sign=y >= 10, edge=y >= 4,
                  moving_edge=abs(x-16) <= 2, motion=(x > 6) & (x < 25), moving_dark=x < 13)
    scene = dict(clean=np.stack([raw]*8), ref=3, cfa="RGGB", masks=labels,
                 points={"wall": [5, 8], "motion": [14, 9], "sign": [20, 12]})
    (home / "configs").mkdir()
    (home / "models").mkdir()
    write_json(home / "configs/compact.json", cfg)
    for key in ("e8", "e8f"):
        (home / f"models/{key}.json").write_bytes(key.encode() + b"\r\n")

    def mock(g, ref, method, tau, indices):
        # Distinct responses make an accidental swap of paired and paired_e8 detectable.
        effective = tau * (.65 if method == "E8" else 1.)
        return benchmark.prior.r2(g, ref, tau=effective, indices=indices)

    with pytest.MonkeyPatch.context() as patch:
        files = ("configs/compact.json", "models/e8.json", "models/e8f.json")
        for module in (audit, benchmark):
            patch.setattr(module, "ROOT", home)
            patch.setattr(module, "CONFIG", home / files[0])
        patch.setattr(benchmark, "SOURCES", files)
        patch.setattr(audit, "FILES", files)
        patch.setattr(benchmark, "source", lambda s: {"chart": scene}[s["name"]])
        patch.setattr(audit, "_scene", lambda name: {"chart": scene}[name])
        patch.setattr(benchmark, "_learned", mock)
        out = home / "mock"
        benchmark.run(out, jobs=1)
        yield out


@pytest.fixture
def replay(miniature, tmp_path):
    return shutil.copytree(miniature, tmp_path / "copy")


def test_all_thirteen_trajectories_and_two_base_models(miniature):
    assert audit.verify(miniature) == dict(scenes=1, rows=13, draws=52, paired=5, paired_e8=5, reference_draws=4)
    record = _read(miniature / "summary.json")
    for key in ("e8", "e8f"):
        assert record["sources"][f"models/{key}.json"] == hashlib.sha256(key.encode() + b"\r\n").hexdigest()
    scene = record["scenes"][0]
    assert scene["rows"] == [scene["curve"][i] for i in (0, 3, 6, 9, 12)]
    assert all(p["ratio"] == 1. and p["delta_se"] == 0. for p in scene["paired"].values())
    assert scene["paired_e8"]["wall_sigma"]["ratio"] != 1.
    with np.load(miniature / "chart/evidence.npz", allow_pickle=False) as z:
        for key in audit.FIELDS:
            assert z[key].shape == (13, 4, 24, 32)
        assert np.array_equal(z["outputs"][6], z["outputs"][12])


def _replace(out, report):
    scene = report["scenes"][0]
    write_json(out / "summary.json", report)
    write_json(out / "chart/summary.json", scene)
    for folder in (out, out / "chart"):
        write_csv(folder / "metrics.csv", scene["curve"])


@pytest.mark.parametrize("change", ["e8", "e8f", "config", "seeds", "projection", "dn", "paired", "paired_e8",
                                    "collapse", "order", "default", "shift_gr", "ssim_y", "psnr_db"])
def test_detect_coordinated_report_and_csv_edits(replay, change):
    report = _read(replay / "summary.json")
    scene = report["scenes"][0]
    if change in ("e8", "e8f"):
        report["sources"][f"models/{change}.json"] = "b"*64
    elif change == "config":
        report["config"]["tau"] = .8
    elif change == "seeds":
        scene["seeds"][1] += 2
    elif change in ("projection", "dn"):
        scene["inputs"][1][change + "_sha256"] = "b"*64
    elif change in ("paired", "paired_e8"):
        scene[change]["motion_mae"]["ratio_se"] += .01
    elif change == "collapse":
        scene["collapse"]["motion_ref_ge_95_rate"] += .05
    elif change == "order":
        scene["curve"][4], scene["curve"][5] = scene["curve"][5], scene["curve"][4]
    elif change == "default":
        scene["rows"][-1] = scene["curve"][11]
    else:
        scene["curve"][10][change] += .002
    _replace(replay, report)
    with pytest.raises(ValueError):
        audit.verify(replay)


@pytest.mark.parametrize("change", ["valid", "edge", "E0", "E8F", "support", "weight", "fallback",
                                    "nonfinite", "shape", "digest"])
def test_replay_uses_numeric_evidence_beyond_the_archive_digest(replay, change):
    report = _read(replay / "summary.json")
    path = replay / "chart/evidence.npz"
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    if change in ("valid", "edge"):
        arrays[change][8, 9] ^= True
    elif change == "E0":
        arrays["outputs"][0, 0, 8, 8] += .1
    elif change == "E8F":
        arrays["outputs"][11, 2, 7, 15] += .13
    elif change == "support":
        arrays["neff"][10, 1, 7, 7] = 3.5  # Index 10 permits at most two active observations.
    elif change == "weight":
        arrays["ref_weight"][3, 1, 7, 7] = 1.2
    elif change == "fallback":
        arrays["fallback"][9, 0, 7, 8] = True
        arrays["outputs"][9, 0, 7, 8] += .1
    elif change == "nonfinite":
        arrays["neff"][5, 2, 6, 3] = np.nan
    elif change == "shape":
        arrays["outputs"] = arrays["outputs"][:-1]
    np.savez(path, **arrays)
    if change != "digest":
        report["scenes"][0]["archives"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        _replace(replay, report)
    with pytest.raises(ValueError):
        audit.verify(replay)


def test_every_seed_measurement_is_checked(replay):
    path = replay / "chart/draws.csv"
    rows = audit.prior._table(path)
    rows[-1]["edge_neff"] = "13"
    write_csv(path, rows)
    with pytest.raises(ValueError, match="edge_neff"):
        audit.verify(replay)
