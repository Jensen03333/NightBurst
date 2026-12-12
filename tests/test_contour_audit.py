"""Independent miniature exports. No real holdout scene or fusion method is run."""
import json
import math
from statistics import mean, stdev

import numpy as np
import pytest

from contour import audit

MEASURES = {"motion_mae": "motion", "dark_sigma": "moving_dark", "wall_sigma": "wall",
            "edge_mae": "moving_edge", "edge_sigma": "moving_edge"}

def _write(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf8")


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _make_report(data, name, offsets, gain):
    """Use scalar per-site statistics and known two-level step profiles."""
    rows = []
    valid, truth = data["valid"], data["truth"]
    for i, method in enumerate(("E0", "E7", "R1", "R2")):
        images = data["outputs"][i].astype(float)
        mu = images.mean(axis=0)
        lo, hi = mu[3, 0], mu[3, -1]
        roi = data["moving_edge"] & valid
        motion = data["motion"] & valid
        psnr = [-10 * math.log10(mean((v-t)**2 for v, t in zip(x[valid], truth[valid])))
                for x in images]
        result = dict(name=name, method=method, edge_px=.8, sign_contrast=(hi-lo)/(hi+lo),
                      motion_neff=float(data["neff"][i][:, motion].mean()),
                      edge_neff=float(data["neff"][i][:, roi].mean()),
                      edge_ref_weight=float(data["ref_weight"][i][:, roi].mean()),
                      fallback_rate=float(data["fallback"][i][:, valid].mean()), psnr_db=mean(psnr))
        for key, label in MEASURES.items():
            sites = np.argwhere(valid & data[label])
            if key.endswith("_sigma"):
                result[key] = mean(stdev(images[:, y, x]) for y, x in sites)
            else:
                result[key] = mean(abs(mu[y, x] - truth[y, x]) for y, x in sites)
        rows.append(result)
    # R1 and R2 are deterministic spatial gain maps times a short sequence of
    # positive offsets. Thus the deletion statistics need no image arithmetic.
    paired = {}
    for key, label in MEASURES.items():
        factor = gain[data[label] & valid].mean() / 1024
        statistic = stdev if key.endswith("_sigma") else mean
        loo = []
        for j in range(len(offsets[0])):
            a, b = [statistic(row[:j] + row[j+1:]) for row in offsets]
            loo.append((b / a, (b - a) * factor))
        n = len(loo)
        a, b = map(statistic, offsets)
        sr, sd = (stdev(values)*(n-1)/math.sqrt(n) for values in zip(*loo))
        paired[key] = dict(ratio=b/a, delta=(b-a)*factor, ratio_se=sr, delta_se=sd)
    return rows, paired


@pytest.fixture
def export(tmp_path, monkeypatch):
    # No regeneration of project scenes. The same tiny fixture exercises the
    # archived-scene and fresh-scene branches, both using synthetic sensor DN.
    cfg = _read(audit.CONFIG)
    specs = [dict(name=name, role=role, title=name, seed=50, a=.01, b=.0003)
             for name, role in (("tram", "development"), ("toy", "holdout"))]
    seeds = list(range(50, 55))
    cfg.update(scenes=specs, size=[16, 6], repeats=len(seeds))
    _write(tmp_path / "config.json", cfg)
    monkeypatch.setattr(audit, "CONFIG", tmp_path / "config.json")
    monkeypatch.setattr(audit, "PREVIOUS", tmp_path / "previous")
    y, x = np.indices((6, 16))
    masks = dict(moving_edge=abs(x-8) <= 2, moving_dark=x < 7, motion=x > 4,
                 wall=x < 5, sign=y >= 0, edge=y >= 2)
    truth = np.where(x < 8, .125, .625).astype(np.float32)
    truth[0, 0] = 1.
    source = dict(ref=3, cfa="RGGB", clean=np.stack([truth]*8), masks=masks)
    dn = np.stack([np.where(x < 8, 570, 2586) + j for j in (1, 3, 10, 6, 7)]).astype(np.uint16)
    dn[1, 1, 1] = 4095
    good = dn < 4095
    valid = good.all(axis=0) & (truth < 1.)
    monkeypatch.setattr(audit, "previous_scene", lambda name: {"tram": source}[name])
    monkeypatch.setattr(audit, "new_scene", lambda name: {"toy": source}[name])

    def observe(s, seed, a, b):
        assert s is source and (a, b) == (.01, .0003)
        frame = np.zeros((8, *truth.shape), np.uint16)
        frame[3] = dn[seed - 50]
        return frame
    monkeypatch.setattr(audit, "observe", observe)
    offsets = ([2, 8, 6, 12, 4], [2, 4, 3, 5, 2])
    gain = np.where(x < 8, 1., 2.)
    images = [(dn.astype(np.float32) - 64) / 4031]
    for sequence in ([5, 7, 3, 6, 1], *offsets):
        raw = truth + np.array(sequence)[:, None, None] * gain / 1024
        raw[:, 0, 0] = .95
        raw[~good] = 1.
        images.append(raw.astype(np.float32))
    counts = np.array([1, 4, 2, 4], np.float32)[:, None, None, None]
    fallback = np.zeros_like(images, dtype=bool)
    fallback[0] = good
    data = dict(truth=truth, valid=valid, outputs=np.array(images), fallback=fallback,
                neff=counts * good, ref_weight=good / counts, **masks)
    previous = audit.PREVIOUS / "tram"
    previous.mkdir(parents=True)
    _write(previous / "summary.json", dict(specs[0], seeds=seeds))
    np.savez(previous / "evidence.npz", truth=truth, valid=valid, E7=images[1], R1=images[2],
             E7_neff=data["neff"][1], R1_neff=data["neff"][2], **masks)
    scenes = []
    for spec in specs:
        out = tmp_path / spec["name"]
        out.mkdir()
        np.savez(out / "evidence.npz", **data)
        rows, paired = _make_report(data, spec["name"], offsets, gain)
        scenes.append(dict(spec, seeds=seeds, rows=rows, paired=paired))
    _write(tmp_path / "summary.json", dict(config=cfg, scenes=scenes))
    return tmp_path


def test_replay_uses_seed_dn_and_paired_deletions(export):
    assert audit.verify(export) == dict(scenes=2, rows=8, draws=40, paired=10,
                                        reference_draws=10, archived_draws=10)


@pytest.mark.parametrize("field", ["config", "scene_order", "seed", "method_order", "edge_px",
                                   "psnr_db", "edge_ref_weight", "fallback_rate", "delta_se",
                                   "ratio_se", "ratio", "delta", "missing_metric"])
def test_invalid_report_is_detected(export, field):
    path = export / "summary.json"
    summary = _read(path)
    first = summary["scenes"][0]
    if field == "config":
        summary["config"]["acceptance"]["edge_sigma_ratio_max"] = 1.1
    elif field == "scene_order":
        summary["scenes"].reverse()
    elif field == "seed":
        first["seeds"][1] += 1
    elif field == "method_order":
        first["rows"].reverse()
    elif field in ("ratio_se", "delta_se", "ratio", "delta"):
        first["paired"]["motion_mae"][field] += .0001
    elif field == "missing_metric":
        first["paired"].pop("dark_sigma")
    else:
        first["rows"][2][field] += .0001
    _write(path, summary)
    with pytest.raises(ValueError):
        audit.verify(export)


@pytest.mark.parametrize("damage", ["truth", "wall", "valid", "e0", "previous", "saturation",
                                    "fallback", "weight", "shape", "nonfinite"])
def test_invalid_evidence_is_detected(export, damage):
    path = export / "tram" / "evidence.npz"
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    if damage == "truth":
        data["truth"][0, 0] = .75
    elif damage in ("wall", "valid"):
        data[damage][0, 1] ^= True
    elif damage == "e0":
        data["outputs"][0, 0, 0, 0] += .05  # Outside the score mask.
    elif damage == "previous":
        data["outputs"][1, 0, 0, 0] += .05
    elif damage == "saturation":
        data["neff"][3, 1, 1, 1] = 1.
    elif damage == "fallback":
        data["fallback"][3, 0, 2, 4] = True
    elif damage == "weight":
        data["ref_weight"][3, 0, 0, 0] = .98
    elif damage == "shape":
        data["outputs"] = data["outputs"][:, :-1]
    else:
        data["outputs"][3, 0, 0, 0] = np.nan
    np.savez(path, **data)
    with pytest.raises(ValueError):
        audit.verify(export)
