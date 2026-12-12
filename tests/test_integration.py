"""Checks across component boundaries, including user-facing evidence files."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from nightburst.experiment import experiment
from nightburst.export import export_burst
from nightburst.pipeline import Capture, METHODS, Pipeline, source_hash
from nightburst.report import build_report
from nightburst.sensor import unpack
from nightburst.synthetic import example


def test_evidence_reconstructs_image_and_neff(tmp_path):
    cap, scene = example(320, 192)
    export_burst(cap, tmp_path, scene)
    meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf8"))
    assert meta["source_sha256"] == source_hash() and meta["tau"] == 1
    restored = np.load(tmp_path / "fused_linear.npy")
    with np.load(tmp_path / "projection.npz") as geom, np.load(tmp_path / "fusion.npz") as fusion:
        weights = fusion["weights"].astype(float)
        good = ~fusion["invalid"]
        np.testing.assert_allclose(weights.sum(axis=0)[good], 1, atol=4e-7)
        reproduced = np.sum(weights * geom["values"], axis=0)
        np.testing.assert_allclose(fusion["image"][good], reproduced[good], atol=5e-7)
        np.testing.assert_allclose(fusion["neff"][good], 1 / (weights**2).sum(axis=0)[good], rtol=1e-6)
        np.testing.assert_array_equal(unpack(fusion["image"]), restored)
    with (tmp_path / "points.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 24
    for spot in scene["points"]:
        local = [r for r in rows if r["point"] == spot]
        x, y = scene["points"][spot]
        assert sum(float(r["weight"])*float(r["value"]) for r in local) == pytest.approx(restored[y, x], abs=5e-7)
    assert cv2.imread(str(tmp_path / "comparison.png")).shape == (192, 3*320, 3)


def test_locked_working_point_and_truth_separation():
    cap, scene = example(320, 192)
    pipeline = Pipeline(cap)
    expected = pipeline.result("E7", 8, 1)
    scene["clean"][:] = 0
    scene["visible"][:] = False
    scene["flow"][:] = 100
    normal = Pipeline(cap).result()
    np.testing.assert_array_equal(normal["image"], expected["image"])
    np.testing.assert_array_equal(normal["weights"], expected["weights"])


def test_single_local_dng_blinding_and_no_truth(tmp_path):
    cap = Capture(np.full((1, 48, 52), 128, np.uint16), 0, cfa="GRBG", origin=(1, 1),
                  metadata={"source":"dng"})
    export_burst(cap, tmp_path)
    assert not (tmp_path / "truth.npz").exists()
    key = json.loads((tmp_path / "reveal_after_scoring.json").read_text())
    assert set(key.values()) == set(METHODS)
    for label, method in key.items():
        assert (tmp_path / "blind" / f"{label}.png").read_bytes() == (tmp_path / f"{method}.png").read_bytes()


def test_pilot_report_and_balanced_csv(tmp_path):
    config = Path(__file__).resolve().parents[1] / "configs/pilot.json"
    cfg = json.loads(config.read_text(encoding="utf8"))
    cfg.update(repeats=2, scenes=cfg["scenes"][:1], tau_grid=[0.5, 1.0], frame_counts=[8])
    small = tmp_path / "small.json"
    small.write_text(json.dumps(cfg))
    folder = tmp_path / "pilot"
    rows = experiment(small, folder)
    html = build_report(folder).read_text(encoding="utf8")
    assert all(r["repeats"] == 2 for r in rows)
    assert set(r["method"] for r in rows) == set(METHODS) | {"oracle"}
    assert "data:image/png;base64," in html and "<svg" in html
    assert "NaN" not in html.split("<script>")[-1]
    assert source_hash() in html
    cfg["scenes"][0]["split"] = "../outside"
    small.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="folder-safe"):
        experiment(small, folder)
