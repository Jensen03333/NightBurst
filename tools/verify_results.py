"""Independent checks on the serialized outputs of run.bat export and evaluate."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nightburst.pipeline import source_hash
from nightburst.sensor import unpack, develop


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    sample = ROOT / "results/sample_0_42"
    pilot = ROOT / "results/pilot"
    meta, manifest = read(sample / "metadata.json"), read(pilot / "manifest.json")
    sha = source_hash()
    if not meta["source_sha256"] == manifest["source_sha256"] == sha:
        raise ValueError("Evidence and code differ. Run export and evaluate again.")
    with np.load(sample / "acquisition.npz") as source:
        assert hashlib.sha256(source["dn"].tobytes()).hexdigest() == meta["dn_sha256"]
    with np.load(sample / "fusion.npz") as result, np.load(sample / "projection.npz") as geometry:
        good = ~result["invalid"]
        weights = result["weights"].astype(float)
        image = result["image"]
        predicted = np.sum(geometry["values"]*weights, axis=0)
        err = float(abs(predicted[good]-image[good]).max())
        np.testing.assert_allclose(weights.sum(0)[good], 1, atol=5e-7)
        np.testing.assert_allclose(result["neff"][good], 1 / (weights**2).sum(0)[good], rtol=1e-6)
        np.testing.assert_allclose(predicted[good], image[good], atol=5e-7)
        np.testing.assert_array_equal(unpack(image), np.load(sample / "fused_linear.npy"))
        np.testing.assert_array_equal(develop(image), cv2.imread(str(sample / "E7.png"))[..., ::-1])
    print(f"All valid RAW sites reconstructed. Max absolute error {err:.3g}.")
    rows = table(pilot / "metrics.csv")
    cfg = manifest["config"]
    total = 0
    for scene in manifest["scenarios"]:
        tag = scene["split"]
        subset = [r for r in rows if r["split"] == tag]
        assert len(subset) == len({(r["method"],r["count"],r["tau"]) for r in subset})
        count = len(table(pilot / tag / "draws.csv"))
        assert count == len(subset) * cfg["repeats"]
        total += count
        with np.load(pilot / tag / "moments.npz") as data:
            for row in subset:
                method = row["method"]
                if int(row["count"]) not in (1, 8) or float(row["tau"]) != cfg["tau"] or method + "_mean" not in data:
                    continue
                wall = data["wall"] & data["valid"]
                motion = data["motion"] & data["valid"]
                s = np.mean(data[method+"_sigma"][wall], dtype=float)
                d = np.mean(abs(data[method+"_mean"]-data["truth"])[motion], dtype=float)
                np.testing.assert_allclose([s,d],[float(row["wall_sigma"]),float(row["motion_mae"])],atol=1e-8)
        print(f"{tag}: {len(subset)} conditions, {count} measurements, moments and metrics agree.")
    assert sha in (pilot / "report.html").read_text(encoding="utf8")
    print(f"Verified {total} measurements. Source SHA-256 {sha}")


if __name__ == "__main__":
    main()
