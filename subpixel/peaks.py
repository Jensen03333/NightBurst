"""Post-hoc audit of the frozen two-motion gate. No warping, fusion or threshold search."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from contour.phone import _target
from nightburst.align import _guide
from nightburst.experiment import write_json
from nightburst.pipeline import source_hash
from nightburst.real import REAL, ROOT, fingerprint, frozen_config
from refine.real import _check, _read, _sha
from subpixel import geometry

DEFAULT = ROOT / "results/subpixel/peaks"
PHONE = ROOT / "results/subpixel/phone"
GEOMETRY = ROOT / "subpixel/geometry.py"
REASONS = ("too_small", "no_pair", "relative_height", "secondary_sigma", "third_peak",
           "shift_limit", "separation", "accepted")
THRESHOLDS = dict(min_side=16, local_window=5, relative_height_strict=.22, secondary_sigma_min=7.,
                  third_ratio_strict_max=.7, shift_fraction_strict_max=1/3, separation_min_cells=3.)


def _ratio(a, b):
    return float(a)/float(b) if a is not None and b is not None and b > 0 else None


def _explain(corr):
    """Rank all local maxima before the initial cut so rejected second peaks remain visible."""
    h, w = corr.shape
    _check(np.isfinite(corr).all(), "non-finite correlation")
    t = THRESHOLDS
    maxima = cv2.dilate(corr, np.ones((t["local_window"],)*2, np.uint8))
    y, x = np.nonzero(corr == maxima)
    ranked = sorted(zip(corr[y, x], x-w//2, y-h//2, strict=True), reverse=True)
    cutoff = t["relative_height_strict"] * corr.max()
    count = int(((corr == maxima) & (corr > cutoff)).sum())
    sigma = corr.std()
    first = ranked[0][0]
    second = ranked[1][0] if len(ranked) > 1 else None
    third = ranked[2][0] if len(ranked) > 2 else None
    shifts = np.array([p[1:] for p in ranked[:2]], np.float32)
    distance = float(np.linalg.norm(shifts[0]-shifts[1])) if len(shifts) == 2 else None
    if min(h, w) < t["min_side"]:
        reason = "too_small"
    elif len(ranked) < 2:
        reason = "no_pair"
    elif count < 2:
        reason = "relative_height"
    elif second < t["secondary_sigma_min"] * sigma:
        reason = "secondary_sigma"
    elif count > 2 and third >= t["third_ratio_strict_max"] * second:
        reason = "third_peak"
    elif np.any(abs(shifts) >= np.array([w, h])/3):
        reason = "shift_limit"
    elif distance < t["separation_min_cells"]:
        reason = "separation"
    else:
        reason = "accepted"
    row = dict(local_maxima=len(ranked), above_floor=count, cutoff=float(cutoff), sigma=float(sigma),
               primary=float(first), secondary=float(second) if second is not None else None,
               third=float(third) if third is not None else None,
               secondary_ratio=_ratio(second, first), secondary_sigma=_ratio(second, sigma),
               third_ratio=_ratio(third, second), primary_dx=int(ranked[0][1]), primary_dy=int(ranked[0][2]),
               secondary_dx=int(ranked[1][1]) if second is not None else None,
               secondary_dy=int(ranked[1][2]) if second is not None else None,
               separation_cells=distance, separation_px=2*distance if distance is not None else None,
               first_failure=reason, layered=reason == "accepted")
    return row, shifts if row["layered"] else None


def _spectrum(image):
    return np.fft.rfft2(image - cv2.GaussianBlur(image, (0, 0), 2))


def _frame(spectrum, source):
    cross = spectrum.conj() * _spectrum(source)
    surface = np.fft.fftshift(np.fft.irfft2(cross/(abs(cross)+1.e-6)**.85, s=source.shape))
    row, shifts = _explain(surface)
    actual = geometry._peaks(spectrum, source)
    _check((actual is None and shifts is None) or
           (actual is not None and shifts is not None and np.array_equal(shifts, actual)),
           "diagnosis differs from frozen _peaks")
    return row


def _distribution(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    percentiles = np.percentile(values, [0, 50, 90, 100]).tolist() if values else [None]*4
    return dict(count=len(values), **dict(zip(("min", "p50", "p90", "max"), percentiles, strict=True)))


def _stats(rows):
    counts = Counter(r["first_failure"] for r in rows)
    _check(sum(counts[k] for k in REASONS) == len(rows), "unknown failure reason")
    return dict(auxiliary_frames=len(rows), layered_frames=counts["accepted"],
                reasons={k: counts[k] for k in REASONS},
                **{key: _distribution(rows, key) for key in
                   ("secondary_ratio", "secondary_sigma", "third_ratio", "separation_cells")})


def _scene(spec, scene):
    sid, files = spec["id"], spec["files"]
    n = len(files)
    width, height = spec["roi"][2:]
    ref = files.index(spec["reference_file"])
    _check(scene["id"] == sid and scene["frames"] == n and scene["ref"] == ref
           and scene["roi"] == spec["roi"], "phone selection")
    path = REAL / sid / "acquisition.npz"
    digest = _sha(path)
    _check(digest == scene["source_files"]["acquisition.npz"], "calibration archive digest")
    with np.load(path, allow_pickle=False) as archive:
        _check(hashlib.sha256(archive["dn"].tobytes()).hexdigest() == scene["dn_sha256"],
               "decoded DN digest")
        values, valid = archive["values"], archive["valid"]
    _check(values.shape == valid.shape == (n, height//2, width//2, 4)
           and values.dtype == np.float32 and np.isfinite(values).all() and valid.dtype == bool,
           "calibrated arrays")
    reference = _guide(values[ref], valid[ref])
    spectrum = _spectrum(reference)
    _check(np.array_equal(spectrum, geometry._spectrum(reference)), "reference spectrum")
    rows = [dict(id=sid, title=spec["title"], ref=ref, frame=i, file=files[i],
                 **_frame(spectrum, _guide(values[i], valid[i]))) for i in range(n) if i != ref]
    stats = _stats(rows)
    _check(stats["layered_frames"] == scene["layered_frames"], f"{sid} phone trigger count")
    return dict(id=sid, title=spec["title"], ref=ref, acquisition_sha256=digest, **stats), rows


def run(out=DEFAULT, verify=False):
    """Read the calibrated phone archives and compare every recorded decision with frozen code."""
    out = Path(out).resolve()
    _check(out.is_relative_to(ROOT) and out != ROOT and all(
        not out.is_relative_to(src.resolve()) and not src.resolve().is_relative_to(out)
        for src in (REAL, PHONE, GEOMETRY.parent)), "select a separate output directory")
    cfg = frozen_config()
    report_path = PHONE / "summary.json"
    report = _read(report_path)
    _check(report["config_sha256"] == fingerprint() and report["source_sha256"] == source_hash()
           and report["geometry_sha256"] == _sha(GEOMETRY)
           and len(report["scenes"]) == len(cfg["scenes"]), "phone or algorithm fingerprint")
    scenes, rows = [], []
    for spec, saved in zip(cfg["scenes"], report["scenes"], strict=True):
        scene, records = _scene(spec, saved)
        scenes.append(scene)
        rows.extend(records)
    stats = _stats(rows)
    _check(stats["layered_frames"] == report["layered_frames"]
           and len(rows) + len(scenes) == report["frames"], "phone totals")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode("utf-8-sig")
    summary = dict(scenes=scenes, thresholds=dict(THRESHOLDS), phone_sha256=_sha(report_path),
                   geometry_sha256=_sha(GEOMETRY), config_sha256=fingerprint(),
                   frames_sha256=hashlib.sha256(data).hexdigest(), **stats)
    if not verify:
        out.mkdir(parents=True, exist_ok=True)
    table = _target(out, "frames.csv")
    target = _target(out, "summary.json")
    if verify:
        _check(table.read_bytes() == data and _read(target) == summary, "saved peak diagnostics")
    else:
        table.write_bytes(data)
        write_json(target, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = run(args.out, verify=args.verify)
    print(result["auxiliary_frames"], result["reasons"])
