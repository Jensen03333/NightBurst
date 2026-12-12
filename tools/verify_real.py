"""Read-only verification of real-burst evidence. Run with python -m tools.verify_real."""
from __future__ import annotations

import base64
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from nightburst.pipeline import METHODS, source_hash
from nightburst.real import CONFIG, REAL, fingerprint, frozen_config, native_roi
from nightburst.sensor import develop, offsets, pack, unpack


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _json(path):
    return json.loads(path.read_text(encoding="utf8"))


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        _require(len(set(reader.fieldnames or [])) == len(reader.fieldnames or []),
                 f"{path.name}: duplicate column")
        return list(reader)


def _archive(path, shapes):
    """Read each member once. Reject missing or additional fields, including synthetic truth."""
    result = {}
    with np.load(path, allow_pickle=False) as archive:
        _require(sorted(archive.files) == sorted(shapes), f"{path.name}: unexpected fields")
        for key, shape in shapes.items():
            dtype = (bool if key in ("valid", "saturated", "invalid", "fallback")
                     else np.uint16 if key == "dn" else np.float32)
            a = archive[key]
            _require(a.shape == shape and a.dtype == dtype and np.isfinite(a).all(),
                     f"{path.name}: invalid {key}")
            result[key] = a
    return result


def _acquisition(folder, meta, shape):
    n, h, w, _ = shape
    data = _archive(folder / "acquisition.npz", dict(
        dn=(n, 2*h, 2*w), values=shape, variance=shape, valid=shape,
        saturated=shape, gains=shape))
    _require(hashlib.sha256(data["dn"]).hexdigest() == meta["dn_sha256"], "DN checksum")
    _require(np.all(data["gains"] > 0), "invalid lens-shading gains")
    # Compute one frame at a time. The shot-noise estimate precedes shading.
    for i, dn in enumerate(data["dn"]):
        raw = pack(dn, meta["cfa"], meta["origin_row_col"])
        black, white, a, b = (np.asarray(meta[k][i], np.float32) for k in ("black", "white", "a", "b"))
        span = white - black
        _require(np.all(span > 0) and np.all(a >= 0) and np.all(b >= 0), "calibration range")
        signal = (raw.astype(np.float32) - black) / span
        latent = np.maximum(cv2.medianBlur(signal, 3), 0)
        variance = a * latent + b + 1 / (12 * span * span)
        gain = data["gains"][i]
        _require(np.array_equal(data["values"][i], signal * gain), "calibrated signal")
        _require(np.array_equal(data["variance"][i], variance * (gain * gain)), "sensor variance")
        _require(np.array_equal(data["valid"][i], raw < white)
                 and np.array_equal(data["saturated"][i], raw >= white), "saturation/validity")
    ref = meta["ref"]
    # Allow the entire acquisition archive except the saturation mask to be freed.
    return data["values"][ref].copy(), data["variance"][ref].copy(), data["saturated"]


def _fusion(geom, result, ref, tau):
    """Check the E7 equations independently, in float64 strips with bounded temporaries."""
    _require((geom["variance"] > 0).all() and (geom["fb"] >= 0).all(), "projection variance/fb")
    confidence = geom["consistency"]
    _require(confidence.min() >= 0 and confidence.max() <= 1
             and np.all(confidence[ref] == 1) and not geom["flow"][ref].any()
             and not geom["fb"][ref].any(), "reference projection or consistency")
    invalid = geom["saturated"][ref]
    _require(np.array_equal(result["invalid"], invalid), "invalid reference mask")
    _require(np.array_equal(result["image"][invalid], geom["values"][ref][invalid]),
             "clipped reference placeholder")
    worst = 0.
    for first in range(0, invalid.shape[0], 16):
        rows = slice(first, first + 16)
        values = geom["values"][:, rows].astype(float)
        var = geom["variance"][:, rows].astype(float)
        valid = geom["valid"][:, rows] & ~invalid[rows]
        z = np.abs(values - values[ref]) / np.sqrt(var + var[ref] + 1e-12)
        z[~valid] = 0
        _require(np.allclose(result["z"][:, rows], z, rtol=1e-6, atol=1e-8), "residual z")
        scores = valid / np.maximum(var, 1e-10) / (1 + (z/tau)**2)
        scores *= confidence[:, rows, :, None]
        norm = scores.sum(0)
        expected = np.divide(scores, norm, out=np.zeros_like(scores), where=norm > 0)
        weights = result["weights"][:, rows].astype(float)
        _require(np.array_equal(weights == 0, scores == 0)
                 and np.allclose(weights, expected, rtol=2e-6, atol=0), "E7 weights")
        _require(np.allclose(weights.sum(0), ~invalid[rows], rtol=0, atol=5e-7), "weight sum")
        fallback = (np.count_nonzero(weights, axis=0) == 1) & ~invalid[rows]
        _require(np.array_equal(result["fallback"][rows], fallback), "fallback mask")
        sq = (weights**2).sum(0)
        neff = np.divide(1, sq, out=np.zeros_like(sq), where=sq > 0)
        _require(np.allclose(result["neff"][rows], neff, rtol=2e-6, atol=0), "effective count")
        predicted = np.where(invalid[rows], values[ref], (values * weights).sum(0))
        actual = result["image"][rows]
        _require(np.allclose(predicted, actual, rtol=1e-6, atol=5e-7), "weighted reconstruction")
        worst = max(worst, float(np.max(np.abs(predicted - actual))))
    return worst


def _traces(folder, spec, meta, geom, result):
    phases = offsets(meta["cfa"], meta["origin_row_col"])
    rows = _rows(folder / "points.csv")
    n, h, w = meta["shape"]
    expected = {(name, i) for name in spec["points"] for i in range(n)}
    _require(expected and len(rows) == len(expected), "points.csv row count")
    for row in rows:
        name, i = row["point"], int(row["frame"])
        _require((name, i) in expected, "points.csv unexpected or duplicate row")
        expected.remove((name, i))
        x, y = spec["points"][name]
        _require(0 <= x < w and 0 <= y < h, "point outside ROI")
        k = y//2, x//2, phases.index((y % 2, x % 2))
        loc = (i, *k)
        values = dict(point=name, x=x, y=y, channel=("R", "Gr", "Gb", "B")[k[2]],
                      frame=i, reference=i == meta["ref"], valid=bool(geom["valid"][loc]),
                      invalid=bool(result["invalid"][k]), fallback=bool(result["fallback"][k]),
                      value=float(geom["values"][loc]), variance=float(geom["variance"][loc]),
                      fb=float(geom["fb"][loc[:-1]]), consistency=float(geom["consistency"][loc[:-1]]),
                      z=float(result["z"][loc]), weight=float(result["weights"][loc]),
                      output=float(result["image"][k]), neff=float(result["neff"][k]))
        _require(row == {key: str(val) for key, val in values.items()},
                 f"points.csv mismatch: {name}, frame {i}")
    return len(rows)


def _flat(folder, spec, single, result, summary):
    """Recalculate within-channel adjacent differences on the same valid pairs."""
    box = spec["flat"]
    details = []
    if box is not None:
        x, y, w, h = (i//2 for i in box)
        for k, label in enumerate(("R", "Gr", "Gb", "B")):
            idx = np.s_[y:y+h, x:x+w, k]
            ok = ~result["invalid"][idx]
            keep = [ok[1:] & ok[:-1], ok[:, 1:] & ok[:, :-1]]
            count = sum(int(mask.sum()) for mask in keep)
            if count < 32:
                continue
            mad = []
            for im in (single, result["image"]):
                diff = np.concatenate([np.diff(im[idx], axis=i)[mask] for i, mask in enumerate(keep)])
                mad.append(float(np.median(np.abs(diff - np.median(diff)))))
            if mad[0] > 0:
                details.append(dict(channel=label, pairs=count, before=mad[0],
                                    after=mad[1], ratio=mad[1]/mad[0]))
    ratio = float(np.median([c["ratio"] for c in details])) if details else None
    _require(_json(folder / "flat.json") == dict(box=box, ratio=ratio, channels=details)
             and summary["flat_ratio"] == ratio, "flat patch statistics")


def _images(folder, meta, single, result):
    cfa, origin = meta["cfa"], meta["origin_row_col"]

    def rgb(key):
        data = np.frombuffer((folder / key).read_bytes(), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        _require(image is not None and image.ndim == 3 and image.shape[2] == 3
                 and image.dtype == np.uint8, f"unreadable {key}")
        return image[..., ::-1]

    def mosaic(array):
        return unpack(array, cfa, origin)

    raw = np.load(folder / "fused_linear.npy", allow_pickle=False)
    _require(np.array_equal(mosaic(result["image"]), raw), "fused_linear.npy")
    for key, array in (("E0", single), ("E7", result["image"])):
        expected = develop(array, cfa, origin, meta["wb"], meta["ccm"])
        _require(np.array_equal(expected, rgb(key + ".png")), f"{key} display")
    for key in ("invalid", "fallback"):
        pixels = mosaic(result[key]).astype(np.uint8) * 255
        _require(np.all(rgb(key + ".png") == pixels[..., None]), f"{key} image")
    n, h, w = meta["shape"]
    ramp = (np.clip(mosaic(result["neff"]) / n, 0, 1) * 255).astype(np.uint8)
    _require(np.array_equal(cv2.applyColorMap(ramp, cv2.COLORMAP_VIRIDIS)[..., ::-1],
                            rgb("neff.png")), "neff image")
    rgb("context.jpg")
    compared = np.concatenate([rgb(name + ".png") for name in ("E0", "E2", "E7")], axis=1)
    _require(np.array_equal(compared, rgb("comparison.png")), "comparison.png")

    blind = folder / "blind"
    labels = [f"P{i+1:02d}" for i in range(len(METHODS))]
    key = _json(folder / "reveal_after_scoring.json")
    _require(sorted(key) == labels and sorted(key.values()) == sorted(METHODS), "blind key")
    _require(sorted(p.stem for p in blind.glob("*.png") if p.name != "grid.png") == labels
             and not (blind / "reveal_after_scoring.json").exists(), "blind folder")
    scores = _rows(blind / "scores.csv")
    columns = {"image", "reviewer", "ghosting", "noise", "detail", "chroma", "note"}
    _require(sorted(r["image"] for r in scores) == labels
             and all(set(r) == columns for r in scores), "blind score sheet")
    for name, method in key.items():
        path = folder / (method + ".png")
        _require(rgb(path.name).shape == (h, w, 3), f"dimensions of {method}")
        _require(path.read_bytes() == (blind / (name + ".png")).read_bytes(),
                 f"blind image {name}")


def _provenance(meta, summary, spec, tau, sha, cfg_sha):
    data = meta["input"]
    n = len(spec["files"])
    w, h = spec["roi"][2:]
    ref = spec["files"].index(spec["reference_file"])
    _require(meta["method"] == "E7" and meta["tau"] == tau
             and meta["source_sha256"] == summary["source_sha256"] == sha
             and summary["config_sha256"] == cfg_sha, "source or configuration fingerprint")
    _require(meta["shape"] == [n, h, w] and n*h*w <= 12_000_000
             and meta["ref"] == summary["ref"] == data["ref"] == ref
             and summary["frames"] == n, "frame count, shape or reference")
    _require(data["source"] == "dng" and data["burst_folder"] == spec["id"]
             and data["noise_source"] == "NoiseProfile" and data["noise_override"] is None
             and data["matrix_source"] == "rgb2rgb.txt" and data["ccm"] == meta["ccm"]
             and data["ccm"] is not None and len(data["gain_files"]) == n
             and summary["shading"] is True, "DNG calibration provenance")
    _require(all(data[k] == spec[k] for k in ("files", "reference_file", "excluded", "points"))
             and [f["file"] for f in data["frames"]] == spec["files"]
             and data["display_roi"] == spec["roi"] and data["display_gain"] == spec["display_gain"],
             "source frame selection")
    frame = data["frames"][ref]
    native = native_roi(spec["roi"], frame["active"], frame["orientation"])
    _require(tuple(data["roi"]) == native and data["orientation_applied"] == frame["orientation"]
             and meta["origin_row_col"] == [0, 0], "sensor coordinates")
    _require(all(summary[k] == spec[k] for k in ("id", "title", "category", "points", "roi",
                                                 "display_gain", "excluded"))
             and all(summary[k] == frame[k] for k in ("model", "iso", "exposure_s"))
             and summary["warnings"] == data["warnings"]
             and summary["decoder"] == " / ".join(sorted(set(data["decoders"]))), "scene summary")
    _require(meta["wb"] == [v * spec["display_gain"] for v in frame["wb"]], "display white balance")
    order = [0, 2, 1, 3] if frame["orientation"] in (6, 8) else [0, 1, 2, 3]
    for i, f in enumerate(data["frames"]):
        p = np.asarray(f["profile"])[order]
        expected = [np.asarray(f["black"])[order], [f["white"]]*4, p[:, 0], p[:, 1]]
        for k, v in zip(("black", "white", "a", "b"), expected):
            _require(np.array_equal(meta[k][i], np.float32(v)), f"{k} calibration source")
    return n, h//2, w//2, 4


def _scene(folder, spec, item, tau, sha, cfg_sha):
    meta, summary = _json(folder / "metadata.json"), _json(folder / "summary.json")
    _require(not any((folder / name).exists() for name in ("clean.png", "truth.npz", "oracle.png"))
             and not any(key.lower() in {"psnr", "ssim", "truth", "oracle", "clean"}
                         for obj in (meta, meta["summary"], summary, item) for key in obj),
             "unexpected ground truth or reference metric")
    _require({**summary, "observation": item["observation"], "limitation": item["limitation"]} == item,
             "manifest and summary differ")
    shape = _provenance(meta, summary, spec, tau, sha, cfg_sha)
    single, variance, saturated = _acquisition(folder, meta, shape)
    ref = meta["ref"]
    geom = _archive(folder / "projection.npz", dict(
        values=shape, valid=shape, variance=shape, saturated=shape,
        flow=(*shape[:-1], 2), fb=shape[:-1], consistency=shape[:-1]))
    _require(np.array_equal(single, geom["values"][ref])
             and np.array_equal(variance, geom["variance"][ref])
             and np.array_equal(geom["saturated"], saturated)
             and np.array_equal(geom["valid"][ref], ~saturated[ref]), "reference projection")
    result = _archive(folder / "fusion.npz", dict(
        image=shape[1:], invalid=shape[1:], fallback=shape[1:],
        neff=shape[1:], weights=shape, z=shape))
    err = _fusion(geom, result, ref, tau)
    count = _traces(folder, spec, meta, geom, result)
    del geom
    valid = ~result["invalid"]
    neff = np.percentile(result["neff"][valid], [10, 50, 90]).tolist() if valid.any() else None
    fallback = float(result["fallback"][valid].mean()) if valid.any() else None
    invalid = float(1 - valid.mean())
    _require(neff == summary["neff"] == meta["summary"]["neff_p10_p50_p90"]
             and fallback == summary["fallback_rate"] == meta["summary"]["fallback_fraction"]
             and invalid == summary["invalid_rate"] == meta["summary"]["invalid_fraction"],
             "fusion statistics")
    _flat(folder, spec, single, result, summary)
    _images(folder, meta, single, result)
    if (folder / "blind/grid.png").exists():
        # This optional sheet is a montage. Check every anonymous patch at native scale.
        from PIL import Image
        with Image.open(folder / "blind/grid.png") as grid:
            _require(grid.size == (750, 840), "blind grid dimensions")
            for i in range(9):
                x, y = 250*(i % 3), 280*(i // 3)
                with Image.open(folder / f"blind/P{i+1:02}.png") as tile:
                    for label, start, height in (("detail", 23, 162), ("shadow", 188, 86)):
                        px, py = spec["points"][label]
                        l = max(0, min(px-122, tile.width-244))
                        t = max(0, min(py-height//2, tile.height-height))
                        actual = grid.crop((x, y+start, x+244, y+start+height))
                        expected = tile.crop((l, t, l+244, t+height))
                        _require(actual.tobytes() == expected.tobytes(), "anonymous review grid")
    return err, count


def _report(folder, manifest):
    """Walk the self-contained report one asset per line instead of loading it all."""
    marker = b'<script id="index" type="application/json">'
    assets = {key: key + ".png" for key in (*METHODS, "neff", "fallback")}
    assets["context"] = "context.jpg"
    expected = {}
    for i, scene in enumerate(manifest["scenes"]):
        for key, filename in assets.items():
            kind = "jpeg" if key == "context" else "png"
            prefix = (f'<script id="photo-{i}-{key}" type="application/octet-stream">'
                      f'data:image/{kind};base64,').encode()
            expected[prefix] = folder / scene["id"] / filename
    index = None
    complete = False
    with (folder / "report.html").open("rb") as stream:
        for line in stream:
            if marker in line:
                _require(index is None, "duplicate report index")
                index = json.loads(line.partition(marker)[2].partition(b"</script>")[0])
            if line.startswith(b'<script id="photo-'):
                header, sep, data = line.rstrip().partition(b";base64,")
                path = expected.pop(header + sep, None)
                _require(path is not None and data.endswith(b"</script>")
                         and base64.b64decode(data[:-9], validate=True) == path.read_bytes(),
                         f"incorrect report asset {header!r}")
            if b"</body></html>" in line:
                complete = True
    _require(complete and not expected and index is not None, "incomplete report")
    _require(index["source_sha256"] == manifest["source_sha256"] and index["tau"] == manifest["tau"]
             and index.get("reviews", {}) == manifest.get("reviews", {})
             and index.get("diagnostics", {}) == manifest.get("diagnostics", {})
             and set(index["methods"]) == set(METHODS)
             and len(index["scenes"]) == len(manifest["scenes"]), "report index")
    fields = {"id", "title", "frames", "ref", "roi", "points", "neff", "invalid_rate", "fallback_rate"}
    for row, item in zip(index["scenes"], manifest["scenes"]):
        _require(fields <= row.keys() and all(item[k] == v for k, v in row.items()),
                 "report scene data")


def verify(folder=REAL, config=CONFIG):
    """Verify one scene at a time, without re-running the alignment or fusion pipeline."""
    folder, config = Path(folder), Path(config)
    cfg = frozen_config(config)
    sha, cfg_sha = source_hash(), fingerprint(config)
    manifest = _json(folder / "manifest.json")
    _require(manifest["source_sha256"] == sha and manifest["tau"] == cfg["tau"],
             "manifest source or tau")
    _require([s["id"] for s in manifest["scenes"]] == [s["id"] for s in cfg["scenes"]],
             "manifest scene order or count")
    worst, total = 0., 0
    for spec, item in zip(cfg["scenes"], manifest["scenes"]):
        sid = spec["id"]
        try:
            err, count = _scene(folder / sid, spec, item, cfg["tau"], sha, cfg_sha)
        except (ValueError, KeyError, OSError, IndexError, TypeError) as exc:
            raise ValueError(f"{sid}: {exc}") from exc
        print(f"{sid}  {item['frames']} frames  {count} trace rows  max error {err:.3g}", flush=True)
        worst, total = max(worst, err), total + count
    if manifest.get("reviews"):
        from tools.real_cases import original_review
        originals = _json(CONFIG.parent / "real_blind.json")["scenes"]
        notes = _json(CONFIG.parent / "real_observations.json")
        _require(set(manifest["reviews"]) == set(originals) == set(notes), "original review scene ids")
        from tools.real_diagnostics import PROBES
        _require(set(manifest["diagnostics"]) == set(PROBES), "post-hoc scene ids")
        scores = _rows(folder / "original_ai_review.csv")
        _require(len(scores) == len(originals)*len(METHODS), "review CSV size")
        expected_rows = []
        for item in manifest["scenes"]:
            sid = item["id"]
            _require(all(notes[sid][k] == item[k] for k in ("observation", "limitation")),
                     "changed observation")
            review = original_review(folder / sid, originals[sid], notes[sid]["reveal"])
            _require(manifest["reviews"][sid] == review, "changed original review")
            expected_rows.extend([[sid, r[0], r[1], *map(str, r[2:]), review["note"]]
                                  for r in review["rows"]])
            if sid in PROBES:
                probe = manifest["diagnostics"][sid]
                _require(all(PROBES[sid][k] == probe[k] for k in PROBES[sid]), "probe location")
                x, y = probe["point"]
                meta = _json(folder / sid / "metadata.json")
                ch = offsets(meta["cfa"], meta["origin_row_col"]).index((y%2, x%2))
                with np.load(folder / sid / "fusion.npz") as fusion:
                    w = fusion["weights"][:,y//2,x//2,ch]
                    neff = float(fusion["neff"][y//2,x//2,ch])
                    _require(neff == probe["neff"] and w[item["ref"]] == probe["reference_weight"],
                             "post-hoc weights")
                rows = _rows(folder / sid / "posthoc.csv")
                _require(len(rows) == len(w) and all(float(r["weight"]) == float(w[i])
                         and int(r["frame"]) == i and int(r["x"]) == x and int(r["y"]) == y
                         and float(r["neff"]) == neff for i,r in enumerate(rows)), "post-hoc trace")
        keys = ("id","original_label","method","ghosting","noise","detail","chroma","note")
        _require([[r[k] for k in keys] for r in scores] == expected_rows, "review CSV contents")
    _report(folder, manifest)
    print(f"Verified {len(cfg['scenes'])} scenes and {total} trace rows. "
          f"Max absolute error {worst:.3g}. Source SHA-256 {sha}")
    return worst, total


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=REAL)
    cv2.setNumThreads(1)
    verify(parser.parse_args().folder)
