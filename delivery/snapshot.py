"""Reproduce the default street-corner demo and preserve three inspectable sites per setting."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from nightburst.export import pixel_traces
from nightburst.pipeline import Pipeline, frame_ids, source_hash
from nightburst.real import frozen_config
from nightburst.sensor import unpack
from nightburst.synthetic import example
from nightburst.web import png
from .checks import ROOT, OUT, digest

SAMPLE = ROOT/"results/sample_0_42"
REAL = ROOT/"results/real"
WIDTHS = (.5, 1., 2.5)
COUNTS = (1, 2, 4, 8)


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def csv_rows(file):
    with file.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_name(path):
    return path.relative_to(ROOT).as_posix()


def publish(file, data, verify):
    if verify:
        require(file.read_bytes() == data, f"Changed {file.name}")
    else:
        file.parent.mkdir(exist_ok=True, parents=True)
        tmp = file.with_suffix(file.suffix+".tmp")
        tmp.write_bytes(data)
        tmp.replace(file)


def traces(cap, points, geom, result, count):
    ids = frame_ids(len(cap.dn), cap.ref, count)
    records = pixel_traces(cap, points, geom, result)
    groups = {}
    for label, (x, y) in points.items():
        rows = [r for r in records if r["point"] == label]
        first = rows[0]
        weights = np.array([r["weight"] for r in rows])
        values = np.array([r["value"] for r in rows])
        usable = np.array([r["valid"] and r["frame"] in ids for r in rows])
        require(not first["invalid"] and len(rows) == len(cap.dn), "Invalid inspection point")
        require(np.all(weights >= 0) and np.all(weights[~usable] == 0), "Excluded sample contributed")
        require(abs(weights.sum()-1) < 1.e-6 and abs(weights @ values-first["output"]) < 1.e-6,
                "Weights do not reproduce site")
        require(abs(1/(weights @ weights)-first["neff"]) < 2.e-5, "Effective count mismatch")
        groups[label] = dict(x=x, y=y, channel=first["channel"], output=first["output"],
                             neff=first["neff"], fallback=first["fallback"],
                             rows=[dict(selected=r["frame"] in ids,
                                        **{k:r[k] for k in ("frame","value","variance","valid","weight",
                                                            "fb","consistency","z")}) for r in rows])
    return groups


def check_rows(groups, file, alt=None):
    records = csv_rows(file)
    require(len(records) == sum(len(g["rows"]) for g in groups.values()), "Missing saved observations")
    seen = set()
    for r in records:
        label, i = alt or r["point"], int(r["frame"])
        p = groups[label]
        require((label, i) not in seen and 0 <= i < len(p["rows"]), "Duplicate or invalid probe")
        seen.add((label, i))
        require((int(r["x"]),int(r["y"]),r["channel"]) == (p["x"],p["y"],p["channel"]),
                "Different CFA position")
        fields = dict(p["rows"][i], output=p["output"], neff=p["neff"])
        for key in ("neff","weight","output","value","z","fb","variance","consistency"):
            if alt and key in ("variance","consistency"):
                continue
            col = "aligned" if alt and key == "value" else key
            require(float(r[col]) == fields[key], f"Changed saved {key} at {label} #{i}")


def street(verify):
    cap, scene = example()
    meta = read(SAMPLE/"metadata.json")
    require(meta["input"]["seed"] == 42 and meta["source_sha256"] == source_hash()
            and meta["points"] == scene["points"] and meta["ref"] == cap.ref
            and meta["dn_sha256"] == hashlib.sha256(cap.dn.tobytes()).hexdigest(), "Stale street sample")
    pipe = Pipeline(cap)
    g = pipe.geometry("E7")
    single = SAMPLE/"E0.png"
    publish(single, png(cap.render(pipe.result("E0")["image"])), True)
    settings = []
    for count in COUNTS:
        mean = single if count == 1 else SAMPLE/"E2.png" if count == 8 else OUT/f"mean-{count}.png"
        publish(mean, png(cap.render(pipe.result("E2",count)["image"])), verify or count in (1,8))
        for tau in ((1.,) if count == 1 else WIDTHS):
            current = pipe.result("E7", count, tau)
            points = traces(cap, scene["points"], g, current, count)
            default = count == 8 and tau == 1.
            if default:
                check_rows(points, SAMPLE/"points.csv")
                require(np.array_equal(unpack(current["image"]), np.load(SAMPLE/"fused_linear.npy")),
                        "Default linear RAW changed")
            path = single if count == 1 else SAMPLE/"E7.png" if default else OUT/f"e7-{count}-{tau:g}.png"
            publish(path, png(cap.render(current["image"])), verify or count == 1 or default)
            settings.append(dict(count=count, tau=tau, average=file_name(mean), fused=file_name(path),
                                 points=points))
            del current
    return dict(width=cap.dn.shape[2], height=cap.dn.shape[1], ref=cap.ref, seed=42,
                single=file_name(single), settings=settings, dn_sha256=meta["dn_sha256"])


def mobile():
    spec = frozen_config()["scenes"][0]
    folder = REAL/spec["id"]
    meta = read(folder/"metadata.json")
    require(meta["source_sha256"] == source_hash() and meta["method"] == "E7"
            and meta["tau"] == 1. and spec["id"] == "0127_20161107_171749_524", "Wrong DNG case")
    n, h, w = meta["shape"]
    cap = SimpleNamespace(ref=meta["ref"], cfa=meta["cfa"], origin=tuple(meta["origin_row_col"]),
                          dn=range(n))
    extra = csv_rows(folder/"posthoc.csv")[0]
    with np.load(folder/"projection.npz") as src, np.load(folder/"fusion.npz") as output:
        geom = {k:src[k] for k in ("values","variance","valid","fb","consistency")}
        res = {k:output[k] for k in ("weights","z","image","fallback","invalid","neff")}
        points = traces(cap, dict(spec["points"], shoe=[int(extra["x"]), int(extra["y"])]), geom, res, n)
    check_rows({k:points[k] for k in spec["points"]}, folder/"points.csv")
    check_rows({"shoe":points["shoe"]}, folder/"posthoc.csv", "shoe")
    settings = [dict(count=n, tau=1., average=file_name(folder/"E2.png"),
                     fused=file_name(folder/"E7.png"), points=points)]
    return dict(width=w, height=h, ref=cap.ref, id=spec["id"], roi=spec["roi"],
                single=file_name(folder/"E0.png"), settings=settings, dn_sha256=meta["dn_sha256"])


def files(scene):
    return {scene["single"]} | {r[k] for r in scene["settings"] for k in ("average","fused")}


def build(verify=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    s, m = street(verify), mobile()
    inventory = {p:digest(ROOT/p) for p in sorted(files(s) | files(m))}
    data = dict(schema=1, source_sha256=source_hash(), street=s, mobile=m, images=inventory)
    publish(OUT/"captures.json", (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n")
            .encode("utf8"), verify)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    data = build(p.parse_args().verify)
    print("Street settings", len(data["street"]["settings"]), "mobile settings",
          len(data["mobile"]["settings"]), "images", len(data["images"]))
