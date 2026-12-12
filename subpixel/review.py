"""Acceptance, paired pixel replay, and post-hoc localization of motion errors."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from contour.fusion import fuse as r2
from learn import assess, benchmark as linear
from learn.assess import check, read
from learn.report import edge_profile
from nightburst.experiment import write_json
from nightburst.pipeline import Pipeline, frame_ids
from nightburst.sensor import develop, pack, unpack
from nightburst.synthetic import simulate
from steady.fusion import fuse
from . import benchmark, motion, phone
from .match import OUT, METHODS

PAIR = ("E8G", "E8H")


def errors(scene):
    return {m: {area: float(np.mean([p["epe"][key][area] for p in scene["inputs"]]))
                for area in ("moving", "static", "subject")}
            for m, key in zip(PAIR, ("E8G", "FLOW"), strict=True)}


def verdict(bench, matching):
    limits = bench["config"]["acceptance"]
    extra = ("moving_epe_ratio_max", "static_epe_growth_max_px",
             "edge_sigma_vs_e8g_max", "edge_bias_vs_e8g_max")
    scenes = []
    for s, m in zip(bench["scenes"], matching["scenes"], strict=True):
        check(s["name"] == m["name"], "Mixed measurements")
        rows = {r["method"]: r for r in s["rows"]}
        cur, prev = rows["E8H"], rows["E8G"]
        # Reuse the ten frozen R2 gates under their original candidate alias.
        shadow = dict(s, rows=[rows["R2"], dict(cur, method="E8")], matched=dict(ratio=m["ratio"]))
        group = assess.criteria(shadow, {k: v for k, v in limits.items() if k not in extra})
        e = errors(s)
        def ratio(a, b):
            return a/b if b > 0 else None
        values = (ratio(e["E8H"]["moving"], e["E8G"]["moving"]),
                  e["E8H"]["static"] - e["E8G"]["static"],
                  ratio(cur["edge_sigma"], prev["edge_sigma"]),
                  ratio(cur["edge_mae"], prev["edge_mae"]))
        for label, value in zip(extra, values, strict=True):
            good = value is not None and np.isfinite(value) and value <= limits[label]
            group["tests"][label] = dict(value=value, limit=limits[label], passed=bool(good))
        group["passed"] = all(t["passed"] for t in group["tests"].values())
        group["successes"] = sum(t["passed"] for t in group["tests"].values())
        scenes.append(group)
    check([(r["name"], r["role"]) for r in scenes] ==
          [("umbrella", "development"), ("balloon", "holdout"), ("courier", "holdout")],
          "Unexpected split")
    held = [r for r in scenes if r["role"] == "holdout"]
    return dict(scenes=scenes, holdouts=len(held), successful=sum(r["passed"] for r in held),
                passed=all(r["passed"] for r in held))


def settings(s, match):
    result = []
    for n in (2, 4, 8):
        indices = {r["method"]: i for i, r in enumerate(s["curve"]) if r["count"] in (1, n)}
        check(set(indices) == set(benchmark.METHODS), "Missing condition")
        result.append(dict(tau=1., count=n, indices=indices, widths={k: 1. for k in indices}))
    widths = {k: match["methods"][k]["search"]["tau"] for k in METHODS}
    if all(v is not None for v in widths.values()):
        idx = {k: len(s["curve"])+j for j, k in enumerate(METHODS)}
        result.append(dict(tau=widths["R2"], count=8, indices=idx, widths=widths))
    return result


def regenerate(scene, s, j):
    cap = simulate(scene, s["seeds"][j], s["a"], s["b"])
    gs, hashes = benchmark._projections(Pipeline(cap))
    check(hashes == s["inputs"][j]["projections"], "Changed projection")
    return cap, gs


def solve(gs, ref, item):
    ids = frame_ids(len(gs["E8G"]["values"]), ref, item["count"])
    results, source = {}, {}
    for k, width in item["widths"].items():
        if k == "E0":
            continue
        g = gs["E8G" if k == "R2" else k]
        results[k] = (r2 if k == "R2" else fuse)(g, ref, tau=width, indices=ids)
        source[k] = g
    return dict(ref=ref, cfa="RGGB", origin_row_col=[0, 0]), source, results


def probes(points, meta, geometries, results):
    return {m: phone._traces(m, points, meta, geometries[m], r, r["z"])[0]
            for m, r in results.items()}


def orientations(scene, data, idx):
    """Classify edge tangents by the gradient of a smoothed binary silhouette."""
    silhouette = scene["masks"]["person"].astype(np.float32)
    blurred = cv2.GaussianBlur(silhouette, (9, 9), 1.5)
    dx, dy = (abs(cv2.Sobel(blurred, cv2.CV_32F, *order)) for order in [(1, 0), (0, 1)])
    horizontal, vertical = (dy > 2*dx), (dx > 2*dy)
    masks = dict(horizontal=horizontal, vertical=vertical,
                 diagonal=~(horizontal | vertical) & (dx+dy > 0), other=(dx+dy == 0))
    records = {}
    edge = data["moving_edge"] & data["valid"]
    for label, mask in masks.items():
        use = edge & mask
        if not use.any():
            continue
        row = dict(pixels=int(use.sum()), methods={})
        for method in benchmark.VARIANTS:
            raw = data["outputs"][idx[method]][:, use].astype(float)
            row["methods"][method] = dict(sigma=float(raw.std(0, ddof=1).mean()),
                bias=float(abs(raw.mean(0)-data["truth"][use]).mean()))
        records[label] = row
    check(sum(v["pixels"] for v in records.values()) == int(edge.sum()), "Edge classification")
    return records


def _accumulate(maps, scene, cap, gs):
    for k in PAIR:
        totals, counts = maps[k]
        for _, e, masks in motion.samples(scene, gs[k], cap):
            use = masks["static"] | masks["subject"]
            totals[use] += e[use]
            counts[use] += 1


def _spatial(maps, scene, folder, verify):
    """Pool all visible pairs. Separate background close to the silhouette."""
    actor = scene["masks"]["person"]
    near = cv2.distanceTransform((~actor).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= 6.
    areas = dict(near=~actor & near, far=~actor & ~near, inner=actor & scene["masks"]["moving_edge"])
    check(np.array_equal(maps["E8G"][1], maps["E8H"][1]), "Changed EPE support")
    rows = {}
    for key, (total, count) in maps.items():
        epe = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        gray = np.uint8(np.clip(epe*255./12., 0., 255.))
        color = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)[..., ::-1].copy()
        color[count == 0] = (36, 45, 55)
        assess._png(folder/f"{key}-epe.png", color, verify)
        rows[key] = {}
        for label, mask in areas.items():
            n = int(count[mask].sum())
            check(n > 0, "Empty EPE region")
            rows[key][label] = dict(samples=n, error=float(total[mask].sum()/n))
    return rows


def _scene(out, s, m, verify):
    name = s["name"]
    folder = out/"analysis"/name
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    data = assess._archive(out/"benchmark"/name/"evidence.npz", s["archives"]["evidence.npz"])
    direct = assess._archive(out/"match"/name/"matched.npz", m["matched_sha256"])
    scene = benchmark.source(s)
    ref = scene["ref"]
    shots = settings(s, m)
    main = shots[2]["indices"]
    stacks = list(data["outputs"])
    if len(shots) == 4:
        stacks.extend(direct[k] for k in METHODS)
    assess._png(folder/"truth.png", develop(pack(data["truth"])), verify)
    for idx, stack in enumerate(stacks):
        assess._previews(folder, idx, stack, data, verify)
    profile = edge_profile(folder, dict(s, curve=stacks))
    maps = {k: (np.zeros_like(data["truth"], float), np.zeros_like(data["truth"], np.int32))
            for k in PAIR}
    activated = []
    for j, proof in enumerate(s["inputs"]):
        cap, gs = regenerate(scene, s, j)
        check(motion.measure(scene, gs, cap) == proof["epe"], "EPE differs")
        activated.append(gs["E8H"]["layered"].tolist())
        _accumulate(maps, scene, cap, gs)
        for item in shots:
            meta, source, results = solve(gs, ref, item)
            for method, r in results.items():
                idx = item["indices"][method]
                check(np.array_equal(unpack(r["image"]), stacks[idx][j]), "Different RAW replay")
                if item["tau"] == 1.:
                    for key, arr in (("neff", r["neff"]), ("ref_weight", r["weights"][ref]),
                                     ("fallback", r["fallback"])):
                        check(np.array_equal(unpack(arr), data[key][idx, j]), "Changed evidence")
            if j == 0:
                item["probes"] = probes(s["points"], meta, source, results)
    spatial = _spatial(maps, scene, folder, verify)
    epe = errors(s)
    for key in PAIR:
        check(abs(spatial[key]["inner"]["error"] - epe[key]["moving"]) < 1.e-9,
              "Unexpected motion denominator")
    paired = None
    if "R2" in direct and "E8H" in direct:
        subset = np.stack([stacks[main["E0"]], stacks[main["E8G"]], direct["R2"], direct["E8H"]])
        paired = linear.paired(dict(data, outputs=subset))
        check(paired["edge_mae"]["ratio"] == m["ratio"], "Direct match drift")
    return dict(name=name, inspections=shots, profile=profile, epe=epe, spatial=spatial,
                orientations=orientations(scene, data, main), layered=activated, matched_paired=paired)


def run(out=OUT, verify=False):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    out = Path(out)
    bench, matching = (read(out/k/"summary.json") for k in ("benchmark", "match"))
    check(bench["config"] == benchmark.config() and bench["sources"] == benchmark._sources(),
          "Stale inputs")
    decision = verdict(bench, matching)
    records = []
    for s, m in zip(bench["scenes"], matching["scenes"], strict=True):
        records.append(_scene(out, s, m, verify))
        print("Pixel replay", s["name"], flush=True)
    result = dict(scenes=records, decision=decision)
    target = out/"analysis/summary.json"
    if verify:
        check(read(target) == result, "Changed analysis")
    else:
        write_json(target, result)
    return result


if __name__ == "__main__":
    run()
