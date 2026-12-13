"""Independent deployment checks and reconstruction of the predeclared gates."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from learn import assess, benchmark as linear
from learn.assess import check, read
from learn.report import edge_profile
from nightburst.experiment import write_json
from nightburst.pipeline import Pipeline
from nightburst.sensor import develop, pack, unpack
from nightburst.synthetic import simulate
from subpixel.review import solve, probes
from . import benchmark, motion
from .match import OUT, METHODS

PAIR = ("E8H", "E9")
TASK = {"boundary": "near", "small": "subject"}


def errors(s):
    return {m: {area: float(np.mean([p["epe"][m][area] for p in s["inputs"]]))
                for area in benchmark.AREAS} for m in benchmark.VARIANTS}


def verdict(bench, matching):
    limits = bench["config"]["acceptance"]
    extra = ("moving_epe_vs_e8g_max", "static_epe_growth_max_px",
             "edge_sigma_vs_e8h_max", "edge_bias_vs_e8h_max", "task_epe_vs_e8h_max")
    scenes = []
    for s, m in zip(bench["scenes"], matching["scenes"], strict=True):
        check(s["name"] == m["name"], "Mixed scenes")
        rows = {r["method"]: r for r in s["rows"]}
        cur, prev = rows["E9"], rows["E8H"]
        shadow = dict(s, rows=[rows["R2"], dict(cur, method="E8")], matched=dict(ratio=m["ratio"]))
        group = assess.criteria(shadow, {k: v for k, v in limits.items() if k not in extra})
        e = errors(s)
        check(s["task"] in TASK, "Unknown motion task")
        area = TASK[s["task"]]
        group["area"] = area

        def ratio(a, b):
            return a/b if b > 0 else None

        values = (ratio(e["E9"]["moving"], e["E8G"]["moving"]),
                  e["E9"]["static"] - e["E8G"]["static"],
                  ratio(cur["edge_sigma"], prev["edge_sigma"]),
                  ratio(cur["edge_mae"], prev["edge_mae"]),
                  ratio(e["E9"][area], e["E8H"][area]))
        for label, value in zip(extra, values, strict=True):
            good = value is not None and np.isfinite(value) and value <= limits[label]
            group["tests"][label] = dict(value=value, limit=limits[label], passed=bool(good))
        group["passed"] = all(t["passed"] for t in group["tests"].values())
        group["successes"] = sum(t["passed"] for t in group["tests"].values())
        scenes.append(group)
    check([(r["name"], r["role"], r["area"]) for r in scenes] == [
        ("courier", "development", "near"), ("busker", "holdout", "near"),
        ("rover", "holdout", "subject")], "Unexpected roles or primary regions")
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


def _accumulate(maps, scene, cap, gs):
    for k in PAIR:
        totals, counts = maps[k]
        for _, e, use in motion.samples(scene, gs[k], cap, gs["E8G"]):
            totals[use] += e[use]
            counts[use] += 1


def _spatial(maps, scene, folder, verify):
    areas = motion.regions(scene)
    check(np.array_equal(maps["E8H"][1], maps["E9"][1]), "EPE support changed")
    rows, mean = {}, {}
    for key, (total, count) in maps.items():
        epe = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        mean[key] = epe
        gray = np.uint8(np.clip(epe*255./12., 0., 255.))
        colour = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)[..., ::-1].copy()
        colour[count == 0] = (36, 45, 55)
        assess._png(folder/f"{key}-epe.png", colour, verify)
        rows[key] = {}
        for label, mask in areas.items():
            n = int(count[mask].sum())
            check(n > 0, "Empty EPE region")
            rows[key][label] = dict(samples=n, error=float(total[mask].sum()/n))
    # Left panel shows the fixed truth regions. Right is the signed change
    # of the mean per-site EPE. These display thresholds have no vote.
    base = develop(pack(scene["clean"][scene["ref"]])).astype(float)
    support = maps["E9"][1] > 0
    annotated = .43*base
    for label, colour in (("near", [221, 143, 42]), ("subject", [52, 177, 217])):
        annotated[areas[label] & support] += .54*np.asarray(colour)
    assess._png(folder/"regions.png", np.uint8(annotated), verify)
    change = mean["E9"]-mean["E8H"]
    better, worse = support & (change <= -.5), support & (change >= .5)
    overlay = .46*base
    overlay[better] = [55, 222, 181]
    overlay[worse] = [255, 99, 65]
    assess._png(folder/"change.png", np.uint8(overlay), verify)
    return rows, dict(improved=int(better.sum()), degraded=int(worse.sum()),
                      support=int(support.sum()))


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
    for j, proof in enumerate(s["inputs"]):
        cap, gs = regenerate(scene, s, j)
        check(motion.measure(scene, gs, cap) == proof["epe"], "EPE differs")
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
    spatial, change = _spatial(maps, scene, folder, verify)
    epe = errors(s)
    for key in PAIR:
        for area in benchmark.AREAS:
            check(abs(spatial[key][area]["error"] - epe[key][area]) < 1.e-8, "Inconsistent EPE")
    paired = None
    if "R2" in direct and "E9" in direct:
        subset = np.stack([stacks[main["E0"]], stacks[main["E8G"]], direct["R2"], direct["E9"]])
        paired = linear.paired(dict(data, outputs=subset))
        check(paired["edge_mae"]["ratio"] == m["ratio"], "Direct match drift")
    return dict(name=name, inspections=shots, profile=profile, epe=epe, spatial=spatial,
                change=change, subject_fraction=float(scene["masks"]["person"].mean()),
                local_count=sum(sum(p["local"]["E9"]) for p in s["inputs"]),
                global_count=sum(sum(p["layered"]["E8H"]) for p in s["inputs"]),
                total_pairs=len(s["inputs"])*(len(scene["flow"])-1), matched_paired=paired)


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
