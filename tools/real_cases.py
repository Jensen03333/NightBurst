"""Run a frozen HDR+ comparison. The first pass remains anonymous for review."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from nightburst.experiment import hardware, write_csv, write_json
from nightburst.export import export_burst, pixel_traces
from nightburst.pipeline import METHODS, source_hash
from nightburst.real import DATA, REAL, ROOT, LICENSE, fingerprint, frozen_config, load_scene


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def neighbour_stats(single, fused, good, box):
    """Signed same-colour adjacent differences on identical finite pairs in linear RAW."""
    if box is None:
        return None, []
    x, y, w, h = (v // 2 for v in box)
    region = np.s_[y:y+h, x:x+w, :]
    good = (good & np.isfinite(single) & np.isfinite(fused))[region]
    channels = []
    for k, name in enumerate(("R", "Gr", "Gb", "B")):
        ok = good[..., k]
        vertical, horizontal = ok[:-1, :] & ok[1:, :], ok[:, :-1] & ok[:, 1:]
        pairs = int(vertical.sum() + horizontal.sum())
        if pairs < 32:
            continue
        def mad(values):
            a = values[region][..., k]
            d = np.concatenate([np.diff(a, axis=0)[vertical], np.diff(a, axis=1)[horizontal]])
            return float(np.median(np.abs(d - np.median(d))))
        before, after = mad(single), mad(fused)
        if before > 0:
            channels.append(dict(channel=name, pairs=pairs, before=before, after=after, ratio=after/before))
    return (float(np.median([c["ratio"] for c in channels])) if channels else None), channels


def context_photo(spec, head, dest):
    """LibRaw's automatic preview is only a locator. It is never used by inference or scoring."""
    import rawpy
    with rawpy.imread(str(DATA / spec["id"] / spec["reference_file"])) as raw:
        rgb = raw.postprocess(use_camera_wb=True, half_size=True, user_flip=0)
        top, left, bottom, right = head["active"]
        if (raw.sizes.left_margin, raw.sizes.top_margin) != (left, top):
            raise ValueError("Preview origin and ActiveArea differ")
        if (rgb.shape[1], rgb.shape[0]) != ((right-left+1)//2, (bottom-top+1)//2):
            raise ValueError("Preview size and ActiveArea differ")
    image = Image.fromarray(np.ascontiguousarray(np.rot90(rgb, {1:0, 3:2, 6:-1, 8:1}[head["orientation"]])))
    width, height = image.width*2, image.height*2
    image.thumbnail((820, 600), Image.Resampling.LANCZOS)
    x, y, w, h = spec["roi"]
    sx, sy = image.width / width, image.height / height
    box = [round(x*sx), round(y*sy), round((x+w)*sx)-1, round((y+h)*sy)-1]
    draw = ImageDraw.Draw(image)
    draw.rectangle(box, outline="#0b1316", width=5)
    draw.rectangle([box[0]+1, box[1]+1, box[2]-1, box[3]-1], outline="#84ffe0", width=3)
    image.save(dest, quality=92, subsampling=0)


def summarize(c, spec, folder):
    meta = read(folder / "metadata.json")
    data = c.metadata
    head = data["frames"][c.ref]
    with np.load(folder / "acquisition.npz") as ac, np.load(folder / "projection.npz") as geom, \
            np.load(folder / "fusion.npz") as out:
        projection = {key: geom[key] for key in ("values","variance","valid","fb","consistency")}
        result = {key: out[key] for key in ("image","invalid","z","neff","fallback","weights")}
        rows = pixel_traces(c, spec["points"], projection, result)
        write_csv(folder / "points.csv", rows)
        ratio, details = neighbour_stats(ac["values"][c.ref], result["image"],
                                         ac["valid"][c.ref] & ~result["invalid"], spec["flat"])
        write_json(folder / "flat.json", dict(box=spec["flat"], ratio=ratio, channels=details))
    summary, timing = meta["summary"], meta["timings"]
    timing["decode_s"] = timing.pop("decode_or_simulation_s")
    return dict(id=spec["id"], title=spec["title"], category=spec["category"],
                observation="", limitation="", model=head["model"], iso=head["iso"],
                exposure_s=head["exposure_s"], frames=len(c.dn), ref=c.ref, roi=spec["roi"],
                excluded=data["excluded"], warnings=data["warnings"], neff=summary["neff_p10_p50_p90"],
                fallback_rate=summary["fallback_fraction"], invalid_rate=summary["invalid_fraction"],
                timings=timing, peak_mib=hardware()["peak_wset_mib"], flat_ratio=ratio,
                points=spec["points"], decoder=" / ".join(sorted(set(data["decoders"]))),
                shading=c.gains is not None, display_gain=spec["display_gain"],
                config_sha256=fingerprint(), source_sha256=meta["source_sha256"])


def run_one(job):
    spec, tau, folder = job
    cv2.setNumThreads(1)
    folder.mkdir()
    start = time.perf_counter()
    c = load_scene(spec)
    elapsed = time.perf_counter() - start
    export_burst(c, folder, tau=tau, decode_s=elapsed)
    context_photo(spec, c.metadata["frames"][c.ref], folder / "context.jpg")
    summary = summarize(c, spec, folder)
    write_json(folder / "summary.json", summary)
    print(f"{spec['id']}  {len(c.dn)} frames  {time.perf_counter()-start:.2f} s  "
          f"{summary['peak_mib']:.1f} MiB", flush=True)


def original_review(path, blind, reveal):
    """Match the original anonymous labels by image digest, even after a fresh shuffle."""
    if set(reveal) != set(blind["images"]) or sorted(reveal.values()) != sorted(METHODS):
        raise ValueError("Review key is not a permutation of methods")
    rows = []
    for label, method in reveal.items():
        record = blind["images"][label]
        if sha(path / (method + ".png")) != record["sha256"]:
            raise ValueError("Reviewed PNG changed. Withhold old observations and repeat review.")
        scores = record["scores"]
        if len(scores) != 4 or any(type(v) is not int or v not in (1, 2, 3) for v in scores):
            raise ValueError("Invalid review scale")
        rows.append([label, method, *scores])
    return dict(note=blind["note"], rows=rows)


def assemble(folder, config, notes=None):
    from tools.real_diagnostics import diagnose
    entries, reviews, csv_rows, probes = [], {}, [], {}
    if notes is not None:
        original = read(ROOT / "configs/real_blind.json")["scenes"]
    for spec in config["scenes"]:
        path = folder / spec["id"]
        item = read(path / "summary.json")
        if (item["id"] != spec["id"] or item["config_sha256"] != fingerprint()
                or item["source_sha256"] != source_hash()):
            raise ValueError(f"Evidence changed for {spec['id']}. Choose a fresh --out folder.")
        if notes is not None:
            entry = notes[spec["id"]]
            if probe := diagnose(path, spec):
                probes[spec["id"]] = probe
            review = original_review(path, original[spec["id"]], entry["reveal"])
            reviews[spec["id"]] = review
            for label, method, ghost, noise, detail, chroma in review["rows"]:
                csv_rows.append(dict(id=spec["id"], title=spec["title"], reviewer="AI-1",
                                     original_label=label, method=method, ghosting=ghost, noise=noise,
                                     detail=detail, chroma=chroma, note=review["note"]))
            item.update(observation=entry["observation"], limitation=entry["limitation"])
        entries.append(item)
    write_json(folder / "manifest.json", dict(source_sha256=source_hash(), config_sha256=fingerprint(),
               tau=config["tau"], license_url=LICENSE, scenes=entries, reviews=reviews, diagnostics=probes))
    if csv_rows:
        write_csv(folder / "original_ai_review.csv", csv_rows)
    write_csv(folder / "scene_metrics.csv", [
        dict(id=row["id"], title=row["title"], frames=row["frames"], ref=row["ref"],
             p10=row["neff"][0], median=row["neff"][1], p90=row["neff"][2],
             fallback_rate=row["fallback_rate"], invalid_rate=row["invalid_rate"],
             flat_ratio=row["flat_ratio"], peak_mib=row["peak_mib"], **row["timings"])
        for row in entries
    ])
    from tools.real_report import build_report
    print(build_report(folder))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REAL)
    parser.add_argument("--jobs", type=int, choices=[1, 2], default=2)
    parser.add_argument("--assemble", action="store_true", help="Build report from finished numerical exports")
    parser.add_argument("--reviewed", action="store_true", help="Attach observations only to identical named PNGs")
    args = parser.parse_args()
    config = frozen_config()
    folder = args.out.resolve()
    base = (ROOT / "results").resolve()
    if folder == base or not folder.is_relative_to(base) or not base.is_relative_to(ROOT):
        parser.error("--out must be a subfolder of this project's results folder")
    manifest = folder / "manifest.json"
    previous = read(manifest) if manifest.exists() else {}
    if (previous and previous.get("config_sha256") != fingerprint()) or (
            not previous and (folder / "report.html").exists()):
        parser.error("Unrelated output exists. Choose a fresh --out directory.")
    if not args.assemble:
        from tools.fetch_hdrplus import verify_sources
        print(verify_sources(), flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        tasks = []
        for spec in config["scenes"]:
            dest = folder / spec["id"]
            if dest.resolve().parent != folder or dest.is_symlink() or dest.is_junction():
                parser.error("Scene folder must be a direct child of the output folder")
            if dest.exists():
                if not (dest / "summary.json").is_file():
                    raise FileExistsError(f"Incomplete directory {dest}. Use a fresh --out folder.")
                continue  # Never overwrite an existing blind key or a reviewer sheet.
            tasks.append((spec, config["tau"], dest))
        if tasks:
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                os.environ[name] = "1"
            with ProcessPoolExecutor(max_workers=args.jobs, max_tasks_per_child=1) as pool:
                list(pool.map(run_one, tasks))
    reviewed = args.reviewed or bool(previous.get("reviews"))
    notes = read(ROOT / "configs/real_observations.json") if reviewed else None
    assemble(folder, config, notes)


if __name__ == "__main__":
    main()
