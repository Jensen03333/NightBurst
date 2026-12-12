"""Isolate same-colour interpolation with two analytically sampled RAW frames.

Only the offline oracle consumes the known translation. No fitted threshold,
image files, real evaluation scenes or optical flow estimates enter this run.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import cv2
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nightburst.align import prepare
from nightburst.fusion import fuse
from nightburst.metrics import edge_width
from nightburst.sensor import pack, unpack

LOW, HIGH = 0.025, 0.28
SIGMA, TAU, DRAWS, SEED = 0.01, 1.0, 16, 20261212
LINE, WIDTH, SLOPE = 72., 1.25, 1./8
SHIFTS = np.arange(17) / 8
Y, X = np.indices((96, 160))
DISTANCE = (X - 48) - (Y - 48) * SLOPE
INTERIOR = (Y >= 8) & (Y < 88)
EDGE_ROI = INTERIOR & (X >= 24) & (X < 72)
EDGE = INTERIOR & (abs(DISTANCE) <= 1)
WALL = INTERIOR & (X >= 6) & (X < 30)
TRACE_X = np.arange(-32, 33) / 8
METHODS = ("E0", "warp", "E4", "IV", "E7")


def coverage(distance):
    """Exact unit-square integral of the light side of an edge of slope 1/8."""
    half = (1. + SLOPE) / 2.
    d = np.asarray(distance, dtype=float)
    tail = np.maximum(half - np.abs(d), 0)**2 / (2*SLOPE)
    return np.where(np.abs(d) <= (1.-SLOPE)/2., .5+d, np.where(d < 0., tail, 1.-tail))


def sample(dx):
    """Shift continuous geometry first, then integrate and sample a neutral CFA."""
    d = DISTANCE - dx
    bar = coverage(d) - coverage(d-32.)
    stroke = coverage(d-LINE+WIDTH/2) - coverage(d-LINE-WIDTH/2)
    return (LOW + (HIGH-LOW)*(bar+stroke)).astype(np.float32)


def pair(dx, noise=None):
    values = pack(np.stack([sample(0), sample(dx)]))
    if noise is not None:
        values += pack(noise)
    valid = np.ones_like(values, dtype=bool)
    flow = np.zeros(values.shape + (2,), np.float32)
    flow[1, ..., 0] = dx
    # Retain the same nominal variance on clean inputs so the gate's scale
    # stays fixed. For noisy inputs this is the actual observation variance.
    return prepare(values, np.full_like(values, SIGMA**2), valid, ref=0, mode="oracle",
                   flow=flow, visible=valid)


def outputs(registered):
    for name in METHODS:
        if name in ("E0", "warp"):
            i = int(name == "warp")
            yield name, unpack(registered["values"][i]), None
        else:
            result = fuse(registered, ref=0, method=name, tau=TAU)
            yield name, unpack(result["image"]), unpack(result["neff"])


def _bins(center):
    t = DISTANCE - center
    mask = INTERIOR & (abs(t) <= 4.)
    locations = np.rint((t[mask]+4)*8).astype(int)
    return mask, locations, np.bincount(locations)


EDGE_BINS, LINE_BINS = _bins(0.), _bins(LINE)


def profile(array, bins):
    mask, indices, counts = bins
    intensity = np.bincount(indices, weights=array[mask]) / counts
    return (intensity - LOW) / (HIGH - LOW)


def width(trace):
    """10–90% width on a phase-binned horizontal edge spread function."""
    def cross(p):
        idx = np.flatnonzero((trace[:-1] <= p) & (trace[1:] > p))
        if not idx.size:
            raise ValueError("The measured profile does not span the required threshold")
        j = idx[np.argmin(abs(TRACE_X[idx]))]
        return TRACE_X[j] + (p-trace[j])/(trace[j+1]-trace[j])/8.
    return float(cross(.9) - cross(.1))


def sweep(shifts=SHIFTS, draws=DRAWS):
    """Paired draws share noise across displacement settings, not across frames."""
    if draws < 2:
        raise ValueError("At least two draws required for temporal sample variance")
    rows, profiles = [], []
    for dx in shifts:
        reg = pair(dx)
        if not unpack(reg["valid"][1])[WALL | EDGE_ROI | LINE_BINS[0]].all():
            raise ValueError("Invalid auxiliary samples inside fixed evaluation region")
        # The source is generated at dx. The oracle maps each reference point
        # back with exactly dx. This avoids resampling the reference twice.
        clean = dict((m, (arr, n)) for m, arr, n in outputs(reg))
        rng = np.random.default_rng(SEED)
        flat = {m: [] for m in METHODS}
        for _ in range(draws):
            noise = rng.normal(0., SIGMA, (2, *X.shape)).astype(np.float32)
            for method, array, _ in outputs(pair(dx, noise)):
                flat[method].append(array[WALL])
        phase = (float(dx) / 2) % 1
        factor = (1-phase)**2 + phase**2
        theory = {"E0": SIGMA, "warp": SIGMA*np.sqrt(factor),
                  "E4": SIGMA*np.sqrt((1+factor)/4), "IV": SIGMA*np.sqrt(factor/(1+factor))}
        for method, (arr, neff) in clean.items():
            esf, line = profile(arr, EDGE_BINS), profile(arr, LINE_BINS)
            var = np.var(flat[method], axis=0, ddof=1, dtype=float)
            rows.append(dict(dx_raw=float(dx), phase=phase, method=method, edge_width_px=width(esf),
                             row_width_px=edge_width(arr, EDGE_ROI),
                             stroke_center_ratio=float(line[len(TRACE_X)//2]),
                             edge_mae=float(np.mean(abs(arr[EDGE]-clean["E0"][0][EDGE]))),
                             edge_neff=1. if neff is None else float(neff[EDGE].mean()),
                             flat_sigma=float(np.sqrt(var.mean())),
                             predicted_sigma=theory.get(method)))
            for x, y, z in zip(TRACE_X, esf, line):
                profiles.append(dict(dx_raw=float(dx), method=method, offset_raw=float(x),
                                     edge=float(y), stroke=float(z)))
    return rows, profiles


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest():
    files = [Path(__file__).resolve(), *[ROOT / "nightburst" / (k+".py")
            for k in ("align", "fusion", "metrics", "sensor")], ROOT / "requirements.lock"]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(
        p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}


def run(folder):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    rows, profiles = sweep()
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "measurements.csv", rows)
    write_csv(folder / "profiles.csv", profiles)
    summary = dict(frames=2, ref=0, cfa="RGGB", shape=list(X.shape), sigma=SIGMA,
                   tau=TAU, draws=DRAWS, seed=SEED, stroke_width_px=WIDTH, slope=SLOPE,
                   offsets=SHIFTS.tolist(), clean_cases=len(rows), files_sha256=digest(),
                   python=sys.version.split()[0], numpy=np.__version__, opencv=cv2.__version__,
                   threads=cv2.getNumThreads(), dx1={r["method"]: r for r in rows if r["dx_raw"] == 1})
    (folder / "report.html").write_text(report(rows, profiles), encoding="utf-8")
    mem = psutil.Process().memory_info()
    summary["peak_working_set_mib"] = getattr(mem, "peak_wset", mem.rss)/2**20
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                        encoding="utf-8")
    return summary


LABELS = {"E0": "单张参考", "warp": "仅重采样", "E4": "等权平均", "IV": "仅逆方差", "E7": "残差门控"}
PALETTE = {"E0": "#edf3f6", "warp": "#ffb863", "E4": "#90b9ff", "IV": "#db96ef", "E7": "#5ce4bf"}


def _plot(series, xmin, xmax, ymin, ymax, xlabel, ylabel):
    def px(x):
        return 50 + (x-xmin)*406/(xmax-xmin)
    def py(y):
        return 208 - (y-ymin)*169/(ymax-ymin)
    parts = [f'<svg viewBox="0 0 480 262" role="img" aria-label="{ylabel} 对 {xlabel}">',
             f'<text x="10" y="17">{ylabel}</text><text x="251" y="255" text-anchor="middle">{xlabel}</text>']
    for y in np.linspace(ymin, ymax, 5):
        parts.append(f'<path d="M50 {py(y)}H456" stroke="#31424a"/><text x="40" y="{py(y)+4}" text-anchor="end">{y:.3g}</text>')
    for x in np.linspace(xmin, xmax, 5):
        parts.append(f'<text x="{px(x)}" y="230" text-anchor="middle">{x:.3g}</text>')
    for name in ("warp", "IV", "E4", "E7", "E0"):
        poly = " ".join(f"{px(x):.2f},{py(y):.2f}" for x,y in series[name])
        style = 'stroke-dasharray="5 4" stroke-width="1.4"' if name == "E0" else 'stroke-width="2.5"'
        parts.append(f'<polyline points="{poly}" fill="none" stroke="{PALETTE[name]}" {style}><title>{LABELS[name]}</title></polyline>')
    return "".join(parts) + "</svg>"


def _legend():
    return '<div class="legend">' + "".join(f'<span style="color:{PALETTE[m]}">● {LABELS[m]}'
               f'{" · " + m if m != "warp" else ""}</span>' for m in METHODS) + "</div>"


def _table(rows):
    cells = []
    for r in rows:
        m = r["method"]
        cells.append(f'<tr><td style="color:{PALETTE[m]}">{LABELS[m]}</td>'
                     f'<td>{r["edge_width_px"]:.3f}</td><td>{r["stroke_center_ratio"]:.2%}</td>'
                     f'<td>{r["edge_neff"]:.3f}</td><td>{r["flat_sigma"]:.5f}</td></tr>')
    return ('<div class="scroll"><table><thead><tr><th>方法</th><th>边宽 / px</th><th>细线中心幅度</th>'
            '<th>边缘有效帧数</th><th>平坦区噪声 σ</th></tr></thead><tbody>' + "".join(cells) + "</tbody></table></div>")


def report(rows, profiles):
    def scan(key, ymin, ymax, yname):
        data = {m: [(r["dx_raw"], r[key]) for r in rows if r["method"] == m] for m in METHODS}
        return _plot(data, 0, 2, ymin, ymax, "水平位移 / RAW 像素", yname)

    views = []
    shifts = sorted({r["dx_raw"] for r in rows})
    default = shifts.index(1.) if 1. in shifts else 0
    for i, dx in enumerate(shifts):
        selected = [r for r in rows if r["dx_raw"] == dx]
        def trace(key, xlabel):
            data = {m: [(v["offset_raw"], v[key]) for v in profiles
                        if v["dx_raw"] == dx and v["method"] == m] for m in METHODS}
            return _plot(data, -4, 4, 0, 1, xlabel, "归一化线性亮度")
        edge = trace("edge", "距斜边中心的水平距离 / px")
        stroke = trace("stroke", "距细线中心的水平距离 / px")
        views.append(f'<section data-shift="{dx:g}" {"hidden" if i != default else ""}>'
                     f'<div class="charts"><div>{edge}</div><div>{stroke}</div></div>{_table(selected)}</section>')
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NightBurst · 同色采样与边缘宽度</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#0e1519;color:#e3ecf1;font:15px/1.7 "Segoe UI","Microsoft YaHei",sans-serif}}
main{{max-width:1100px;margin:auto;padding:26px 28px 42px}}header,.legend,.controls{{display:flex;align-items:center;gap:16px;flex-wrap:wrap}}
header{{border-bottom:1px solid #304148;padding:0 0 15px}}header strong{{font-size:22px}}b,output{{color:#7fe5c6}}
header span{{margin-left:auto;color:#aabac2;font-size:13px}}h1{{font-size:clamp(23px,3vw,34px);margin:24px 0 8px;line-height:1.4}}
h2{{font-size:20px;margin:24px 0 9px}}p{{margin:5px 0 12px}}.legend{{gap:8px 20px;font-size:13px;margin:10px 0 14px}}
.charts{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}}.charts div{{background:#152026;padding:10px;border:1px solid #283942;border-radius:7px}}
svg{{display:block;width:100%;height:auto}}svg text{{fill:#bfcfd7;font-size:12px}}
.controls{{margin:20px 0 12px;border-left:3px solid #62dfc0;background:#142b2a;padding:12px 16px}}
input{{flex:1;min-width:110px;accent-color:#74ddc2}}output{{min-width:140px;font-variant-numeric:tabular-nums}}
button{{font:inherit;padding:4px 9px;background:#25393e;color:#dce4e8;cursor:pointer;border:1px solid #44595f;border-radius:5px}}
table{{width:100%;border-collapse:collapse;font-size:14px;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}}
td,th{{padding:7px 12px;border-bottom:1px solid #34464e}}th{{color:#a6b8c3;font-weight:500}}td:first-child,th:first-child{{text-align:left}}
.scroll{{overflow:auto;margin:14px 0}}.note{{font-size:13px;color:#aabac2}}.summary{{color:#9bedda}}
@media(max-width:700px){{main{{padding:16px}}.charts{{grid-template-columns:1fr}}header span{{margin-left:0}}}}
</style><main>
<header><strong>NightBurst</strong><b>同色采样实验</b><span>合成真值　·　两帧　·　固定 τ = 1</span></header>
<h1>位移完全正确，边缘为什么仍会变宽？</h1>
<p>同色 Bayer 采样点水平相隔 2 个 RAW 像素。位移 1 个像素时，目标恰好位于两个同色采样点中间。
比例相同的插值降低了随机波动，也压低了窄笔画的亮度。</p>
<div class="controls"><label for="dx">辅助帧水平位移</label>
<input id="dx" type="range" min="0" max="{len(shifts)-1}" step="1" value="{default}">
<output id="value" for="dx">{shifts[default]:g} RAW px</output>
<button id="reset">回到 1 px</button></div>
{_legend()}
{''.join(views)}
<p class="note">曲线与前三项指标来自无噪输入。斜边沿水平距离每 1/8 像素分箱，边宽量取 10% 至 90% 的过渡。
细线中心幅度以原始 1.25 像素宽笔画的亮暗差为 100%。平坦区 σ 来自另一次固定方差的 16 组重复。
仅重采样一行只看辅助帧，E0 只看参考帧。</p>
<h2>位移从 0 到 2 像素时的变化</h2>{_legend()}
<div class="charts"><div>{scan("edge_width_px",0,3,"无噪斜边宽度 / px")}</div>
<div>{scan("flat_sigma",0.004,0.012,"平坦区噪声标准差")}</div></div>
<h2>如何理解 E7 的细节保留</h2>
<p class="summary">比较位移 1 与 2 像素的边缘有效帧数。位移 1 像素时，即使没有遮挡，插值造成的亮度差也会让门控降低辅助帧贡献。</p>
<p>已知位移下，不同帧的同一像素完全可见。仅逆方差会更信任插值后方差较小的观测，却无法判断结构偏差。
E7 在高梯度区更依赖参考帧，平坦区仍可多帧降噪。边缘接近参考图不能单独证明运动区域降噪有效。</p>
<p class="note">实验固定前向和反向的一致性为 1，未估计光流。亮度级 0.025 / 0.28，单帧标称 σ = 0.01，
无饱和、曝光变化、量化与 ISP。该实验解释单一重采样机制，不提供实际手机的成像指标。</p></main>
<script>
const dx=document.getElementById("dx"), views=[...document.querySelectorAll("section[data-shift]")];
function refresh(){{
  const k=Number(dx.value), d=Number(views[k].dataset.shift);
  views.forEach((v,i)=>v.hidden=i!==k);
  document.getElementById("value").textContent=d+" px · 同色相位 "+((d/2)%1).toFixed(4);
}}
dx.oninput=refresh;
document.getElementById("reset").onclick=()=>{{dx.value={default};refresh();}};
refresh();
</script></html>"""


if __name__ == "__main__":
    print(json.dumps(run(ROOT / "results/phase_sweep"), indent=2, allow_nan=False))
