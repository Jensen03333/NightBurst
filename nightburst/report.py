"""Self-contained HTML report. Tables and charts are built only from saved measurements."""
import base64
import csv
import json
from html import escape
from pathlib import Path

import numpy as np

COLORS = {"E0": "#a8baf5", "E1": "#af9ce8", "E2": "#ffa95c", "E5": "#ebbd6b",
          "E6": "#8faaff", "E7": "#64e4c1", "truth": "#f7f7f7",
          "R": "#ef9384", "Gr": "#8ae1bf", "Gb": "#b7ca78", "B": "#85b0ff"}
NAMES = {"dev": "开发 · 便利店", "test": "常规 · 咖啡店", "unseen": "强噪与大运动 · 唱片店",
         "stress": "闪烁 · 面馆"}
LABELS = {"E0": "单帧", "E1": "单帧空间滤波", "E2": "直接平均", "E3": "全局配准",
          "E4": "局部配准", "IV": "仅逆方差", "E5": "固定亮度差", "E6": "噪声归一化",
          "E7": "双向一致性", "oracle": "真值几何对照"}

STYLE = """
*{box-sizing:border-box}html{color-scheme:dark}body{margin:0;background:#101518;color:#e7edee;font:15px/1.72 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1180px;margin:auto;padding:25px 32px 50px}header,nav,.flex{display:flex;align-items:center;gap:16px;flex-wrap:wrap}
header{padding-bottom:17px;border-bottom:1px solid #354048}b,.eyebrow,a{color:#7be3c1}header strong{font-size:22px;letter-spacing:-.6px}header span{margin-left:auto}
header span,figcaption,.note,small{color:#a7b5c0;font-size:13px}h1{font-size:clamp(25px,3.3vw,39px);letter-spacing:-1px;line-height:1.28;margin:26px 0 12px}
h2{font-size:22px;line-height:1.4;margin:32px 0 10px}h3{margin:0 0 10px;font-size:16px}p{margin:6px 0 13px}
nav{gap:8px;margin:20px 0 16px}button{font:inherit;font-weight:500;font-size:14px;background:#1c2429;color:#ccd7dc;border:1px solid #344047;padding:7px 14px;border-radius:6px;cursor:pointer}
button[aria-pressed=true],button:hover{color:#8eeace;border-color:#49987e;background:#183b35}
.gallery,.plots{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.plots{grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
img{display:block;width:100%;height:auto;border-radius:5px}figure{margin:0}figcaption{margin:5px 0 9px}
.lead{font-size:17px;line-height:1.75;color:#cfdbde}.lead strong{color:#82ecca;font-variant-numeric:tabular-nums}
.scroll{overflow:auto;margin:12px 0}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{text-align:right;padding:8px 11px;border-bottom:1px solid #2d383f}th:first-child,td:first-child{text-align:left}
th{font-weight:500;color:#b7c5cc;background:#1c2429}tr.active{background:#16342f;color:#91ecd1}
.chart{border:1px solid #2d393f;border-radius:8px;padding:16px 16px 10px;background:#161e22;overflow:hidden}
svg{display:block;width:100%;height:auto;overflow:visible}svg text{font-family:"Segoe UI","Microsoft YaHei",sans-serif;font-size:12px;fill:#b7c7d0}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:13px;margin:0 0 6px}.legend span:before{content:'●';margin-right:5px}
.call{padding:14px 18px;background:#182c2b;border-left:3px solid #6ddaba;margin:12px 0 18px}
.call p:last-child{margin-bottom:0}details{border-top:1px solid #334047;margin:18px 0;padding-top:15px}summary{cursor:pointer;color:#98dfcf}
code{overflow-wrap:anywhere;color:#c1d0d8;font-size:13px}.caveat{color:#ecc386}
@media(max-width:780px){main{padding:18px 16px}.plots{grid-template-columns:1fr}.gallery{gap:6px}header span{margin:0}h2{font-size:20px}.chart{padding:11px}figcaption{font-size:12px}nav{gap:6px}button{padding:5px 8px;font-size:13px}}
@media(max-width:530px){.gallery{grid-template-columns:1fr}.lead{font-size:15px}}
@media print{article[hidden]{display:block}nav{display:none}article{page-break-before:always}body{print-color-adjust:exact}}
"""


def _image(path, label):
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<figure><img alt="{label}" src="data:image/png;base64,{data}"><figcaption>{label}</figcaption></figure>'


def _table(head, rows):
    body = []
    for row in rows:
        klass = ' class="active"' if str(row[0]).startswith("E7") else ""
        body.append(f"<tr{klass}>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>")
    return ('<div class="scroll"><table><thead><tr>' + "".join(f"<th>{v}</th>" for v in head)
            + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>")


def _chart(lines, xlabel, ylabel, *, dots=False, highlight=None, floor=True, fits=None):
    pts = np.concatenate([np.array([pt[:2] for pt in p], dtype=float) for p in lines.values()])
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    if floor:
        ymin = 0
    if xmax <= xmin:
        xmax = xmin + 1
    ymax = max(ymax * 1.05, ymin + 0.01)
    def x(v):
        return 57 + (v-xmin)*405/(xmax-xmin)
    def y(v):
        return 225 - (v-ymin)*185/(ymax-ymin)
    legend = "".join(f'<span style="color:{COLORS[k]}">{k if k != "truth" else "真值"}</span>' for k in lines)
    pieces = [f'<div class="legend">{legend}</div><svg viewBox="0 0 490 280" role="img" aria-label="{ylabel} 随 {xlabel} 变化">',
              f'<text x="10" y="19">{ylabel}</text><text x="256" y="272" text-anchor="middle">{xlabel}</text>']
    if highlight:
        x0, x1, focus = map(x, highlight)
        pieces += [f'<rect x="{x0}" y="40" width="{x1-x0}" height="185" fill="#28514a" opacity=".55"/>',
                   f'<path d="M{focus} 40V225" stroke="#7ce5c0" stroke-dasharray="4 4"/>']
    for val in np.linspace(ymin, ymax, 5):
        pieces.append(f'<path d="M57 {y(val)}H462" stroke="#334149"/><text x="48" y="{y(val)+4}" text-anchor="end">{val:.3g}</text>')
    for val in np.linspace(xmin, xmax, 5):
        pieces.append(f'<text x="{x(val)}" y="245" text-anchor="middle">{val:.3g}</text>')
    for name, points in lines.items():
        color = COLORS[name]
        line = points if fits is None else fits[name]
        coords = " ".join(f"{x(p[0]):.2f},{y(p[1]):.2f}" for p in line)
        dash = ' stroke-dasharray="5 4"' if name == "truth" else ""
        pieces.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="1.9" fill="none"{dash}/>')
        if dots:
            for p in points:
                r = 4.6 if len(p) > 3 and p[3] else 3
                title = escape(f"{name} {p[2]} · {p[0]:.4g}, {p[1]:.4g}")
                pieces.append(f'<circle cx="{x(p[0])}" cy="{y(p[1])}" r="{r}" fill="{color}" stroke="#15202a"><title>{title}</title></circle>')
    return "".join(pieces) + "</svg>"


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{k: (v if k in ("split", "method") else float(v)) for k, v in r.items()}
                for r in csv.DictReader(f)]


def _scenario(folder, rows, info, cfg, first):
    tag, t = info["split"], cfg["tau"]
    title = NAMES.get(tag, escape(tag))
    locked = {r["method"]: r for r in rows if r["count"] in (1, 8) and r["tau"] == t}
    a, d, b = (locked[m] for m in ("E0", "E2", "E7"))
    decrease = (1-b["wall_sigma"]/a["wall_sigma"])*100
    bias_drop = (1-b["motion_mae"]/d["motion_mae"])*100
    gallery = "".join(_image(folder / f"{m}.png", f"{m}　{LABELS[m]}") for m in ("E0", "E2", "E7"))
    bias = "".join(_image(folder / f"bias_{m}.png", f"{m}　{LABELS[m]}") for m in ("E2", "E5", "E7"))
    curves = {}
    for m in ("E1", "E5", "E6", "E7"):
        curves[m] = sorted((1000*r["wall_sigma"], 1000*r["motion_mae"], f'τ={r["tau"]:g}', r["tau"] == t)
                           for r in rows if r["count"] in (1, 8) and r["method"] == m)
    matched = info["matched"]
    band = [1000*matched[k] for k in ("low", "high", "sigma")] if matched else None
    curve = _chart(curves, "暗墙噪声 σ × 1000", "运动区平均绝对偏差 × 1000", dots=True, highlight=band)
    match_note = "各方法没有共同覆盖的噪声范围，本组不排名。"
    match_table = ""
    if matched:
        match = matched["interpolated"]
        best = min(match, key=lambda m: match[m]["motion_mae"])
        best_multi = min(("E5","E6","E7"), key=lambda m: match[m]["motion_mae"])
        match_note = (f'在各曲线共有的噪声范围内，取中点 σ = {matched["sigma"]:.6f} 做分段线性插值。'
                      f'运动区偏差最低的是 {best}，三种多帧门控中最低的是 {best_multi}。')
        match_table = _table(["方法", "运动偏差 × 1000", "边宽 px", "字对比度"],
                             [[k, f'{v["motion_mae"]*1000:.3f}', f'{v["edge_px"]:.3f}', f'{v["sign_contrast"]:.4f}']
                              for k,v in match.items()])
    profile = _read(folder / "profile.csv")
    profiles = {k: [(r["x"],r[k]) for r in profile] for k in ("E2","E7","truth")}
    line = _chart(profiles, "横坐标 x / px", "sRGB 亮度 (0–255)")
    scatter, fits = {}, {}
    for channel, v in info["fit"].items():
        scatter[channel] = [(xi, yi*1e6, f"灰阶 {i+1}") for i,(xi,yi) in enumerate(zip(v["x"],v["var"]))]
        fits[channel] = [(xi,(v["a"]*xi+v["b"])*1e6) for xi in (min(v["x"]), max(v["x"]))]
    noise = _chart(scatter, "线性信号均值", "方差 × 10⁶", dots=True, fits=fits)
    noise_table = _table(["通道", "斜率 a", "截距 b", "拟合 RMSE"],
                         [[k,f'{v["a"]:.3e}',f'{v["b"]:.3e}',f'{v["rmse"]:.2e}'] for k,v in info["fit"].items()])
    columns = ["方法", "暗墙 σ", "运动偏差", "边宽 px", "字对比度", "PSNR ± SD", "SSIM", "有效帧数", "回退率"]
    table = _table(columns, [[f"{k}　{LABELS[k]}", f'{r["wall_sigma"]:.6f}', f'{r["motion_mae"]:.6f}',
                    f'{r["edge_px"]:.2f}', f'{r["sign_contrast"]:.4f}', f'{r["psnr_db"]:.2f} ± {r["psnr_sd"]:.2f}',
                    f'{r["ssim_y"]:.4f}', f'{r["neff"]:.2f}', f'{r["fallback_rate"]:.3%}'] for k,r in locked.items()])
    counts = _table(["E7 帧数", "暗墙 σ", "运动偏差", "运动区有效帧数", "线性 PSNR"],
                    [[int(r["count"]), f'{r["wall_sigma"]:.6f}', f'{r["motion_mae"]:.6f}',
                      f'{r["motion_neff"]:.2f}', f'{r["psnr_db"]:.2f} dB'] for r in rows if r["method"]=="E7" and r["tau"]==t])
    paired = info["e7_paired_psnr"]["E0"]
    hidden = "" if first else " hidden"
    return f"""
<article{hidden}>
<div class="gallery">{gallery}</div>
<p class="lead">与单帧相比，E7 的暗墙噪声标准差降低 <strong>{decrease:.1f}%</strong>。与直接平均相比，运动区平均绝对偏差降低 <strong>{bias_drop:.1f}%</strong>。两个百分比使用不同基线。</p>
<p class="note">{title}　·　合成图示取首个种子 {info["seeds"][0]}　·　固定 τ = {t:g}　·　同一参考时刻，统一显色</p>
<h2>01　把静态噪声调到同一水平再比较</h2>
<div class="plots"><section class="chart">{curve}<p class="note">越靠左下越好。大点是固定工作点，绿色区域为共同覆盖范围，虚线标出比较位置。悬停查看各点阈值。</p></section>
<section><h3>同噪声下的运动与细节</h3><p>{match_note}</p>{match_table}<p class="note">E1 是单帧空间滤波。E5 使用固定亮度差，E6 按噪声归一化，E7 进一步检查正反向一致性。固定工作点与此表插值的阈值不同。</p></section></div>
<h2>02　误差落在什么地方</h2>
<div class="gallery">{bias}</div>
<p class="note">跨噪声重复的线性均值相对干净参考的绝对偏差。三图共用 0 至 0.08 的显示范围，亮色偏差较大。参考无效区标黑。</p>
<div class="plots"><section class="chart">{line}</section>
<section><h3>穿过行人移动区域的水平剖面</h3>
<p>纵坐标来自线性均值显色后的亮度。横穿 y = {int(profile[0]["y"])} 的剖面可以帮助区分重复轮廓、错位和边缘变宽。偏差指标包含这些因素及有限次重复留下的随机误差。</p>
<p>本组 E7 在运动区的平均有效帧数为 <b>{b["motion_neff"]:.2f}</b>。有效帧数衡量权重集中程度，不能作为降噪倍数。</p>
<p class="caveat">E7 相对 E0 的逐次配对 PSNR 差为 {paired["mean_db"]:+.2f} ± {paired["sd_db"]:.2f} dB。暗墙更干净也可能伴随边缘损失。</p></section></div>
<h2>03　固定工作点的全部对照</h2>{table}
<p class="note">E0、E1 仅使用参考帧，回退率 100% 表示无辅助贡献。其余为八帧。真值几何仅供离线排查，使用相同的 E7 融合规则。PSNR 以 1 为信号范围，± 表示各次噪声重复的样本标准差。SSIM 使用统一显色后的亮度。</p>
<h3>增加帧数后的变化</h3>{counts}
<h2>04　噪声参数是否与观测一致</h2>
<div class="plots"><section class="chart">{noise}</section><section>
<p>本组设定 a = {info["a"]:.2e}、b = {info["b"]:.2e}。每个通道在五个平坦灰阶块内估计逐像素跨次方差，再用最小二乘拟合。小样本下截距可能为负，缺乏物理意义，拟合只作核查。实际计算始终使用设定值。</p>{noise_table}</section></div>
<details><summary>查看场景口径和复现参数</summary>
<p>种子 {info["seeds"][0]} 至 {info["seeds"][-1]}，暗墙 {info["wall_pixels"]} 像素，运动区 {info["motion_pixels"]} 像素。RAW 有效范围占 {info["supported_raw_fraction"]:.2%}。DNG 实拍待测。</p>
<p>线性指标在所有重复共享的未饱和参考区计算。静态量先逐像素求跨次样本标准差再取区域均值。运动量先逐像素求跨次均值，再在扫过区计算相对真值的平均绝对差。斜边宽度为各行 10% 至 90% 水平过渡距离的中位数。字对比度基于招牌区域第 90 与 10 百分位的差和比。</p>
<code>results/pilot/{escape(tag)}/summary.json · draws.csv · moments.npz · profile.csv</code></details>
</article>"""


def build_report(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    cfg = manifest["config"]
    rows = _read(folder / "metrics.csv")
    tabs, content = [], []
    scenes = sorted(manifest["scenarios"], key=lambda r: r["split"] != "test")
    for index, info in enumerate(scenes):
        tag = info["split"]
        tabs.append(f'<button aria-pressed="{str(index == 0).lower()}">{NAMES.get(tag, escape(tag))}</button>')
        content.append(_scenario(folder/tag, [r for r in rows if r["split"] == tag], info, cfg, index == 0))
    hw = manifest["hardware"]
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>NightBurst · 合成评测报告</title>
<style>{STYLE}</style><main><header><strong>NightBurst</strong><b>合成评测报告</b><span>{cfg["width"]} × {cfg["height"]}　/　每组 {cfg["repeats"]} 次　/　参考帧 #{cfg["ref"]:02d}</span></header>
<h1>夜景连拍中的噪声与行人残影</h1>
<p>固定手抖和行人运动，逐次更换噪声。切换店铺查看相同算法在不同运动、照度波动和噪声下的表现。</p>
<nav>{''.join(tabs)}</nav>{''.join(content)}
<h2>结论边界</h2><div class="call">所有场景都来自同一套程序化街景，几何布局与部分素材共用。不同店铺是压力测试变体，不能当成独立拍摄的场景。此处没有真实相机画质或量产性能结论。没有使用网络训练。</div>
<p class="note">完成 {len(rows)} 组设置，每组独立加噪 {cfg["repeats"]} 次。CPU 评测用时 {manifest["elapsed_s"]:.1f} 秒，进程峰值工作集 {hw["peak_wset_mib"]:.1f} MiB。计时含批量导出，不代表单次推理速度。</p>
<small>Python {hw["python"]}　·　NumPy {hw["numpy"]}　·　OpenCV {hw["opencv"]}　·　源码 SHA-256</small><br>
<code>{manifest["source_sha256"]}</code></main>
<script>
const buttons = Array.from(document.querySelectorAll("nav button"));
const views = Array.from(document.querySelectorAll("article"));
buttons.forEach((btn, i) => btn.onclick = () => {{
  buttons.forEach((b,j) => b.setAttribute("aria-pressed",String(i===j)));
  views.forEach((v,j) => v.hidden = i!==j);
}});
</script></html>"""
    path = folder / "report.html"
    path.write_text(html, encoding="utf-8")
    return path
