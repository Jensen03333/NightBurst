"""Static HDR+ regression workbench. Embed the data and load only the selected PNGs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from PIL import Image


ASSETS = ("E7", "CTR", "R1", "E0", "delta", "blend", "neff", "fallback")
METHODS = ("E7", "CTR", "R1")


def _validate(out, data):
    seen = set()
    for scene in data["scenes"]:
        sid = scene["id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", sid) or sid in seen:
            raise ValueError("Invalid or duplicate scene id")
        seen.add(sid)
        n, ref = scene["frames"], scene["ref"]
        _, _, width, height = scene["roi"]
        if not 0 <= ref < n or min(width, height) <= 0:
            raise ValueError("Invalid image geometry")
        probes = scene["probes"]
        if not {"detail", "shadow"} <= probes.keys():
            raise ValueError("Missing preset")
        for name, probe in probes.items():
            x, y = probe["point"]
            if not (0 <= x < width and 0 <= y < height and [x,y] == scene["points"][name]):
                raise ValueError("Inconsistent probe position")
            fields = ("values", "variance", "valid", "z", "centre_z", "fb")
            if any(len(probe[k]) != n for k in fields):
                raise ValueError("Probe frame count")
            for m in METHODS:
                row = probe["methods"][m]
                if len(row["weights"]) != n or row["weights"][ref] != row["ref_weight"]:
                    raise ValueError("Inconsistent reference weight")
        for region in scene["regions"].values():
            x, y, w, h = region["box"]
            if min(w,h) < 1 or min(x,y) < 0 or x+w > width or y+h > height:
                raise ValueError("Region outside image")
        for asset in ASSETS:
            path = out / sid / f"{asset}.png"
            if not path.resolve().is_relative_to(out):
                raise ValueError("Unexpected asset location")
            with Image.open(path) as image:
                if image.format != "PNG" or image.size != (width, height):
                    raise ValueError(f"Wrong image format or size at {path}")
                image.verify()
    if not seen or sum(s["frames"] for s in data["scenes"]) != data["frames"]:
        raise ValueError("Inconsistent scene or frame total")


HTML = """<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NightBurst · 实拍融合对照</title><link rel="icon" href="data:,">
<style>
:root{color-scheme:dark;--bg:#0e1215;--surface:#151b1f;--row:#192126;--line:#2b363c;--muted:#a1b0b9;--fg:#edf3f4;--mint:#73e2c1;--yellow:#f6c779;--blue:#aec7ec}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1510px;width:95%;margin:auto;padding-bottom:22px}h1,h2,h3,figure,p{margin:0}h1{font-size:25px;letter-spacing:.02em}h2{font-size:17px}h3{font-size:13px}
small,.sub,footer,p{color:var(--muted);font-size:12px}p{line-height:1.7}a{color:var(--mint);text-decoration:none}a:hover{text-decoration:underline}
header,.line,.cluster,.tools,.cap,nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.line,header,.cap{justify-content:space-between}header{padding:14px 0;border-bottom:1px solid var(--line)}
.brand{font-size:19px;font-weight:650;letter-spacing:-.5px}.brand svg{width:26px;color:var(--mint)}.brand span{border-left:1px solid #465258;padding-left:13px;color:#c3ced3;font-size:14px;font-weight:450}
button,select{appearance:auto;font:inherit;font-size:13px;border:1px solid var(--line);border-radius:5px;background:#182126;padding:5px 10px;color:#c5d0d6;cursor:pointer;white-space:nowrap}
button:hover,select:hover{border-color:#677d83}button[aria-pressed=true]{background:#163830;color:var(--mint);border-color:#397f6c}
button:focus-visible,select:focus-visible,[tabindex]:focus-visible,a:focus-visible{outline:2px solid var(--yellow);outline-offset:2px}
nav{gap:6px;margin:16px 0 14px}nav button{padding:6px 10px}nav small{font:11px Consolas,monospace;margin-right:7px;opacity:.86}nav button[aria-pressed=true] small{color:inherit}
#category{color:var(--mint);font-size:13px}#capture{color:var(--muted);font-size:12px}.tools{margin-top:11px;background:var(--surface);border:1px solid var(--line);border-radius:7px 7px 0 0;padding:9px 12px;gap:8px 14px}
#presets,#zoom{gap:5px}.tools button{padding:3px 10px;font-size:12px}#xy{font:13px Consolas,monospace;color:var(--mint)}#zoom{margin-left:auto}
#shots{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-top:none;border-radius:0 0 7px 7px;overflow:hidden}
figure{background:var(--surface);min-width:0}.cap{padding:6px 11px;min-height:39px;gap:4px}.cap select{font-size:12px;padding:3px 5px;color:var(--yellow);max-width:100%}
.cap h3,.cap label{display:flex;align-items:center;gap:8px}.cap small{font-size:11px}i{font-style:normal}figure{--accent:var(--blue)}figure:nth-child(2){--accent:var(--yellow)}figure:nth-child(3){--accent:var(--mint)}
.cap i{color:var(--accent);font:600 13px Consolas,monospace}.photo,.crop{position:relative;overflow:hidden;background:#080c10;cursor:crosshair;touch-action:manipulation}
.photo img{display:block;width:100%;height:100%;pointer-events:none}.photo img:not(.ready){opacity:0}
.pin,.cross{position:absolute;transform:translate(-50%,-50%);width:15px;height:15px;border-radius:50%;border:1px solid white;box-shadow:0 0 0 1px #0007;pointer-events:none}
.pin:before,.pin:after{content:"";position:absolute;left:50%;top:50%;width:1px;height:25px;background:#fff;transform:translate(-50%,-50%);box-shadow:0 0 1px #000}
.pin:after{height:1px;width:25px}.pin:before,.pin:after{opacity:.8}.cross{left:50%;top:50%;width:6px;height:6px;border-radius:1px;opacity:.85}
.crop{border-top:1px solid var(--line)}.crop canvas{display:block;width:100%;height:clamp(100px,10vw,156px);image-rendering:pixelated}
.scale{position:absolute;left:8px;bottom:7px;background:#06090bc7;color:white;font:12px Consolas,monospace;padding:3px 6px;border-radius:3px;pointer-events:none}
.help{margin-top:7px;color:var(--muted);font-size:12px;gap:4px 10px}#release,#problem{color:var(--yellow)}#problem{padding:12px 0}#release:empty{display:none}
.section{margin:22px 0 10px}.section span{color:var(--mint);font:14px Consolas,monospace;margin-right:9px}
.cols{display:grid;grid-template-columns:minmax(0,1.68fr) minmax(0,1fr);gap:18px;align-items:start}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;text-align:right;white-space:nowrap}
td,th{border-bottom:1px solid var(--line);padding:6px 7px}th{font-size:12px;color:var(--muted);font-weight:450}th:first-child,td:first-child{text-align:left}
tbody tr:hover{background:#1b252a}.ref{background:#20332f}.ref td:first-child,.mint{color:var(--mint)}.amber{color:var(--yellow)}.blue{color:var(--blue)}
td.track{min-width:76px;background:linear-gradient(to right,var(--bar) var(--value),transparent var(--value)) no-repeat 0 96% / 100% 2px}
aside{min-width:0;padding-left:16px;border-left:1px solid var(--line)}.annotation{font-size:14px;color:#d6e6e8;margin-bottom:10px}
.annotation strong{font-weight:600;color:var(--mint)}.note{margin-top:9px}#pointline{color:var(--mint);font-size:13px}#issue{color:var(--yellow);font-size:13px;margin:6px 0}
#regions td:first-child{font-weight:500}.context{font-size:11px;color:var(--muted);margin-left:7px}#file{font-family:Consolas,monospace}
footer{margin-top:25px;border-top:1px solid var(--line);padding:14px 0;line-height:1.9}footer p{margin-top:3px}
@media(max-width:1050px){.cols{display:block}aside{padding:0;margin-top:16px;border:none}.cap small{display:none}.cap{min-height:40px}nav{gap:6px}nav button{padding:5px 8px}}
@media(max-width:720px){main{width:94%}header{padding:11px 0;gap:5px}.brand{font-size:17px}.brand span{font-size:13px}header .sub{display:none}
h1{font-size:22px}h2{font-size:16px}.line{gap:4px}nav{flex-wrap:nowrap;overflow-x:auto;padding:3px 0 7px;margin:8px 0;scrollbar-width:thin}.tools{padding:7px 8px;gap:6px 14px}.tools button{padding:4px 8px}
#zoom{margin-left:0}#xy{font-size:12px}.tools .sub{display:none}#shots{grid-template-columns:1fr}figure{display:grid;grid-template-columns:54% 46%;align-items:stretch}.cap{grid-column:1/-1;min-height:31px;padding:4px 7px}.cap small{display:block}
.crop canvas{position:absolute;inset:0;height:100%}.crop{border-top:none;border-left:1px solid var(--line)}.pin{width:10px;height:10px}.section{margin:17px 0 7px}.help{gap:3px}.context{display:block;margin-left:0}
td,th{padding:6px 5px}td.track{min-width:66px}table{font-size:12px}.annotation{font-size:13px}}
</style>
</head>
<body><main>
<header>
  <div class="cluster brand"><svg viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><circle cx="16" cy="16" r="13.5"/><path d="M8 5l8 14M4 22h15M9 28l7-13M24 27l-8-14M28 10H13M23 4l-7 13"/></svg>NightBurst<span>实拍融合对照</span></div>
  <div class="cluster"><span class="sub" id="count"></span><a href="../report.html">← 实验总览</a></div>
</header>
<nav id="tabs" aria-label="实拍场景"></nav>
<div class="line"><div class="cluster"><h1 id="title"></h1><span id="category"></span></div><span id="capture"></span></div>
<div class="tools">
  <div class="cluster" id="presets" aria-label="预设取样点"></div>
  <span id="xy"></span>
  <div class="cluster" id="zoom"><span class="sub">局部倍率</span>
    <button data-scale="1">1:1</button><button data-scale="2">2×</button><button data-scale="4">4×</button>
  </div>
  <button id="reset">重置</button>
</div>
<div id="shots">
  <figure><div class="cap"><h3><i>E7</i>参考帧门控</h3><small></small></div></figure>
  <figure><div class="cap"><label><select id="choice" aria-label="中图内容">
    <option value="CTR">CTR　多帧中位数门控</option><option value="E0">E0　单张参考帧</option>
    <option value="delta">差分　|R1 − E7| × 8</option><option value="blend">R1　混合系数 α</option>
    <option value="neff">R1　有效帧数</option><option value="fallback">R1　回退掩码</option>
  </select></label><small></small></div></figure>
  <figure><div class="cap"><h3><i>R1</i>自适应融合</h3><small></small></div></figure>
</div>
<template id="preview">
  <div class="photo" tabindex="0" role="img"><img alt=""><span class="pin"></span></div>
  <div class="crop"><canvas tabindex="0" role="img"></canvas><span class="cross"></span><span class="scale"></span></div>
</template>
<div class="line help"><span>点击图像或按方向键同步取景。下表只记录预设点。</span><span id="legend"></span></div>
<p id="release" role="status"></p><p id="problem" role="alert" hidden></p>
<div class="section line"><h2><span>01</span>预设点的逐帧贡献</h2><div id="pointline"></div></div>
<div class="cols">
  <div>
    <div class="scroll"><table id="frames" aria-label="逐帧配准与融合权重">
      <thead><tr><th>帧号</th><th>线性值</th><th>方差</th><th>往返 px</th><th>zᵣ</th><th>zₘ</th><th class="blue">E7</th><th class="amber">CTR</th><th class="mint">R1</th></tr></thead><tbody></tbody>
    </table></div>
    <p class="note">带星号的是参考帧。zᵣ 与 zₘ 分别使用参考读数和多帧中位数计算标准化残差。无效观测不报告残差，权重条共用 0–100% 刻度。</p>
  </div>
  <aside>
    <p id="readout" class="annotation"></p><p id="issue" hidden></p>
    <div class="scroll"><table id="probe" aria-label="预设点诊断">
      <thead><tr><th>当前采样</th><th class="blue">E7</th><th class="amber">CTR</th><th class="mint">R1</th></tr></thead><tbody></tbody>
    </table></div>
    <p class="note">α 表示 R1 门控向多帧中心倾斜的程度。R1 还会压低局部不一致的辅助帧权重。有效帧数反映权重集中程度。</p>
  </aside>
</div>
<section id="local">
  <div class="section line"><h2><span>02</span>同一统计框内的变化</h2><small>比值低于 1 表示 R1 局部波动较小</small></div>
  <div class="scroll"><table id="regions" aria-label="统计框内的色差和同色变化">
    <thead><tr><th>区域和坐标</th><th>同色邻差比<br>E7 / E0</th><th>同色邻差比<br>CTR / E0</th><th>同色邻差比<br>R1 / E0</th><th class="mint">同色邻差比<br>R1 / E7</th><th>色差 MAD<br>E7</th><th>色差 MAD<br>CTR</th><th>色差 MAD<br>R1</th><th class="mint">色差比<br>R1 / E7</th></tr></thead><tbody></tbody>
  </table></div>
  <p id="region-note" class="note"></p>
</section>
<div class="section line"><h2><span id="num">03</span>全窗统计</h2><small id="file"></small></div>
<div class="scroll"><table id="global" aria-label="整幅观察窗统计">
  <thead><tr><th>方法</th><th>N_eff　P10</th><th>P50</th><th>P90</th><th>参考权重均值</th><th>仅参考回退</th><th>参考无效</th></tr></thead><tbody></tbody>
</table></div>
<p class="note">除参考无效比例外，统计范围均为有效参考采样。不同方法共用已保存的配准、观测方差和固定显色。</p>
<footer>
  这批实拍已用于上阶段的失败排查，本页用于回归观察。没有干净真值，局部波动也受纹理、插值与模糊影响。
  <p>影像来自 <a href="https://www.hdrplusdata.org/dataset.html" target="_blank" rel="noopener noreferrer">Google HDR+ Burst Photography Dataset</a>，Hasinoff 等人，2016 年。裁剪、配准、融合、显色与标注后的改编影像按 <a href="https://creativecommons.org/licenses/by-sa/4.0/" target="_blank" rel="noopener noreferrer">CC BY-SA 4.0</a> 提供。</p>
</footer>
</main>
"""


SCRIPT = r"""
(() => {
  "use strict";
  const $=id=>document.getElementById(id);
  const text=(id,value)=>{$(id).textContent=value;};
  const data=JSON.parse($("data").textContent);
  const methods=["E7","CTR","R1"], tones=["blue","amber","mint"];
  const fraction=(n,d=1)=>Number.isFinite(n)?(n*100).toFixed(d)+"%":"—";
  const weight=n=>n>0&&n<.0005?"<0.05%":fraction(n);
  const fixed=(n,d=2)=>Number.isFinite(n)?n.toFixed(d):"—";
  const frame=i=>"#"+String(i).padStart(2,"0");
  const angle=(node,yes)=>node.setAttribute("aria-pressed",String(yes));
  const panels=[], tabs=[], scales=[...document.querySelectorAll("[data-scale]")];
  let scene, width, height, probe, x, y, zoom=2;

  function append(parent,tag,value,style="") {
    const node=document.createElement(tag);
    node.textContent=value;
    if(style) node.className=style;
    parent.append(node);
    return node;
  }
  function table(id) {
    const target=$(id).tBodies[0];
    target.replaceChildren();
    return (cells,style="")=>{
      const row=append(target,"tr","",style);
      cells.forEach(value=>append(row,"td",value));
      return row;
    };
  }
  function label(name) {
    if(name==="posthoc") return scene.probes[name].invalid?"饱和高光":"鞋面彩点";
    return name==="detail"?"细节":"对照区";
  }
  function weights() {
    const p=scene.probes[probe], ms=methods.map(k=>p.methods[k]);
    text("pointline",label(probe)+"　("+p.point.join(", ")+")　·　"+p.channel+
      (probe==="posthoc"?"　·　事后排查":"　·　预设位置"));
    const row=table("frames");
    for(let i=0;i<scene.frames;i++){
      const ref=i===scene.ref, usable=p.valid[i]&&!p.invalid;
      const tr=row([frame(i)+(ref?" ★":"")+(p.valid[i]?"":" 无效"),fixed(p.values[i],5),
        p.variance[i].toExponential(1),ref?"—":fixed(p.fb[i]),usable?fixed(p.z[i]):"—",
        usable?fixed(p.centre_z[i]):"—"],ref?"ref":"");
      ms.forEach((m,k)=>{
        const value=m.weights[i], cell=append(tr,"td",weight(value),"track "+tones[k]);
        cell.style.setProperty("--bar","var(--"+tones[k]+")");
        cell.style.setProperty("--value",fraction(value,4));
        cell.title=fraction(value,5);
      });
    }
    const detail=table("probe");
    detail(["参考权重",...ms.map(m=>weight(m.ref_weight))]);
    detail(["有效帧数",...ms.map(m=>fixed(m.neff))]);
    detail(["线性输出",...ms.map(m=>fixed(m.output,5))]);
    detail(["状态",...ms.map(m=>p.invalid?"无效":m.fallback?"回退":"有效")]);
    $("issue").hidden=!p.invalid;
    if (p.invalid) {
      text("readout","参考采样已饱和，三种方法的权重与有效帧数都为零。");
      text("issue","显示保留参考剪切值，此处无法判断恢复效果。");
    } else {
      text("readout","多帧中位数 "+fixed(p.centre,5)+"　·　R1 α = "+fixed(ms[2].blend,4));
    }
  }
  function summaries() {
    const rows=table("regions"), names={flat:"低纹理区",shoe:"鞋面附近",pants:"深色裤腿"};
    const boxes=Object.entries(scene.regions);
    $("local").hidden=boxes.length===0;
    text("num",boxes.length?"03":"02");
    for(const [key,r] of boxes){
      const [left,top,w,h]=r.box;
      const tr=rows([names[key]||key,...methods.map(k=>fixed(r.mad_ratio[k],3)),
        fixed(r.r1_over_e7,3),...methods.map(k=>fixed(r.chroma_mad[k],5)),fixed(r.chroma_r1_over_e7,3)]);
      append(tr.cells[0],"span","("+left+", "+top+")　"+w+" × "+h,"context");
      tr.cells[4].className=tr.cells[8].className="mint";
    }
    text("region-note","同色邻差比取各通道相邻采样差的 MAD 比值中位数。色差 MAD 统计白平衡后 R−G 和 B−G 的邻差波动。只比较同一框，不能将变化换算成降噪倍数。"+
      (scene.regions.shoe?"鞋面与裤腿框为事后排查区域。":""));
    const whole=table("global");
    methods.forEach((m,j)=>{
      const r=scene.metrics[m];
      const tr=whole([m,...r.neff.map(n=>fixed(n)),fraction(r.ref_weight,2),
        fraction(r.fallback_rate,4),fraction(r.invalid_rate,4)]);
      tr.cells[0].className=tones[j];
    });
    text("file",scene.id);
  }

  function draw(panel) {
    const {img,canvas,pin,scale}=panel;
    pin.style.left=((x+.5)/width*100)+"%";
    pin.style.top=((y+.5)/height*100)+"%";
    scale.textContent=zoom===1?"1:1":zoom+"×";
    const w=canvas.clientWidth, h=canvas.clientHeight;
    if(!w || !h) return;
    if(canvas.width!==w) canvas.width=w;
    if(canvas.height!==h) canvas.height=h;
    const ctx=canvas.getContext("2d");
    ctx.clearRect(0,0,w,h);
    if(!img.classList.contains("ready")||!img.complete||!img.naturalWidth) return;
    panel.left=Math.round(w/2-(x+.5)*zoom);
    panel.top=Math.round(h/2-(y+.5)*zoom);
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(img,panel.left,panel.top,width*zoom,height*zoom);
  }
  function view(px,py) {
    x=Math.max(0,Math.min(width-1,Math.floor(px)));
    y=Math.max(0,Math.min(height-1,Math.floor(py)));
    const point=scene.probes[probe].point, locked=point[0]===x&&point[1]===y;
    text("xy","X "+x+" · Y "+y);
    text("release",locked?"":"自由取景中。表格仍对应「"+label(probe)+"」("+point.join(", ")+")。点击该预设可返回。");
    for(const b of $("presets").children) angle(b,locked&&b.dataset.point===probe);
    scales.forEach(b=>angle(b,Number(b.dataset.scale)===zoom));
    panels.forEach(draw);
  }
  function choose(name) {
    probe=name;
    weights();
    view(...scene.probes[name].point);
  }
  function show(panel,method) {
    const {img,photo,canvas,info}=panel;
    img.classList.remove("ready");
    const header=scene.metrics[method];
    info.textContent=header?"全窗中位数 "+fixed(header.neff[1])+" 帧":"";
    photo.setAttribute("aria-label",method+" 对照全图，点击或按方向键取景");
    canvas.setAttribute("aria-label",method+" 局部放大，点击或按方向键取景");
    img.src="./"+scene.id+"/"+method+".png";
    draw(panel);
  }
  function middle() {
    const method=$("choice").value;
    const notes={CTR:"CTR 仅用多帧中位数作为门控中心。",E0:"E0 保留参考时刻的单张观测。",
      delta:"显色后逐通道绝对差 × 8，亮处表示变化较大。",
      neff:"R1 有效帧数由紫到黄，对应 0 至 "+scene.frames+" 帧。",
      blend:"R1 门控中 α 由黑到白，对应 0 至 1。",fallback:"白色表示 R1 仅使用有效参考帧。"};
    text("legend",notes[method]);
    show(panels[1],method);
  }
  function switchScene(index) {
    scene=data.scenes[index];
    width=scene.roi[2];height=scene.roi[3];
    tabs.forEach((b,k)=>angle(b,k===index));
    text("title",scene.title);
    text("category",scene.category);
    text("capture",scene.frames+" 帧　·　参考 "+frame(scene.ref)+"　·　"+width+" × "+height+
      "　·　显示 ×"+scene.display_gain+"　·　τ = "+data.tau);
    $("presets").replaceChildren();
    for (const name of ["posthoc","detail","shadow"]) {
      if(!scene.probes[name]) continue;
      const button=append($("presets"),"button",label(name));
      button.dataset.point=name;
      button.onclick=()=>choose(name);
    }
    $("problem").hidden=true;
    panels.forEach(panel=>panel.photo.style.aspectRatio=width+" / "+height);
    summaries();
    show(panels[0],"E7");
    middle();
    show(panels[2],"R1");
    choose(scene.probes.posthoc?"posthoc":"detail");
  }

  const watch=new ResizeObserver(()=>{if(scene) panels.forEach(draw);});
  for(const figure of document.querySelectorAll("#shots figure")) {
    figure.append($("preview").content.cloneNode(true));
    const get=s=>figure.querySelector(s);
    const panel={photo:get(".photo"),img:get("img"),canvas:get("canvas"),info:get("small"),
      pin:get(".pin"),scale:get(".scale"),left:0,top:0};
    const {img,canvas,photo}=panel;
    img.onload=()=>{img.classList.add("ready");draw(panel);};
    img.onerror=()=>{$("problem").hidden=false;text("problem","未能读取实拍图，请将报告与场景图片目录保存在一起。");};
    for(const target of [photo,canvas]) {
      target.onclick=e=>{
        if(!img.classList.contains("ready"))return;
        const r=target.getBoundingClientRect(), px=e.clientX-r.left, py=e.clientY-r.top;
        if(target===photo) view(px*width/r.width,py*height/r.height);
        else view((px*canvas.width/r.width-panel.left)/zoom,(py*canvas.height/r.height-panel.top)/zoom);
      };
      target.onkeydown=e=>{
        const move={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
        if(!move)return;
        e.preventDefault();
        view(x+move[0],y+move[1]);
      };
    }
    panels.push(panel);
    watch.observe(canvas);
  }
  data.scenes.forEach((s,i)=>{
    const b=append($("tabs"),"button","");
    append(b,"small",String(i+1).padStart(2,"0"));
    b.append(document.createTextNode(s.title));
    b.onclick=()=>switchScene(i);
    tabs.push(b);
  });
  text("count",data.scenes.length+" 组回归场景 · "+data.frames+" 帧");
  $("choice").onchange=middle;
  scales.forEach(b=>b.onclick=()=>{zoom=Number(b.dataset.scale);view(x,y);});
  $("reset").onclick=()=>{zoom=2;$("choice").value="CTR";switchScene(data.scenes.indexOf(scene));};
  switchScene(0);
})();
"""


def build(out: Path) -> Path:
    """Construct a file://-compatible report, preserving all exported PNG bytes."""
    out = Path(out).resolve()
    data = json.loads((out / "summary.json").read_text(encoding="utf8"))
    _validate(out, data)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", r"\u003c")
    page = (HTML + '<script type="application/json" id="data">' + payload + "</script>\n<script>" +
            SCRIPT + "</script></body></html>\n")
    final = out / "report.html"
    pending = out / ".real-page.part"
    try:
        with pending.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(page)
    except FileExistsError:
        raise
    except Exception:
        pending.unlink(missing_ok=True)
        raise
    pending.replace(final)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    print(build(parser.parse_args().out))
