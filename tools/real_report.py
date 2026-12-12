"""Standalone comparison page for real NightBurst crops, built from frozen evidence.

Run from the project directory with "python tools/real_report.py results/real".
Only the active scene is decoded by the browser. Original PNG samples are never
re-encoded, and the report has no runtime network or filesystem dependencies.
"""
from __future__ import annotations

import argparse
import base64
from html import escape
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from PIL import Image

METHODS = {
    "E0": "单张参考帧", "E1": "单帧空间降噪", "E2": "直接平均",
    "E3": "全局配准平均", "E4": "局部配准平均", "IV": "仅逆方差",
    "E5": "固定阈值融合", "E6": "噪声归一化", "E7": "双向一致性融合",
}
ASSETS = {**{name: name + ".png" for name in METHODS},
          "neff": "neff.png", "fallback": "fallback.png", "context": "context.jpg"}
# Keep per-observation numerical arrays and paths out of the distributable page.
FIELDS = ("id", "title", "category", "observation", "limitation", "model", "iso",
          "exposure_s", "frames", "ref", "roi", "excluded", "warnings", "neff",
          "fallback_rate", "invalid_rate", "timings", "peak_mib", "flat_ratio",
          "points", "decoder", "shading", "display_gain")

STYLE = """
:root{color-scheme:dark;--bg:#0f1417;--panel:#161d21;--rule:#2a353b;--muted:#a6b8c1;--accent:#7be3c1;--amber:#ffc17c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#edf2f4;font:14px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1570px,96%);margin:auto;padding-bottom:32px}
header,.row,.tools,.brand,.buttons,nav,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header{min-height:61px;border-bottom:1px solid var(--rule);justify-content:space-between}
.brand{letter-spacing:-.6px;font-size:22px;font-weight:700}.brand svg{width:29px;stroke:var(--accent);fill:none;stroke-width:1.7}
.brand span{font-size:14px;font-weight:500;letter-spacing:0;color:var(--muted);margin-left:4px;padding-left:16px;border-left:1px solid #3b484e}
h1,h2,h3,p,figure,dl,dd{margin:0}h1{font-size:clamp(20px,2.1vw,30px);font-weight:620;letter-spacing:-.3px}
h2{font-size:18px;font-weight:600}h3{font-size:14px;font-weight:600}h2 span{color:var(--accent);margin-right:10px;font-size:13px}
a{color:var(--accent);text-underline-offset:4px}
small,.muted,dt,figcaption,footer,.meta,summary{font-size:13px;color:var(--muted)}
b{font-weight:600}button,select{font:inherit;font-size:13px;cursor:pointer;color:#dce6eb;border:1px solid #334149;border-radius:5px;background:#192227;padding:5px 12px}
button[aria-pressed=true],button:hover,select:hover{border-color:#4c917c;background:#183832;color:var(--accent)}
select{padding-right:7px}button:focus-visible,select:focus-visible,canvas:focus-visible,.view:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
button:disabled{cursor:default;opacity:.5}button[hidden],[hidden]{display:none!important}
nav{gap:7px;margin:16px 0 14px}nav button span{color:#88a0ad;font-size:12px;margin-right:7px}nav button[aria-pressed=true] span{color:var(--accent)}
.row{justify-content:space-between}.heading{gap:10px}.kicker{font-size:12px;letter-spacing:.03em;color:var(--accent);border:1px solid #365247;padding:2px 8px;border-radius:4px}
#observation{font-size:15px;line-height:1.7;color:#d3dfe4;margin:6px 0 14px;max-width:100ch}
.tools{background:#182126;border:1px solid var(--rule);padding:9px 12px;border-radius:7px 7px 0 0;gap:9px 20px}
.tools label,.buttons{display:flex;align-items:center;gap:7px;white-space:nowrap}
.buttons button{padding:3px 9px}.tools label,.tools .label{font-size:13px;color:#c0cdd2}
#coords{color:var(--accent);font:13px Consolas,monospace;white-space:nowrap}
.grow{flex:1}.shots{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1px;background:var(--rule);border:1px solid var(--rule);border-top:none;border-radius:0 0 7px 7px;overflow:hidden}
.shot{background:#141a1e;min-width:0;--color:#b1c4ff}.shot:nth-child(2){--color:var(--amber)}.shot:nth-child(3){--color:var(--accent)}
.shot h3{display:flex;gap:8px;align-items:center;padding:8px 12px;font-size:13px}.shot h3:before{content:"";width:7px;height:7px;background:var(--color);border-radius:50%}
.shot h3 span,.badge{font:12px Consolas,monospace;color:var(--color);font-weight:400}
.view,.magnify{position:relative;cursor:crosshair;background:#080b0d;overflow:hidden;touch-action:manipulation}
.view img{display:block;width:100%;height:auto;pointer-events:none}.pin,.cross{position:absolute;transform:translate(-50%,-50%);border:1px solid white;box-shadow:0 0 0 1px #0008;pointer-events:none}
.pin{width:15px;height:15px;border-radius:100%}.pin:before,.pin:after{position:absolute;content:"";display:block;background:#fffd;top:50%;left:50%;transform:translate(-50%,-50%);width:1px;height:23px;box-shadow:0 0 1px #000}
.pin:after{height:1px;width:23px}.cross{left:50%;top:50%;width:7px;height:7px;opacity:.75}
.magnify{border-top:1px solid #38474e}.magnify canvas{width:100%;height:clamp(118px,11vw,176px);display:block}
.zoomtag{position:absolute;bottom:7px;left:8px;font:12px Consolas,monospace;padding:2px 6px;background:#0b1116c9;color:white;pointer-events:none}
#loading{font-size:12px;color:var(--amber)}.help{font-size:12px;margin-top:8px;color:var(--muted);display:flex;flex-wrap:wrap;gap:6px;justify-content:space-between}
#limitation{color:#f2d2a1}#error{padding:12px;color:#ffac98;background:#421f20}
.chapter{margin:25px 0 11px}.diagnostics{display:grid;grid-template-columns:1fr 1.5fr;gap:15px}
.stats,.maps,.sheet{background:var(--panel);border:1px solid var(--rule);border-radius:7px;min-width:0;padding:15px}
.stats{display:flex;flex-direction:column;justify-content:center}.stats dt{font-size:12px}.stats strong{font-size:clamp(20px,2vw,30px);color:var(--accent);font-weight:600}
.amounts{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:10px 0 12px}
#range{height:7px;border-radius:5px;background:linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725);position:relative;margin:9px 3px 4px}
#range i{position:absolute;top:-4px;width:2px;height:15px;transform:translateX(-1px);background:white;box-shadow:0 0 1px 1px #0007}
.legend{justify-content:space-between;font-size:12px;color:var(--muted)}
dl.rows>div{display:flex;justify-content:space-between;gap:14px;align-items:baseline;padding:6px 0;border-bottom:1px solid var(--rule)}
dl.rows>div:last-child{border-bottom:none}dd{text-align:right;overflow-wrap:anywhere}.amounts dd{text-align:left}
.stats p,.sheet p{font-size:12px;color:var(--muted);line-height:1.7;margin-top:7px}.maps{display:grid;grid-template-columns:1fr 1fr;gap:14px;align-content:center}
.maps img,.sheet img{display:block;width:100%;height:auto;border-radius:4px}.maps figcaption,.sheet figcaption{margin-top:7px;line-height:1.55}
.audit{display:grid;grid-template-columns:1fr 1fr 1fr;gap:15px}.sheet h3{margin-bottom:6px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;margin-top:9px}
th,td{border-bottom:1px solid var(--rule);text-align:left;padding:6px 10px;font-size:13px;white-space:nowrap}th{color:var(--muted);font-weight:500}
#review-note{color:#dce6e9;font-size:14px}.chosen{color:var(--accent)}
#context{max-height:245px;object-fit:contain;background:#090f12}
#context-id{font-family:Consolas,monospace;font-size:12px;overflow-wrap:anywhere}
#alerts{margin-top:12px;color:#f7c985;overflow-wrap:anywhere}#alerts p{margin:5px 0}
footer{margin-top:24px;padding-top:15px;border-top:1px solid var(--rule);font-size:12px;line-height:1.8}footer code{color:#94a8af;overflow-wrap:anywhere}
@media(max-width:1020px){.diagnostics{grid-template-columns:1fr}.stats{display:grid;grid-template-columns:1fr 1fr;column-gap:22px}.stats .reading{grid-row:span 2}.audit{grid-template-columns:1fr 1fr}.audit figure{grid-column:span 2}.tools .grow{display:none}.meta{font-size:12px}}
@media(max-width:700px){main{width:94%}header{padding:10px 0;gap:3px}.brand{font-size:20px}.brand span{font-size:13px}.row{gap:3px}nav{margin:11px 0;gap:5px}nav button{padding:4px 7px}.tools{padding:8px 10px;gap:7px 12px}.tools .label{font-size:12px}.shots{grid-template-columns:1fr}.shot{display:grid;grid-template-columns:55% 45%;align-items:stretch}.shot h3{grid-column:span 2}.magnify{border-top:none;border-left:1px solid #374248}.magnify canvas{position:absolute;inset:0;height:100%}.audit,.stats{display:block}.sheet+.sheet{margin-top:10px}.heading{display:flex;align-items:center}.maps{padding:9px;gap:8px}.maps figcaption{font-size:12px}#observation{font-size:14px}.diagnostics{gap:10px}.chapter{margin-top:17px}.help{gap:4px}.pin{width:12px;height:12px}#coords{font-size:12px}}
"""

BODY = """
<main>
<header>
  <div class="brand">
    <svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="16" r="13.5"/>
    <path d="M8 5l8 14M4 22h15M9 28l7-13M24 27l-8-14M28 10H13M23 4l-7 13"/></svg>
    NightBurst <span>实拍 RAW 对照</span>
  </div>
  <span class="meta" id="summary"></span>
</header>
<nav id="tabs" aria-label="实拍场景"></nav>
<div class="row">
  <div class="row heading"><h1 id="title"></h1><span class="kicker" id="category"></span></div>
  <span class="meta" id="camera"></span>
</div>
<p id="observation"></p>
<div id="error" role="alert" hidden></div>
<div class="tools">
  <label>右图方法<select id="method" aria-label="右图方法"></select></label>
  <div class="buttons" id="presets">
    <span class="label">观察点</span>
    <button data-point="detail">细节</button><button data-point="shadow">对照区</button>
    <button id="probe" data-point="posthoc" hidden></button>
  </div>
  <span id="coords"></span>
  <span class="grow"></span><span id="loading" role="status"></span>
  <div class="buttons" id="zooms">
    <span class="label">局部倍率</span>
    <button data-zoom="1">1:1</button><button data-zoom="2">2×</button><button data-zoom="4">4×</button>
  </div>
  <button id="reset">重置</button>
</div>
<div id="shots" class="shots" aria-label="同坐标图像对照"></div>
<template id="shot">
  <figure class="shot">
    <h3><b></b><span></span></h3>
    <div class="view" tabindex="0" role="img"><img alt=""><span class="pin"></span></div>
    <div class="magnify">
      <canvas tabindex="0" role="img"></canvas><span class="cross"></span><span class="zoomtag"></span>
    </div>
  </figure>
</template>
<div class="help"><span>点击任一图同步取样，方向键微调。局部 1:1 对应一个原图像素占一个 CSS 像素。</span><span id="roi-label"></span></div>
<div class="chapter row"><h2><span>01</span>E7 融合诊断</h2><small>下方数据固定使用 E7，不随右图切换</small></div>
<div class="diagnostics">
  <div class="stats">
    <div class="reading">
      <h3>有效帧数分布 · 有效参考区域</h3>
      <dl class="amounts">
        <div><dt>第 10 百分位</dt><dd><strong id="p10"></strong></dd></div>
        <div><dt>中位数</dt><dd><strong id="p50"></strong></dd></div>
        <div><dt>第 90 百分位</dt><dd><strong id="p90"></strong></dd></div>
      </dl>
      <div id="range"><i></i><i></i><i></i></div>
      <div class="legend"><span>0 帧</span><span id="max-frames"></span></div>
    </div>
    <dl class="rows" id="diagnostic"></dl>
    <p id="proxy-note"></p>
  </div>
  <div class="maps">
    <figure><img id="neff" alt="E7 有效帧数热图"><figcaption>有效帧数 · 紫色低，黄色高。帧数反映权重集中程度，不能直接换算降噪倍数。</figcaption></figure>
    <figure><img id="fallback" alt="E7 仅参考帧回退掩码"><figcaption>回退掩码 · 白色代表参考有效且所有辅助帧均未贡献。极小的非零权重仍算有贡献。</figcaption></figure>
  </div>
</div>
<div class="chapter row"><h2><span>02</span>拍摄与处理记录</h2><small>原始输入与显示窗口使用同一坐标约定</small></div>
<div class="audit">
  <figure class="sheet">
    <img alt="输入画面及固定观察窗口" id="context">
    <figcaption>缩略图仅用于定位，框线标出对照窗口。请以上方统一显色的对照图判断画质。<br><span id="context-id"></span></figcaption>
  </figure>
  <section class="sheet"><h3>输入与预处理</h3><dl class="rows" id="source"></dl><p id="origin"></p></section>
  <section class="sheet"><h3>本机耗时与峰值工作集</h3><dl class="rows" id="performance"></dl><p>仅列本次处理记录。总耗时包含输入读取，浏览器切换展示预先保存的图像。</p></section>
</div>
<div id="alerts" aria-live="polite"></div>
<div class="chapter"><h2><span>03</span>局限与判读</h2></div>
<p id="limitation"></p><p id="probe-note" class="muted" hidden></p>
<p class="muted">同一窗口内各方法共享参考时刻和显色设置。实拍缺少干净真值，局部观察与统计不能代替有真值的受控实验。场景间的亮度、快门和可用帧数可能不同。</p>
<section id="review" hidden>
  <div class="chapter row"><h2><span>04</span>匿名观察记录</h2><small>一次 AI 观察 · 无独立人工评分</small></div>
  <div class="sheet">
    <p id="review-note"></p>
    <p>按原始随机编号查看两处原尺寸裁块后记录，再揭晓算法。3 表示问题轻微或细节清楚，1 表示问题明显或细节模糊。高分不代表有真值验证。分数只供同组比较。</p>
    <div class="scroll"><table><thead><tr><th>编号</th><th>方法</th><th>残影</th><th>噪点</th><th>细节</th><th>色斑</th></tr></thead><tbody id="review-rows"></tbody></table></div>
  </div>
</section>
<footer>
  <p>影像来自 <a href="https://www.hdrplusdata.org/dataset.html" target="_blank" rel="noopener noreferrer">Google HDR+ Burst Photography Dataset</a>，Hasinoff 等人，2016 年。
  <a href="https://research.google/pubs/burst-photography-for-high-dynamic-range-and-low-light-imaging-on-mobile-cameras/" target="_blank" rel="noopener noreferrer">原始论文</a> ·
  <a id="license" href="LICENSE_LINK" target="_blank" rel="noopener noreferrer">CC BY-SA 许可</a>。</p>
  <p>本页影像由原始 DNG 经裁剪、配准、融合或单帧处理、统一显色及诊断标注生成。改编影像按上述相同许可提供。各组原始连拍编号见定位图下方。</p>
  <p>算法源码 SHA-256　<code id="sha"></code></p>
</footer>
<noscript>请启用 JavaScript 查看离线对照图。</noscript>
</main>
"""

SCRIPT = r"""
(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const manifest = JSON.parse($("index").textContent);
  const {scenes, methods} = manifest;
  const fmt = (v, digits=2) => Number.isFinite(v) ? v.toFixed(digits) : "待测";
  const pct = v => Number.isFinite(v) ? (100*v).toFixed(3) + "%" : "待测";
  const ms = v => Number.isFinite(v) ? (1000*v).toFixed(1) + " ms" : "待测";
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const text = (id, value) => { $(id).textContent = value; };
  const mark = (btn, yes) => btn.setAttribute("aria-pressed", String(yes));
  const buttons = [...document.querySelectorAll("[data-point]")];
  const zooms = [...document.querySelectorAll("[data-zoom]")];
  const shots = [];
  let current, sceneIndex, x, y, zoom = 1;
  function fill(id, rows) {
    const panel = $(id);
    panel.replaceChildren();
    for (const [label, value] of rows) {
      const row = document.createElement("div");
      const key = document.createElement("dt"), val = document.createElement("dd");
      key.textContent = label;
      val.textContent = value ?? "待测";
      row.append(key, val);
      panel.append(row);
    }
  }
  function details(s) {
    const [left, top, w, h] = s.roi;
    const exposure = Number.isFinite(s.exposure_s) ? fmt(s.exposure_s*1000,2)+" ms" : "待测";
    text("summary", scenes.length+" 组实拍　/　同窗对照　/　τ = "+manifest.tau);
    text("title", s.title);
    text("category", s.category);
    $("category").hidden = !s.category;
    text("camera", [s.model, "ISO "+s.iso, exposure, s.frames+" 帧", "参考 #"+s.ref].join("　·　"));
    text("observation", s.observation || "本组观察待记录。");
    text("limitation", s.limitation || "本组局限待记录。");
    text("roi-label", "观察窗口 "+w+" × "+h+"　·　起点 ("+left+", "+top+")");
    text("context-id", s.id);
    const probe=manifest.diagnostics?.[s.id];
    $("probe").hidden=$("probe-note").hidden=!probe;
    if (probe) {
      text("probe", probe.name);
      text("probe-note", "事后排查点 ("+probe.point.join(", ")+")　·　"+(probe.invalid ?
        "同一传感器坐标有 "+probe.saturated_at_same_xy+" / "+probe.frames+" 帧饱和，参考帧无效，全部权重置零。未对齐的同址计数不能当作同一场景点的真值。" :
        "鞋面附近区域有效帧数中位数为 "+fmt(probe.box_median)+"，固定路面统计框为 "+fmt(probe.flat_median)+"。该点用于解释失败，未参与预设窗口评分。"));
    }
    const review=manifest.reviews?.[s.id];
    $("review").hidden=!review;
    $("review-rows").replaceChildren();
    if (review) {
      text("review-note", review.note);
      for (const [label,method,...scores] of review.rows) {
        const tr=document.createElement("tr");
        if (method==="E7") tr.className="chosen";
        for (const value of [label,method+" "+methods[method],...scores]) {
          const td=document.createElement("td");
          td.textContent=value;
          tr.append(td);
        }
        $("review-rows").append(tr);
      }
    }
    const values = s.neff || [];
    ["p10","p50","p90"].forEach((id,i) => {
      text(id,fmt(values[i]));
      const marker = $("range").children[i];
      marker.hidden = !Number.isFinite(values[i]);
      marker.style.left = (100*clamp(values[i]/s.frames,0,1))+"%";
    });
    text("max-frames", s.frames+" 帧");
    const data = [["仅参考帧回退率", pct(s.fallback_rate)], ["参考无效占比", pct(s.invalid_rate)]];
    const hasFlat = Number.isFinite(s.flat_ratio);
    if (hasFlat) data.push(["同色邻差 MAD 比值 · E7 / E0", fmt(s.flat_ratio,3)]);
    fill("diagnostic", data);
    text("proxy-note", hasFlat
      ? "固定平坦窗口中的线性 RAW 同色邻差同时受纹理、模糊与噪声影响。比值降低只说明局部波动减小。"
      : "本组未提供平坦窗口的同色邻差统计。");
    fill("source", [
      ["相机", s.model], ["感光度", "ISO "+s.iso], ["曝光时间", exposure],
      ["入选 / 排除", s.frames+" / "+(s.excluded || []).length+" 帧"],
      ["参考帧序号", "#"+s.ref+"（从 0 起）"], ["解码器", s.decoder],
      ["镜头阴影表", s.shading ? "已应用" : "未应用"],
      ["各方法统一显示增益", Number.isFinite(s.display_gain) ? "×"+s.display_gain : "未记录"]
    ]);
    text("origin", "窗口起点相对于有效区，取样坐标相对于窗口左上角。");
    const t = s.timings || {};
    fill("performance", [
      ["读取与解码", ms(t.decode_s ?? t.decode_or_simulation_s)], ["校准", ms(t.calibration_s)],
      ["局部配准", ms(t.local_s)], ["融合", ms(t.fusion_E7_s)], ["显色", ms(t.isp_s)],
      ["含输入总耗时", ms(t.total_with_input_s)], ["进程峰值", Number.isFinite(s.peak_mib) ? fmt(s.peak_mib,1)+" MiB" : "待测"]
    ]);
    $("alerts").replaceChildren();
    for (const note of [...(s.excluded || []).map(v=>"排除 "+v.file+" · "+v.reason), ...(s.warnings || [])]) {
      const p = document.createElement("p");
      p.textContent = note;
      $("alerts").append(p);
    }
  }
  function point(name) {
    const p = name === "posthoc" ? manifest.diagnostics?.[current.id]?.point : current.points?.[name];
    if (!p || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) return null;
    const [, , w, h] = current.roi;
    return p[0]>=0 && p[0]<w && p[1]>=0 && p[1]<h ? p : null;
  }
  function repaint() {
    if (!current) return;
    const [, , w, h] = current.roi;
    text("coords","X "+x+"  ·  Y "+y);
    for (const b of buttons) {
      const p = point(b.dataset.point);
      b.disabled = !p;
      mark(b,!!p && p[0]===x && p[1]===y);
    }
    for (const b of zooms) mark(b,Number(b.dataset.zoom)===zoom);
    for (const shot of shots) {
      const {img,canvas,pin} = shot;
      pin.style.left = (100*(x+0.5)/w)+"%";
      pin.style.top = (100*(y+0.5)/h)+"%";
      shot.label.textContent = zoom===1 ? "1:1" : zoom+"×";
      const cw = canvas.clientWidth, ch = canvas.clientHeight;
      if (cw<1 || ch<1) continue;
      if (canvas.width!==cw) canvas.width=cw;
      if (canvas.height!==ch) canvas.height=ch;
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0,0,cw,ch);
      if (!img.complete || img.naturalWidth!==w || img.naturalHeight!==h) continue;
      shot.left=Math.round(cw/2-(x+.5)*zoom);
      shot.top=Math.round(ch/2-(y+.5)*zoom);
      ctx.imageSmoothingEnabled=false;
      ctx.drawImage(img,shot.left,shot.top,w*zoom,h*zoom);
    }
    if (shots.every(s=>s.img.complete && s.img.naturalWidth===w)) text("loading","");
  }
  function select(xx,yy) {
    x=clamp(Math.floor(xx),0,current.roi[2]-1);
    y=clamp(Math.floor(yy),0,current.roi[3]-1);
    repaint();
  }
  function pick(event,shot,isCrop) {
    const box=event.currentTarget.getBoundingClientRect();
    const [, , w, h] = current.roi;
    const u=(event.clientX-box.left)/box.width, v=(event.clientY-box.top)/box.height;
    const xx=isCrop ? (u*shot.canvas.width-shot.left)/zoom : u*w;
    const yy=isCrop ? (v*shot.canvas.height-shot.top)/zoom : v*h;
    if (xx>=0 && xx<w && yy>=0 && yy<h) select(xx,yy);
  }
  function step(event) {
    const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[event.key];
    if (!delta) return;
    event.preventDefault();
    select(x+delta[0],y+delta[1]);
  }

  function assign(img,key) {
    const source=$("photo-"+sceneIndex+"-"+key);
    img.src=source.textContent;
  }
  function render(shot,code) {
    const caption = methods[code];
    shot.root.querySelector("h3 b").textContent=caption;
    shot.root.querySelector("h3 span").textContent=code;
    shot.view.setAttribute("aria-label",caption+"全图，点击取样");
    shot.canvas.setAttribute("aria-label",caption+"局部裁剪，点击取样");
    shot.view.style.aspectRatio=current.roi[2]+" / "+current.roi[3];
    text("loading","读取图像");
    assign(shot.img,code);
  }
  function changeScene(index) {
    sceneIndex=index;
    current=scenes[index];
    [...$("tabs").children].forEach((b,i)=>mark(b,index===i));
    $("error").hidden=true;
    details(current);
    for (const k of ["neff","fallback","context"]) assign($(k),k);
    render(shots[0],"E0");
    render(shots[1],"E2");
    render(shots[2],$("method").value);
    select(...(point("detail") || point("shadow") || [current.roi[2]/2,current.roi[3]/2]));
  }
  function fail() {
    $("error").hidden=false;
    text("error","图像读取失败，请检查离线报告文件是否完整。");
    text("loading","");
  }
  function init() {
    text("sha",manifest.source_sha256);
    for (const [code,title] of Object.entries(methods)) $("method").add(new Option(code+"　"+title,code));
    $("method").value="E7";
    scenes.forEach((scene,i)=>{
      const button=document.createElement("button"), num=document.createElement("span");
      num.textContent=String(i+1).padStart(2,"0");
      button.append(num,document.createTextNode(scene.title));
      button.addEventListener("click",()=>changeScene(i));
      $("tabs").append(button);
    });
    for (const key of ["context","neff","fallback"]) $(key).onerror=fail;
    const observer=new ResizeObserver(repaint);
    for (let i=0;i<3;i++) {
      const root=$("shot").content.firstElementChild.cloneNode(true);
      const shot={root, img:root.querySelector("img"), canvas:root.querySelector("canvas"),
                  view:root.querySelector(".view"), pin:root.querySelector(".pin"),
                  label:root.querySelector(".zoomtag"),left:0,top:0};
      shot.view.onclick=e=>pick(e,shot,false);
      shot.canvas.onclick=e=>pick(e,shot,true);
      shot.view.onkeydown=shot.canvas.onkeydown=step;
      shot.img.onload=repaint;
      shot.img.onerror=fail;
      shots.push(shot);
      $("shots").append(root);
      observer.observe(shot.canvas);
    }
    $("method").onchange=()=>{render(shots[2],$("method").value);repaint();};
    $("reset").onclick=()=>{zoom=1;$("method").value="E7";changeScene(sceneIndex);};
    for (const b of buttons) b.onclick=()=>{const p=point(b.dataset.point); if (p) select(...p);};
    for (const b of zooms) b.onclick=()=>{zoom=Number(b.dataset.zoom);repaint();};
    changeScene(0);
  }
  init();
})();
"""


def _manifest(folder):
    obj = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    license_url = obj["license_url"]
    url = urlsplit(license_url)
    if url.scheme not in ("http", "https") or url.hostname not in ("creativecommons.org", "www.creativecommons.org"):
        raise ValueError("Expected a Creative Commons license URL")
    scenes, seen = [], set()
    for raw in obj["scenes"]:
        sid = raw["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sid) or sid in seen:
            raise ValueError(f"Invalid or duplicate scene id: {sid}")
        seen.add(sid)
        x, y, w, h = raw["roi"]
        if (any(type(n) is not int for n in (x, y, w, h)) or min(x, y) < 0 or min(w, h) < 1
                or not 0 <= raw["ref"] < raw["frames"]):
            raise ValueError(f"Invalid ROI or reference frame: {sid}")
        scenes.append({k: raw.get(k) for k in FIELDS})
    if not scenes:
        raise ValueError("Empty scene list")
    return {"scenes": scenes, "methods": METHODS, "source_sha256": obj["source_sha256"],
            "tau": obj["tau"], "reviews": obj.get("reviews", {}),
            "diagnostics": obj.get("diagnostics", {})}, license_url


def _asset(folder, sid, key, shape):
    path = (folder / sid / ASSETS[key]).resolve()
    if not path.is_relative_to(folder):
        raise ValueError(f"Asset outside report folder: {path}")
    expected = "JPEG" if key == "context" else "PNG"
    with Image.open(path) as image:
        if image.format != expected:
            raise ValueError(f"Expected {expected}: {path}")
        if key != "context" and image.size != shape:
            raise ValueError(f"Image and ROI dimensions disagree: {path}")
        image.verify()
    return path, expected.lower()


def build_report(folder: Path) -> Path:
    """Embed each saved PNG once. Replace a previous report only on success."""
    folder = Path(folder).resolve()
    obj, license_url = _manifest(folder)
    payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # The JSON index is a raw-text element. Guard against a closing script tag
    # inside a scene title or a camera string; all visible labels use textContent.
    payload = payload.replace("<", r"\u003c")
    path = folder / "report.html"
    pending = folder / ".report.html.part"
    try:
        with pending.open("w", encoding="utf-8", newline="\n") as output:
            output.write('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
                         '<meta name="viewport" content="width=device-width,initial-scale=1">'
                         '<title>NightBurst · 实拍 RAW 对照</title>'
                         '<link rel="icon" href="data:,"><style>' + STYLE + '</style></head><body>')
            output.write(BODY.replace("LICENSE_LINK", escape(license_url, quote=True)))
            output.write('<script id="index" type="application/json">' + payload + '</script>\n')
            for i, scene in enumerate(obj["scenes"]):
                shape = tuple(scene["roi"][2:])
                for key in ASSETS:
                    source, kind = _asset(folder, scene["id"], key, shape)
                    output.write(f'<script id="photo-{i}-{key}" type="application/octet-stream">'
                                 f'data:image/{kind};base64,')
                    with source.open("rb") as image:
                        # A multiple of 3 avoids base64 padding between chunks.
                        while part := image.read(192 * 1024):
                            output.write(base64.b64encode(part).decode("ascii"))
                    output.write("</script>\n")
            output.write("<script>" + SCRIPT + "</script></body></html>\n")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build NightBurst's offline real-burst comparison report")
    parser.add_argument("folder", type=Path)
    print(build_report(parser.parse_args().folder))
