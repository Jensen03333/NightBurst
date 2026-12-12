"use strict"
const $=id=>document.getElementById(id)
const D=JSON.parse($("evidence").textContent),B=D.bench,P=D.phone,A=D.analysis
const online=location.protocol!=="file:"
const fmt=(n,d=2)=>n==null?"—":Number(n).toFixed(d)
const pct=(n,d=2)=>n==null?"—":fmt(100*n,d)+"%"
const delta=r=>r==null?"未匹配":(r>=1?"+":"−")+pct(Math.abs(r-1))
const milli=x=>fmt(x*1000,4)
const labels={E0:"单帧",E8G:"E8.2",FLOW:"仅配准",CUBIC:"仅插值",E8H:"E8.3",R2:"R2",truth:"真值"}
const titles={sample:"单次成片",mean:"平均成片",bias:"绝对偏差",sigma:"噪声波动",epe:"位移误差",delta:"成片差异",flow:"位移变化",neff:"有效帧数",fallback:"回退位置"}
const landmarks={motion:"遮挡区",contour:"运动边缘",dark:"移动暗部",wall:"暗墙",sign:"招牌",detail:"细节",shadow:"阴影"}
const tabs=[["sim","合成检验"],["phone","手机实拍"],["fit","配准与速度"]]
const methods=["R2","E8G","E8H"]
const colors={R2:"#a65523",E8G:"#3859a0",E8H:"#007263",truth:"#39454c"}
const html=(id,s)=>{$(id).innerHTML=s}
const text=(id,s)=>{$(id).textContent=s}
const block=(t,body)=>`<section class="block"><h2>${t}</h2>${body}</section>`
const table=(heads,rows)=>`<div class="scroll"><table><thead><tr>${heads.map(h=>`<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`
const metric=(t,n,b)=>`<div class="measure"><small>${t}</small><strong>${n}</strong><em>${b}</em></div>`
let page="sim",scene=1,mob=0,setting=2,view="sample",base="E8G",zoom=1,point="contour",picked=null,version=0
const phone=()=>page==="phone"
const current=()=>phone()?P.scenes[mob]:B.scenes[scene]
const trial=()=>A.scenes[scene].inspections[setting]
const matched=()=>!phone()&&trial().tau!==1
const probes=()=>phone()?current().probes:trial().probes
const site=()=>picked||Object.fromEntries(Object.entries(probes()).map(([k,r])=>[k,r[point]]))
const dims=()=>phone()?current().roi.slice(2):B.config.size
const direct=()=>D.matching.scenes[scene]
function choices(id,pairs,selected,action){
 const el=$(id)
 el.replaceChildren()
 for(const [k,label] of pairs){
  const b=document.createElement("button")
  b.textContent=label;b.setAttribute("aria-pressed",String(k===selected))
  b.onclick=()=>{action(k);if(document.activeElement===document.body)$(id).querySelector('[aria-pressed="true"]')?.focus({preventScroll:true})}
  el.append(b)
 }
}
function reset(){
 setting=2;view="sample";base="E8G";zoom=1
 point=phone()?(current().points.posthoc?"posthoc":"detail"):"contour"
 update()
}
function update(keep=false){
 version++
 if(!keep)picked=null
 choices("nav",tabs,page,k=>{page=k;reset()})
 $("lab").hidden=page==="fit";$("training").hidden=page!=="fit"
 if(page==="fit"){diagnostics();return}
 const s=current(),sim=!phone(),a=A.scenes[scene],score=D.decision
 $("frames").hidden=!sim;$("tauLabel").hidden=true
 if(sim){
  const d=score.scenes[scene],tests=d.tests
  const failure={
   edge_sigma_vs_e8g_max:`边缘噪声变化 ${delta(tests.edge_sigma_vs_e8g_max.value)}，目标为至少降低 1%`,
   static_epe_growth_max_px:`静态误差增加 ${fmt(tests.static_epe_growth_max_px.value,3)} px，超过 0.10 px`,
   matched_edge_bias_ratio_max:`同噪声边缘偏差变化 ${delta(tests.matched_edge_bias_ratio_max.value)}，目标为至少降低 3%`
  }
  const failed=Object.keys(tests).filter(k=>!tests[k].passed).map(k=>failure[k]||gates[k]+"未达标")
  text("title","斜向运动与亚像素配准")
  text("intro",`${s.title} · ${s.role==="development"?"开发复核":"独立测试"}，${d.successes} / 14 项通过。${d.passed?"本景所有指标均达标。":failed.join("。")+"。"}`)
  html("status",`<span class="flag">独立验收　${score.successful} / ${score.holdouts} 通过</span>`)
  choices("scenes",[1,2,0].map(i=>[i,B.scenes[i].title+(i===0?" · 开发":"")]),scene,k=>{scene=k;reset()})
  choices("frames",a.inspections.map((v,i)=>[i,v.tau===1?v.count+" 帧":"同噪声 · 8 帧"]),setting,k=>{
   setting=k;if(matched()&&!["R2","E8G","truth"].includes(base))base="R2"
   if(view==="epe"&&setting!==2)view="sample"
   update()
  })
 }else{
  text("title","手机实拍与投影差异")
  text("intro",`${P.frames-P.scenes.length} 个辅助帧中有 ${P.layered_frames} 个启用双平移。位移相同时，成片变化只来自重新插值及其对融合权重的影响。`)
  html("status",`<span class="flag other">${P.scenes.length} 组 · ${P.frames} 帧</span>`)
  html("scenes",`<select id="capture" aria-label="实拍场景">${P.scenes.map((r,i)=>`<option value="${i}" ${i===mob?"selected":""}>${String(i+1).padStart(2,"0")}　${r.title} · ${r.frames} 帧</option>`).join("")}</select>`)
  $("capture").onchange=e=>{mob=+e.target.value;reset()}
 }
 const views=sim?["sample","mean","bias","sigma",...(setting===2?["epe"]:[])]:["sample","delta","flow","neff","fallback"]
 choices("views",views.map(k=>[k,titles[k]]),view,k=>{view=k;if(k==="epe"||base==="truth"&&k!=="sample")base="E8G";update(true)})
 choices("zoom",[1,2,4,8].map(n=>[n,`${n}×`]),zoom,k=>{zoom=k;update(true)})
 const bases=sim&&view!=="epe"?["E8G",...(matched()?[]:["FLOW","CUBIC"]),"R2",...(matched()?[]:["E0"]),...(view==="sample"?["truth"]:[])]:["E8G"]
 choices("base",bases.map(m=>[m,labels[m]]),base,k=>{base=k;update(true)})
 const points=sim?["motion","contour","dark","wall","sign"]:Object.keys(s.points)
 choices("points",points.map(k=>[k,k==="posthoc"?(mob===0?"鞋面彩点":"饱和高光"):landmarks[k]||k]),picked?"":point,k=>{point=k;update()})
 text("captionA",sim?(base==="truth"?"干净参考":matched()?`τ ${trial().widths[base]}`:view==="sample"?`种子 ${s.seed}`:"12 组观测"):"768 × 512")
 text("captionB",`E8.3 · ${titles[view]}`)
 const notes={epe:"0 至 12 px · 灰色未计入",flow:"最大变化 · 0 至 1 px",delta:"RGB 绝对差 × 8",neff:`上限 ${s.frames} 帧`,fallback:"白色表示回退",bias:"暗 → 亮　0 至 0.025",sigma:"暗 → 亮　0 至 0.015"}
 $("aboutB").className=["epe","sigma","bias"].includes(view)?"scale":""
 text("aboutB",notes[view]||(sim?`${trial().count} 帧 · τ ${trial().widths.E8H}`:`${s.frames} 帧 · 参考 #${s.ref}`))
 for(const [id,m] of [["left",base],["right","E8H"]]){
  const img=$(id).querySelector("img")
  const file=sim?`analysis/${s.name}/`+(m==="truth"?"truth.png":view==="epe"?`${m}-epe.png`:`${trial().indices[m]}-${view}.png`):
   `phone/${s.id}/${id==="right"&&view!=="sample"?view:m}.png`
  img.src=file;img.alt=`${s.title} ${labels[m]} ${titles[!sim&&id==="left"?"sample":view]}`
  $(id).style.aspectRatio=dims().join(" / ");$(id).disabled=!online
 }
 inspect();if(sim)synthetic();else real()
}
function inspect(){
 const group=site(),p=group.E8H,ref=phone()?current().ref:B.config.ref,[w,h]=dims()
 const k=group[base]?base:"E8G",q=group[k]
 const [x,y]=p.point,ox=(x+.5)/w,oy=(y+.5)/h
 const offset=v=>Math.min(zoom-1,Math.max(0,v*zoom-.5))
 for(const id of ["left","right"]){
  const img=$(id).querySelector("img"),marker=$(id).querySelector("i")
  const dx=offset(ox),dy=offset(oy)
  $(id).dataset.dx=dx;$(id).dataset.dy=dy
  img.style.transform=`translate(${-100*dx}%,${-100*dy}%) scale(${zoom})`
  marker.style.left=`${100*(ox*zoom-dx)}%`;marker.style.top=`${100*(oy*zoom-dy)}%`
 }
 text("notice",online?"点选任一图像查看逐帧贡献":"离线报告 · 选择预设观察点")
 const note=p.invalid?"参考无效":p.fallback?"回退到参考帧":`E8.3 有效帧数 ${fmt(p.neff)}　·　参考权重 ${pct(p.ref_weight)}`
 const pair=[q,p],names=[labels[k],"E8.3"]
 const rows=p.values.map((_,i)=>[`${i===ref?"参考 ":""}#${i}`,...pair.flatMap(v=>[
  v.flow[i].map(z=>fmt(z,2)).join(", "),v.valid[i]?fmt(v.values[i],5):"无效",fmt(v.variance[i]*1e6,2),
  fmt(v.consistency[i],2),fmt(v.z[i],2),pct(v.weights[i])
 ])])
 const cols=["帧号",...names.flatMap(n=>[n+" 位移","读数","方差 × 10⁶","置信度","残差 z",n+" 权重"])]
 html("inspector",`<div class="label"><h2>逐帧贡献　<span class="tag">(${x}, ${y}) · ${p.channel}</span></h2><b class="teal">${note}</b></div><p>${phone()?current().title:`首组观测，种子 ${current().seed}`}。该位置的线性输出为 ${names[0]}　${fmt(q.output,5)}，E8.3　${fmt(p.output,5)}。</p>
 <p class="factor">位移是 Bayer 单元中心从参考帧到源帧的 (dx, dy)，单位为 RAW 像素。两组读数、传播方差和权重按各自投影计算。${group[base]?"":"左图没有多帧权重，表格仍以 E8.2 为对照。"}${!phone()&&trial().count<8?"未选入的帧权重和残差列为零。":""}${view==="epe"?"误差图在各色实际采样位置计算后，按全部可见帧与重复求平均。":""}</p>`+table(cols,rows))
 $("inspector").querySelectorAll("tbody tr").forEach((row,i)=>{
  if(i===ref)row.className="ref"
  pair.forEach((v,j)=>{const td=row.children[6*(j+1)];td.className="w";td.style.setProperty("--pct",pct(v.weights[i]))})
 })
}
async function pick(e){
 if(!online)return
 const el=e.currentTarget,box=el.getBoundingClientRect(),[w,h]=dims(),s=current()
 const coord=(q,offset,size)=>Math.min(size-1,Math.max(0,Math.floor((q+Number(offset))*size/zoom)))
 const x=coord((e.clientX-box.left)/box.width,el.dataset.dx,w),y=coord((e.clientY-box.top)/box.height,el.dataset.dy,h)
 const params=new URLSearchParams({x,y,scene:s.name||s.id,count:phone()?s.frames:trial().count,tau:phone()?1:trial().tau})
 const id=++version
 text("notice",`复算中　(${x}, ${y})`)
 try{
  const res=await fetch("/pixel?"+params)
  if(!res.ok)throw Error()
  const data=await res.json()
  if(id===version){picked=data;update(true)}
 }catch{if(id===version)text("notice","复算失败，已保留原取样点。请检查本机服务。")}
}
$("left").onclick=pick;$("right").onclick=pick;$("reset").onclick=reset
function plot(lines,xlabel,ylabel,places,direct=[]){
 const pts=lines.flatMap(z=>z.pts).concat(direct.map(d=>d.pt))
 const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1])
 const min=Math.min(...xs),max=Math.max(...xs)
 const low=Math.min(...ys),high=Math.max(...ys)
 const bottom=low*(low<0?1.06:.92),top=high<=0?0:high*1.04
 const log=direct.length>0&&bottom>0,scale=y=>log?Math.log(y):y
 const X=x=>57+(x-min)/Math.max(max-min,1e-10)*414,Y=y=>207-(scale(y)-scale(bottom))/Math.max(1e-10,scale(top)-scale(bottom))*161
 let svg=`<svg aria-label="${xlabel}与${ylabel}" role="img" class="plot" viewBox="0 0 500 255"><text x="7" y="17" fill="#576d74">${ylabel}</text>`
 for(let i=0;i<=4;i++){
  const y=log?bottom*(top/bottom)**(i/4):bottom+(top-bottom)*i/4,x=min+(max-min)*i/4
  svg+=`<path d="M57 ${Y(y)} H471" stroke="#dbe3e3"/><text text-anchor="end" x="49" y="${Y(y)+4}" fill="#596d76">${fmt(y,places)}</text><text text-anchor="middle" x="${X(x)}" y="225" fill="#596d76">${fmt(x,direct.length?3:1)}</text>`
 }
 if(bottom<0&&top>=0)svg+=`<path d="M57 ${Y(0)} H471" stroke="#657984" stroke-dasharray="4 3"/>`
 for(const line of lines){
  const ps=line.pts.map(p=>`${X(p[0])},${Y(p[1])}`)
  svg+=`<polyline points="${ps.join(" ")}" fill="none" stroke-linejoin="round" stroke="${line.color}" stroke-width="2.3"/>`
  line.pts.forEach(([x,y,h])=>{svg+=`<circle cx="${X(x)}" cy="${Y(y)}" r="3.6" fill="${line.color}" stroke="white" stroke-width="1"><title>${line.label} · ${h} · ${fmt(y,5)}</title></circle>`})
 }
 for(const p of direct){
  const x=X(p.pt[0]),y=Y(p.pt[1])
  svg+=`<path d="M${x} 46 V207" stroke="${p.color}" stroke-dasharray="3,4" opacity=".5"/><path d="M${x} ${y-7}l7 7 -7 7 -7 -7z" stroke="${p.color}" stroke-width="2" fill="white"><title>直接复算 ${p.label} · ${fmt(p.pt[1],4)}</title></path>`
 }
 return svg+`<text x="471" y="250" text-anchor="end" fill="#576d74">${xlabel}</text></svg><div class="legend">${lines.map(l=>`<b style="color:${l.color}">${l.label}</b>`).join("")}${direct.length?"<span>◇ 直接复算</span>":""}</div>`
}


const gates={matched_edge_bias_ratio_max:"同噪声边缘偏差比",edge_sigma_ratio_max:"默认边缘噪声比",motion_bias_ratio_max:"运动区偏差比",edge_bias_ratio_max:"边缘偏差比",wall_sigma_ratio_max:"暗墙噪声比",dark_sigma_ratio_max:"移动暗部噪声比",edge_growth_max_px:"静态边宽增量 / px",contrast_ratio_min:"招牌对比度比",motion_neff_min:"运动区有效帧数",motion_ref_ge_95_rate_max:"运动区参考 ≥ 95% 占比",moving_epe_ratio_max:"移动轮廓位移误差比",static_epe_growth_max_px:"静态位移误差增量 / px",edge_sigma_vs_e8g_max:"相对 E8.2 的边缘噪声比",edge_bias_vs_e8g_max:"相对 E8.2 的边缘偏差比"}
function synthetic(){
 const s=current(),d=direct(),a=A.scenes[scene],v=D.decision.scenes[scene]
 const row=k=>matched()?d.methods[k].actual:s.curve[trial().indices[k]]
 const change=(m,k,label)=>metric(label+" · 对比 "+labels[m],delta(row("E8H")[k]/row(m)[k]),`${milli(row("E8H")[k])} / ${milli(row(m)[k])}　× 10⁻³`)
 const e=a.epe
 html("numbers",metric("运动轮廓位移误差 · 8 帧",delta(e.E8H.moving/e.E8G.moving),`${fmt(e.E8G.moving)} → ${fmt(e.E8H.moving)} px`)+
 change("E8G","edge_sigma","边缘噪声")+change("E8G","edge_mae","边缘偏差")+change("R2","edge_mae","边缘偏差"))
 const results=(matched()?methods:B.config.methods).map(k=>{
  const r=row(k)
  return [labels[k],fmt(r.tau,6),milli(r.wall_sigma),milli(r.edge_mae),milli(r.edge_sigma),milli(r.motion_mae),...(matched()?[]:[milli(r.dark_sigma),fmt(r.psnr_db),fmt(r.ssim_y,4)])]
 })
 const summary=table(["方法","τ","暗墙 σ","边缘偏差","边缘 σ","运动区偏差",...(matched()?[]:["暗部 σ","PSNR / dB","SSIM"])],results)
 const lines=methods.map(k=>({label:labels[k],color:colors[k],pts:d.methods[k].curve.map(p=>[p.wall_sigma*1000,p.edge_mae*1000,`τ ${p.tau}`])}))
 const hits=methods.filter(k=>d.methods[k].actual).map(k=>{const r=d.methods[k].actual;return {label:labels[k],color:colors[k],pt:[r.wall_sigma*1000,r.edge_mae*1000]}})
 const checks=Object.entries(v.tests).map(([k,i])=>[gates[k],fmt(i.value,4),(k.endsWith("_min")?"≥ ":"≤ ")+fmt(i.limit),`<b class="${i.passed?"good":"bad"}">${i.passed?"通过":"未通过"}</b>`])
 const rows=methods.map(k=>{
  const r=d.methods[k].actual
  return [labels[k],r?fmt(r.tau,6):"未匹配",r?milli(r.wall_sigma):"—",r?milli(r.edge_mae):"—"]
 })
 const pr=a.profile,curves=["truth",...methods].map(k=>{
  const Y=k==="truth"?pr.truth:pr.curves[trial().indices[k]]
  return {label:labels[k],color:colors[k],pts:pr.positions.map((x,j)=>[x,Y[j],`${pr.axis} = ${x}`])}
 })
 const err=curves.slice(1).map(l=>({...l,pts:l.pts.map(([x,y,z],j)=>[x,y-pr.truth[j],z])}))
 const se=a.matched_paired?.edge_mae?.ratio_se
 html("findings",block(matched()?"同噪声对照 · 直接复算":`当前设置 · ${trial().count} 帧，τ 1`,summary+
 `<p>偏差和 σ 的单位为线性 RAW 的 10⁻³。每个位置跨 12 次独立观测求均值和标准差，再在共同有效区域汇总。偏差是重复均值与真值之差的绝对值。${matched()?"当前比较使用各方法独立求得的 τ。":"E0 固定单帧。仅配准指双平移与双线性插值，仅插值指原运动场与混合三次插值，E8.3 合并两项。四路均使用 E8.2 的融合规则。"}</p>`)+
 `<div class="grid">`+block("同等暗墙噪声 · 固定 8 帧",plot(lines,"暗墙 σ × 10³","边缘偏差 × 10³ · 对数刻度",2,hits)+
 `<p>按 τ 递增连接实测点。以 R2 在 τ = 0.625 的噪声为目标，限定在首个下降段内二分重跑。匹配相对误差不超过 0.05%。</p>`+
 table(["方法","实测 τ","暗墙 σ × 10³","边缘偏差 × 10³"],rows)+
 `<p class="note">E8.3 相对 R2 的边缘偏差变化 <b>${delta(d.ratio)}</b>。固定匹配点后的配对比值标准误为 ${fmt(se,4)}，未计入搜索工作点的不确定性。</p>`)+
 block(`逐项验收 · ${v.successes} / 14 通过`,table(["项目","结果","门槛","结论"],checks)+
 `<p>首项使用直接匹配点，其余采用默认工作点。前十项对照 R2 或使用绝对门槛，末四项对照 E8.2。${s.role==="development"?"雨巷花伞用于开发，不参与独立验收。":"每个独立场景须分别通过所有条件。"}</p>`)+"</div>"+
 block("配准误差出现在哪里",spatial(a)+`<p>只统计有真值对应的非混合像素。运动轮廓取主体内侧，近处背景距主体不超过 6 个 RAW 像素。近处与远处是验收后增加的分组。上方选择「8 帧」和「位移误差」可查看两种运动场。</p>`)+
 `<div class="grid">`+block("当前设置 · 运动边缘剖面",plot(curves,pr.axis+" 坐标 / RAW 像素","成片亮度 Y",1)+
 `<p>固定点 (${s.points.contour.join(", ")})，沿干净参考的主梯度方向切过边缘。先在线性 RAW 上求 12 次均值，再统一显色。</p>`)+
 block("同一位置 · 亮度误差",plot(err,pr.axis+" 坐标 / RAW 像素","成片亮度 Y − 干净参考 Y",2)+
 "<p>正值偏亮，负值偏暗。可与绝对偏差图对照，检查边缘错位和过渡变宽。</p>")+"</div>")
}




function spatial(a){
 const before=a.spatial.E8G,after=a.spatial.E8H
 const rows=Object.entries({inner:"主体轮廓内侧",near:"近处背景",far:"远处背景"}).map(([key,label])=>{
  const x=before[key].error,y=after[key].error
  return [label,before[key].samples.toLocaleString("zh-CN"),fmt(x,4),fmt(y,4),`<b class="${y>x?"bad":"good"}">${fmt(y-x,4)}</b>`]
 })
 return table(["统计区域","对应点对","E8.2 / px","E8.3 / px","增量 / px"],rows)
}

function real(){
 const s=current(),a=s.metrics.E8G,b=s.metrics.E8H,l=D.peaks.scenes[mob]
 const regions={flat:"低纹理区",shoe:"鞋面",pants:"裤腿"}
 const summary=table(["画面","帧数","启用双平移","最大次峰比","E8.2 色点","E8.3 色点","差值","低纹理区色差波动"],P.scenes.map((r,i)=>[
  r.title,r.frames,r.layered_frames,pct(D.peaks.scenes[i].secondary_ratio.max),r.spots.E8G.spot_count,r.spots.E8H.spot_count,
  r.spots.E8H.spot_count-r.spots.E8G.spot_count,r.regions.flat?delta(r.regions.flat.chroma_e8h_over_e8g):"—"
 ]))
 html("numbers",metric("双平移 · 辅助帧",`${s.layered_frames} / ${s.frames-1}`,`最高次峰比 ${pct(l.secondary_ratio.max)}`)+
 metric("有效位置的多帧占比",pct(b.multi_rate,3),`E8.2　${pct(a.multi_rate,3)}`)+
 metric("参考权重达到 95% 的占比",pct(b.eligible_ref_ge_95_rate,3),`有辅助可用 · E8.2 ${pct(a.eligible_ref_ge_95_rate,3)}`)+
 metric("孤立色点检出数",b.spot_count.toLocaleString("zh-CN"),`E8.2　${a.spot_count.toLocaleString("zh-CN")}`))
 const boxes=Object.entries(s.regions).map(([k,r])=>[regions[k],r.box.join(", "),r.complete_cells,delta(r.chroma_e8h_over_e8g),fmt(r.neff.E8G,3),fmt(r.neff.E8H,3)])
 html("findings",(boxes.length?block("当前画面的固定观察区",table(["区域","左上与宽高","完整单元","色差波动变化","E8.2 有效帧","E8.3 有效帧"],boxes)+
 "<p>对比白平衡后色差邻差的中位绝对偏差。鞋面和裤腿来自已看过的画面，只用于定位。</p>"):"")+
 block("十组手机连拍",summary+`<p>共 ${P.spots.E8H.eligible_cells.toLocaleString("zh-CN")} 个合格的 Bayer 单元。孤立色点检出数从 ${P.spots.E8G.spot_count.toLocaleString("zh-CN")} 变为 ${P.spots.E8H.spot_count.toLocaleString("zh-CN")}。小光源和真实纹理也可能触发，缺少干净真值，无法断定画质改善。</p>`+
 "<p>位移变化图取每个 Bayer 单元所有辅助帧中最大的位移改变量，全部使用同一色阶。选择「成片差异」比较两张图的绝对差。</p>"))
}

function diagnostics(){
 const t=D.timing,q=D.peaks,stages={decode:"DNG 读取与解码",calibration:"标定",local:"配准与重采样",fusion:"时域融合",isp:"显色",png:"PNG 编码",total:"端到端"}
 text("title","配准误差与运行代价")
 text("intro","双平移能否启动取决于引导图的相关峰。按轮廓方向和背景距离拆分的结果仅用于事后排查。")
 html("status",'<span class="flag other">本机 CPU · 单线程</span>')
 const directions={horizontal:"近水平",vertical:"近垂直",diagonal:"斜向",other:"方向未定"}
 const rows=A.scenes.flatMap((a,i)=>Object.entries(a.orientations).map(([k,v])=>{
  const m=v.methods
  return [B.scenes[i].title,directions[k],v.pixels,milli(m.E8G.sigma),milli(m.FLOW.sigma),milli(m.CUBIC.sigma),milli(m.E8H.sigma),delta(m.E8H.sigma/m.E8G.sigma),delta(m.E8H.bias/m.E8G.bias)]
 }))
 const timing=Object.entries(stages).map(([k,label])=>[label,...["E8G","E8H"].map(m=>fmt(t.methods[m].median_ms[k],2)),delta(t.methods.E8H.median_ms[k]/t.methods.E8G.median_ms[k])])
 const peaks=q.scenes.map(r=>[r.title,r.auxiliary_frames,pct(r.secondary_ratio.p50),pct(r.secondary_ratio.max),r.layered_frames])
 const counts=A.scenes.map((a,i)=>[B.scenes[i].title,a.layered.flat().filter(Boolean).length+" / "+a.layered.length*7,fmt(a.epe.E8G.moving,3),fmt(a.epe.E8H.moving,3),fmt(a.epe.E8G.static,3),fmt(a.epe.E8H.static,3)])
 html("training",block("合成画面 · 平均位移误差",table(["合成画面","双平移帧","原运动轮廓","新运动轮廓","原静态背景","新静态背景"],counts)+
 "<p>单位为全分辨率 RAW 像素。参考帧、遮挡和混合覆盖的位置不计入端点误差。主体内部和静态背景使用相同的可见性规则，投影失败仍纳入。</p>")+
 block("边缘方向 · 8 帧固定门宽",table(["画面","轮廓切向","像素数","E8.2 σ","仅配准 σ","仅插值 σ","E8.3 σ","噪声变化","偏差变化"],rows)+
 "<p>在平滑主体轮廓上计算法线。一个分量超过另一个的两倍时，切线归入近水平或近垂直，其余有方向的像素归入斜向。σ 单位为线性 RAW 的 10⁻³，最后两列为 E8.3 相对 E8.2 的变化。少量像素的结果容易波动。</p>")+
 '<div class="grid">'+block("手机 · 第二个运动峰",table(["画面","辅助帧","次峰比中位数","最高比值","启用帧"],peaks)+
 `<p class="note">${q.reasons.relative_height} / ${q.auxiliary_frames} 帧因次峰不足而退出。次峰须严格高于主峰的 ${pct(q.thresholds.relative_height_strict,0)}，最高实测 ${pct(q.secondary_ratio.max)}。这一批实拍未覆盖新运动场生效时的表现。</p>`)+
 block("从原始 DNG 到 PNG",table(["阶段","E8.2 / ms","E8.3 / ms","耗时变化"],timing)+
 `<p>${t.title}，${t.frames} 帧，${t.width} × ${t.height}。每条路径独立预热 ${t.warmup} 轮，交替实测 ${t.rounds} 轮。各列报告中位数，分项中位数相加可与总计不同。</p><p>${t.hardware.cpu}，OpenCV ${t.hardware.opencv}。本组未启用双平移，计时包含候选搜索，不含两层迭代求解。</p>`)+"</div>"+
 block("如何解释四路对照","<p>四种方案都保留同一套融合权重公式。仅配准替换局部运动和前后向置信度，仅插值在有纹理的位置混入最多四分之一的同色三次卷积。E8.3 组合两项。混合后的插值系数先相加再平方传播方差。外圈含坏点、支撑不足或三次估计超出四个中心样本范围时沿用双线性结果。</p>"))
}
update()
