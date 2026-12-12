"use strict"
const $=id=>document.getElementById(id)
const D=JSON.parse($("evidence").textContent),B=D.bench,P=D.phone,A=D.analysis
const online=location.protocol!=="file:"
const fmt=(n,d=2)=>n==null?"—":Number(n).toFixed(d)
const pct=(n,d=2)=>n==null?"—":fmt(100*n,d)+"%"
const delta=r=>r==null?"未匹配":(r>=1?"+":"−")+pct(Math.abs(r-1))
const milli=x=>fmt(x*1000,4)
const labels={E0:"E0 单帧",E7:"E7",E8:"E8",E8F:"E8.1",R2:"R2",truth:"干净参考"}
const titles={sample:"单次成片",mean:"平均成片",bias:"绝对偏差",sigma:"噪声波动",delta:"与 E8 的差异",neff:"有效帧数",fallback:"回退位置"}
const landmarks={motion:"遮挡区",contour:"运动边缘",dark:"移动暗部",wall:"暗墙",sign:"招牌",detail:"细节",shadow:"阴影"}
const tabs=[["sim","合成检验"],["phone","手机实拍"],["fit","训练与速度"]]
const methods=["R2","E8","E8F"],all=["E7",...methods]
const colors={R2:"#b3521a",E8:"#7864ae",E8F:"#08766d",truth:"#354b5a"}
const html=(id,s)=>{$(id).innerHTML=s}
const text=(id,s)=>{$(id).textContent=s}
const block=(t,body)=>`<section class="block"><h2>${t}</h2>${body}</section>`
const table=(heads,rows)=>`<div class="scroll"><table><thead><tr>${heads.map(h=>`<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`
const metric=(t,n,b)=>`<div class="measure"><small>${t}</small><strong>${n}</strong><em>${b}</em></div>`
let page="sim",scene=1,mob=0,setting=2,view="sample",base="E8",zoom=1,point="motion",picked=null,version=0
const phone=()=>page==="phone"
const current=()=>phone()?P.scenes[mob]:B.scenes[scene]
const trial=()=>A.scenes[scene].inspections[setting]
const matched=()=>!phone()&&trial().tau!==1
const probes=()=>phone()?current().probes:trial().probes
const site=()=>picked||probes()[point]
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
 setting=2;view="sample";base="E8";zoom=1
 point=phone()?(current().points.posthoc?"posthoc":"detail"):"motion"
 update()
}
function update(keep=false){
 version++
 if(!keep)picked=null
 choices("nav",tabs,page,k=>{page=k;reset()})
 $("lab").hidden=page==="fit";$("training").hidden=page!=="fit"
 if(page==="fit"){training();return}
 const s=current(),sim=!phone(),a=A.scenes[scene],score=D.decision
 $("frames").hidden=!sim;$("tauLabel").hidden=true
 if(sim){
  const d=score.scenes[scene],keys=Object.keys(d.tests)
  const failed=keys.filter(k=>!d.tests[k].passed).map(k=>gates[k]),n=keys.length-failed.length
  text("title","E8.1 紧凑融合")
  text("intro",`${s.title} · ${s.role==="validation"?"选轮验证":"独立测试"}，${n} / ${keys.length} 项通过。${d.passed?"默认点与同噪声比较均达到预设要求。":failed.join("、")+"未达标，保留默认算法 E7。"}`)
  html("status",`<span class="flag">独立验收　${score.successful} / ${score.holdouts} 通过</span>`)
  choices("scenes",[1,2,0].map(i=>[i,B.scenes[i].title+(i===0?" · 验证":"")]),scene,k=>{scene=k;reset()})
  choices("frames",a.inspections.map((v,i)=>[i,v.tau===1?v.count+" 帧":"同噪声 · 8 帧"]),setting,k=>{
   setting=k;if(matched()&&!["R2","E8","truth"].includes(base))base="R2";update()
  })
 }else{
  text("title","手机实拍复核")
  text("intro","所有方法共用同一裁片、配准和显色。实拍缺少干净真值，请同时观察低纹理区域和运动细节。")
  html("status",`<span class="flag other">${P.scenes.length} 组 · ${P.frames} 帧</span>`)
  html("scenes",`<select id="capture" aria-label="实拍场景">${P.scenes.map((r,i)=>`<option value="${i}" ${i===mob?"selected":""}>${String(i+1).padStart(2,"0")}　${r.title} · ${r.frames} 帧</option>`).join("")}</select>`)
  $("capture").onchange=e=>{mob=+e.target.value;reset()}
 }
 const views=sim?["sample","mean","bias","sigma"]:["sample","delta","neff","fallback"]
 choices("views",views.map(k=>[k,titles[k]]),view,k=>{view=k;if(k==="delta"||base==="truth"&&k!=="sample")base="E8";update(true)})
 choices("zoom",[1,2,4,8].map(n=>[n,`${n}×`]),zoom,k=>{zoom=k;update(true)})
 const bases=sim?["E8","R2",...(matched()?[]:["E7","E0"]),...(view==="sample"?["truth"]:[])]:view==="delta"?["E8"]:["E8","R2","E7"]
 choices("base",bases.map(m=>[m,labels[m]]),base,k=>{base=k;update(true)})
 const points=sim?["motion","contour","dark","wall","sign"]:Object.keys(s.points)
 choices("points",points.map(k=>[k,k==="posthoc"?(mob===0?"鞋面彩点":"饱和高光"):landmarks[k]||k]),picked?"":point,k=>{point=k;update()})
 text("captionA",sim?(matched()&&base!=="truth"?`τ ${trial().widths[base]}`:view==="sample"?`种子 ${s.seed}`:"12 组观测"):"768 × 512")
 text("captionB",`E8.1 · ${titles[view]}`)
 const notes={delta:"RGB 绝对差 × 8",neff:`上限 ${s.frames} 帧`,fallback:"白色表示回退",bias:"暗 → 亮　0 至 0.025",sigma:"暗 → 亮　0 至 0.015"}
 text("aboutB",notes[view]||(sim?`${trial().count} 帧 · τ ${trial().widths.E8F}`:`${s.frames} 帧 · 参考 #${s.ref}`))
 for(const [id,m] of [["left",base],["right","E8F"]]){
  const img=$(id).querySelector("img")
  const file=sim?`analysis/${s.name}/`+(m==="truth"?"truth.png":`${trial().indices[m]}-${view}.png`):
   `phone/${s.id}/${id==="right"&&view!=="sample"?view:m}.png`
  img.src=file;img.alt=`${s.title} ${labels[m]} ${titles[!sim&&id==="left"?"sample":view]}`
  $(id).style.aspectRatio=dims().join(" / ");$(id).disabled=!online
 }
 inspect();if(sim)synthetic();else real()
}
function inspect(){
 const p=site(),m=p.methods,ref=phone()?current().ref:B.config.ref,[w,h]=dims()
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
 const note=p.invalid?"参考无效":m.E8F.fallback?"回退到参考帧":`E8.1 有效帧数 ${fmt(m.E8F.neff)}　·　参考权重 ${pct(m.E8F.ref_weight)}`
 const shown=matched()?methods:all
 const rows=p.values.map((u,i)=>[`${i===ref?"参考 ":""}#${i}`,p.valid[i]?"✓":"×",fmt(u,5),fmt(p.variance[i]*1e6,2),fmt(p.z[i],2),fmt(p.consistency[i],3),...shown.map(k=>{
  const v=m[k].weights[i];return v>0&&v<.00005?"&lt;0.01%":pct(v)
 })])
 html("inspector",`<div class="label"><h2>逐帧贡献　<span class="tag">(${x}, ${y}) · ${p.channel}</span></h2><b class="teal">${note}</b></div><p>${phone()?current().title:`首组观测，种子 ${current().seed}`}。同色位置线性输出为 ${shown.map(k=>`${labels[k]} ${fmt(m[k].output,5)}`).join("、")}。</p>`+table(["帧号","有效","读数","方差 × 10⁶","残差 z","一致性",...shown.map(k=>labels[k]+" 权重")],rows))
 $("inspector").querySelectorAll("tbody tr").forEach((row,i)=>{
  if(i===ref)row.className="ref"
  shown.forEach((key,j)=>{const td=row.children[j+6];td.className="w";td.style.setProperty("--pct",pct(m[key].weights[i]))})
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



const gates={matched_edge_bias_ratio_max:"同噪声边缘偏差比",edge_sigma_ratio_max:"默认边缘噪声比",motion_bias_ratio_max:"运动区偏差比",edge_bias_ratio_max:"边缘偏差比",wall_sigma_ratio_max:"暗墙噪声比",dark_sigma_ratio_max:"移动暗部噪声比",edge_growth_max_px:"静态边宽增量 / px",contrast_ratio_min:"招牌对比度比",motion_neff_min:"运动区有效帧数",motion_ref_ge_95_rate_max:"运动区参考 ≥ 95% 占比",wall_vs_e8_max:"相对 E8 的暗墙噪声比",speedup_vs_e8_min:"相对 E8 的加速倍数"}
function synthetic(){
 const s=current(),d=direct(),a=A.scenes[scene],t=D.timing.scenes[scene],v=D.decision.scenes[scene]
 const row=k=>matched()?d.methods[k].actual:s.curve[trial().indices[k]]
 const change=(m,k,label)=>metric(label+" · 对比 "+m,delta(row("E8F")[k]/row(m)[k]),`${milli(row("E8F")[k])} / ${milli(row(m)[k])}　× 10⁻³`)
 html("numbers",change("E8","wall_sigma","暗墙噪声")+change("R2","edge_mae","运动边缘偏差")+change("R2","edge_sigma","边缘噪声")+
 metric("固定 8 帧 · 相对 E8 提速",fmt(t.speedup_vs_e8)+"×",`E8.1 融合 ${fmt(t.methods.E8F.median_ms)} ms`))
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
 const regions=Object.entries(a.regions).map(([k,r])=>[({wall:"暗墙",moving_edge:"运动边缘",moving_dark:"移动暗部"})[k],fmt(r.activity,5),...methods.map(m=>pct(r.reference[m]))])
 const detail=methods.map(k=>{
  const r=s.rows.find(r=>r.method===k)
  return [labels[k],fmt(r.motion_neff),fmt(r.edge_px,3),fmt(r.sign_contrast,4),...[r.shift_r,r.shift_gr,r.shift_gb,r.shift_b].map(milli)]
 })
 const se=a.matched_paired?.edge_mae?.ratio_se
 html("findings",block(matched()?"同噪声对照 · 直接复算":`当前设置 · ${trial().count} 帧，τ 1`,summary+
 `<p>偏差和 σ 的单位为线性 RAW 的 10⁻³。每个位置跨 12 次独立观测求均值和标准差，再在共同有效区域汇总。偏差是重复均值与真值之差的绝对值。${matched()?"当前比较使用各方法独立求得的 τ。":"E0 固定单帧。"}</p>`)+
 `<div class="grid">`+block("同等暗墙噪声 · 固定 8 帧",plot(lines,"暗墙 σ × 10³","边缘偏差 × 10³ · 对数刻度",2,hits)+
 `<p>按 τ 递增连接实测点。以 R2 在 τ = 0.625 的噪声为目标，限定在首个下降段内二分重跑。匹配相对误差不超过 0.05%。</p>`+
 table(["方法","实测 τ","暗墙 σ × 10³","边缘偏差 × 10³"],rows)+
 `<p class="note">E8.1 相对 R2 的边缘偏差变化 <b>${delta(d.ratio)}</b>。固定匹配点后的配对比值标准误为 ${fmt(se,4)}，未计入搜索工作点的不确定性。</p>`)+
 block("逐项验收 · 固定 8 帧",table(["项目","结果","门槛","结论"],checks)+
 `<p>首项使用直接匹配点，其余采用默认工作点。除单列 E8 的两项，图像质量比值均以 R2 为分母。${s.role==="validation"?"夜市只用于验证，不参与独立验收。":"每个独立场景须分别通过所有条件。"}</p>`)+"</div>"+
 block("参考帧依赖 · 默认 8 帧",table(["区域","纹理特征均值","R2 参考权重","E8 参考权重","E8.1 参考权重"],regions)+
 `<p>纹理特征从带噪参考的同色邻域估计。运动区输出恰好等于单帧的占比为 ${pct(s.collapse.ref_only_rate,3)}。有效帧数只反映权重分布，不能直接推算降噪倍数。</p>`+
 table(["方法","运动区有效帧数","静态边宽 / px","招牌对比度","R","Gr","Gb","B"],detail)+
 "<p>四个颜色平面的数值为平坦灰块相对真值的平均偏移，单位 10⁻³。</p>")+
 `<div class="grid">`+block("当前设置 · 运动边缘剖面",plot(curves,pr.axis+" 坐标 / RAW 像素","成片亮度 Y",1)+
 `<p>固定点 (${s.points.contour.join(", ")})，沿干净参考的主梯度方向切过边缘。先在线性 RAW 上求 12 次均值，再统一显色。</p>`)+
 block("同一位置 · 亮度误差",plot(err,pr.axis+" 坐标 / RAW 像素","成片亮度 Y − 干净参考 Y",2)+
 "<p>正值偏亮，负值偏暗。可与绝对偏差图对照，检查边缘错位和过渡变宽。</p>")+"</div>")
}


function real(){
 const s=current(),e=s.metrics.E8,f=s.metrics.E8F
 html("numbers",metric("E8.1 平均参考权重",pct(f.ref_weight),"E8　"+pct(e.ref_weight))+
  metric("有效帧数中位数",fmt(f.neff[1]),"E8　"+fmt(e.neff[1]))+
  metric("有辅助时参考 ≥ 95%",pct(f.eligible_ref_ge_95_rate,3),"E8　"+pct(e.eligible_ref_ge_95_rate,3))+
  metric("完全回退",pct(f.fallback_rate,3),f.valid_sites.toLocaleString()+" 个有效位置"))
 const regions=Object.entries(s.regions).map(([k,v])=>[({flat:"低纹理框",shoe:"鞋面",pants:"裤腿"})[k],v.complete_cells,...methods.map(m=>fmt(v.chroma_mad[m],6)),delta(v.chroma_e8f_over_e8)])
 const summary=[["全部实拍","support"],["低纹理区域","flat_support"],["三帧连拍","short_support"],["其余连拍","other_support"]].map(([k,v])=>{
  const a=P[v].E8,b=P[v].E8F
  return [k,b.eligible_sites.toLocaleString(),pct(a.ref_weight),pct(b.ref_weight),pct(a.eligible_ref_ge_95_rate,3),pct(b.eligible_ref_ge_95_rate,3)]
 })
 html("findings",block("区域色差波动",regions.length?table(["区域","完整色块","R2","E8","E8.1","相对 E8"],regions)+
 "<p>在同一批完整 Bayer 色块上测量色差邻差 MAD。它也会受到纹理、错位和真实颜色的影响。鞋面和裤腿属于事后诊断位置。</p>":"<p>此场景未指定色差框，可查看图中固定观察点。</p>")+
 block("整体统计与局部反例",table(["样本","有辅助的位置","E8 平均权重","E8.1 平均权重","E8 参考 ≥ 95%","E8.1 参考 ≥ 95%"],summary)+
 "<p>参考平均权重以参考有效位置为分母，后两列只计算存在可用辅助帧的位置。首组鞋面点的参考权重反而上升，鞋面区域色差波动增加。没有干净真值，不能凭局部噪声变化给实拍画质排名。</p>")+
 block("十组实拍 · 有效帧与回退",table(["场景","帧数","R2 中位数","E8 中位数","E8.1 中位数","E8.1 回退"],P.scenes.map(s=>[s.title,s.frames,...methods.map(m=>fmt(s.metrics[m].neff[1])),pct(s.metrics.E8F.fallback_rate,3)]))))
}
function training(){
 const r=D.training,t=D.timing
 text("title","六个参数如何改变融合权重")
 text("intro","在相同的配准结果上，使用局部纹理和帧间分歧调整 R2 的残差与辅助帧权重。平坦且一致时保留原公式。")
 html("status",'<span class="flag other">固定模型 · CPU</span>')
 const lines=["train","validation"].map((k,i)=>({label:i?"验证损失":"训练损失",color:i?colors.E8F:colors.R2,pts:r.history.map(o=>[o.epoch,o[k],`第 ${o.epoch} 轮`])}))
 const ablation=A.scenes[0].controls.map(v=>[fmt(v.stability),v.epoch,milli(v.metrics.edge_mae),milli(v.metrics.edge_sigma),fmt(v.metrics.psnr_db)])
 const times=t.scenes.map(s=>[s.title,`${s.width} × ${s.height}`,s.frames,...methods.map(k=>fmt(s.methods[k].median_ms)),fmt(s.methods.E8F.p90_ms),fmt(s.speedup_vs_e8)+"×"])
 const full=["median_ms","p90_ms"].map((name,j)=>[j?"P90":"中位",...["decode","calibration","local","fusion_E8F","isp","total"].map(k=>fmt(t.full[name][k]))])
 html("training",`<section class="numbers">${metric("训练观测",r.samples.train.toLocaleString(),"4 幅画面 · 24 组噪声")}${metric("验证观测",r.samples.validation.toLocaleString(),"夜市街口 · 4 组噪声")}${metric("入选轮次",r.selected+" / 16",`验证损失 ${fmt(r.history[r.selected].validation,6)}`)}${metric("训练峰值工作集",fmt(r.hardware.peak_wset_mib,1)+" MiB",`训练耗时 ${fmt(r.elapsed_s,1)} 秒`)}</section>`+
 `<div class="grid">`+block("训练过程",plot(lines,"训练轮次","损失",4)+"<p>两组独立观测取相同的感光位置，监督最终线性输出，并抑制两次输出之间的波动。第 0 轮等价于 R2，第 1 至 16 轮中仅按验证损失选轮。</p>")+
 block("稳定性约束 · 夜市验证",table(["系数","选轮","边缘偏差","边缘 σ","PSNR"],ablation)+
 "<p>固定 8 帧和 τ = 1。偏差与 σ 单位为 10⁻³，PSNR 单位 dB。在验证画面比较不同的稳定性系数后选用 0.12，新测试只使用这个版本。</p><h3>有界校正系数</h3>"+
 table(["输出","纹理","分歧","两者兼有"],D.model.corners.map((row,j)=>[j?"辅助惩罚":"残差缩放",...row.map(n=>fmt(n,4))]))+
 "<p>第四个角点固定为 1，按两个特征做双线性插值。饱和检测、有效性判断和辅助帧失效时的回退沿用原规则。</p>")+"</div>"+
 block("完整融合 · 单线程毫秒",table(["场景","尺寸","帧数","R2 中位","E8 中位","E8.1 中位","E8.1 P90","相对 E8 提速"],times)+`<p>${t.hardware.cpu}。同一投影下各预热 ${t.warmup} 次、轮换 ${t.rounds} 轮，计入模型读取、特征构造和推理。未计入解码、校正和配准。</p>`)+
 block("实拍从 DNG 到 RGB · 毫秒",table(["统计","解码","校正","配准","E8.1 融合","显色","合计"],full)+`<p>暮色行人，9 帧，768 × 512 裁片。独立运行 ${t.full.rounds} 轮，成片与档案逐字节一致。总时长单独测量，各阶段中位数之和可能不同。</p>`)+
 block("复现信息",`<p>PyTorch ${r.torch} · Python ${r.hardware.python} · 随机种子 ${r.config.training.init_seed}</p><p>模型 <code>models/e8f.json</code>　SHA-256　<code>${r.model_sha256}</code></p>`))
}
reset()
