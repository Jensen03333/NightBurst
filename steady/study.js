"use strict"
const $=id=>document.getElementById(id)
const D=JSON.parse($("evidence").textContent),B=D.bench,P=D.phone,A=D.analysis
P.scenes=P.scenes.map((r,i)=>({...r,...A.mobile[i]}))
const online=location.protocol!=="file:"
const fmt=(n,d=2)=>n==null?"—":Number(n).toFixed(d)
const pct=(n,d=2)=>n==null?"—":fmt(100*n,d)+"%"
const delta=r=>r==null?"未匹配":(r>=1?"+":"−")+pct(Math.abs(r-1))
const milli=x=>fmt(x*1000,4)
const labels={E0:"E0 单帧",E7:"E7",E8:"E8",E8F:"E8.1",E8G:"E8.2",R2:"R2",truth:"干净参考"}
const titles={sample:"单次成片",mean:"平均成片",bias:"绝对偏差",sigma:"噪声波动",delta:"与 E8.1 的差异",changes:"色点变化",neff:"有效帧数",fallback:"回退位置"}
const landmarks={motion:"遮挡区",contour:"运动边缘",dark:"移动暗部",wall:"暗墙",sign:"招牌",detail:"细节",shadow:"阴影",added:"新增色点",removed:"消失色点"}
const tabs=[["sim","合成检验"],["phone","手机实拍"],["fit","复测与速度"]]
const methods=["R2","E8","E8F","E8G"],all=["E7",...methods]
const colors={R2:"#b3521a",E8:"#7864ae",E8F:"#265eb3",E8G:"#08766d",truth:"#354b5a"}
const html=(id,s)=>{$(id).innerHTML=s}
const text=(id,s)=>{$(id).textContent=s}
const block=(t,body)=>`<section class="block"><h2>${t}</h2>${body}</section>`
const table=(heads,rows)=>`<div class="scroll"><table><thead><tr>${heads.map(h=>`<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`
const metric=(t,n,b)=>`<div class="measure"><small>${t}</small><strong>${n}</strong><em>${b}</em></div>`
let page="sim",scene=1,mob=0,setting=2,view="sample",base="E8F",zoom=1,point="contour",picked=null,version=0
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
 setting=2;view="sample";base="E8F";zoom=1
 point=phone()?(current().points.posthoc?"posthoc":"detail"):"contour"
 update()
}
function update(keep=false){
 version++
 if(!keep)picked=null
 choices("nav",tabs,page,k=>{page=k;reset()})
 $("lab").hidden=page==="fit";$("training").hidden=page!=="fit"
 if(page==="fit"){repeatStudy();return}
 const s=current(),sim=!phone(),a=A.scenes[scene],score=D.decision
 $("frames").hidden=!sim;$("tauLabel").hidden=true
 if(sim){
  const d=score.scenes[scene],keys=Object.keys(d.tests)
  const failed=keys.filter(k=>!d.tests[k].passed).map(k=>gates[k]),n=keys.length-failed.length
  text("title","E8.2 运动边缘复核")
  text("intro",`${s.title} · ${s.role==="development"?"开发复核":"独立测试"}，${n} / ${keys.length} 项通过。${d.passed?"默认点与同噪声比较均达到预设要求。":failed.join("、")+"未达标，保留默认算法 E7。"}`)
  html("status",`<span class="flag">独立验收　${score.successful} / ${score.holdouts} 通过</span>`)
  choices("scenes",[1,2,0].map(i=>[i,B.scenes[i].title+(i===0?" · 开发":"")]),scene,k=>{scene=k;reset()})
  choices("frames",a.inspections.map((v,i)=>[i,v.tau===1?v.count+" 帧":"同噪声 · 8 帧"]),setting,k=>{
   setting=k;if(matched()&&!["R2","E8","E8F","truth"].includes(base))base="R2";update()
  })
 }else{
  text("title","手机实拍 · 孤立色点")
  text("intro","选择「色点变化」查看哪些色块触发了检测，再回到成片核对。实拍缺少干净真值。")
  html("status",`<span class="flag other">${P.scenes.length} 组 · ${P.frames} 帧</span>`)
  html("scenes",`<select id="capture" aria-label="实拍场景">${P.scenes.map((r,i)=>`<option value="${i}" ${i===mob?"selected":""}>${String(i+1).padStart(2,"0")}　${r.title} · ${r.frames} 帧</option>`).join("")}</select>`)
  $("capture").onchange=e=>{mob=+e.target.value;reset()}
 }
 const views=sim?["sample","mean","bias","sigma"]:["sample","changes","delta","neff","fallback"]
 choices("views",views.map(k=>[k,titles[k]]),view,k=>{view=k;if(k==="delta"||k==="changes"||base==="truth"&&k!=="sample")base="E8F";update(true)})
 choices("zoom",[1,2,4,8].map(n=>[n,`${n}×`]),zoom,k=>{zoom=k;update(true)})
 const bases=sim?["E8F","R2","E8",...(matched()?[]:["E7","E0"]),...(view==="sample"?["truth"]:[])]:["delta","changes"].includes(view)?["E8F"]:["E8F","R2","E8","E7"]
 choices("base",bases.map(m=>[m,labels[m]]),base,k=>{base=k;update(true)})
 const points=sim?["motion","contour","dark","wall","sign"]:Object.keys(s.points)
 choices("points",points.map(k=>[k,k==="posthoc"?(mob===0?"鞋面彩点":"饱和高光"):landmarks[k]||k]),picked?"":point,k=>{point=k;if(k==="added"||k==="removed"){view="changes";base="E8F";zoom=4}update()})
 text("captionA",sim?(matched()&&base!=="truth"?`τ ${trial().widths[base]}`:view==="sample"?`种子 ${s.seed}`:"12 组观测"):"768 × 512")
 text("captionB",`E8.2 · ${titles[view]}`)
 const notes={changes:"青绿 消失　橙色 新增",delta:"RGB 绝对差 × 8",neff:`上限 ${s.frames} 帧`,fallback:"白色表示回退",bias:"暗 → 亮　0 至 0.025",sigma:"暗 → 亮　0 至 0.015"}
 text("aboutB",notes[view]||(sim?`${trial().count} 帧 · τ ${trial().widths.E8G}`:`${s.frames} 帧 · 参考 #${s.ref}`))
 for(const [id,m] of [["left",base],["right","E8G"]]){
  const img=$(id).querySelector("img")
  const file=sim?`analysis/${s.name}/`+(m==="truth"?"truth.png":`${trial().indices[m]}-${view}.png`):
   id==="right"&&view==="changes"?`analysis/${s.id}/changes.png`:`phone/${s.id}/${id==="right"&&view!=="sample"?view:m}.png`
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
 const note=p.invalid?"参考无效":m.E8G.fallback?"回退到参考帧":`E8.2 有效帧数 ${fmt(m.E8G.neff)}　·　参考权重 ${pct(m.E8G.ref_weight)}`
 const shown=matched()?methods:all
 const rows=p.values.map((u,i)=>[`${i===ref?"参考 ":""}#${i}`,p.valid[i]?"✓":"×",fmt(u,5),fmt(p.variance[i]*1e6,2),fmt(p.z[i],2),fmt(p.consistency[i],3),...(p.adjustments[i]||[null,null,null]).map(v=>fmt(v,3)),...shown.map(k=>{
  const v=m[k].weights[i];return v>0&&v<.00005?"&lt;0.01%":pct(v)
 })])
 html("inspector",`<div class="label"><h2>逐帧贡献　<span class="tag">(${x}, ${y}) · ${p.channel}</span></h2><b class="teal">${note}</b></div><p>${phone()?current().title:`首组观测，种子 ${current().seed}`}。同色位置线性输出为 ${shown.map(k=>`${labels[k]} ${fmt(m[k].output,5)}`).join("、")}。</p><p class="factor">ρ 是辅助帧相对参考的精度，A 由同色纹理和邻域分歧决定。G 乘在归一化前的辅助权重上。${matched()?"同噪声模式的两种门宽可能不同。":"参考帧不乘 G，最终占比仍会随其他帧变化。"}</p>`+table(["帧号","有效","读数","方差 × 10⁶","残差 z","一致性","精度比 ρ","活动度 A","校正 G",...shown.map(k=>labels[k]+" 权重")],rows))
 $("inspector").querySelectorAll("tbody tr").forEach((row,i)=>{
  if(i===ref)row.className="ref"
  shown.forEach((key,j)=>{const td=row.children[j+9];td.className="w";td.style.setProperty("--pct",pct(m[key].weights[i]))})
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


const gates={matched_edge_bias_ratio_max:"同噪声边缘偏差比",edge_sigma_ratio_max:"默认边缘噪声比",motion_bias_ratio_max:"运动区偏差比",edge_bias_ratio_max:"边缘偏差比",wall_sigma_ratio_max:"暗墙噪声比",dark_sigma_ratio_max:"移动暗部噪声比",edge_growth_max_px:"静态边宽增量 / px",contrast_ratio_min:"招牌对比度比",motion_neff_min:"运动区有效帧数",motion_ref_ge_95_rate_max:"运动区参考 ≥ 95% 占比",wall_vs_e8_max:"相对 E8 的暗墙噪声比",speedup_vs_e8_min:"相对 E8 的加速倍数",edge_sigma_vs_e8f_max:"相对 E8.1 的边缘噪声比",edge_bias_vs_e8f_max:"相对 E8.1 的边缘偏差比"}
function synthetic(){
 const s=current(),d=direct(),a=A.scenes[scene],t=D.timing.scenes[scene],v=D.decision.scenes[scene]
 const row=k=>matched()?d.methods[k].actual:s.curve[trial().indices[k]]
 const change=(m,k,label)=>metric(label+" · 对比 "+labels[m],delta(row("E8G")[k]/row(m)[k]),`${milli(row("E8G")[k])} / ${milli(row(m)[k])}　× 10⁻³`)
 html("numbers",change("E8F","edge_sigma","边缘噪声")+change("E8F","edge_mae","边缘偏差")+change("R2","edge_mae","边缘偏差")+
 metric("默认 8 帧 · 相对 E8 提速",fmt(t.speedup_vs_e8)+"×",`E8.2 融合 ${fmt(t.methods.E8G.median_ms)} ms`))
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
 const regions=Object.entries(a.regions).map(([k,r])=>[({wall:"暗墙",moving_edge:"运动边缘",moving_dark:"移动暗部",motion:"运动区域"})[k],...methods.map(m=>pct(r[m].ref_weight)),fmt(r.E8F.neff),fmt(r.E8G.neff)])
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
 `<p class="note">E8.2 相对 R2 的边缘偏差变化 <b>${delta(d.ratio)}</b>。固定匹配点后的配对比值标准误为 ${fmt(se,4)}，未计入搜索工作点的不确定性。</p>`)+
 block(`逐项验收 · ${v.successes} / 14 通过`,table(["项目","结果","门槛","结论"],checks)+
 `<p>首项使用直接匹配点，其余采用默认工作点。除单列 E8 与 E8.1 的四项，图像质量比值均以 R2 为分母。${s.role==="development"?"河灯夜航用于开发，不参与独立验收。":"每个独立场景须分别通过所有条件。"}</p>`)+"</div>"+
 block("参考帧依赖 · 默认 8 帧",table(["区域","R2 参考权重","E8 参考权重","E8.1 参考权重","E8.2 参考权重","E8.1 有效帧","E8.2 有效帧"],regions)+
 `<p>E8.2 的校正只作用于辅助帧。运动区输出恰好等于单帧的占比为 ${pct(s.collapse.ref_only_rate,3)}。有效帧数只反映权重分布，不能直接推算降噪倍数。</p>`+
 table(["方法","运动区有效帧数","静态边宽 / px","招牌对比度","R","Gr","Gb","B"],detail)+
 "<p>四个颜色平面的数值为平坦灰块相对真值的平均偏移，单位 10⁻³。</p>")+
 `<div class="grid">`+block("当前设置 · 运动边缘剖面",plot(curves,pr.axis+" 坐标 / RAW 像素","成片亮度 Y",1)+
 `<p>固定点 (${s.points.contour.join(", ")})，沿干净参考的主梯度方向切过边缘。先在线性 RAW 上求 12 次均值，再统一显色。</p>`)+
 block("同一位置 · 亮度误差",plot(err,pr.axis+" 坐标 / RAW 像素","成片亮度 Y − 干净参考 Y",2)+
 "<p>正值偏亮，负值偏暗。可与绝对偏差图对照，检查边缘错位和过渡变宽。</p>")+"</div>")
}




function real(){
 const s=current(),o=s.spots.E8F,n=s.spots.E8G,c=s.changes
 const integer=v=>v.toLocaleString("zh-CN")
 const sign=v=>(v>0?"+":"")+integer(v)
 const all=A.changes,addresses=["E7","R2","E8","E8F","E8G"]
 const maskLabel=`${integer(n.eligible_cells)} 个合格色块`
 html("numbers",metric("E8.2 孤立色点率",pct(n.spot_rate,3),"E8.1　"+pct(o.spot_rate,3))+
   metric("本组新增",integer(c.added),"橙色 · 仅 E8.2 检出")+
   metric("本组消失",integer(c.removed),"青绿 · 仅 E8.1 检出")+
   metric("本组净变化",sign(n.spot_count-o.spot_count),maskLabel))
 const names={flat:"低纹理框",shoe:"鞋面",pants:"裤腿"}
 const regions=Object.entries(s.regions).map(([k,v])=>[names[k],integer(v.complete_cells),...methods.map(m=>fmt(v.chroma_mad[m],6)),delta(v.chroma_e8g_over_e8f)])
 const methodsTable=addresses.map(k=>{
  const r=P.spots[k],u=P.support[k]
  return [labels[k],integer(r.spot_count),pct(r.spot_rate,4),pct(u.ref_weight),pct(u.eligible_ref_ge_95_rate,3),pct(u.fallback_rate,3)]
 })
 const amounts=P.scenes.map(item=>[item.title,item.frames,integer(item.spots.E8G.eligible_cells),...[item.spots.R2,item.spots.E8F,item.spots.E8G].map(z=>pct(z.spot_rate,3)),item.changes.added,item.changes.removed,sign(item.changes.added-item.changes.removed)])
 const regTable=regions.length?table(["区域","色块",...methods.map(k=>labels[k]),"相对 E8.1"],regions)+
 "<p>按同一批完整 Bayer 色块统计两种色差的邻差 MAD。鞋面和裤腿为事后诊断框，纹理和真实颜色也会改变数值。</p>":"<p>本组没有预设色差框，可在上方检查细节、阴影及色点变化。</p>"
 html("findings",block("孤立色点怎样判定",`<p class="key"><b class="plus">● 新增 ${integer(c.added)}</b><b class="minus">● 消失 ${integer(c.removed)}</b>两版都检出 ${integer(c.shared)}。选择上方「新增色点」或「消失色点」查看离中心最近的对应色块，标记落在 Gr 位置。切回「单次成片」观察原图。</p>`+
 `<p>在白平衡后的线性色块上，若 R−G 或 B−G 超出周围八个有效邻居的范围，且与邻居中位数的差超过 0.01 和 3.5 × 1.4826 × MAD 两者中较大的一项，就记一次。一个色块只计一次。纹理、运动和细小光源也可能触发，因此检出数不能用来判定真实画质。</p>`)+
 block("当前场景 · 区域色差波动",regTable)+
 block("十组实拍 · 位置变化",table(["场景","帧数","合格色块","R2","E8.1","E8.2","新增","消失","净变化"],amounts)+
 `<p>相同的 ${integer(P.spots.E8G.eligible_cells)} 个合格中心中，${integer(all.shared)} 个两版都检出。新增 ${integer(all.added)} 个，消失 ${integer(all.removed)} 个，合计变化 ${sign(all.added-all.removed)} 个。</p>`)+
 block("十组汇总 · 参考帧与色点",table(["方法","检出数","检出率","平均参考权重","参考 ≥ 95%","完全回退"],methodsTable)+
 "<p>检出率按合格色块汇总。平均权重和回退率使用参考有效的位置，参考权重达到 95% 的占比只看具备辅助帧的位置。</p>"))
}
function repeatStudy(){
 const t=D.timing,R=D.repeat.scenes
 text("title","换一批噪声，结论还成立吗")
 text("intro","每幅画面追加 48 组独立噪声，分成四批重算。画面和算法保持不变，补充结果不参与原验收。")
 html("status",'<span class="flag other">事后复测 · 96 组</span>')
 const cards=R.map((r,i)=>{
  const v=D.decision.scenes[i+1].tests.edge_sigma_vs_e8f_max
  return metric(r.title+" · 初测",delta(v.value),"12 组 · 目标至少降低 1%")+metric(r.title+" · 复测",delta(r.pooled.ratio),`48 组合并 · 比值标准误 ${fmt(r.pooled.ratio_se,5)}`)
 }).join("")
 function chart(r){
  const points=[...r.blocks,r.pooled]
  const bars=points.map((b,j)=>{
   const d=100*(1-b.ratio)
   return `<div class="bars"><span>${j===4?"48 组合并":"第 "+(j+1)+" 批"}</span><div><i style="width:${Math.max(0,Math.min(100,100*d/1.6))}%;background:${d>=1?"#147569":"#bf7337"}"></i></div><b>${fmt(d,3)}%</b></div>`
  }).join("")
  return block(r.title+" · 边缘 σ 降幅",`<p>相对 E8.1，虚线为初测门槛 1%。</p><div class="barplot">${bars}</div>`+
   table(["起始种子","组数","E8.1 σ","E8.2 σ","比值标准误"],points.map(b=>[b.start,b.count,milli(b.e8f),milli(b.e8g),fmt(b.ratio_se,5)]))+
   `<p>额外排除 ${r.excluded_pixels} 个在复测中剪切的位置，保留 ${r.pixels.toLocaleString()} 个轮廓点。σ 的单位为 10⁻³。合并行按 48 组重新计算，分批与合并行使用相同位置。</p>`)
 }
 const rows=A.scenes[0].controls.map(r=>[r.pivot==null?"关闭校正":fmt(r.pivot,1)+(r.name==="main"?" · 选用":""),milli(r.metrics.edge_sigma),milli(r.metrics.edge_mae),milli(r.metrics.dark_sigma),fmt(r.metrics.psnr_db,3)])
 const times=t.scenes.map(s=>[s.title,`${s.width} × ${s.height}`,s.frames,...methods.map(k=>fmt(s.methods[k].median_ms)),fmt(s.methods.E8G.p90_ms),fmt(s.speedup_vs_e8)+"×",delta(1/s.speedup_vs_e8f)])
 const full=["median_ms","p90_ms"].map((name,i)=>[i?"P90":"中位",...["decode","calibration","local","fusion_E8G","isp","total"].map(k=>fmt(t.full[name][k]))])
 html("training",`<section class="numbers">${cards}</section><div class="grid">${R.map(chart).join("")}</div>`+
 block("校正参数 · 河灯夜航开发实验",table(["交叉点 p","边缘 σ","边缘偏差","移动暗部 σ","PSNR / dB"],rows)+
 `<p>沿用 E8.1 的六个冻结系数。将 ρ 定义为辅助帧与参考帧的精度比，计算时考虑配准置信度。纹理 t 和邻域分歧 q 共同决定 A = 1 − (1 − t)(1 − q)。</p><div class="equation">G = (1 − A) + A × min(${D.rule.cap}, (${D.rule.offset} + p) / (${D.rule.offset} + ρ))</div>`+
 `<p>在归一化之前，用 G 调整辅助帧的权重。平坦且一致时 G = 1。活动度较高时，限制过大的相对精度。关闭校正可以逐点复现 E8.1。在开发图上权衡偏差和波动后选定 p = ${D.rule.pivot}，新画面只测试这一版。噪声与偏差单位均为 10⁻³。</p>`)+
 block("单线程融合 · 毫秒",table(["画面","尺寸","帧数",...methods.map(k=>labels[k]),"E8.2 P90","比 E8 提速","耗时对比 E8.1"],times)+
 `<p>${t.hardware.cpu}。在同一投影上预热 ${t.warmup} 次，轮换计时 ${t.rounds} 轮。各方法列为中位耗时，包括模型读取、特征构造和融合，不含解码和配准。最后一列为 E8.2 耗时相对 E8.1 的变化。</p>`)+
 block("暮色行人 · 从 DNG 到 RGB",table(["统计","解码","校正","配准","E8.2 融合","显色","合计"],full)+
 `<p>9 帧、768 × 512 裁片，独立处理 ${t.full.rounds} 轮，单位毫秒。各段中位数之和与总耗时中位数可能不同。计时可能命中系统缓存。</p><p>规则源码 SHA-256　<code>${t.steady_fusion_sha256}</code></p>`))
}
reset()
