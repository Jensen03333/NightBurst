"use strict";
const $=id=>document.getElementById(id)
const D=JSON.parse($("evidence").textContent)
const B=D.bench, cfg=B.config, V=D.analysis.verdict, phones=D.phone.scenes
const modes=[["sim","合成对照"],["phone","手机实拍"],["train","训练记录"]]
const layers={sample:"单次成片",mean:"平均成片",bias:"绝对偏差",sigma:"噪声波动",neff:"有效帧数",delta:"两图差异",fallback:"回退位置"}
const names={wall:"暗墙",motion:"遮挡区",contour:"运动边缘",dark:"移动暗部",sign:"招牌",detail:"细节",shadow:"阴影"}
const fmt=(x,n=2)=>x==null?"—":x.toFixed(n)
const pct=(x,n=2)=>x==null?"—":fmt(100*x,n)+"%"
const delta=r=>r==null?"未匹配":(r>=1?"+":"−")+pct(Math.abs(r-1))
const num=(x,n=3)=>fmt(x*1000,n)
const table=(heads,rows)=>`<div class="scroll"><table><thead><tr>${heads.map(h=>`<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`
const metric=(name,value,note)=>`<div class="measure"><small>${name}</small><strong>${value}</strong><em>${note}</em></div>`
const block=(title,body)=>`<section class="block"><h2>${title}</h2>${body}</section>`
const html=(id,text)=>{$(id).innerHTML=text}
const text=(id,t)=>{$(id).textContent=t}
const show=(id,yes)=>{$(id).hidden=!yes}
const live=location.protocol!=="file:"
let mode="sim",si=1,pi=0,base="R2",count=8,tau=1,zoom=1,view="sample",point="motion",picked=null,request=0
const mobile=()=>mode==="phone"
const active=()=>mobile()?phones[pi]:B.scenes[si]
const traceSet=()=>mobile()?active().probes:D.analysis.scenes[si].inspections.find(r=>r.count===count&&r.tau===tau).probes
const object=()=>picked||traceSet()[point]
const sampleRow=m=>active().curve.find(r=>r.method===m&&(m==="E0"||r.count===count&&r.tau===tau))
const dims=()=>mobile()?active().roi.slice(2):cfg.size
function choices(id,options,val,action){
 const el=$(id)
 el.replaceChildren()
 for(const [key,name] of options){
  const button=document.createElement("button")
  button.textContent=name
  button.setAttribute("aria-pressed",String(key===val))
  button.addEventListener("click",()=>{action(key);if(document.activeElement===document.body)$(id).querySelector('[aria-pressed="true"]')?.focus({preventScroll:true})})
  el.append(button)
 }
}
function reset(){
 base="R2";count=8;tau=1;zoom=1;view="sample";point=mobile()?(active().points.posthoc?"posthoc":"detail"):"motion"
 refresh()
}
function refresh(keep=false){
 request++
 if(!keep)picked=null
 choices("nav",modes,mode,k=>{mode=k;reset()})
 show("lab",mode!=="train");show("training",mode==="train")
 if(mode==="train"){training();return}
 const s=active(),phone=mobile(),direct=D.direct.scenes[si]
 if(phone){
  text("title","实拍区域复核")
  text("intro","同一组手机 RAW，固定裁剪、投影和显色。实拍没有干净真值，仅比较局部观测和权重。")
  html("status",'<span class="flag other">10 组 · 74 帧</span>')
  html("scenes",`<select id="phoneList" aria-label="选择实拍场景">${phones.map((r,i)=>`<option value="${i}" ${pi===i?"selected":""}>${String(i+1).padStart(2,"0")}　${r.title} · ${r.frames} 帧</option>`).join("")}</select>`)
  $("phoneList").onchange=e=>{pi=Number(e.target.value);reset()}
 }else{
  text("title","E8 学习式融合")
  const change=direct.ratio==null?"未能唯一匹配":`比 R2 ${direct.ratio>=1?"高":"低"} ${pct(Math.abs(direct.ratio-1))}`
  text("intro",`${s.title} · ${s.role==="holdout"?"独立测试":"验证场景"}。8 帧直接匹配暗墙噪声后，E8 的运动边缘偏差${change}（事后复核）。`)
  html("status",`<span class="flag">留出验收　${V.successful} / ${V.holdouts} 通过</span>`)
  choices("scenes",[1,2,0].map(i=>[i,B.scenes[i].title+(i===0?" · 验证":"")]),si,k=>{si=k;reset()})
  choices("frames",cfg.counts.map(n=>[n,n+" 帧"]),count,k=>{count=k;tau=1;refresh()})
  html("tau",cfg.grid.map(t=>`<option value="${t}" ${t===tau?"selected":""}>${t}</option>`).join(""))
  $("tau").disabled=count!==8
  $("tau").onchange=e=>{tau=Number(e.target.value);refresh()}
 }
 show("frames",!phone);show("tauLabel",!phone)
 const views=phone?["sample","delta","neff","fallback"]:["sample","mean","bias","sigma"]
 choices("views",views.map(k=>[k,k==="delta"?"E8 与 R2 差异":layers[k]]),view,k=>{view=k;if(view!=="sample"&&base==="truth")base="R2";if(view==="delta")base="R2";refresh(true)})
 choices("zoom",[1,2,4,8].map(k=>[k,k+"×"]),zoom,k=>{zoom=k;refresh(true)})
 const bases=phone?(view==="delta"?["R2"]:["R2","E7"]):["R2","E7","E0",...(view==="sample"?["truth"]:[])]
 choices("base",bases.map(k=>[k,k==="truth"?"干净参考":k==="E0"?"E0 单帧":k]),base,k=>{base=k;refresh(true)})
 const items=phone?Object.keys(s.points):["motion","contour","wall","dark","sign"]
 choices("points",items.map(k=>[k,k==="posthoc"?(pi===0?"鞋面彩点":"饱和高光"):names[k]||k]),picked?"":point,k=>{point=k;refresh()})
 text("captionA",phone?"768 × 512":view==="sample"?`320 × 192  ·  ${s.seed}`:"12 组独立噪声")
 text("captionB",phone&&view!=="sample"?"E8 · "+layers[view]:"E8 · 学习式权重")
 text("aboutB",phone?({delta:"RGB 绝对差 × 8",fallback:"白色表示回退",neff:`上限 ${s.frames} 帧`}[view]||`${s.frames} 帧 · 参考 #${s.ref}`):({bias:"0 → 0.025 · 暗至亮",sigma:"0 → 0.015 · 暗至亮"}[view]||`${count} 帧 · τ ${tau}`))
 for(const [id,m] of [["left",base],["right","E8"]]){
  let file
  if(phone)file=`phone/${s.id}/${m==="E8"&&view!=="sample"?view:m}.png`
  else file=`analysis/${s.name}/`+(m==="truth"?"truth.png":`${s.curve.indexOf(sampleRow(m))}-${view}.png`)
  const img=$(id).querySelector("img")
  img.src=file;img.alt=`${s.title} ${m} ${layers[phone&&id==="left"?"sample":view]}`
  $(id).style.aspectRatio=dims().join(" / ")
  $(id).disabled=!live
 }
 showMetrics();inspect();findings()
}
function showMetrics(){
 const s=active()
 if(mobile()){
  const a=s.metrics.R2,b=s.metrics.E8
  html("numbers",metric("E8 有效帧数中位数",fmt(b.neff[1]),"R2　"+fmt(a.neff[1]))+
   metric("E8 平均参考权重",pct(b.ref_weight),"R2　"+pct(a.ref_weight))+
   metric("参考权重 ≥ 95%",pct(b.eligible_ref_ge_95_rate),"仅统计有辅助帧的位置")+
   metric("完全回退",pct(b.fallback_rate,3),`${b.valid_sites.toLocaleString()} 个有效位置`))
 }else{
  const a=sampleRow("R2"),b=sampleRow("E8")
  const change=(name,k)=>metric(name+" · E8 / R2",delta(b[k]/a[k]),`${num(b[k])} / ${num(a[k])}　× 10⁻³`)
  html("numbers",change("运动边缘偏差","edge_mae")+change("暗墙噪声 σ","wall_sigma")+change("运动区偏差","motion_mae")+
    metric("运动区有效帧数",fmt(b.motion_neff),"R2　"+fmt(a.motion_neff)))
 }
}
function position(){
 const [w,h]=dims(),[x,y]=object().point
 const offset=t=>Math.min(zoom-1,Math.max(0,t*zoom-.5))
 for(const id of ["left","right"]){
  const photo=$(id),img=photo.querySelector("img"),dot=photo.querySelector("i")
  const u=(x+.5)/w,v=(y+.5)/h,dx=offset(u),dy=offset(v)
  photo.dataset.dx=dx;photo.dataset.dy=dy
  img.style.transform=`translate(${-100*dx}%,${-100*dy}%) scale(${zoom})`
  dot.style.left=`${(u*zoom-dx)*100}%`;dot.style.top=`${(v*zoom-dy)*100}%`
 }
}
function inspect(){
 const p=object(),ref=mobile()?active().ref:cfg.ref,m=p.methods
 position()
 text("notice",live?"点选任一图像，可查看对应的单次权重":"离线模式 · 使用预设观察点")
 const label=p.invalid?"参考已失效":m.E8.fallback?"E8 回退参考帧":`E8 有效帧数 ${fmt(m.E8.neff)}　·　参考权重 ${pct(m.E8.ref_weight)}`
 const rows=p.values.map((v,i)=>[i===ref?`#${i}　参考`:`#${i}`,p.valid[i]?"✓":"×",fmt(v,5),fmt(p.variance[i]*1e6,2),fmt(p.z[i],3),fmt(p.consistency[i],3),...["E7","R2","E8"].map(k=>(m[k].weights[i]>0&&m[k].weights[i]<.00005?"&lt;0.01%":pct(m[k].weights[i])))])
 const heads=["帧号","有效","线性读数","方差 × 10⁶","残差 z","一致性","E7 权重","R2 权重","E8 权重"]
 html("inspector",`<div class="label"><h2>逐帧贡献　<span class="tag">(${p.point.join(", ")}) · ${p.channel}</span></h2><b class="teal">${label}</b></div>
 <p>${mobile()?"同一实拍裁块":`取第 1 组观测（种子 ${active().seed}），其余帧即使有效也可能未被选中`}。参考帧 #${ref}，同色位置的线性输出为 E7 ${fmt(m.E7.output,5)}、R2 ${fmt(m.R2.output,5)}、E8 ${fmt(m.E8.output,5)}。</p>${table(heads,rows)}`)
 const trs=$("inspector").querySelectorAll("tbody tr")
 trs[ref].className="ref"
 trs.forEach((r,i)=>["E7","R2","E8"].forEach((key,j)=>{const td=r.children[6+j];td.className="w";td.style.setProperty("--pct",pct(m[key].weights[i]))}))
}
async function pick(evt){
 if(!live||mode==="train")return
 const photo=evt.currentTarget,box=photo.getBoundingClientRect(),[w,h]=dims()
 const x=Math.min(w-1,Math.max(0,Math.floor(w*((evt.clientX-box.left)/box.width+Number(photo.dataset.dx))/zoom)))
 const y=Math.min(h-1,Math.max(0,Math.floor(h*((evt.clientY-box.top)/box.height+Number(photo.dataset.dy))/zoom)))
 const id=++request,s=active(),qs=new URLSearchParams({x,y,scene:s.name||s.id,count:mobile()?s.frames:count,tau})
 text("notice",`复算中　(${x}, ${y})`)
 try{
  const res=await fetch("/pixel?"+qs)
  if(!res.ok)throw Error("point")
  const p=await res.json()
  if(id===request){picked=p;refresh(true)}
 }catch{
  if(id===request)text("notice","复算失败，保留上一个取样点。请检查本地服务。")
 }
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
function profile(s){
 const data=D.profiles[si],cols=["#343d49","#9388b5","#c76122","#08756e"]
 const curves=["truth","E7","R2","E8"].map((m,i)=>{
  const values=m==="truth"?data.truth:data.curves[s.curve.indexOf(sampleRow(m))]
  return {label:m==="truth"?"干净参考":m,color:cols[i],pts:data.positions.map((x,j)=>[x,values[j],data.axis+" = "+x])}
 })
 const residuals=curves.slice(1).map(l=>({...l,pts:l.pts.map(([x,y,h],i)=>[x,y-data.truth[i],h])}))
 const detail=["E0","E7","R2","E8"].map(m=>{
  const r=sampleRow(m)
  return [m,fmt(r.edge_px,3),fmt(r.sign_contrast,4),...[r.shift_r,r.shift_gr,r.shift_gb,r.shift_b].map(n=>num(n,3))]
 })
 return '<div class="grid">'+block("穿过运动边缘的亮度剖面",plot(curves,data.axis+" 坐标 / RAW 像素","成片亮度 Y",1)+
  `<p>取干净参考在 (${s.points.contour.join(", ")}) 的主梯度方向，沿 ${data.axis} 轴穿过轮廓。各曲线先在 RAW 域平均 12 组观测，再统一显色。位置固定，帧数和 τ 跟随上方设置。</p>`)+
  block("同一剖面的亮度误差",plot(residuals,data.axis+" 坐标 / RAW 像素","成片亮度 Y − 干净参考 Y",2)+
  "<p>每个位置都减去干净参考的显示亮度。正值偏亮，负值偏暗。边缘两侧的误差方向有助于辨认偏移和过渡变宽，还需结合上方偏差图判断。</p>")+"</div>"+
  block("静态细节与颜色",table(["方法","边宽","对比度","R","Gr","Gb","B"],detail)+
  "<p>边宽为静态斜边 10% 到 90% 的上升距离，单位为 RAW 像素。对比度取自细字招牌。四个同色平面的数字为平坦灰块上的有符号均值偏移，单位 10⁻³，正值表示偏亮。</p>")
}
function findings(){
 if(mobile()){
  const s=active()
  const ratios=Object.entries(s.regions).map(([k,v])=>[({shoe:"鞋面",pants:"裤腿",flat:"低纹理区域"})[k],v.complete_cells,fmt(v.chroma_mad.R2,6),fmt(v.chroma_mad.E8,6),delta(v.chroma_e8_over_r2)])
  const regs=ratios.length?table(["区域","完整色块","R2 色差 MAD","E8 色差 MAD","相对变化"],ratios):"<p>这一组没有预先设置的色差测量框。可在图上比较固定观察点。</p>"
  const all=phones.map(r=>[r.title,r.frames,fmt(r.metrics.R2.neff[1]),fmt(r.metrics.E8.neff[1]),pct(r.metrics.E8.ref_weight),pct(r.metrics.E8.eligible_ref_ge_95_rate)])
  html("findings",block("局部色差波动",regs+"<p>在共同有效的完整 Bayer 色块上测量色差邻差 MAD。它受纹理、色彩和噪声共同影响，数值降低不能直接推出成片更好。鞋面与裤腿是事后检查区域。</p>")+
  block("参考帧依赖 · 10 组实拍",table(["场景","帧数","R2 有效帧中位数","E8 有效帧中位数","E8 平均参考权重","有辅助时参考 ≥ 95%"],all)+`<p>10 组合计 ${D.phone.support.E8.eligible_sites.toLocaleString()} 个位置有可用辅助帧。参考权重达到 95% 的占比为 E7 ${pct(D.phone.support.E7.eligible_ref_ge_95_rate,3)}、R2 ${pct(D.phone.support.R2.eligible_ref_ge_95_rate,3)}、E8 ${pct(D.phone.support.E8.eligible_ref_ge_95_rate,3)}。高光饱和位置单独标记为无效。</p>`))
  return
 }
 const s=active(),d=D.direct.scenes[si],gates=V.scenes[si].tests,ma=s.matched
 const curves=["R2","E8"].map((label,i)=>({label,color:i?"#08756e":"#c76122",pts:s.curve.filter(r=>r.method===label&&r.count===8).map(r=>[r.wall_sigma*1e3,r.edge_mae*1e3,"τ "+r.tau])}))
 const extras=curves.flatMap(l=>(d.crossings[l.label]||[]).map(v=>({...l,pt:[v.result.wall_sigma*1000,v.result.edge_mae*1000]})))
 const matchRows=curves.flatMap(l=>(d.crossings[l.label]||[]).map(({result:r})=>[l.label,fmt(r.tau,6),num(r.wall_sigma,5),num(r.edge_mae,5)]))
 const simulation=table(["方法","暗墙 σ","边缘偏差","边缘 σ","运动区偏差","移动暗部 σ","RAW PSNR","亮度 SSIM"],cfg.methods.map(k=>{
  const r=sampleRow(k)
  return [k,num(r.wall_sigma),num(r.edge_mae),num(r.edge_sigma),num(r.motion_mae),num(r.dark_sigma),fmt(r.psnr_db)+" dB",fmt(r.ssim_y,4)]
 }))
 const labels=["同噪声边缘偏差比 · 预案","运动边缘噪声比","运动区域偏差比","运动边缘偏差比","暗墙噪声比","移动暗部噪声比","静态边宽增量 / px","招牌对比度比","运动区有效帧数","运动区参考权重 ≥ 95% 的占比"]
 const checks=Object.entries(gates).map(([k,v],i)=>[labels[i],fmt(v.value,4),(k.endsWith("_min")?"≥ ":"≤ ")+fmt(v.limit,2),`<b class="${v.passed?"good":"bad"}">${v.passed?"通过":"未通过"}</b>`])
 const t=s.paired
 html("findings",block(`当前设置 · ${count} 帧，τ ${tau}`,simulation+
 `<p>每项汇总 12 组独立噪声。前五列数值以线性 RAW 的 10⁻³ 为单位。偏差为重复均值与真值之差的绝对值，σ 为重复间标准差。E0 固定单帧。R2 和 E7 调节残差门宽，E8 调节网络输出温度。</p>`)+
 `<div class="grid">`+block("相同暗墙噪声下的运动边缘",plot(curves,"暗墙 σ × 10³","边缘偏差 × 10³ · 对数刻度",2,extras)+
 `<p>连线按 τ 由小到大排列。R2 曲线折返，按暗墙 σ 排序会连接原本相隔很远的扫描点。预案插值给出 <b>${delta(ma?.ratio)}</b>，不能据此断定 E8 在同等降噪下占优。</p>
 ${table(["事后复算","τ","暗墙 σ × 10³","边缘偏差 × 10³"],matchRows)}
 <p class="note">保持原目标 σ × 10³ = ${ma?num(ma.sigma,5):"—"}，沿相邻 τ 区间二分，重新融合全部 12 组观测。容差为目标值的 ${pct(D.direct.target_relative_tolerance)}。<b>实测边缘偏差变化 ${delta(d.ratio)}</b>。复核结果不参与正式验收。</p>`)+
 block("固定验收 · 8 帧，τ 1",table(["项目","结果","要求","判定"],checks)+
 `<p>比值为 E8 / R2。${s.role==="holdout"?"两个独立场景各自需要通过全部十项。":"夜市用于选择训练轮次，不计入独立测试。"}预案插值与默认点分开判定。暗墙噪声比的配对标准误为 ${fmt(t.wall_sigma.ratio_se,4)}，运动边缘偏差比为 ${fmt(t.edge_mae.ratio_se,4)}。</p>
 <p>运动区输出与参考读数完全相等的比例为 ${pct(s.collapse.ref_only_rate,3)}。观测之间的相关性会影响有效帧数的解释。</p>`)+"</div>"+profile(s))
}
function training(){
 const t=D.training,best=t.history[t.selected],initial=t.history[0],timing=D.timing
 text("title","从第 0 轮到第 "+t.selected+" 轮")
 text("intro","只监督融合后的线性 RAW。训练、选轮与测试按完整场景隔离，冻结模型后再查看新画面。")
 html("status",`<span class="flag other">${t.parameters} 个参数 · CPU</span>`)
 const lines=["train","validation"].map((k,i)=>({label:i?"验证损失":"训练损失",color:i?"#07746f":"#bf5d23",pts:t.history.map(r=>[r.epoch,r[k],"第 "+r.epoch+" 轮"])}))
 const scores=B.scenes.map((s,i)=>{const z=D.analysis.scenes[i].initial,r=s.rows[2],e=s.rows[3];return [s.title,fmt(z.psnr_db),fmt(r.psnr_db),fmt(e.psnr_db),fmt(e.psnr_db-z.psnr_db)]})
 const keys=["decode","calibration","local","fusion_E8","isp","total"]
 const durations=["median_ms","p90_ms"].map((k,i)=>[i?"P90":"中位",...keys.map(x=>fmt(D.full[k][x]))])
 const times=timing.scenes.map(s=>[s.title,`${s.width} × ${s.height}`,s.frames,...["E7","R2","E8"].map(k=>fmt(s.methods[k].median_ms)),fmt(s.methods.E8.p90_ms),fmt(s.e8_over_r2)+"×"])
 html("training",`<section class="numbers">${metric("单色训练样本",t.patches.train,"4 幅画面 · 24 组连拍")}${metric("验证样本",t.patches.validation,"夜市街口 · 4 组连拍")}${metric("验证损失",fmt(best.validation,5),`初始值 ${fmt(initial.validation,5)}`)}${metric("训练峰值工作集",fmt(t.hardware.peak_wset_mib,1)+" MiB",`本次训练 ${fmt(t.elapsed_s,1)} 秒`)}</section>
 <div class="grid">${block("固定 14 轮 · 按验证损失选轮",plot(lines,"轮次","损失",3)+`<p>第 0 轮为初始化。训练损失为批次更新过程中的平均值，验证损失使用每轮结束时的固定模型。选择第 1 至 14 轮中验证损失最低的检查点。</p>`)}
 ${block("权重学习带来了什么",table(["场景","第 0 轮","R2","第 14 轮","训练增益"],scores)+`<p>表内为全图有效区的 RAW PSNR，单位 dB。训练增益相对第 0 轮，两者使用相同网络与投影。全图误差不能代替运动边缘、静态噪声和退化检查。</p>
 <h3>输入与约束</h3><p>网络只看同色残差、局部细节、方差、一致性及参考标记。3 × 3 卷积提取周围残差，逐点网络输出置信度。无效和饱和位置遵循原有规则，输出只由同一位置的观测加权得到。</p>`)}
 </div>`+
 block("单线程融合耗时 · 毫秒",table(["场景","RAW 尺寸","帧数","E7 中位","R2 中位","E8 中位","E8 P90","E8 / R2"],times)+`<p>${timing.hardware.cpu}。每种方法预热 ${timing.warmup} 次，轮换计时 ${timing.rounds} 次。使用固定投影，包含权重文件读取、特征构造和推理，未计入文件解码、配准或显色。</p>`)+
 block("实拍完整处理 · 毫秒",table(["统计","DNG 解码","校正","配准","E8 融合","显色","总耗时"],durations)+
 `<p>从 ${D.full.title} 的 ${D.full.frames} 帧原始 DNG 重新处理 ${D.full.rounds} 轮。每轮成片与存档逐字节相同。耗时按阶段分别汇总，总耗时单独测量。</p>`)+
 block("模型与可复现记录",`<p>${t.torch} · Python ${t.hardware.python} · OpenCV ${t.hardware.opencv} · 固定随机种子 ${cfg.training.init_seed}。权重保存在 <code>models/e8.json</code>，部署仅依赖 NumPy 与 OpenCV。</p><p>SHA-256　<code>${t.model_sha256}</code></p>`))
}
reset()
