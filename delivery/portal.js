"use strict";
(() => {
 const D=window.NIGHTBURST
 if (!D) return
 const $=id=>document.getElementById(id)
 const write=(id,s)=>{$(id).textContent=s}
 const put=(id,s)=>{$(id).innerHTML=s}
 const fmt=(x,d=2)=>Number(x).toFixed(d)
 const percent=(x,d=2)=>fmt(x*100,d)+"%"
 const signed=(x,d=2)=>(x>0?"+":"")+fmt(x,d)
 const frac=x=>signed((x-1)*100)+"%"
 const pad=i=>"#"+String(i).padStart(2,"0")
 const milli=x=>fmt(x*1000,4)
 const labels={motion:"行人经过",wall:"暗墙",sign:"招牌细字",shoe:"鞋面彩点",detail:"衣物细节",shadow:"阴影"}
 const pages=[["demo","像素对比"],["metrics","定量复测"],["library","实验目录"]]
 const splits=[["test","常规 · 咖啡店"],["dev","开发 · 便利店"],["unseen","高噪大运动"],["stress","光源闪烁"]]
 const inline=Boolean(D.inline)
 const imageSrc=path=>inline?D.inline[path]:path
 const table=(heads,rows,hot=-1)=>`<div class="scroll"><table><thead><tr>${heads.map(t=>`<th scope="col">${t}</th>`).join("")}</tr></thead><tbody>${rows.map((row,i)=>`<tr class="${i===hot?"highlight":""}">${row.map(v=>`<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`
 const block=(title,body)=>`<section class="paper"><h2>${title}</h2>${body}</section>`
 let page="demo",scene="street",point="motion",count=8,tau=1,zoom=1,frame=1,split="test"
 const phone=()=>scene==="mobile"
 const source=()=>D.captures[scene]
 const current=()=>source().settings.find(s=>s.count===count&&s.tau===tau)
 const selected=()=>current().points[point]

 function controls(id,items,value,set){
  const el=$(id),hasFocus=el.contains(document.activeElement)
  el.replaceChildren()
  for(const [v,label] of items){
   const b=document.createElement("button")
   b.type="button";b.textContent=label;b.setAttribute("aria-pressed",String(v===value))
   b.onclick=()=>set(v)
   el.append(b)
  }
  if(hasFocus)el.querySelector('[aria-pressed="true"]')?.focus({preventScroll:true})
 }
 function go(p){
  page=p
  pages.forEach(([id])=>{$(id).hidden=page!==id})
  controls("pages",pages,page,go)
  if(page==="demo")draw()
  if(page==="metrics")results()
  if(page==="library")library()
  window.scrollTo(0,0)
 }
 function choose(s,site,mag=1){
  scene=s
  point=site||(phone()?"shoe":"motion")
  zoom=mag;tau=1;count=phone()?9:8
  frame=({motion:1,wall:0,sign:5,shoe:5,detail:0,shadow:1})[point]
  $("raw").parentElement.open=false
 }
 function draw(){
  const a=source(), s=current(), p=selected(), mobile=phone()
  const w=a.width,h=a.height,ref=a.ref
  if(!p.rows[frame]?.selected) frame=count===1?ref:p.rows.find(r=>r.selected&&r.frame!==ref).frame
  write("headline",mobile?"暮色行人，鞋面为何还有彩点？":"夜景连拍，怎样只留下一个行人？")
  write("subtitle",mobile?"手机实拍　·　9 帧 DNG　·　无干净真值":"同一组 8 帧 RAW　·　参考 #03　·　离线回放")
  controls("scenes",[["street","合成街口"],["mobile","手机实拍"]],scene,k=>{choose(k);draw()})
  write("frameLabel",mobile?"原始连拍":"参与帧")
  $("tauBox").hidden=mobile||count===1
  $("count").hidden=mobile
  if(mobile)write("frameLabel","9 帧 · 参考 #04 · τ 1")
  controls("count",[[1,"仅参考帧"],[2,"2 帧"],[4,"4 帧"],[8,"8 帧"]],count,k=>{
   count=k;if(count===1)tau=1;draw()
  })
  controls("tau",[.5,1,2.5].map(i=>[i,String(i)]),tau,k=>{tau=k;draw()})
  controls("zoom",[1,2,4,8].map(i=>[i,i+"×"]),zoom,k=>{zoom=k;draw()})
  const options=mobile?["shoe","detail","shadow"]:["motion","wall","sign"]
  controls("positions",options.map(k=>[k,labels[k]]),point,k=>{
   point=k;frame=({motion:1,wall:0,sign:5,shoe:5,detail:0,shadow:1})[point];draw()
  })
  write("coordinate",`${w} × ${h}　·　(${p.x}, ${p.y})　${p.channel}`)
  const fx=(p.x+.5)/w,fy=(p.y+.5)/h,offset=v=>Math.min(zoom-1,Math.max(0,v*zoom-.5))
  const dx=offset(fx),dy=offset(fy)
  const panels=[["E0","单张参考",pad(ref),a.single],["E2","直接平均",count===1?"无辅助帧":count+" 帧 · 未配准",s.average],
                ["E7","鲁棒融合",count===1?"回到参考帧":count+" 帧 · τ "+tau,s.fused]]
  put("gallery",panels.map(([k,title,note,path])=>`<figure><figcaption class="cap"><div><b>${k}</b>${title}</div><span>${note}</span></figcaption>
   <div class="image" style="aspect-ratio:${w}/${h}"><img draggable="false" src="${imageSrc(path)}" alt="${mobile?"暮色行人":"便利店"} · ${title} · ${note}" style="transform:translate(${-dx*100}%,${-dy*100}%) scale(${zoom})"><span class="marker" aria-hidden="true" style="left:${(fx*zoom-dx)*100}%;top:${(fy*zoom-dy)*100}%"></span></div></figure>`).join(""))
  const why={
   motion:"行人挡住了前两帧的背景。对齐后的读数与参考相差很大，算法会降低它们的权重。",
   wall:"墙面静止，多帧对齐后能共同降噪。点「仅参考帧」可检查丢掉所有辅助帧的代价。",
   sign:"细字笔画只有几个像素。即使位移正确，重采样也能改变亮度。调大门宽会放宽残差筛选。",
   shoe:"鞋面有残留色点。这里的参考帧占了大部分权重，其他帧提供的降噪有限。这是看图后选取的失败点。",
   detail:"看行人的衣物。部分移动区域依然有可对应的辅助帧，权重随局部匹配质量而变化。",
   shadow:"对照同一幅实拍中较暗的区域。有效帧数反映权重的分布，不能直接换算成画质提升。"
  }
  write("site",labels[point])
  write("why",count===1?"已关闭全部辅助帧。三幅图使用同一个参考时刻，没有叠加鬼影，也无法用多帧平均压低噪声。":
      point==="motion"&&count<8?"当前仅使用参考时刻附近的帧。切换到 8 帧，再看 #00 和 #01 如何被降权。":why[point])
  put("quick",[["有效帧数",fmt(p.neff)],["参考权重",percent(p.rows[ref].weight,1)],["线性 RAW",fmt(p.output,5)]].map(([k,v])=>`<div><span>${k}</span><strong>${v}</strong></div>`).join(""))
  write("scope",mobile?"来自 HDR+ 精选集，固定 768 × 512 窗口。对这批实拍做过一次 AI 匿名观察，没有独立人工评分。":"合成示例为便利店，种子 42。三幅图同坐标、同倍率、同显色。放大倍率相对于适应窗口的初始尺寸。定量复测另用四组 320 × 192 输入。")
  bars()
 }
 function bars(){
  const p=selected(), rows=p.rows, ref=source().ref, focus=$("weights").contains(document.activeElement)
  const max=Math.max(...rows.map(r=>r.weight))
  const fmtWeight=x=>x>0&&x<.001?"&lt;0.1%":percent(x,1)
  put("weights",rows.map((r,i)=>`<button class="column ${i===ref?"reference":""} ${r.selected?"":"off"}" aria-pressed="${i===frame}" aria-label="${pad(i)} ${i===ref?"参考帧":""} ${r.selected?percent(r.weight,4):"未选入"}">
   <span>${r.selected?fmtWeight(r.weight):"—"}</span>
   <span class="stem"><i style="height:${100*r.weight/max}%"></i></span><b>${pad(i)}${i===ref?" 参":""}</b></button>`).join(""))
  Array.from($("weights").children).forEach((b,i)=>{b.onclick=()=>{frame=i;bars()}})
  if(focus)$("weights").children[frame].focus({preventScroll:true})
  const q=rows[frame]
  const fields=[["读数",q.valid?fmt(q.value,5):"无效"],["往返误差",fmt(q.fb,2)+" px"],["残差 z",q.selected?fmt(q.z,2):"—"],["权重",percent(q.weight,4)]]
  put("reading",`<strong>${pad(frame)}${frame===ref?" 参考":q.selected?"":" 未选入"}</strong>`+fields.map(([k,v])=>`<span>${k} <em>${v}</em></span>`).join(""))
  put("raw",table(["帧号","状态","线性读数","方差 × 10⁶","往返误差 / px","置信度","残差 z","归一权重"],
   rows.map((r,i)=>[pad(i),i===ref?"参考":!r.selected?"未选入":!r.valid?"无效":"辅助",r.valid?fmt(r.value,6):"—",fmt(r.variance*1e6,3),fmt(r.fb,3),fmt(r.consistency,4),r.selected?fmt(r.z,3):"—",percent(r.weight,5)]),frame)+
   "<p>色柱按该点最大权重定标，橙色为参考帧。原始帧号从零开始。未选入的帧可查看投影读数，权重为零。有效帧数等于归一权重平方和的倒数。线性 RAW 是各读数按权重求和的结果。</p>")
 }
 function results(){
  controls("splits",splits,split,k=>{split=k;results()})
  const s=D.scenes.find(r=>r.split===split)
  const [e0,e2,short,,e7]=s.rows
  const tile=(key,n,about,style="")=>`<div class="tile ${style}">${key}<strong>${n}</strong>${about}</div>`
  const stats=tile("暗墙噪声 σ",frac(e7.wall_sigma/e0.wall_sigma),"E7 八帧相对 E0 单帧")+
      tile("运动区平均绝对偏差",frac(e7.motion_mae/e2.motion_mae),"E7 八帧相对 E2 直接平均")+
      tile("运动区平均有效帧数",fmt(e7.motion_neff),"E7 八帧 · 参考独占时为 1")+
      tile("全图 RAW PSNR",signed(e7.psnr_db-e0.psnr_db)+" dB","E7 八帧相对 E0 单帧","cost")
  const rows=s.rows.map(r=>[r.method+" · "+r.count+" 帧",milli(r.wall_sigma),milli(r.motion_mae),fmt(r.motion_neff),fmt(r.edge_px,3),fmt(r.sign_contrast,4),fmt(r.psnr_db,3),fmt(r.ssim_y,4)])
  const m=s.matched, comp=["E1","E5","E6","E7"].map(k=>[k,milli(m.interpolated[k].motion_mae),fmt(m.interpolated[k].edge_px,3),fmt(m.interpolated[k].sign_contrast,4)])
  put("measurements",`<div class="tiles">${stats}</div>`+
   block("固定设置 · 参考 #03，门宽 τ = 1", table(["方法与帧数","暗墙 σ","运动偏差","运动有效帧数","斜边宽度 / px","招牌对比度","PSNR / dB","SSIM"],rows,4)+
   `<p>σ 与运动偏差均放大 1,000 倍。先在每个采样位置计算跨 8 次观测的标准差，或观测均值相对干净参考的绝对差，再对区域求平均。运动偏差还会受到模糊和错位影响。</p>
   <p class="callout">从 2 帧加到 8 帧，暗墙 σ 从 ${milli(short.wall_sigma)} 降到 ${milli(e7.wall_sigma)}，运动偏差却从 ${milli(short.motion_mae)} 升到 ${milli(e7.motion_mae)}。单帧本身没有叠加鬼影，运动偏差为 ${milli(e0.motion_mae)}。</p>`)+
   '<div class="pair">'+block("相近噪声下的比较",`<p>以共有范围的中点为目标，暗墙 σ × 1,000 为 ${milli(m.sigma)}。以下来自原参数扫描曲线的线性插值，未新增测量。</p>`+
   table(["方法","运动偏差 × 10³","斜边宽度 / px","招牌对比度"],comp,3)+
   "<p>E1 是单帧空间降噪，E5 使用固定差值尺度，E6 按噪声归一化，E7 再检查往返一致性。偏差越小越好。</p>")+
   block("这些数值从哪里来",`<p>本页用 320 × 192 的受控合成画面。当前种子 ${s.seeds[0]}–${s.seeds.at(-1)}。四个变体共享场景布局，重复加噪不能当作多台相机的独立测试。</p>
   <p>重新生成 ${D.bursts} 组输入，复算 ${D.draws} 份结果。有效位置用读数和权重重建 RAW 时，最大绝对误差为 ${D.error.toExponential(3)}。</p>
   <p>当前 E7 八帧结果在有效参考位置的回退比例为 ${percent(e7.fallback_rate,5)}。有效帧数只衡量权重集中程度，无法直接换算为降噪倍数。</p>
   <p>实拍只做同窗口对照。十组实拍均没有干净真值，未用于计算这里的 PSNR 或 SSIM。</p>`)+"</div>")
 }
 function library(){
  write("libraryNote",inline?"这是单文件演示版。完整离线包收录下方 11 份报告、源码和复现说明。":"九个阶段均已完成程序复核。选择下方条目可打开离线报告。")
  const links=D.catalog.map(({title,note,file,vote},i)=>{
   const content=`<span class="no">${String(i+1).padStart(2,"0")}</span><div><strong>${title}</strong><p>${note}</p></div><em>${vote||""}${inline?"":" ↗"}</em>`
   return inline?`<div class="report">${content}</div>`:`<a class="report" href="${file}" target="_blank" rel="noopener">${content}</a>`
  }).join("")
  const more=inline?"":`<div class="downloads">${D.links.map(([label,file])=>`<a href="${file}" target="_blank" rel="noopener">${label} ↗</a>`).join("")}</div>`
  put("catalog",block("11 份报告 · 从街口到小目标",`<p>右侧分数指通过各自全部门槛的留出场景数。不同阶段使用不同画面和标准，分数不能直接排名。默认工作台保留 E7。</p><div class="reports">${links}</div>`)+
   block("复现与现场演示",`<p>本页回放已保存的设置。完整仓库中运行 <code>run.bat demo --open</code> 可在街景任意点取样。读取手机原片或复算历史档案需按说明准备数据。</p>
    <p>程序化合成画面有干净真值。手机实拍来自 Google HDR+ 精选集，同一连拍的算法对照共用固定窗口与显示参数。已知限制包括快速运动模糊、混合边缘，以及所有帧都饱和的高光。</p>${more}`))
 }
 const steps=[
  ["0:00–0:30","看同一街口的单帧、直接平均和 E7。先找平均图里的多道人影。","street","motion",1],
  ["0:30–1:10","放大暗墙。切换到仅参考帧，注意有效帧数和噪声怎样变化。","street","wall",4],
  ["1:10–2:05","看行人刚走过的区域。比较 #01 和 #07 的读数与权重。","street","motion",4],
  ["2:05–2:50","对准招牌细字，检查 #05 的往返误差和残差，试着改变门宽。","street","sign",4],
  ["2:50–4:10","进入定量复测。比较 2、4、8 帧，再看同噪声下的运动偏差。","metrics"],
  ["4:10–5:00","回到手机实拍，看鞋面色点和参考帧占比，说明实拍结论的边界。","mobile","shoe",4]
 ]
 for(const [time,label,s,k,z] of steps){
  const b=document.createElement("button")
  b.innerHTML=`<b>${time}</b><span>${label}</span>`
  b.onclick=()=>{$("tour").close();if(s==="metrics"){split="test";go("metrics")}else{choose(s,k,z);go("demo")}}
  $("steps").append(b)
 }
 $("guide").onclick=()=>$("tour").showModal()
 $("close").onclick=()=>$("tour").close()
 $("reset").onclick=()=>{choose(scene);draw()}
 go("demo")
 $("loading").hidden=true
})()
