(()=>{
"use strict";
const $=id=>document.getElementById(id), data=JSON.parse($("data").textContent);
const {bench,phone,diagnosis,timing,verdict}=data, cfg=bench.config;
const names={E0:"单张参考",E7:"原始基线",R1:"多帧中心",R2:"同色邻域引导",truth:"干净真值"};
const methods=["E7","R1","R2"], scenes=["ferry","market","tram","rain"];
const spotNames={contour:"轮廓",dark:"移动暗部",motion:"遮挡",wall:"暗墙",sign:"细字",detail:"细节",shadow:"对照区"};
const layers={sample:"单次成片",sigma:"噪声 σ",bias:"平均偏差",neff:"有效帧数"};
const realLayers={sample:"实拍成片",delta:"差分 ×8",neff:"有效帧数",fallback:"回退位置"};
const number=(v,p=2)=>Number.isFinite(v)?v.toFixed(p):"—";
const pct=(v,p=1)=>number(100*v,p)+"%", diff=v=>(v>0?"+":"")+pct(v,2);
const pad=n=>String(n).padStart(2,"0"), text=(id,t)=>{$(id).textContent=t;};
const clamp=(v,n)=>Math.max(0,Math.min(Math.floor(v),n-1));
const active=(b,x)=>b.setAttribute("aria-pressed",String(x));
const safe=(root,tag,t,cls="")=>{const e=document.createElement(tag);e.className=cls;e.textContent=t;root.append(e);return e;};
const clear=id=>$(id).replaceChildren();
function table(id,list,heading=false,cls=""){
  const tr=safe($(id),"tr","",cls);
  list.forEach(t=>safe(tr,heading?"th":"td",t));return tr;
}
function button(id,label,val,fn){
  const b=safe($(id),"button",label);b.value=val;b.onclick=()=>fn(val);return b;
}
function mark(id,key){for(const b of $(id).children)active(b,b.value===key);}
function warning(t){$("error").hidden=!t;text("error",t);}
const local=/^https?:$/.test(location.protocol);
const shots=[];
let record,real=false,key,W,H,ref,frames,mode="sample",zoom=4,X,Y,selected,serial=0,request;
function renderPhoto(){
  const container=$("shot").content.firstElementChild.cloneNode(true),q=t=>container.querySelector(t);
  const shot={container,full:q(".full"),crop:q(".crop"),img:q("img"),pin:q(".full i"),
              canvas:q("canvas"),title:q("b"),small:q("small")};
  shot.img.onload=paint;
  shot.img.onerror=()=>warning("无法读取图像。请将报告与原有的 benchmark 和 phone 子目录一起保留。");
  shot.full.onclick=e=>{
    const rect=shot.full.getBoundingClientRect();pick((e.clientX-rect.left)*W/rect.width,(e.clientY-rect.top)*H/rect.height);
  };
  shot.crop.onclick=e=>{
    const rect=shot.canvas.getBoundingClientRect();pick((e.clientX-rect.left-shot.dx)/zoom,(e.clientY-rect.top-shot.dy)/zoom);
  };
  shot.full.onkeydown=shot.crop.onkeydown=e=>{
    const step={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
    if(step){e.preventDefault();pick(X+step[0],Y+step[1]);}
  };
  $("photos").append(container);shots.push(shot);
}
function paint(){
  if(!record||!Number.isFinite(X))return;
  text("xy","X "+X+"　Y "+Y);mark("spots",selected);
  for(const b of $("zoom").children)active(b,Number(b.dataset.z)===zoom);
  for(const shot of shots){
    const {pin,img,canvas}=shot;
    pin.style.left=(X+.5)/W*100+"%";pin.style.top=(Y+.5)/H*100+"%";
    const width=canvas.clientWidth,height=canvas.clientHeight;
    if(!width||!height)continue;
    canvas.width=width;canvas.height=height;
    const g=canvas.getContext("2d");g.fillStyle="#091016";g.fillRect(0,0,width,height);
    if(!img.complete||!img.naturalWidth)continue;
    shot.dx=Math.round(width/2-(X+.5)*zoom);shot.dy=Math.round(height/2-(Y+.5)*zoom);
    g.imageSmoothingEnabled=false;g.drawImage(img,shot.dx,shot.dy,W*zoom,H*zoom);
  }
}
function compare(){
  mark("layers",mode);
  $("leftBox").hidden=real||mode!=="sample";
  $("left").disabled=mode!=="sample";
  const left=real||mode!=="sample"?"E7":$("left").value;
  const titles=real?realLayers:layers;
  for(const [i,m] of [left,"R1","R2"].entries()){
    const shot=shots[i],diagnostic=real&&i===1&&mode!=="sample";
    const image=real?"phone/"+key+"/"+(diagnostic?mode:m)+".png":
      "benchmark/"+key+"/"+(m==="truth"?"truth":mode+"_"+m)+".png";
    const title=diagnostic?(mode==="delta"?"|R2 − R1| · 差分":"R2 · "+titles[mode]):
      m==="truth"?"干净真值":m+" · "+names[m];
    shot.title.textContent=title;shot.title.className=diagnostic?"":m;
    shot.small.textContent=diagnostic?"诊断图":m==="truth"?"参考时刻":mode!=="sample"&&!real?
      titles[mode]:((m==="E0"?1:frames)+" 帧");
    shot.img.alt=title+"　"+record.title;
    shot.full.setAttribute("aria-label",title+"全图");shot.crop.setAttribute("aria-label",title+"局部");
    if(shot.img.getAttribute("src")!==image)shot.img.src=image;
  }
  const scale=real?{sample:"同一窗口 · 统一显色",delta:"中图越亮，变化越大",neff:"中图 0 – "+frames+" 帧",fallback:"中图白色为仅参考回退"}:
    {sample:"相同噪声 · 种子 "+record.seed,sigma:"0 – 0.025",bias:"0 – 0.025",neff:"0 – 8 帧"};
  $("scale").className="right"+((mode==="neff"||mode==="sigma"||mode==="bias")?" map":"");
  text("scale",scale[mode]);
  const hints=real?{sample:"图像切换不改变配准、曝光与白平衡。",delta:"中图显示显色后绝对差的 8 倍。",neff:"中图显示 R2 的有效帧数。",fallback:"白点保留参考原读数，高光无效点不计为回退。"}:
    {sample:"首组噪声抽样，所有方法统一显色。",sigma:"各位置跨 12 次噪声重复的样本标准差。",bias:"12 次线性输出均值与真值之差的绝对值。",neff:"各位置跨 12 次重复的平均有效帧数。"};
  text("caption",hints[mode]+"点图同步放大，方向键逐像素移动。"+(!real&&mode!=="sample"?"未评分位置置零，逐帧表始终对应首个种子。":""));
  paint();
}
function paintProbe(p,origin){
  $("pixel").hidden=false;
  text("site","("+p.point.join(", ")+")　·　"+p.channel+"　·　"+origin);
  clear("weights");clear("evidence");
  for(const m of methods){
    const v=p.methods[m],box=safe($("evidence"),"div","","probe");
    safe(box,"b",m,m);
    for(const [label,value] of [["参考",pct(v.ref_weight)],["有效帧",number(v.neff,3)],["输出",number(v.output,6)]]){
      const span=safe(box,"span",label+" ");safe(span,"strong",value);
    }
  }
  for(let i=0;i<frames;i++){
    const ok=p.valid[i]&&!p.invalid;
    const tr=table("weights",["#"+pad(i)+(i===ref?"　参考":!p.valid[i]?"　无效":""),
      number(p.values[i],6),number(p.variance[i]*1e6),i===ref?"—":number(p.fb[i],3),
      i===ref?"1.000":number(p.consistency[i],3),ok?number(p.z[i]):"—"],false,i===ref?"ref":ok?"":"muted");
    for(const m of methods){
      const w=p.methods[m].weights[i],td=safe(tr,"td",pct(w,2),"w "+m);
      safe(td,"i","").style.width=100*w+"%";
    }
  }
  const note=p.invalid?"参考已剪切，所有权重归零。保留原始显示值，无法由该点证明高光恢复。":
    p.methods.R2.fallback?"所有辅助观测都没有贡献，R2 逐位保留有效参考。":
    "z 为各帧相对单张参考的标准化残差。R2 还计算同色邻域引导值，z 不能单独决定最终权重。";
  text("pointNote",note+"　"+(real?"线性读数含校正增益，可能超过 1。":"读数来自首个种子 "+record.seed+"，σ 和偏差按 12 次重复计算。"));
}
async function pick(x,y){
  X=clamp(x,W);Y=clamp(y,H);const token=++serial;
  selected=Object.keys(record.points).find(k=>record.points[k][0]===X&&record.points[k][1]===Y);
  paint();if(request)request.abort();
  if(selected){paintProbe(record.probes[selected],selected==="posthoc"?"事后排查点":"预设点");return;}
  $("pixel").hidden=true;text("site","("+X+", "+Y+")");text("pointNote","");
  if(!local){text("pointNote","此处已同步放大。离线页可查预设点，双击 NightBurst-Contour.bat 可查看任意点的逐帧权重。");return;}
  request=new AbortController();text("pointNote","正在读取该位置的配准观测与融合权重…");
  try{
    const res=await fetch("/pixel?"+new URLSearchParams({scene:key,x:X,y:Y}),{signal:request.signal});
    if(!res.ok)throw Error("重算未通过校验");
    const p=await res.json();
    if(token===serial)paintProbe(p,"现场复算");
  }catch(err){
    if(token===serial&&err.name!=="AbortError")text("pointNote","无法读取这一点。请检查本机服务和实验存档，已隐藏旧坐标的权重。");
  }
}
function card(label,value,cls=""){
  const box=safe($("cards"),"div","","reading");
  safe(box,"small",label);safe(box,"strong",value,cls);
}
function cost(k){return timing.scenes.find(s=>s.name===k);}
function result(m){return record.rows.find(s=>s.method===m);}
function info(){
  clear("cards");text("title",record.title);
  text("role",real?record.category:record.role==="holdout"?"留出场景":"开发场景");
  text("spec",W+" × "+H+"　·　"+frames+" 帧　·　参考 #"+pad(ref)+"　·　τ = 1　·　"+(real?"手机 DNG　·　R2 全窗统计":"RGGB 合成　·　R2 相对 R1"));
  if(real){
    const m=record.metrics.R2;
    card("有效帧数中位",number(m.neff[1]),"R2");card("平均参考权重",pct(m.ref_weight));
    card("参考回退率",pct(m.fallback_rate,2));card("无效占比",pct(m.invalid_rate,2));
    let message="全窗统计对应 R2。这组实拍已在前两轮看过，缺少干净真值，不能用区域波动推断细节是否准确。";
    if(record.regions.shoe){
      const p=record.probes.posthoc.methods;
      message="鞋面 ("+record.points.posthoc.join(", ")+") 的参考权重从 R1 的 "+pct(p.R1.ref_weight)+" 降到 R2 的 "+pct(p.R2.ref_weight)+
      "，有效帧数从 "+number(p.R1.neff,3)+" 增至 "+number(p.R2.neff,3)+"。鞋面框色差邻差的中位绝对偏差下降 "+pct(1-record.regions.shoe.chroma_r2_over_r1,2)+"，该点仍可见偏紫。";
    }else if(record.probes.posthoc)message="「饱和高光」点的参考读数已剪切。三种方法都保留显示值，所有帧的融合权重为零。";
    text("finding",message);return;
  }
  const changes=record.paired;
  for(const [k,label] of [["edge_sigma","轮廓噪声"],["motion_mae","运动偏差"],["dark_sigma","暗部噪声"]]){
    const ratio=changes[k].ratio;card(label,diff(ratio-1),ratio<1?"R2":"warning");
  }
  card("融合加速",number(cost(key).r1_over_r2)+"×","R2");
  const a=changes.edge_mae.ratio-1,d=verdict.scenes.find(s=>s.name===key);
  text("finding","R2 相对 R1 的轮廓噪声变化为 "+diff(changes.edge_sigma.ratio-1)+"，配对标准误 "+number(100*changes.edge_sigma.ratio_se)+
       " 个百分点。轮廓偏差"+(a>0?"增加 ":"下降 ")+pct(Math.abs(a),2)+"。"+(record.role==="holdout"?
       "本景 "+Object.values(d.checks).filter(Boolean).length+" 项通过，共 10 项。":"本景参与过开发，不计入留出验收。"));
}
function selectScene(id){
  key=id;record=bench.scenes.find(s=>s.name===id);real=!record;
  if(real){record=phone.scenes.find(s=>s.id===id);$("phone").value=id;}
  [W,H]=real?record.roi.slice(2):cfg.size;frames=real?record.frames:cfg.frames;ref=real?record.ref:cfg.ref;
  $("photos").style.setProperty("--aspect",W+"/"+H);
  mode="sample";zoom=real?2:4;$("left").value="E7";
  mark("scenes",key);active($("real"),real);warning("");
  clear("layers");clear("spots");
  for(const [k,label] of Object.entries(real?realLayers:layers))button("layers",label,k,v=>{mode=v;compare();});
  const points=real?["posthoc","detail","shadow"]:["contour","motion","dark","sign","wall"];
  for(const k of points)if(k in record.points)button("spots",spotNames[k]||(record.regions.shoe?"鞋面彩点":"饱和高光"),k,
       v=>pick(...record.points[v]));
  const first=points.find(k=>k in record.points);
  info();compare();pick(...record.points[first]);quality();
}
function rule(label,value,good){
  const b=safe($("rules"),"div","","rule");safe(b,"span",label);safe(b,"b",value);safe(b,"span",good?"通过":"未过",good?"ok":"warning");
}
function quality(){
  clear("columns");clear("metrics");$("accept").hidden=real;
  text("qualityTitle",real?"全窗实拍统计":"同一测量区域的画质比较");
  text("qualityNote",real?"仅观察 · 无干净真值":"线性 RAW · 12 组配对重复");
  if(real){
    table("columns",["方法","有效帧数 P10","中位数","P90","平均参考权重","仅参考回退","无效比例"],true);
    for(const m of methods){
      const a=record.metrics[m];table("metrics",[m,...a.neff.map(x=>number(x)),pct(a.ref_weight,2),pct(a.fallback_rate,2),pct(a.invalid_rate,2)],false,m);
    }
    text("definition","有效帧数反映权重的集中程度。以上统计取同一窗口，实拍没有独立的干净真值或新的盲评。");return;
  }
  table("columns",["方法","轮廓 σ","轮廓偏差","运动偏差","暗部 σ","暗墙 σ","斜边 px","细字对比","运动有效帧","PSNR dB"],true);
  for(const r of record.rows){
    table("metrics",[r.method,...[r.edge_sigma,r.edge_mae,r.motion_mae,r.dark_sigma,r.wall_sigma].map(x=>number(x,6)),
      number(r.edge_px,3),number(r.sign_contrast,4),number(r.motion_neff),number(r.psnr_db)],false,r.method);
  }
  text("definition","σ 为逐位置跨重复的标准差均值。偏差先取逐像素均值，再与干净参考做绝对差。轮廓带有 "+record.pixels.moving_edge.toLocaleString("zh-CN")+
       " 个采样点，运动扫过区有 "+record.pixels.motion.toLocaleString("zh-CN")+" 个。两者范围不同，偏差可以向相反方向变化。");
  const d=verdict.scenes.find(s=>s.name===key),g=d.checks,a=result("R1"),b=result("R2"),c=result("E7");
  text("score",Object.values(g).filter(Boolean).length+" / "+Object.keys(g).length);clear("rules");
  for(const [k,l] of [["edge_sigma","轮廓 σ 至少降低 5%"],["edge_mae","轮廓偏差增加 ≤ 15%"],["motion_mae","运动偏差增加 ≤ 10%"],
      ["dark_sigma","暗部 σ 增加 ≤ 3%"],["wall_sigma","暗墙 σ 增加 ≤ 5%"]])rule(l,diff(b[k]/a[k]-1),g[k]);
  rule("运动偏差不高于 E7",diff(b.motion_mae/c.motion_mae-1),g.motion_vs_e7);
  rule("斜边展宽 ≤ 0.10 px",number(b.edge_px-a.edge_px,3)+" px",g.edge_px);
  rule("细字对比度保留 ≥ 98%",pct(b.sign_contrast/a.sign_contrast,2),g.sign_contrast);
  rule("运动区有效帧数 ≥ 1.5",number(b.motion_neff),g.motion_neff);
  rule("融合加速 ≥ 2 倍",number(cost(key).r1_over_r2)+"×",g.fusion_speed);
  drawProfile();
}
function drawProfile(){
  const s=$("profile"),p=record.profile,u=p.positions;
  const pos=i=>40+i/(u.length-1)*500,y=v=>211-v/255*189;
  function draw(tag,attrs,value=""){
    const t=document.createElementNS("http://www.w3.org/2000/svg",tag);
    for(const [k,v] of Object.entries(attrs))t.setAttribute(k,v);t.textContent=value;s.append(t);
  }
  s.replaceChildren();
  for(let i=0;i<=4;i++){
    const j=Math.round(i*(u.length-1)/4),v=255*i/4;
    draw("path",{d:"M 40 "+y(v)+" H 540",stroke:"#2d3a44"});
    draw("text",{x:32,y:y(v)+4,"text-anchor":"end"},Math.round(v));
    draw("text",{x:pos(j),y:230,"text-anchor":"middle"},u[j]);
  }
  const at=pos(u.indexOf(p.centre));
  draw("path",{d:"M "+at+" 22 V 211",stroke:"#607485","stroke-dasharray":"2 3"});
  for(const m of [...methods,"truth"]){
    draw("polyline",{points:p[m].map((v,i)=>pos(i)+","+y(v)).join(" "),stroke:m==="truth"?"#e8f2f6":"var(--"+m+")",
       "stroke-width":m==="truth"?1.6:2.2,"stroke-dasharray":m==="truth"?"4 3":"none","stroke-linejoin":"round",fill:"none"});
  }
  text("profileInfo","穿过固定轮廓点 ("+record.points.contour.join(", ")+")，沿 "+p.axis+" 轴取样。横轴为 RAW 像素坐标，纵轴为 0–255 显色亮度。先对 12 次线性结果求均值，再统一显色。此图不随放大窗口移动。");
}
function performance(){
  text("machine",timing.hardware.cpu+"　·　OpenCV 单线程　·　OpenCL 关闭");
  for(const id of [...scenes,timing.full.name]){
    const s=cost(id),row=safe($("times"),"div","","timeRow");
    safe(row,"span",s.title);const bars=safe(row,"div","");
    const max=Math.max(...methods.map(m=>s.methods[m].median_ms));
    for(const m of methods){
      const v=s.methods[m],bar=safe(bars,"div","","stripe "+m);
      safe(bar,"i","").style.setProperty("--share",v.median_ms/max*78+"%");
      safe(bar,"span",number(v.median_ms));bar.title=m+" · P90 "+number(v.p90_ms)+" 毫秒";
    }
    safe(row,"b",number(s.r1_over_r2)+"×",s.r1_over_r2>=2?"R2":"E7");
  }
  const vals=timing.full.median_ms;text("elapsed",number(vals.total/1000,3));
  for(const [k,label] of Object.entries({decode:"读取与解码",calibration:"校准",local:"配准",fusion_R2:"融合",isp:"显色"})){
    const row=safe($("stages"),"div","","stage");
    safe(row,"span",label);safe(safe(row,"div",""),"i","").style.width=100*vals[k]/vals.total+"%";
    safe(row,"span",number(vals[k],1)+" ms","mono");
  }
}
function analysis(){
  for(const [m,label] of Object.entries({E7:"E7 原始基线",GUARD:"R1 只加局部保护",MIX:"R1 仅自适应混合",R1:"R1 完整",
                                   no_guide:"R2 关闭引导",no_guard:"R2 关闭保护",R2:"R2 完整"})){
    const cells=[label];
    for(const scene of ["tram","rain"]){
      const a=diagnosis.rows.find(r=>r.name===scene&&r.region==="edge"&&r.method===m);
      const s=bench.scenes.find(r=>r.name===scene);
      const b=[...s.rows,...s.ablations].find(r=>r.method===m);
      cells.push(number(a?a.sigma:b.edge_sigma,6),number(a?a.bias_mae:b.edge_mae,6),pct(a?a.ref_weight:b.edge_ref_weight));
    }
    table("controls",cells,false,methods.includes(m)?m:"");
  }
}
function init(){
  text("live",local?"本机复算 · 任意位置可查":"离线模式 · 仅预设位置有逐帧记录");
  text("verdict","留出验收 "+verdict.successful+" / "+verdict.holdouts+"　·　默认 E7");
  for(const id of scenes){
    const s=bench.scenes.find(a=>a.name===id);button("scenes",s.title,id,selectScene);
  }
  for(const [i,s] of phone.scenes.entries())$("phone").add(new Option(pad(i+1)+" "+s.title,s.id));
  $("real").onclick=() =>selectScene($("phone").value);$("phone").onchange=()=>selectScene($("phone").value);
  $("left").onchange=compare;$("reset").onclick=()=>selectScene(key);
  for(const b of $("zoom").children)b.onclick=()=>{zoom=Number(b.dataset.z);paint();};
  for(let i=0;i<3;i++)renderPhoto();
  const watcher=new ResizeObserver(paint);shots.forEach(s=>watcher.observe(s.canvas));
  performance();analysis();text("hash",data.signature);selectScene("ferry");
}
try{init();}catch(err){warning("无法读取实验记录 · "+err.message);throw err;}
})();
