(()=>{
"use strict";
const $=id=>document.getElementById(id), all=(q,root=document)=>Array.from(root.querySelectorAll(q));
const data=JSON.parse($("data").textContent), cfg=data.bench.config;
const names={E0:"单张参考",E1:"单帧滤波",E5:"固定阈值",E7:"参考帧门控",CTR:"只用多帧中心",GUARD:"只加局部保护",R1:"中心与局部保护"};
const roles={development:"开发场景",holdout:"留出场景",regression:"回归场景"};
const labels={dev:"便利店",tram:"夜班电车",rain:"雨夜书店",flicker:"灯光闪烁"};
const order=["tram","rain","dev","flicker"];
const num=(x,p=2)=>Number.isFinite(x)?x.toFixed(p):"—";
const delta=(a,b)=>a?(b/a-1)*100:NaN;
const pct=(v,n=1)=>Number.isFinite(v)?(v>0?"+":"")+num(v,n)+"%":"—";
const less=(a,b)=>delta(a,b)<0?"减少 "+num(-delta(a,b),2)+"%":"增加 "+num(delta(a,b),2)+"%";
const txt=(id,v)=>{$(id).textContent=v;};
const clamp=(v,lo,hi)=>Math.min(hi,Math.max(lo,v));
function element(parent,tag,text,cls=""){
  const q=document.createElement(tag);q.className=cls;q.textContent=text;parent.append(q);return q;
}
function row(parent,values,tag="td",colors=[]){
  const tr=element($(parent),"tr","");
  values.forEach((s,i)=>element(tr,tag,s,colors[i]||""));
}
function active(button,value){button.setAttribute("aria-pressed",String(value));}
function buttons(id,fn){for(const b of all("button",$(id))) b.onclick=()=>fn(b.dataset);}
function mark(id,key,value){for(const b of all("button",$(id))) active(b,String(value)===b.dataset[key]);}
const [W,H]=cfg.size, shots=[];
const state={name:"tram",n:8,tau:1,mid:"E7",zoom:4,mode:"sample",geo:"frozen",x:0,y:0};
let scene, gallery;
function get(method,n=8,tau=1){
  if(n===1 && method!=="E1")method="E0";
  if(method==="E0"||method==="E1")n=1;
  if(method==="E0" || n!==8 && method!=="E1")tau=1;
  const value=scene.rows.find(r=>r.method===method&&r.count===n&&r.tau===tau);
  if(!value)throw Error("找不到与当前参数对应的实测记录");
  return value;
}
function source(record){
  const base="benchmark/"+scene.name+"/";
  if(state.mode==="bias")return base+"error_"+record.method+".png";
  const view=gallery.views.find(r=>r.method===record.method&&r.count===record.count&&r.tau===record.tau);
  return base+view.file;
}
function select(x,y){
  state.x=clamp(Math.floor(x),0,W-1);state.y=clamp(Math.floor(y),0,H-1);
  paint();
}
function paint(){
  if(!gallery)return;
  const {x,y,zoom}=state;
  txt("xy","X "+x+"　Y "+y);
  for(const b of all("#spots button")){
    const p=gallery.points[b.dataset.spot];active(b,p[0]===x&&p[1]===y);
  }
  mark("zoom","z",zoom);
  for(const shot of shots){
    const {pin,img,canvas}=shot;
    pin.style.left=(x+.5)/W*100+"%";pin.style.top=(y+.5)/H*100+"%";
    const width=Math.max(1,Math.round(canvas.clientWidth)),height=Math.max(1,Math.round(canvas.clientHeight));
    canvas.width=width;canvas.height=height;
    const g=canvas.getContext("2d");
    g.fillStyle="#080d11";g.fillRect(0,0,width,height);
    if(!img.complete||!img.naturalWidth)continue;
    g.imageSmoothingEnabled=false;
    shot.dx=Math.round(width/2-(x+.5)*zoom);
    shot.dy=Math.round(height/2-(y+.5)*zoom);
    g.drawImage(img,shot.dx,shot.dy,W*zoom,H*zoom);
  }
}
function photo(){
  const root=$("frame").content.firstElementChild.cloneNode(true);
  const grab=q=>root.querySelector(q);
  const shot={root,img:grab("img"),view:grab(".view"),pin:grab("i"),canvas:grab("canvas"),title:grab("b"),caption:grab("small")};
  shot.img.onload=paint;
  shot.img.onerror=()=>{$("error").hidden=false;txt("error","图像未能加载。请保持报告与 benchmark、real 目录的相对位置。");};
  shot.view.onclick=e=>{
    const b=shot.view.getBoundingClientRect();select((e.clientX-b.left)/b.width*W,(e.clientY-b.top)/b.height*H);
  };
  shot.canvas.onclick=e=>{
    const b=shot.canvas.getBoundingClientRect();select((e.clientX-b.left-shot.dx)/state.zoom,(e.clientY-b.top-shot.dy)/state.zoom);
  };
  shot.view.onkeydown=shot.canvas.onkeydown=e=>{
    const step={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
    if(step){e.preventDefault();select(state.x+step[0],state.y+step[1]);}
  };
  $("photos").append(root);shots.push(shot);
}
function compare(){
  const {mid,n,tau,mode}=state;
  const records=[get("E0"),get(mid,n,tau),get("R1",n,tau)];
  const bias=mode==="bias", clean=mode==="truth";
  mark("counts","n",n);mark("modes","mode",mode);
  $("middle").value=records[1].method;$("tau").value=cfg.grid.indexOf(tau);
  $("tau").disabled=n!==8||bias;$("middle").disabled=n===1;
  for(const b of all("#counts button"))b.disabled=bias;
  txt("tauval",n===1?"—":num(tau));
  for(const [i,item] of records.entries()){
    const s=shots[i], m=item.method, reference=clean&&i===0;
    const title=reference?"干净参考 · 真值":names[m]+" · "+m;
    s.title.textContent=title;s.caption.textContent=reference?"无噪声":item.count+" 帧";
    s.img.alt=reference?"参考时刻的干净合成图":title+(bias?"的平均绝对偏差图":"的固定种子成片");
    s.view.setAttribute("aria-label",title+"全图");s.canvas.setAttribute("aria-label",title+"局部");
    const path=reference?"benchmark/"+scene.name+"/truth.png":source(item);
    if(s.img.getAttribute("src")!==path)s.img.src=path;
  }
  txt("imageNote",bias?"12 次线性输出均值与真值之差的绝对值。色阶从紫到黄，范围 0–0.05，未计分位置置零。":
      (clean?"左图为干净参考。中、右图沿用种子 ":"同一次噪声抽样 · 种子 ")+scene.seed+" · 统一显色。"+(n===1?"当前已关闭全部辅助帧。":n!==8?"两帧和四帧固定 τ = 1。":""));
  txt("readout","每项 12 次重复 · 参考帧 #03 · 线性量纲");
  $("heads").replaceChildren();$("measure").replaceChildren();
  row("heads",["方法","暗墙 σ","移动暗部 σ","运动偏差","轮廓 σ","斜边宽度 px","细字对比度","运动区有效帧数","RAW PSNR"],"th");
  const keys=["wall_sigma","dark_sigma","motion_mae","edge_sigma","edge_px","sign_contrast","motion_neff","psnr_db"];
  for(const [i,r] of records.entries()){
    if(clean&&i===0)continue;
    row("measure",[r.method,...keys.map((k,j)=>num(r[k],j<4?6:j===5?4:2))],"td",[["","orange","teal"][i]]);
  }
  const rel=keys.map((k,i)=>i===7?num(records[2][k]-records[1][k])+" dB":pct(delta(records[1][k],records[2][k])));
  row("measure",["右图较中图",...rel],"td",["",...keys.map((k,i)=>i===6?"":(records[2][k]-records[1][k])*(i<5?1:-1)<0?"teal":"")]);
  paint();
}
const colors={E7:"#f6c779",R1:"#73e2c1",CTR:"#b6a0ff",truth:"#e8eef2"};
function svg(tag,attrs,root,text){
  const node=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
  if(text!==undefined)node.textContent=text;root.append(node);return node;
}
function axes(id,l,r,b,t,xmin,xmax,ymin,ymax,xTitle,yTitle,decimal=0){
  const panel=$(id);panel.replaceChildren();
  const X=x=>l+(r-l)*(x-xmin)/(xmax-xmin),Y=y=>b-(b-t)*(y-ymin)/(ymax-ymin);
  svg("text",{x:l,y:14},panel,yTitle);
  for(let i=0;i<=4;i++){
    const v=ymin+i*(ymax-ymin)/4,q=xmin+i*(xmax-xmin)/4;
    svg("line",{x1:l,y1:Y(v),x2:r,y2:Y(v)},panel);
    svg("text",{x:l-8,y:Y(v)+4,"text-anchor":"end"},panel,num(v,decimal));
    svg("text",{x:X(q),y:b+18,"text-anchor":"middle"},panel,num(q,decimal?2:0));
  }
  svg("text",{x:(l+r)/2,y:b+40,"text-anchor":"middle"},panel,xTitle);
  return {X,Y,panel};
}
function polyline(ctx,key,values){
  const points=values.map(([x,y])=>ctx.X(x)+","+ctx.Y(y)).join(" ");
  svg("polyline",{points,fill:"none",stroke:colors[key],"stroke-width":key==="truth"?1.6:2.3,
    "stroke-dasharray":key==="truth"?"4 3":"none","stroke-linejoin":"round"},ctx.panel);
}
function charts(){
  const rows=scene.rows.filter(r=>["R1","E7"].includes(r.method)&&r.count===8);
  const xs=rows.map(r=>r.wall_sigma*1000), ys=rows.map(r=>r.motion_mae*1000);
  const c=axes("curve",48,568,242,35,Math.min(...xs)*.94,Math.max(...xs)*1.04,0,Math.ceil(Math.max(...ys)*1.06),
    "暗墙 σ × 1000　越左越低","运动偏差 × 1000　越低越好",1);
  const match=scene.matched;
  if(match){
    svg("rect",{x:c.X(match.low*1000),y:35,width:c.X(match.high*1000)-c.X(match.low*1000),height:207,fill:"#73e2c116"},c.panel);
    const xx=c.X(match.sigma*1000);
    svg("path",{d:"M "+xx+" 35 V 242",stroke:"#87acb6","stroke-dasharray":"3 3"},c.panel);
    const a=match.interpolated.E7.motion_mae,b=match.interpolated.R1.motion_mae;
    txt("match","阴影为实测范围交集。虚线处 σ = "+num(match.sigma,6)+"，E7 的运动偏差为 "+num(a,6)+"，R1 为 "+num(b,6)+"，"+less(a,b)+"。");
  }else txt("match","暗墙 σ 没有共同范围，不外推。");
  for(const m of ["E7","R1"]){
    const list=rows.filter(r=>r.method===m).sort((a,b)=>a.wall_sigma-b.wall_sigma);
    polyline(c,m,list.map(r=>[r.wall_sigma*1000,r.motion_mae*1000]));
    for(const p of list){
      const dot=svg("circle",{cx:c.X(p.wall_sigma*1000),cy:c.Y(p.motion_mae*1000),r:p.tau===1?5:3.4,
         fill:colors[m],stroke:p.tau===1?"#fff":"#11181d"},c.panel);
      svg("title",{},dot,m+"　τ="+p.tau+"　σ="+num(p.wall_sigma,6)+"　偏差="+num(p.motion_mae,6));
    }
  }
  const prof=scene.profile;
  const p=axes("profile",42,917,157,27,prof.x[0],prof.x[prof.x.length-1],0,255,"水平位置 x / px","显色亮度");
  for(const m of ["CTR","E7","R1","truth"])polyline(p,m,prof.x.map((x,i)=>[x,prof[m][i]]));
  txt("profileXY","y = "+prof.y+"　·　八帧　·　τ = 1");
}
function scenario(name){
  state.name=name;
  scene=data.bench.scenes.find(s=>s.name===name);
  gallery=data.gallery.find(s=>s.name===name);
  mark("scenes","name",name);
  txt("title",scene.title);txt("role",roles[scene.role]);
  txt("setup",W+" × "+H+"　·　RGGB　·　a = "+scene.a+"　b = "+scene.b.toFixed(6));
  const a=get("E7"),b=get("R1"),match=scene.matched?.interpolated;
  txt("finding","标准八帧下，R1 较 E7 的运动偏差"+less(a.motion_mae,b.motion_mae)+"，移动暗部噪声"+less(a.dark_sigma,b.dark_sigma)+
      "，轮廓处噪声"+less(a.edge_sigma,b.edge_sigma)+"。"+(scene.checks.dark_sigma?"":"移动暗部未达到 5% 的降幅要求。"));
  const criteria=[
    ["dark_sigma","移动暗部 σ 至少降低 5%",pct(delta(a.dark_sigma,b.dark_sigma),2)],
    ["motion_mae","运动偏差不增加",pct(delta(a.motion_mae,b.motion_mae),2)],
    ["matched_mae","同噪声运动偏差不增加",match?pct(delta(match.E7.motion_mae,match.R1.motion_mae),2):"无交集"],
    ["edge_px","斜边变宽不超过 0.10 px",num(b.edge_px-a.edge_px,3)+" px"],
    ["sign_contrast","细字对比度保留至少 98%",num(100*b.sign_contrast/a.sign_contrast,2)+"%"],
    ["motion_neff","运动区有效帧数至少 1.5",num(b.motion_neff)]
  ];
  txt("verdict",Object.values(scene.checks).filter(Boolean).length+" / 6");
  $("criteria").replaceChildren();
  for(const [key,title,value] of criteria){
    const row=element($("criteria"),"div","");
    element(row,"span",title);element(row,"b",value);
    element(row,"span",scene.checks[key]?"通过":"未通过",scene.checks[key]?"ok":"miss");
  }
  [state.x,state.y]=gallery.points.motion;
  compare();charts();
}
function causal(geo){
  state.geo=geo;mark("geos","geo",geo);$("causal").replaceChildren();
  for(const [region,title] of Object.entries({wall:"暗墙",moving_dark:"移动暗部",moving_edge:"运动轮廓",occluded:"被遮挡背景",revealed:"新显露区域"})){
    const [a,c,b]=["E7","CTR","R1"].map(m=>data.causal.rows.find(r=>r.geometry===geo&&r.region===region&&r.method===m));
    row("causal",[title,...[a,c,b].map(r=>num(r.ref_sigma,6)),pct(delta(a.ref_sigma,b.ref_sigma)),
                  num(a.bias_mae,6)+" → "+num(b.bias_mae,6)],"td",["","","","",a.ref_sigma>=b.ref_sigma?"teal":"orange"]);
  }
}
function explain(){
  const hold=data.bench.scenes.filter(x=>x.role==="holdout");
  txt("decision",hold.length+" 个留出场景　·　"+hold.filter(x=>x.passed).length+" 个全部通过　·　保留 E7 默认设置");
  for(const name of ["tram","rain"]){
    for(const [geo,label] of Object.entries({estimated:"估计配准",flow:"真值位移",oracle:"真值位移与可见性"})){
      const [a,b]=["E7","R1"].map(m=>data.attribution.rows.find(r=>r.name===name&&r.method===m&&r.geometry===geo));
      row("geometry",[labels[name],label,num(a.dark_sigma,6)+" → "+num(b.dark_sigma,6),
                      pct(delta(a.dark_sigma,b.dark_sigma),2),num(100*b.dark_ref_weight,1)+"%",num(b.blend,3)]);
    }
  }
  txt("diagnosis","电车即使用真值位移与可见性，移动暗部噪声降幅仍低于 5%。两种真值实验均将正反向一致性设为 1，与估计配准对比时同时改变了位移和一致性。它们只用于诊断。");
  const s=data.phone, pt=s.probes.posthoc, e=pt.methods.E7, r=pt.methods.R1;
  $("street").src="real/"+s.id+"/R1.png";
  txt("shoe","鞋面框内色差邻差的中位绝对偏差较 E7 "+less(1,s.regions.shoe.chroma_r1_over_e7)+"。但在 ("+
      pt.point.join(", ")+")，参考权重从 "+num(100*e.ref_weight,1)+"% 升至 "+num(100*r.ref_weight,1)+
      "%，有效帧数从 "+num(e.neff)+" 降至 "+num(r.neff)+"。这一点仍主要依赖单帧。");
  txt("record","实验共 "+data.bench.scenes.length+" 个合成场景，"+data.gallery.reduce((n,x)=>n+x.views.length,0)+" 个条件。只用便利店开发，电车与书店独立留出，灯光闪烁只检查回归。图像为预计算回放。");
  txt("digest",data.digest);
}
function init(){
  for(const [i,name] of order.entries()){
    const b=element($("scenes"),"button","");b.dataset.name=name;element(b,"span","0"+(i+1));b.append(labels[name]);
  }
  for(const n of [1,...cfg.counts])element($("counts"),"button",String(n)).dataset.n=String(n);
  for(const m of ["E7","CTR","GUARD","E5","E1","E0"]){
    const option=new Option(m+"　"+names[m],m);
    option.hidden=m==="E0";
    $("middle").add(option);
  }
  for(let i=0;i<3;i++)photo();
  const obs=new ResizeObserver(paint);shots.forEach(s=>obs.observe(s.canvas));
  buttons("scenes",d=>scenario(d.name));
  buttons("modes",d=>{
    if(d.mode==="bias"){state.n=8;state.tau=1;}
    state.mode=d.mode;compare();
  });
  buttons("counts",d=>{state.n=Number(d.n);state.tau=1;compare();});
  buttons("spots",d=>select(...gallery.points[d.spot]));
  buttons("zoom",d=>{state.zoom=Number(d.z);paint();});
  buttons("geos",d=>causal(d.geo));
  $("tau").oninput=()=>{state.tau=cfg.grid[Number($("tau").value)];compare();};
  $("middle").onchange=()=>{state.mid=$("middle").value;compare();};
  $("reset").onclick=()=>{Object.assign(state,{n:8,tau:1,mode:"sample",mid:"E7",zoom:4});scenario(state.name);};
  scenario("tram");causal("frozen");explain();
}
try{init();}catch(error){$("error").hidden=false;txt("error","报告数据无法加载 · "+error.message);throw error;}
})();
