import {PoseLandmarker,FilesetResolver} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";
const $=id=>document.getElementById(id), FPS=15, MAXDUR=90, MAXMB=300;
const WASM="https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";
const IDX={L:{sh:11,hip:23,kn:25,an:27,he:29,to:31},R:{sh:12,hip:24,kn:26,an:28,he:30,to:32}};
let skill,S,T,dir=1,notSide=false,reps=[],findings=[],lengths={},gates=[];
const vid=$("vid"),cv=$("cv"),ctx=cv.getContext("2d");
const status=(m,e)=>{$("status").textContent=m;$("status").className=e?"err":""};
const prog=v=>{$("bar").hidden=false;$("bar").value=v};
const med=a=>{a=a.filter(Number.isFinite).sort((x,y)=>x-y);return a.length?a[a.length>>1]:NaN};
const pct=(a,p)=>{a=a.filter(Number.isFinite).sort((x,y)=>x-y);return a[Math.floor((a.length-1)*p)]};
const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
const A=id=>skill.assumptions[id].value, C=id=>skill.criteria.find(c=>c.id===id);

$("file").onchange=async e=>{
  const f=e.target.files[0]; if(!f)return;
  try{
    skill=await (await fetch("skill/squat_skill.json")).json();
    if(!/^video\/(mp4|quicktime|webm)$/.test(f.type)&&!/\.(mp4|mov|webm)$/i.test(f.name))throw Error("Unsupported format. Use MP4, MOV or WebM.");
    if(f.size>MAXMB*1e6)throw Error(`File is over ${MAXMB} MB.`);
    $("out").hidden=true;status("Reading video...");prog(2);
    const url=URL.createObjectURL(f),av=document.createElement("video");
    av.muted=true;av.playsInline=true;av.src=url;
    await new Promise((ok,no)=>{av.onloadedmetadata=ok;av.onerror=()=>no(Error("Your browser cannot decode this video. Try MP4 (H.264)."))});
    if(av.duration>MAXDUR)throw Error(`Video is ${av.duration.toFixed(0)}s. The limit is ${MAXDUR}s.`);
    status("Loading pose model (first run downloads ~9 MB)...");
    const fs=await FilesetResolver.forVisionTasks(WASM);let lm;
    try{lm=await PoseLandmarker.createFromOptions(fs,{baseOptions:{modelAssetPath:MODEL,delegate:"GPU"},runningMode:"IMAGE",numPoses:1})}
    catch{lm=await PoseLandmarker.createFromOptions(fs,{baseOptions:{modelAssetPath:MODEL},runningMode:"IMAGE",numPoses:1})}
    const n=Math.floor(av.duration*FPS),raw=[];T=[];
    for(let i=0;i<n;i++){
      av.currentTime=i/FPS+.001;await new Promise(r=>av.onseeked=r);
      const r=lm.detect(av),W=av.videoWidth,H=av.videoHeight;
      T.push(i/FPS);raw.push(r.landmarks[0]?r.landmarks[0].map(p=>({x:p.x*W,y:p.y*H,v:p.visibility??0})):null);
      if(i%5==0){status(`Tracking body landmarks: frame ${i+1} of ${n}`);prog(5+85*i/n);await new Promise(r=>setTimeout(r))}
    }
    status("Analysing reps against the standards...");prog(92);
    analyse(raw);prog(100);
    vid.src=url;await new Promise(r=>vid.onloadedmetadata=r);
    cv.width=vid.videoWidth;cv.height=vid.videoHeight;
    $("wrap").style.aspectRatio=`${vid.videoWidth}/${vid.videoHeight}`;
    $("wrap").style.width=`min(100%,${70*vid.videoWidth/vid.videoHeight}vh)`;
    render();$("out").hidden=false;status(`Done: ${reps.length} rep(s) found.`);draw();
  }catch(err){status(err.message||String(err),true);$("bar").hidden=true}
};

function analyse(raw){
  const got=raw.filter(Boolean).length;gates=[];
  if(got<raw.length*.5)throw Error("No person was tracked in most of the video. Film the whole body from the side with good light.");
  const vs=k=>med(raw.map(p=>p?(p[IDX[k].hip].v+p[IDX[k].kn].v+p[IDX[k].an].v):NaN));
  const side=vs("L")>=vs("R")?"L":"R",I=IDX[side];S={};
  for(const k in I){S[k]=raw.map(p=>p?p[I[k]]:null);
    let last=null;S[k]=S[k].map(p=>last=p||last);let nx=null;S[k]=S[k].reduceRight((o,p)=>{nx=p||nx;o.unshift(nx);return o},[]);
    S[k]=S[k].map((p,i,a)=>{const w=[a[i-1],p,a[i+1]].filter(Boolean);return{x:med(w.map(q=>q.x)),y:med(w.map(q=>q.y)),v:raw[i]?raw[i][I[k]].v:0}})}
  const sep=med(raw.map(p=>p&&p[11].v>.5&&p[12].v>.5?Math.abs(p[11].x-p[12].x)/Math.hypot(p[I.sh].x-p[I.hip].x,p[I.sh].y-p[I.hip].y):NaN));
  notSide=sep>A("side_view_max_shoulder_sep");
  if(notSide)gates.push("Both shoulders are clearly separated, so this does not look like a side view. Geometry-based checks are marked cannot assess.");
  dir=Math.sign(med(S.to.map((p,i)=>p.x-S.he[i].x)))||1;
  const n=T.length,fem=med(S.hip.map((p,i)=>dist(p,S.kn[i]))),leg=pct(S.hip.map((p,i)=>dist(p,S.an[i])),.9);
  lengths={fem,foot:med(S.he.map((p,i)=>dist(p,S.to[i])))};
  const hy=S.hip.map(p=>p.y),prom=(a,i)=>{let l=a[i],r=a[i];for(let j=i-1;j>=0&&a[j]<=a[i];j--)l=Math.min(l,a[j]);for(let j=i+1;j<a.length&&a[j]<=a[i];j++)r=Math.min(r,a[j]);return a[i]-Math.max(l,r)};
  const w=Math.round(FPS/2);let c=[];
  for(let i=0;i<n;i++){let m=true;for(let j=Math.max(0,i-w);j<=Math.min(n-1,i+w);j++)if(hy[j]>hy[i])m=false;if(m&&prom(hy,i)>=.12*leg)c.push(i)}
  const b=[];c.sort((x,y)=>hy[y]-hy[x]).forEach(i=>{if(b.every(j=>Math.abs(j-i)>=FPS))b.push(i)});b.sort((x,y)=>x-y);
  const am=(a,s,e)=>{let m=s;for(let i=s;i<=e;i++)if(hy[i]<hy[m])m=i;return m};
  reps=b.map((bt,k)=>({n:k+1,b:bt,s:am(hy,k?b[k-1]:0,bt),e:am(hy,bt,k<b.length-1?b[k+1]:n-1)}));
  findings=[];reps.forEach(r=>{[depth,back,midfoot,path,hipdrive,knee].forEach(f=>findings.push(f(r)))});
  if(!reps.length)gates.push("No complete squat repetition was detected. Check that the lifter squats clearly within frame.");
}
const F=(r,id,res,i,meas,kind,exp,fb,unc)=>({rep:r.n,criterion_id:id,title:C(id).title,source:C(id).source,result:res,timestamp_s:+T[i].toFixed(2),sample_frame:Math.round(T[i]*FPS),measurement:meas,measurement_kind:kind,explanation:exp,feedback:fb,uncertainty:unc});
const ok=(i,ks)=>ks.every(k=>[i-1,i,i+1].every(j=>S[k][Math.min(Math.max(j,0),T.length-1)].v>=A("min_visibility")));
const NA=(r,id,why)=>F(r,id,"cannot_assess",r.b,null,"none",why,"Re-film from the side with the full body visible.","No measurement made.");
const side="Camera does not look side-on, so angles and depth would be wrong.";
function depth(r){const i=r.b;if(notSide)return NA(r,"DEPTH",side);if(!ok(i,["hip","kn"]))return NA(r,"DEPTH","Hip or knee landmark was not confidently visible at the bottom.");
  const f=lengths.fem,top=S.kn[i].y-A("patella_top_offset_femur")*f,m=(S.hip[i].y-top)/f,txt=`hip ${m>0?"below":"above"} estimated patella top by ${Math.abs(m*100).toFixed(0)}% of thigh length`;
  const unc=`Patella top is an estimate (app assumption, ${A("patella_top_offset_femur")} thigh lengths above the knee point); camera tilt shifts depth.`;
  if(Math.abs(m)<A("depth_uncertainty_femur"))return F(r,"DEPTH","cannot_assess",i,txt,"estimate","Too close to call: within the estimated error of the landmark.","Film again with the hip crease clearly visible, or ask someone to check depth.",unc);
  return F(r,"DEPTH",m>0?"meets":"does_not_meet",i,txt,"estimate",C("DEPTH").rule_text,m>0?C("DEPTH").feedback_pass:C("DEPTH").feedback_fail,unc)}
function back(r){const i=r.b,c=C("BACK_ANGLE");if(notSide)return NA(r,c.id,side);if(!ok(i,["sh","hip"]))return NA(r,c.id,"Shoulder or hip not confidently visible.");
  const a=Math.atan2(Math.abs(S.sh[i].y-S.hip[i].y),Math.abs(S.sh[i].x-S.hip[i].x))*180/Math.PI,d=a-c.target_deg,t=c.tolerance_deg;
  const res=Math.abs(d)<=t?"meets":"does_not_meet";
  return F(r,c.id,res,i,`torso ${a.toFixed(0)}° from horizontal (document: about ${c.target_deg}°)`,"estimate",c.rule_text,res==="meets"?c.feedback_pass:d>0?c.feedback_fail_vertical:c.feedback_fail_horizontal,`Uses the shoulder-to-hip line as the torso plane. Tolerance ±${t}° is ${c.tolerance_origin}.`)}
const mid=(r)=>med(S.he.map((p,i)=>i>=r.s&&i<=r.e?(p.x+S.to[i].x)/2:NaN));
function midfoot(r){const c=C("BAR_MIDFOOT"),i=r.b;if(!ok(i,["sh","he","to"]))return NA(r,c.id,"Shoulder or foot landmarks not confidently visible.");
  const d=(S.sh[i].x-mid(r))*dir/lengths.foot,res=Math.abs(d)<=c.tolerance_foot?"meets":"does_not_meet";
  return F(r,c.id,res,i,`bar proxy ${Math.abs(d*100).toFixed(0)}% of foot length ${d>0?"ahead of":"behind"} midfoot`,"estimate",c.rule_text,res==="meets"?c.feedback_pass:c.feedback_fail,`The bar is NOT detected; the shoulder landmark stands in for it. Tolerance is ${c.tolerance_origin}.`)}
function path(r){const c=C("BAR_PATH"),xs=S.sh.slice(r.s,r.e+1).map(p=>p.x),i=r.b;if(!ok(i,["sh","he","to"]))return NA(r,c.id,"Landmarks not confidently visible.");
  const w=(Math.max(...xs)-Math.min(...xs))/lengths.foot,res=w<=c.tolerance_foot?"meets":"does_not_meet";
  return F(r,c.id,res,i,`bar proxy moved ${(w*100).toFixed(0)}% of foot length sideways over the rep`,"estimate",c.rule_text,res==="meets"?c.feedback_pass:c.feedback_fail,`Shoulder landmark used as bar proxy. Tolerance is ${c.tolerance_origin}.`)}
function hipdrive(r){const c=C("HIP_DRIVE"),b=r.b,e=r.e,hr=S.hip[b].y-S.hip[e].y,sr=S.sh[b].y-S.sh[e].y;
  if(!ok(b,["sh","hip"])||hr<=0||sr<=0)return NA(r,c.id,"Ascent could not be measured reliably.");
  let j=b+1;while(j<e&&(S.hip[b].y-S.hip[j].y)/hr<.25)j++;
  const lead=(S.sh[b].y-S.sh[j].y)/sr-(S.hip[b].y-S.hip[j].y)/hr,res=lead<=c.max_shoulder_lead?"meets":"does_not_meet";
  return F(r,c.id,res,j,`at 25% hip rise, shoulders had risen ${(lead*100).toFixed(0)} points more than hips (share of total rise)`,"estimate",c.rule_text,res==="meets"?c.feedback_pass:c.feedback_fail,`Limit of ${c.max_shoulder_lead} is ${c.tolerance_origin}.`)}
function knee(r){const c=C("KNEE_POSITION"),i=r.b;if(!ok(i,["kn","to"]))return NA(r,c.id,"Knee or toe not confidently visible.");
  const d=(S.kn[i].x-S.to[i].x)*dir/lengths.foot;
  return F(r,c.id,"cannot_assess",i,`knee ${Math.abs(d*100).toFixed(0)}% of foot length ${d>0?"ahead of":"behind"} the toe point`,"observed",`${c.rule_text} ${c.note}`,"No pass/fail given; compare the measurement with your coach's guidance.","The reference gives no numeric limit.")}

function draw(){
  requestAnimationFrame(draw);if(!S)return;
  const i=Math.min(T.length-1,Math.max(0,Math.round(vid.currentTime*FPS))),g=k=>S[k][i];ctx.clearRect(0,0,cv.width,cv.height);
  const u=cv.width/400,col="#00e5a8",est="#ffd23f";ctx.lineWidth=3*u;
  const rep=reps.find(r=>i>=r.s&&i<=r.e);
  if(rep){const mx=mid(rep);ctx.setLineDash([8*u,6*u]);ctx.strokeStyle=est;ctx.beginPath();ctx.moveTo(mx,0);ctx.lineTo(mx,cv.height);ctx.stroke();
    ctx.strokeStyle="#ff4d6d";ctx.beginPath();S.sh.slice(rep.s,Math.min(i,rep.e)+1).forEach((p,j)=>j?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));ctx.stroke()}
  ctx.setLineDash([]);ctx.strokeStyle=col;ctx.beginPath();["sh","hip","kn","an","he","to"].forEach((k,j)=>j?ctx.lineTo(g(k).x,g(k).y):ctx.moveTo(g(k).x,g(k).y));ctx.stroke();
  for(const k in S){const p=g(k);ctx.beginPath();ctx.arc(p.x,p.y,5*u,0,7);if(p.v>=A("min_visibility")){ctx.fillStyle=col;ctx.fill()}else{ctx.strokeStyle=col;ctx.stroke()}}
  const dm=(x,y,s)=>{ctx.strokeStyle=est;ctx.beginPath();ctx.moveTo(x,y-s);ctx.lineTo(x+s,y);ctx.lineTo(x,y+s);ctx.lineTo(x-s,y);ctx.closePath();ctx.stroke()};
  dm(g("kn").x,g("kn").y-A("patella_top_offset_femur")*lengths.fem,6*u);dm(g("sh").x,g("sh").y,8*u);
  ctx.fillStyle="#fff";ctx.font=`bold ${14*u}px sans-serif`;ctx.fillText(rep?`Rep ${rep.n}`:"",8*u,20*u);
  if(notSide)ctx.fillText("Not a side view",8*u,40*u);
}
function render(){
  $("reps").innerHTML=reps.map(r=>`<button data-t="${T[r.b]}">Rep ${r.n} bottom · ${T[r.b].toFixed(1)}s</button>`).join("")||"No reps detected.";
  const cnt=id=>{const f=findings.filter(x=>x.criterion_id===id);return[f.filter(x=>x.result==="meets").length,f.filter(x=>x.result==="does_not_meet").length,f.filter(x=>x.result==="cannot_assess").length]};
  $("summary").innerHTML=`<h2>Summary</h2><p>${reps.length} rep(s) found.</p>`+gates.map(g=>`<p class="err">${g}</p>`).join("")+
    skill.criteria.map(c=>{const[a,b,d]=cnt(c.id);return`<p><b>${c.title}:</b> meets ${a}, does not meet ${b}, cannot assess ${d}</p>`}).join("");
  $("findings").innerHTML=findings.map(f=>`<div class="f"><span class="b ${f.result}">${f.result.replace(/_/g," ")}</span><b>Rep ${f.rep}: ${f.title}</b> <a href="#" data-t="${f.timestamp_s}">${f.timestamp_s}s</a>
   <small>Source: ${f.source}</small>${f.measurement?`<div>Measured (${f.measurement_kind}): ${f.measurement}</div>`:""}<div>${f.explanation}</div><div><b>Next:</b> ${f.feedback}</div><small>Uncertainty: ${f.uncertainty}</small></div>`).join("");
  $("na").innerHTML=skill.not_assessable.map(c=>`<div class="f"><b>${c.title}</b><small>${c.source}</small>${c.why}</div>`).join("");
  document.querySelectorAll("[data-t]").forEach(el=>el.onclick=e=>{e.preventDefault();vid.pause();vid.currentTime=+el.dataset.t});
}
$("dl").onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify({skill:skill.name,gates,reps,findings},null,2)],{type:"application/json"}));a.download="squat-report.json";a.click()};
