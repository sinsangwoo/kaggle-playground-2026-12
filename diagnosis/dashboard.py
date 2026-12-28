"""진단 우선 방식의 진행상황 화면 (읽기 전용, 로컬 전용). 사용: python diagnosis/dashboard.py → http://127.0.0.1:8765

지켜야 할 규칙은 DASHBOARD.md. 실행 중인 작업은 experiments/07_diagnosis_first/progress/*.json 에서 읽는다.
"""
import ctypes
import json
import re
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "experiments" / "07_diagnosis_first"
FOLD_LINE = re.compile(r"\| (.+?) Fold (\d)/5 AUC ([\d.]+) \(기준 ([\d.]+)")


def read(path, default=""):
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return default


def read_json(path, default):
    try:
        return json.loads(read(path, "")) if path.exists() else default
    except ValueError:
        return default


def alive(pid):
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return False
    code = ctypes.c_ulong()
    ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(handle)
    return code.value == 259


def status():
    log = read(OUT / "diagnosis.log").splitlines()
    folds = {}
    for line in log:
        m = FOLD_LINE.search(line)
        if m:
            folds.setdefault(m[1], {})[int(m[2])] = [float(m[3]), float(m[4])]
    jobs = []
    for path in sorted((OUT / "progress").glob("*.json")):
        job = read_json(path, None)
        if not job:
            continue
        if job["status"] == "running" and not alive(job["pid"]):
            job["status"] = "stopped"
        job["silent"] = int(time.time() - job["updated_ts"])
        job["elapsed"] = int(time.time() - job["started_ts"])
        done = job["results"]
        job["eta"] = (datetime.fromtimestamp(job["started_ts"] + done[-1]["seconds"] / len(done) * job["folds"])
                      .strftime("%H:%M") if done else None)
        jobs.append(job)
    return {"now": datetime.now().strftime("%H:%M:%S"), "results": read_json(OUT / "results.json", {}),
            "jobs": jobs, "folds": folds, "log": log[-30:]}


PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>진단 우선 Feature 발굴</title><style>
:root{--page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;--series:#2a78d6;--warn:#fab219;--border:rgba(11,11,11,.10)}
@media (prefers-color-scheme:dark){:root{--page:#0d0d0d;--surface:#1a1a19;--ink:#fff;--ink2:#c3c2b7;--grid:#2c2c2a;--series:#3987e5;--border:rgba(255,255,255,.10)}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:14px/1.55 system-ui,"Segoe UI",sans-serif;padding:20px}
main{max-width:900px;margin:0 auto;display:grid;gap:14px}h1{font-size:19px;margin:0}h2{font-size:14px;margin:0 0 4px}
.sub{color:var(--muted);font-size:12px}.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px;overflow-x:auto}
.running{border:2px solid var(--series)}.warn{border:2px solid var(--warn)}
button{font:inherit;color:inherit;cursor:pointer}.steps{display:flex;flex-wrap:wrap;gap:8px}
.step{border:1px solid var(--border);border-radius:99px;padding:3px 11px;font-size:12px;color:var(--muted);background:transparent}
.step.done{color:var(--ink)}.step[aria-pressed=true]{background:var(--series);border-color:var(--series);color:#fff}
.folds{display:grid;grid-template-columns:repeat(5,1fr);gap:3px;margin:8px 0}.fold{height:10px;border-radius:3px;background:var(--grid);overflow:hidden}
.fold i{display:block;height:100%;background:var(--series)}.big{font-size:22px;font-weight:600}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin-top:8px}
th,td{text-align:right;padding:5px 8px;border-bottom:1px solid var(--grid);font-size:13px;white-space:nowrap}
th:first-child,td:first-child{text-align:left;white-space:normal}#concl td{white-space:normal;text-align:left}th{color:var(--ink2);font-weight:500;cursor:pointer;user-select:none}
tr.pick{cursor:pointer}tr.pick:hover{background:var(--grid)}
.bar{display:inline-block;height:9px;border-radius:4px;background:var(--series);vertical-align:middle;margin-right:6px}.bar.neg{background:var(--muted)}
.chart{position:relative}svg{display:block;width:100%;height:auto}
.tip{position:absolute;top:4px;pointer-events:none;background:var(--surface);border:1px solid var(--grid);border-radius:8px;padding:4px 8px;font-size:12px;display:none;white-space:nowrap}
pre{margin:0;font-size:12px;white-space:pre-wrap;color:var(--ink2)}summary{cursor:pointer;font-weight:600}
</style></head><body><main>
<header><h1>진단 우선 Feature 발굴</h1><div class="sub">잃는 점수를 원인별로 재기 → 데이터 생성 규칙 역추적 → 확인된 손실만 메우기</div><div class="sub" id="stamp"></div></header>
<div id="jobs" style="display:grid;gap:14px"></div>
<div class="card"><h2>단계</h2><div class="sub">누르면 그 단계의 결과만 봅니다. 다시 누르면 전체가 보입니다.</div><div class="steps" id="steps" style="margin-top:8px"></div></div>
<div id="sections" style="display:grid;gap:14px"></div>
<details class="card" id="logbox"><summary>실행 기록 (최근 30줄)</summary><pre id="log"></pre></details>
</main><script>
let data=null,step=null,picked=null,sorts={},hovering=false;
const $=id=>document.getElementById(id);
const el=(t,p={},...k)=>{const n=document.createElement(t);Object.assign(n,p);n.append(...k);return n;};
const sg=(v,d=6)=>v==null?"–":(v>=0?"+":"")+v.toFixed(d);
const card=(title,note,...body)=>el("div",{className:"card"},el("h2",{textContent:title}),el("div",{className:"sub",textContent:note}),...body);
const dur=s=>s<60?s+"초":Math.floor(s/60)+"분 "+(s%60)+"초";
function bar(v,max){const s=el("span",{});const b=el("span",{className:"bar"+(v<0?" neg":""),title:sg(v)});b.style.width=Math.min(1,Math.abs(v)/max)*90+"px";s.append(b,sg(v));return s;}
/* 머리글을 누르면 정렬되는 표. rows: {cells:[{v:정렬값, node|text}], pick} */
function table(id,head,rows){
  const s=sorts[id];
  if(s)rows=[...rows].sort((a,b)=>{const x=a.cells[s.i].v,y=b.cells[s.i].v;return (x==null?-Infinity:x)>(y==null?-Infinity:y)?s.d:-s.d;});
  return el("table",{},el("tr",{},...head.map((h,i)=>el("th",{textContent:h+(s&&s.i===i?(s.d>0?" ▲":" ▼"):""),onclick:()=>{sorts[id]={i,d:s&&s.i===i?-s.d:-1};render();}}))),
    ...rows.map(r=>{const tr=el("tr",{},...r.cells.map(c=>el("td",{},c.node??String(c.v??"–"))));if(r.pick){tr.className="pick";tr.onclick=r.pick;tr.title="누르면 Fold별 차이를 봅니다";}return tr;}));
}
function curve(job){
  const p=job.curve,box=el("div",{className:"chart"});
  if(p.length<2){box.append(el("div",{className:"sub",textContent:"곡선은 반복 100회를 넘기면 그립니다."}));return box;}
  const W=860,H=150,L=64,R=8,T=8,B=20,NS="http://www.w3.org/2000/svg",s=(t,a)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);return e;};
  const q=p.filter(x=>x[0]>=Math.min(200,p[p.length-1][0]/3));const pts=q.length>1?q:p;
  const lo=Math.min(...pts.map(x=>x[1])),hi=Math.max(...pts.map(x=>x[1])),x0=pts[0][0],x1=pts[pts.length-1][0];
  const x=v=>L+(v-x0)/(x1-x0||1)*(W-L-R),y=v=>T+(hi-v)/(hi-lo||1)*(H-T-B);
  const svg=s("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":"학습 중인 Fold의 AUC 곡선"});
  const txt=(px,py,t,a)=>{const e=s("text",{x:px,y:py,"text-anchor":a,"font-size":11,fill:"var(--muted)"});e.textContent=t;svg.append(e);};
  [lo,hi].forEach(v=>{svg.append(s("line",{x1:L,x2:W-R,y1:y(v),y2:y(v),stroke:"var(--grid)"}));txt(L-6,y(v)+4,v.toFixed(5),"end");});
  txt(L,H-5,"반복 "+x0,"start");txt(W-R,H-5,"반복 "+x1,"end");
  svg.append(s("path",{fill:"none",stroke:"var(--series)","stroke-width":2,d:pts.map((v,i)=>(i?"L":"M")+x(v[0]).toFixed(1)+" "+y(v[1]).toFixed(1)).join("")}));
  const tip=el("div",{className:"tip"});
  svg.onpointermove=e=>{hovering=true;const r=svg.getBoundingClientRect(),want=x0+((e.clientX-r.left)/r.width*W-L)/(W-L-R)*(x1-x0);
    const at=pts.reduce((m,v)=>Math.abs(v[0]-want)<Math.abs(m[0]-want)?v:m);tip.textContent=`반복 ${at[0]} · AUC ${at[1].toFixed(6)}`;tip.style.display="block";tip.style.left=Math.min(x(at[0])/W*r.width+8,r.width-180)+"px";};
  svg.onpointerleave=()=>{hovering=false;tip.style.display="none";};
  box.append(svg,tip);return box;
}
function jobs(){
  const live=data.jobs.filter(j=>j.status!=="done");
  if(!live.length){$("jobs").replaceChildren(card("지금 돌고 있는 학습","지금은 돌고 있는 학습이 없습니다."));return;}
  $("jobs").replaceChildren(...live.map(j=>{
    const bad=j.status!=="running"||j.silent>180;
    const folds=el("div",{className:"folds"},...Array.from({length:j.folds},(_,k)=>{const i=el("i");const done=j.results.some(r=>r.fold===k+1);
      i.style.width=done?"100%":j.fold===k+1?Math.min(95,(j.iteration||0)/30)+"%":"0";return el("div",{className:"fold",title:`Fold ${k+1}: ${done?"완료":j.fold===k+1?"학습 중":"대기"}`},i);}));
    const c=card(`${bad?"⚠ ":"▶ "}${j.title}`,
      j.status==="paused"?"이동 때문에 잠시 멈춰 두었습니다. 다시 시작하면 끝난 Fold 다음부터 이어집니다.":j.status==="stopped"?"프로세스가 끝났는데 결과가 없습니다. 중간에 멈춘 것입니다.":j.status==="failed"?"실패했습니다. step3b.txt를 확인해야 합니다.":j.silent>180?`${dur(j.silent)}째 기록이 없습니다.`:`${dur(j.elapsed)} 경과 · 종료 예상 ${j.eta||"첫 Fold가 끝나면 계산"}`,
      el("div",{className:"big",textContent:`Fold ${j.fold} / ${j.folds} · 반복 ${j.iteration.toLocaleString()}`+(j.auc?` · AUC ${j.auc.toFixed(6)}`:"")}),folds,
      curve(j),el("div",{className:"sub",textContent:"곡선의 AUC는 학습 Fold에서 떼어 둔 5%의 값이라 기준 모델과 바로 비교할 수 없습니다. 비교는 Fold가 끝나면 아래 표에 나옵니다."}));
    if(j.results.length)c.append(el("div",{textContent:"끝난 Fold (기준 대비): "+j.results.map(r=>`Fold ${r.fold} ${sg(r.auc-r.base)}`).join(" · ")}));
    c.className="card "+(bad?"warn":"running");return c;}));
}
function foldDetail(name){
  const f=data.folds[name];
  if(!f)return el("div",{className:"sub",textContent:"Fold별 기록이 없습니다."});
  return el("div",{},el("h2",{textContent:`${name}: Fold별 차이 (전체 행, 기준 대비)`}),
    table("fold",["Fold","AUC","기준","차이"],Object.entries(f).map(([k,[a,b]])=>({cells:[{v:+k},{v:a,node:a.toFixed(6)},{v:b,node:b.toFixed(6)},{v:a-b,node:bar(a-b,0.004)}]}))));
}
const STEPS=[
 ["headroom","표현에서 잃는 점수",r=>!!(r.headroom||{})["모두 섞음"]],["income","소득 신호의 구조",r=>!!(r.income_width||{})["64"]],
 ["origin","원본 역추적",r=>!!r.income_origin],["model","Feature 밖의 여지",r=>!!(r.model||{})["CatBoost 깊이 3 + 소득 Feature"]],
 ["design","조합 설계",r=>!!r.design],["verify","봉인 구간 확인",r=>!!r.verify]];
function modelCard(key,title,note,entries,first){
  const rows=entries.map(([k,v])=>({pick:data.folds[k]?()=>{picked=picked===k?null:k;render();}:null,
    cells:[{v:k,node:(picked===k?"▾ ":data.folds[k]?"▸ ":"")+k},{v:v.delta,node:k.includes("기준")?v.auc.toFixed(6):bar(v.delta,0.005)},{v:v.blend,node:v.blend==null?"–":bar(v.blend,0.0006)}]}));
  const c=card(title,note,table(key,["모델","단독",first],rows));
  if(picked&&entries.some(([k])=>k===picked))c.append(foldDetail(picked));
  return c;
}
const BUILD={
 conclusion:r=>r.conclusion&&card("결론","설계에 쓰지 않은 30% 행까지 확인한 결과입니다.",table("conclusion",["항목","내용"],Object.entries(r.conclusion).map(([k,v])=>({cells:[{v:k},{v:v.note}]})))),
 headroom:r=>r.headroom&&modelCard("headroom","표현에서 잃는 점수","개발 구간(70%) AUC, 기준 CatBoost 대비. ▸ 가 있는 줄을 누르면 Fold별로 봅니다. 회색 막대는 기준보다 낮음.",Object.entries(r.headroom),"섞으면"),
 model:r=>r.model&&modelCard("model","Feature 밖의 여지","부스팅 설정, 원본 행 추가, 얕은 CatBoost. 개발 구간 AUC, 기준 대비.",Object.entries(r.model),"기준과 반반"),
 design:r=>r.design&&card("조합 설계","같은 가중치로 평균. 개발 구간, 기준 대비.",table("design",["조합","AUC 변화","오른 Fold"],Object.entries(r.design).map(([k,v])=>({cells:[{v:k},{v:v.delta,node:bar(v.delta,0.0008)},{v:v.note}]})))),
 income:r=>r.income_width&&card("소득 신호는 얼마나 좁은가","소득 값별 보정을 이웃 값끼리 섞을수록 이득이 사라지는지 봅니다. 폭 0은 값마다 따로입니다.",table("width",["이웃 폭(원)","기준 위 AUC"],Object.entries(r.income_width).sort((a,b)=>a[0]-b[0]).map(([k,v])=>({cells:[{v:+k},{v:v.delta,node:bar(v.delta,0.0004)}]})))),
 origin:r=>r.income_origin&&card("소득 값별 효과가 원본에서 왔는가","같은 소득의 원본 행과의 상관. |z|가 3을 넘어야 관계가 있다고 봅니다.",table("origin",["원본의 항목","상관","|z|"],Object.entries(r.income_origin).map(([k,v])=>({cells:[{v:k},{v:v.corr,node:sg(v.corr,3)},{v:Math.abs(v.z),node:Math.abs(v.z).toFixed(1)}]})))),
 verify:r=>r.verify&&card("봉인 구간 확인","설계에 쓰지 않은 30% 행. 한 번만 엽니다.",table("verify",["항목","AUC 변화","구간"],Object.entries(r.verify).map(([k,v])=>({cells:[{v:k},{v:v.delta,node:bar(v.delta,0.0008)},{v:v.note}]}))))};
function render(){
  if(!data)return;
  const r=data.results;
  $("stamp").textContent=data.now+" 기준 · 3초마다 갱신";
  if(!hovering)jobs();
  $("steps").replaceChildren(...STEPS.map(([k,t,done])=>{const b=el("button",{className:"step"+(done(r)?" done":""),type:"button",textContent:(done(r)?"✓ ":"○ ")+t,onclick:()=>{step=step===k?null:k;render();}});b.setAttribute("aria-pressed",step===k);return b;}));
  const order=step?[step]:["conclusion","verify","design","model","headroom","income","origin"];
  const made=order.map(k=>{const c=BUILD[k](r);if(c&&k==="conclusion")c.id="concl";return c;}).filter(Boolean);
  $("sections").replaceChildren(...(made.length?made:[card("아직 결과가 없습니다","이 단계는 시작 전이거나 진행 중입니다.")]));
  $("log").textContent=data.log.join("\n");
}
async function tick(){
  try{data=await (await fetch("/api",{cache:"no-store"})).json();render();}
  catch(e){$("stamp").textContent="화면 서버에 연결할 수 없습니다. 마지막으로 받은 값을 보여줍니다.";}
}
tick();setInterval(tick,3000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api":
            body, ctype = json.dumps(status(), ensure_ascii=False).encode(), "application/json; charset=utf-8"
        else:
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("http://127.0.0.1:8765", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
