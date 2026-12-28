"""Feature 가설 발전 진행상황 화면 (읽기 전용, 로컬 전용).

사용: python feature_validation/dashboard.py   →  http://127.0.0.1:8765
가설 목록(recursive/hypotheses.json)과 학습 폴더의 로그·결과 파일만 읽는다. 학습 프로세스에는 손대지 않는다.
"""
from __future__ import annotations

import csv
import ctypes
import json
import sys
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score  # noqa: E402
from run_queue import ROOT  # noqa: E402

PORT = 8765
OUT = score.OUT
DIR = OUT / "recursive"
BASELINE = ROOT / "experiments" / "04_catboost_baseline"
N_FOLDS = 5
STALE_TRAIN = 180          # 학습 로그가 이 시간(초) 넘게 그대로면 경고
STALE_MEASURE = 1500       # 측정 단계가 이 시간 넘게 넘어가지 않으면 경고

_cache: dict[Path, tuple[float, object]] = {}


def read_cached(path: Path, parse):
    """파일이 바뀐 경우에만 다시 읽는다. 쓰는 중이라 깨진 내용이면 None."""
    try:
        mtime = path.stat().st_mtime
        if path not in _cache or _cache[path][0] != mtime:
            _cache[path] = (mtime, parse(path))
        return _cache[path][1]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def parse_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_history(path: Path):
    with open(path, encoding="utf-8", newline="") as f:
        return [round(float(r["valid_auc"]), 7) for r in csv.DictReader(f)]


def parse_log_current_fold(path: Path):
    """training.log의 마지막 Fold에서 [반복 횟수, 검증 AUC]를 뽑는다 (50회마다 한 줄)."""
    text = path.read_text(encoding="utf-8").rsplit("] 학습 시작", 1)[-1]
    points = []
    for line in text.splitlines():
        parts = line.split("|")
        if len(parts) > 9 and "/" in parts[2]:
            try:
                points.append([int(parts[2].split("/")[0].replace(",", "")), float(parts[8])])
            except ValueError:
                continue
    return points


def parse_folds(path: Path):
    with open(path, encoding="utf-8", newline="") as f:
        return {int(r["fold"]): {"auc": float(r["final_valid_auc"]), "iters": int(r["iterations_run"])}
                for r in csv.DictReader(f)}


def parse_tail(path: Path):
    return path.read_text(encoding="utf-8").splitlines()[-12:]


def clock_to_seconds(text: str) -> int:
    h, m, s = (int(x) for x in text.split(":"))
    return h * 3600 + m * 60 + s


def run_info(hid: str) -> dict | None:
    dirs = sorted((DIR / "runs" / hid).glob("catboost_cv_*"))
    if not dirs:
        return None
    run = dirs[-1]
    live = read_cached(run / "live_status.json", parse_json) or {}
    done = read_cached(run / "fold_results.csv", parse_folds) or {}
    state = "completed" if live.get("state") == "completed" else "failed" if live.get("error") else "training"
    current = int(str(live.get("fold", "0/5")).split("/")[0]) if state != "completed" else 0
    info = {"id": hid, "state": state, "live": live if state == "training" else None, "history": {}, "folds": [],
            "eta": None, "stale": None}
    for k in range(1, N_FOLDS + 1):
        hist = read_cached(run / f"fold_{k}" / "training_history.csv", parse_history)
        if hist:
            info["history"][k] = [[i + 1, v] for i, v in enumerate(hist)]
        elif k == current and state == "training":
            info["history"][k] = read_cached(run / "training.log", parse_log_current_fold) or []
        fold = {"fold": k, "state": "waiting", "auc": None, "iters": None}
        if k in done:
            fold.update(state="done", **done[k])
        elif hist and k < current:
            fold.update(state="done", auc=max(hist), iters=len(hist))
        elif k == current and state == "training":
            fold.update(state="running", iters=live.get("current_iteration"), auc=live.get("best_valid_auc"))
        info["folds"].append(fold)
    if state == "training":
        try:
            updated = datetime.strptime(live["updated_at"], "%Y-%m-%d %H:%M:%S")
            age = (datetime.now() - updated).total_seconds()
            info["stale"] = int(age) if age > STALE_TRAIN else None
            info["eta"] = (updated + timedelta(seconds=clock_to_seconds(live["run_remaining_estimate"]))).strftime("%H:%M")
        except (KeyError, ValueError):
            pass
    return info


def free_memory_gb() -> float | None:
    class Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("totalPhys", "availPhys", "totalPage", "availPage",
                                              "totalVirtual", "availVirtual", "availExtended")]
    try:
        s = Status(dwLength=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return round(s.availPhys / 2**30, 1)
    except (AttributeError, OSError):
        return None


def previous_rows() -> list:
    card = read_cached(OUT / "analysis" / "scorecard.json", parse_json) or {"rows": []}
    text = read_cached(DIR / "previous.json", parse_json) or {"rows": {}}
    out = []
    for r in card["rows"]:
        t = text["rows"].get(r["candidate"], {})
        out.append({"id": r["candidate"], "title": t.get("title", r["features"]), "hypothesis": t.get("hypothesis", ""),
                    "feature": r["features"], "C1": r.get("C1"), "C2": r.get("C2"), "C3": r.get("C3"),
                    "total": r.get("total"), "delta_oof": r.get("delta_oof"), "result": r.get("result"),
                    "note": r.get("note") or ""})
    return out


def status() -> dict:
    now = datetime.now()
    hyps = read_cached(DIR / "hypotheses.json", parse_json) or []
    base_folds = read_cached(BASELINE / "fold_results.csv", parse_folds) or {}
    base_oof = (read_cached(BASELINE / "live_status.json", parse_json) or {}).get("oof_auc")
    base = {"oof": base_oof, "folds": base_folds,
            "history": {k: read_cached(BASELINE / f"fold_{k}" / "training_history.csv", parse_history) or []
                        for k in range(1, N_FOLDS + 1)}}
    runs = {h["id"]: r for h in hyps if (r := run_info(h["id"])) is not None}
    log = read_cached(DIR / "recursive.log", parse_tail) or []
    elapsed = {}
    for h in hyps:
        if h.get("updated") and h["status"].endswith("측정 중"):
            elapsed[h["id"]] = int((now - datetime.strptime(h["updated"], "%Y-%m-%d %H:%M:%S")).total_seconds())
    return {"now": now.strftime("%H:%M:%S"), "hyps": hyps, "previous": previous_rows(), "runs": runs, "base": base,
            "conclusion": read_cached(DIR / "conclusion.json", parse_json), "log": log, "elapsed": elapsed, "staleMeasure": STALE_MEASURE, "memory": free_memory_gb()}


PAGE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Feature 가설 발전 진행상황</title>
<style>
:root{--page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;
--series:#2a78d6;--good:#0ca30c;--warn:#fab219;--bad:#d03b3b;--border:rgba(11,11,11,.10)}
@media (prefers-color-scheme:dark){:root{--page:#0d0d0d;--surface:#1a1a19;--ink:#fff;--ink2:#c3c2b7;--muted:#898781;
--grid:#2c2c2a;--axis:#383835;--series:#3987e5;--border:rgba(255,255,255,.10)}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;padding:20px}
main{max-width:920px;margin:0 auto;display:grid;gap:14px}
h1{font-size:19px;margin:0} h2{font-size:14px;margin:0 0 10px} .sub{color:var(--muted);font-size:12px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px}
.tile .label{color:var(--ink2);font-size:12px} .tile .value{font-size:22px;font-weight:600}
button{font:inherit;color:inherit;cursor:pointer}
.seg{display:inline-flex;border:1px solid var(--border);border-radius:8px;overflow:hidden;margin:0 10px 8px 0}
.seg button{background:transparent;border:0;padding:4px 11px;font-size:12px;color:var(--ink2)}
.seg button[aria-pressed=true]{background:var(--series);color:#fff}
.node{border:1px solid var(--border);border-radius:10px;margin-bottom:8px;background:var(--surface)}
.node.live{border:2px solid var(--series)}
.head{display:grid;grid-template-columns:1fr auto;gap:4px 12px;width:100%;text-align:left;background:transparent;border:0;padding:10px 12px}
.chip{border:1px solid var(--axis);border-radius:99px;padding:0 9px;font-size:12px;white-space:nowrap;justify-self:end}
.body{padding:0 12px 12px;border-top:1px solid var(--grid)}
.body dt{color:var(--ink2);font-size:12px;margin-top:8px} .body dd{margin:0}
.body .action{margin-top:10px;border:1px solid var(--axis);border-radius:8px;background:transparent;padding:4px 11px;font-size:12px}
.score{grid-column:1/-1;display:flex;align-items:center;gap:10px}
.bar{position:relative;flex:1;height:8px;background:var(--grid);border-radius:4px;display:flex;gap:2px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--series)}
.bar b{position:absolute;left:90%;top:0;bottom:0;width:2px;background:var(--ink)}
.num{font-size:12px;color:var(--ink2);min-width:230px;text-align:right;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:5px 8px;border-bottom:1px solid var(--grid);font-size:13px}
th:first-child,td:first-child{text-align:left;white-space:normal;width:55%} th,td{white-space:nowrap} th{color:var(--ink2);font-weight:500}
.scroll{overflow-x:auto} summary{cursor:pointer;font-weight:600}
.alert{border-color:var(--warn);border-width:2px}
.legend{font-size:12px;color:var(--ink2);display:flex;gap:14px;margin-bottom:4px}
.key{display:inline-block;width:14px;height:2px;vertical-align:middle;margin-right:5px}
.chart{position:relative} svg{display:block;width:100%;height:auto}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--axis);border-radius:8px;
padding:6px 9px;font-size:12px;white-space:nowrap;display:none}
pre{margin:0;font-size:12px;white-space:pre-wrap;color:var(--ink2)}
</style></head><body><main>
<header><h1>Feature 가설 발전 진행상황</h1><div class="sub">목표: 평가표 90점 초과 (새 정보 25 + CatBoost가 못 배운 관계 25 + 실제 이득 50)</div><div class="sub" id="stamp">불러오는 중</div></header>
<div class="card alert" id="alert" hidden></div>
<div class="tiles" id="tiles"></div>
<div class="card alert" id="conclusion" hidden></div>
<div class="card"><h2>가설 계보</h2><span class="seg" id="filter"></span>
<div class="sub">카드를 누르면 가설, 그 가설이 나온 이유, 측정값, 배운 점이 펼쳐집니다. 막대의 검은 세로선이 90점입니다.</div>
<div id="tree" style="margin-top:8px"></div></div>
<div class="card" id="chartcard" hidden>
  <h2 id="ctitle">학습 곡선</h2>
  <span class="seg" id="views"></span><span class="seg" id="foldsel"></span>
  <div class="legend" id="legend"></div>
  <div class="chart" id="chart"><div class="tip" id="tip"></div></div>
  <div class="sub" id="chartnote"></div>
</div>
<details class="card scroll" id="prev"><summary>이전 후보 13개와 각각의 가설</summary><div id="prevtable"></div></details>
<details class="card"><summary>실행 기록 (최근 12줄)</summary><pre id="log"></pre></details>
</main>
<script>
let data=null, filter="all", open=new Set(), sel=null, fold=1, view="diff", picked=false;
const $=id=>document.getElementById(id);
const el=(tag,props={},...kids)=>{const n=document.createElement(tag);Object.assign(n,props);n.append(...kids);return n;};
const signed=(v,d=6)=>v==null?"–":(v>=0?"+":"")+v.toFixed(d);
const ACTIVE=["새 정보 측정 중","난이도 측정 중","본 학습 중","간이 검사 중"], WAIT=["대기","학습 대기","간이 검사 대기"];
const icon=h=>h.result==="합격"?"★ ":ACTIVE.includes(h.status)?"▶ ":WAIT.includes(h.status)?"… ":h.result==="확인필요"?"⚠ ":"✕ ";
const kind=h=>ACTIVE.includes(h.status)||WAIT.includes(h.status)?"open":h.status==="채점 완료"?"scored":"out";
function buttons(box,items,current,pick){
  if(!box.children.length)box.append(...items.map(([v,t])=>{const b=el("button",{textContent:t,type:"button"});
    b.onclick=()=>{pick(v);render();};return b;}));
  [...box.children].forEach((b,i)=>b.setAttribute("aria-pressed",items[i][0]===current));
}
const tile=(name,value,sub)=>el("div",{className:"card tile"},el("div",{className:"label",textContent:name}),
  el("div",{className:"value",textContent:value}),el("div",{className:"sub",textContent:sub}));
function scoreBar(h){
  const bar=el("div",{className:"bar"});
  [h.C1,h.C2,h.C3].forEach(v=>{if(v){const i=el("i");i.style.width=v+"%";bar.append(i);}});
  bar.append(el("b"));
  const f=v=>v==null?"–":v;
  const text=`새 정보 ${f(h.C1)} · 난이도 ${f(h.C2)} · 이득 ${f(h.C3)} · `+(h.total!=null?`합계 ${h.total}`:h.max_total!=null?`최고 ${h.max_total}`:"측정 전");
  return el("div",{className:"score"},bar,el("span",{className:"num",textContent:text}));
}
function progressLine(h){
  const run=data.runs[h.id];
  if(h.status==="본 학습 중"&&run&&run.live)return `Fold ${run.live.fold} · 반복 ${run.live.current_iteration} · AUC ${run.live.valid_auc.toFixed(6)}`+(run.eta?` · 종료 예상 ${run.eta}`:"");
  const s=data.elapsed[h.id];
  return s!=null?`이 항목 ${Math.floor(s/60)}분 ${s%60}초 경과`:"";
}
function node(h){
  const isOpen=open.has(h.id), box=el("div",{className:"node"+(ACTIVE.includes(h.status)?" live":"")});
  box.style.marginLeft=Math.min(h.generation,6)*18+"px";
  const head=el("button",{className:"head",type:"button"},
    el("strong",{textContent:`${h.id} · ${h.title}`}),
    el("span",{className:"chip",textContent:icon(h)+(h.status==="채점 완료"?h.result:h.status)}),
    el("div",{className:"sub",textContent:`${h.generation}세대`+(h.parent?` · ${h.parent}에서 이어짐`:"")+(h.feature?` · ${h.feature}`:" · Feature 없는 탐색 가설")+(progressLine(h)?" · "+progressLine(h):"")}));
  if(h.feature)head.append(scoreBar(h));
  head.setAttribute("aria-expanded",isOpen);
  head.onclick=()=>{isOpen?open.delete(h.id):open.add(h.id);render();};
  box.append(head);
  if(isOpen){
    const dl=el("dl",{className:"body"});
    const add=(t,v)=>{if(v!=null&&v!=="")dl.append(el("dt",{textContent:t}),el("dd",{textContent:v}));};
    add("가설",h.hypothesis);add("이 가설이 나온 이유",h.why);
    add("새 정보: 기존 변수로 복원한 R² (낮을수록 새 정보)",h.r2==null?null:h.r2.toFixed(4));
    add("난이도: 기준 모델 위에 얹었을 때 AUC 변화",h.residual_delta==null?null:signed(h.residual_delta));
    add("본 학습 결과",h.delta_oof==null?null:`OOF ${signed(h.delta_oof)} · 오른 Fold ${h.folds_up}/5 · DeLong p ${h.delong_p.toPrecision(2)}`);
    add("간이 검사 AUC 변화",h.screen_delta==null?null:signed(h.screen_delta));add("배운 점",h.learned);
    if(data.runs[h.id]){const b=el("button",{className:"action",type:"button",textContent:"학습 곡선 보기"});
      b.onclick=()=>{picked=true;sel=h.id;render();$("chartcard").scrollIntoView({behavior:"smooth"});};dl.append(b);}
    box.append(dl);
  }
  return box;
}
function ordered(list){
  const kids=new Map();list.forEach(h=>{const p=list.some(x=>x.id===h.parent)?h.parent:null;(kids.get(p)||kids.set(p,[]).get(p)).push(h);});
  const out=[],walk=p=>(kids.get(p)||[]).forEach(h=>{out.push(h);walk(h.id);});walk(null);return out;
}
function render(){
  if(!data)return;
  const hyps=data.hyps, runs=data.runs;
  $("stamp").textContent=`${data.now} 기준 · 5초마다 갱신`;
  const now=hyps.find(h=>ACTIVE.includes(h.status)), waiting=hyps.filter(h=>WAIT.includes(h.status)).length;
  const passed=hyps.filter(h=>h.result==="합격");
  const done=!now&&!waiting?data.conclusion:null;   // 새 가설이 들어오면 결론 칸은 사라진다
  const stale=now&&(runs[now.id]?.stale&&now.status==="본 학습 중"?`${now.id}의 학습 로그가 ${Math.floor(runs[now.id].stale/60)}분째 갱신되지 않았습니다. 학습이 멈췄을 수 있습니다.`
    :data.elapsed[now.id]>data.staleMeasure?`${now.id} 측정이 ${Math.floor(data.elapsed[now.id]/60)}분째 끝나지 않았습니다. 멈췄을 수 있습니다.`:"");
  const failed=hyps.some(h=>h.result==="확인필요")?"확인이 필요한 가설이 있습니다.":"";
  $("alert").hidden=!(stale||failed);$("alert").textContent="⚠ "+(stale||failed);
  const featured=hyps.filter(h=>h.feature);
  $("conclusion").hidden=!done;
  if(done)$("conclusion").replaceChildren(el("strong",{textContent:done.title}),el("div",{textContent:done.text}));
  const best=featured.filter(h=>h.total!=null).sort((a,b)=>b.total-a.total)[0];
  $("tiles").replaceChildren(
    tile("지금 하는 일",now?`${now.id} ${now.status}`:done?"사용자 결정 대기":passed.length?"90점 초과 후보 있음":waiting?"다음 가설 대기":"다음 세대 가설 만드는 중",
      now?now.title:done?"아래 결론을 보세요":waiting?`${waiting}개가 차례를 기다립니다`:"목록의 가설은 모두 처리했습니다"),
    tile("처리한 Feature 가설",`${featured.filter(h=>kind(h)!=="open").length} / ${featured.length}`,
      `본 학습으로 채점 ${featured.filter(h=>h.status==="채점 완료").length}개 · 90점 초과 ${passed.length}개`),
    tile("이번 계보의 최고 점수",best?best.total+"점":"–",best?`${best.id} · 90점을 넘어야 합격`:"아직 채점한 가설이 없습니다"),
    tile("남은 메모리",data.memory==null?"–":data.memory+" GB","16GB 중 여유"));
  buttons($("filter"),[["all","전체"],["open","진행·대기"],["scored","채점함"],["out","탈락·기각"]],filter,v=>filter=v);
  const list=ordered(hyps).filter(h=>filter==="all"||kind(h)===filter);
  $("tree").replaceChildren(...(list.length?list.map(node):[el("p",{className:"sub",textContent:"해당하는 가설이 없습니다."})]));
  const training=hyps.find(h=>h.status==="본 학습 중"&&runs[h.id]);
  if(!picked){sel=training?training.id:Object.keys(runs).pop()||null;
    const a=sel&&runs[sel].folds.find(f=>f.state==="running");if(a)fold=a.fold;}
  $("chartcard").hidden=!sel;
  if(sel){buttons($("views"),[["diff","기준과의 차이"],["auc","AUC 곡선"]],view,v=>view=v);
    buttons($("foldsel"),[1,2,3,4,5].map(k=>[k,"Fold "+k]),fold,v=>fold=v);chart(runs[sel]);}
  const row=(cells,tag="td")=>el("tr",{},...cells.map(c=>el(tag,{textContent:c??"–"})));
  $("prevtable").replaceChildren(el("table",{},row(["후보와 가설","새 정보","난이도","이득","합계","OOF 변화","결과"],"th"),
    ...[...data.previous].sort((a,b)=>(b.total??-1)-(a.total??-1)).map(r=>{
      const tr=row(["",r.C1,r.C2,r.C3,r.total,r.delta_oof==null?null:signed(r.delta_oof),r.result]);
      tr.firstChild.replaceChildren(el("strong",{textContent:`${r.id} · ${r.title}`}),el("div",{className:"sub",textContent:r.hypothesis+(r.note?" / "+r.note:"")}));
      return tr;})));
  $("log").textContent=data.log.join("\n")||"아직 기록이 없습니다.";
}
function chart(run){
  const box=$("chart"),tip=$("tip"),base=data.base;
  [...box.querySelectorAll("svg,p")].forEach(n=>n.remove());tip.style.display="none";
  $("ctitle").textContent=`학습 곡선 · ${run.id} · Fold ${fold}`;
  const b=base.history[fold]||[], start=101;
  const a=(run.history[fold]||[]).filter(p=>p[0]>=start);
  const basePts=b.map((v,i)=>[i+1,v]).filter(p=>p[0]>=start);
  const diff=a.filter(p=>p[0]<=b.length).map(p=>[p[0],p[1]-b[p[0]-1]]);
  $("legend").replaceChildren();$("chartnote").textContent="";
  const series=view==="diff"?[["후보 − 기준","var(--series)",diff]]:[["후보","var(--series)",a],["기준","var(--muted)",basePts]];
  if(series[0][2].length<2){box.append(el("p",{className:"sub",textContent:
    run.folds[fold-1]?.state==="waiting"?"아직 시작하지 않은 Fold입니다.":"반복 150회를 넘기면 곡선을 그립니다."}));return;}
  series.forEach(([t,c])=>{const k=el("span",{className:"key"});k.style.background=c;$("legend").append(el("span",{},k,t));});
  $("chartnote").textContent=(view==="diff"?"0선 위이면 같은 반복 횟수에서 후보가 기준보다 높습니다."
    :"같은 Fold의 검증 AUC입니다. 차이가 작아 두 선이 거의 겹칩니다.")+" 처음 100회는 변동이 커서 뺐습니다.";
  const W=880,H=260,L=70,R=12,T=10,B=28,NS="http://www.w3.org/2000/svg";
  const thin=p=>{const k=Math.max(1,Math.floor(p.length/400));return p.filter((_,i)=>i%k===0||i===p.length-1);};
  const drawn=series.map(([t,c,p])=>[t,c,thin(p)]);
  const vals=drawn.flatMap(([,,p])=>p.map(q=>q[1])), end=Math.max(...drawn.map(([,,p])=>p[p.length-1][0]));
  let lo=Math.min(...vals),hi=Math.max(...vals);if(view==="diff"){lo=Math.min(lo,0);hi=Math.max(hi,0);}
  const pad=(hi-lo)*0.08||1e-4;lo-=pad;hi+=pad;
  const x=i=>L+(i-start)/(end-start||1)*(W-L-R), y=v=>T+(hi-v)/(hi-lo)*(H-T-B);
  const s=(tag,at)=>{const e=document.createElementNS(NS,tag);for(const k in at)e.setAttribute(k,at[k]);return e;};
  const svg=s("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":$("ctitle").textContent});
  const txt=(px,py,t,anchor)=>{const e=s("text",{x:px,y:py,"text-anchor":anchor,"font-size":11,fill:"var(--muted)"});e.textContent=t;svg.append(e);};
  const raw=(hi-lo)/4, mag=10**Math.floor(Math.log10(raw)), unit=mag*([1,2,5,10].find(m=>m*mag>=raw));
  for(let n=Math.ceil(lo/unit);n*unit<=hi;n++){const v=n*unit;svg.append(s("line",{x1:L,x2:W-R,y1:y(v),y2:y(v),stroke:"var(--grid)"}));
    txt(L-6,y(v)+4,view==="diff"?signed(v,5):v.toFixed(5),"end");}
  if(view==="diff")svg.append(s("line",{x1:L,x2:W-R,y1:y(0),y2:y(0),stroke:"var(--axis)","stroke-width":2}));
  txt(L,H-8,"반복 "+start,"start");txt(W-R,H-8,"반복 "+end,"end");
  drawn.slice().reverse().forEach(([,c,p])=>svg.append(s("path",{fill:"none",stroke:c,"stroke-width":2,"stroke-linejoin":"round",
    d:p.map((q,j)=>(j?"L":"M")+x(q[0]).toFixed(1)+" "+y(q[1]).toFixed(1)).join("")})));
  const cross=s("line",{y1:T,y2:H-B,stroke:"var(--axis)",visibility:"hidden"});svg.append(cross);
  svg.onpointermove=e=>{const r=svg.getBoundingClientRect(),px=(e.clientX-r.left)/r.width*W;
    const want=start+(px-L)/(W-L-R)*(end-start);
    const near=p=>p.reduce((m,q)=>Math.abs(q[0]-want)<Math.abs(m[0]-want)?q:m);
    const at=near(series[0][2]);
    cross.setAttribute("x1",x(at[0]));cross.setAttribute("x2",x(at[0]));cross.setAttribute("visibility","visible");
    tip.replaceChildren(el("div",{textContent:"반복 "+at[0]}),...series.map(([t,,p])=>{const q=p.find(q=>q[0]===at[0]);
      return el("div",{textContent:`${t} ${q?(view==="diff"?signed(q[1]):q[1].toFixed(6)):"–"}`});}));
    tip.style.display="block";const cx=x(at[0])/W*r.width;
    tip.style.left=Math.min(cx+10,r.width-tip.offsetWidth)+"px";tip.style.top="8px";};
  svg.onpointerleave=()=>{tip.style.display="none";cross.setAttribute("visibility","hidden");};
  box.append(svg);
}
async function tick(){
  try{data=await (await fetch("/api/status",{cache:"no-store"})).json();render();}
  catch(e){$("stamp").textContent="화면 서버에 연결할 수 없습니다. 마지막으로 받은 값을 보여주고 있습니다.";}
}
let hover=false;$("chart").onpointerenter=()=>hover=true;$("chart").onpointerleave=()=>hover=false;
tick();setInterval(()=>{if(!hover)tick();},5000);
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/status":
            body, ctype = json.dumps(status(), ensure_ascii=False).encode(), "application/json; charset=utf-8"
        elif self.path == "/":
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # 5초마다 찍히는 접속 기록은 남기지 않는다
        pass


if __name__ == "__main__":
    print(f"진행상황 화면: http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
