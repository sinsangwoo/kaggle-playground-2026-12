"""XGBoost·역추적 실험(08)의 실시간 화면 (읽기 전용, 이 컴퓨터에서만 열림).

사용: 프로젝트 폴더의 open_dashboard.bat 을 두 번 누르거나  python xgb_study/dashboard.py  → http://127.0.0.1:8765
실험 스크립트가 남기는 파일만 읽으므로, 화면을 껐다 켜도 실험에는 영향이 없다. 규칙은 DASHBOARD.md.
"""
import ctypes
import json
import re
import sys
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "experiments" / "08_xgb_reverse"
PORT = 8765
FOLD_LINE = re.compile(r"\| (.+?) Fold (\d)/5 AUC ([\d.]+) \(기준 ([\d.]+)")


def read(path):
    for _ in range(3):              # 실험이 파일을 바꾸는 순간과 겹치면 잠깐 기다렸다 다시 읽는다
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            time.sleep(0.05)
    return ""


def read_json(path, default):
    try:
        return json.loads(read(path))
    except ValueError:
        return default


def alive(pid):
    k = ctypes.windll.kernel32
    handle = k.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return False
    code = ctypes.c_ulong()
    k.GetExitCodeProcess(handle, ctypes.byref(code))
    k.CloseHandle(handle)
    return code.value == 259


class Memory(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("total", "free", "a", "b", "c", "d", "e")]


def memory():
    m = Memory()
    m.length = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return {"load": m.load, "free_gb": round(m.free / 2 ** 30, 1)}


def status():
    lines = read(OUT / "diagnosis.log").splitlines()
    folds = {}
    for line in lines:
        m = FOLD_LINE.search(line)
        if m:
            folds.setdefault(m[1], {})[int(m[2])] = [float(m[3]), float(m[4])]
    jobs = []
    for path in sorted((OUT / "progress").glob("*.json"), key=lambda p: p.stat().st_mtime):
        job = read_json(path, None)
        if not job:
            continue
        if job["status"] in ("running", "queued") and not alive(job["pid"]):
            job["status"] = "stopped"
        job["silent"] = int(time.time() - job["updated_ts"])
        job["elapsed"] = int((time.time() if job["status"] == "running" else job["updated_ts"]) - job["started_ts"])
        done = job["results"]
        job["eta"] = (datetime.fromtimestamp(job["started_ts"] + done[-1]["seconds"] / len(done) * job["folds"])
                      .strftime("%H:%M") if done else None)
        jobs.append(job)
    decisions = [json.loads(x) for x in read(OUT / "decisions.jsonl").splitlines() if x.strip()]
    files = [f for f in [*OUT.glob("*.json"), OUT / "diagnosis.log", OUT / "decisions.jsonl", *(OUT / "progress").glob("*.json")] if f.exists()]
    return {"activity": read_json(OUT / "activity.json", {}), "idle": int(time.time() - max(f.stat().st_mtime for f in files)) if files else 0,
            "now": datetime.now().strftime("%H:%M:%S"), "memory": memory(),
            "plan": read_json(OUT / "plan.json", {"goal": "", "stages": []}),
            "hypotheses": read_json(OUT / "hypotheses.json", []), "results": read_json(OUT / "results.json", {}),
            "jobs": jobs, "folds": folds, "decisions": decisions, "log": lines[-60:]}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api":
            body, ctype = json.dumps(status(), ensure_ascii=False).encode(), "application/json; charset=utf-8"
        else:                        # 화면 파일은 요청마다 새로 읽어, 고친 내용이 새로고침만으로 보인다
            body, ctype = (Path(__file__).parent / "dashboard.html").read_bytes(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    url = f"http://127.0.0.1:{PORT}"
    if "--open" in sys.argv:
        webbrowser.open(url)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        print("화면 서버가 이미 떠 있습니다:", url)
        raise SystemExit(0)
    print(url, flush=True)
    server.serve_forever()
