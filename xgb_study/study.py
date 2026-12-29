"""XGBoost·역추적 실험(08)의 공통 도구.

데이터·Fold·개발 구간(70%)·진행상황 기록은 07단계의 diagnosis/common.py, progress.py를 그대로 쓰고,
결과를 쓰는 폴더만 experiments/08_xgb_reverse로 바꾼다.
화면(dashboard.py)은 여기서 남기는 plan.json, hypotheses.json, results.json, decisions.jsonl, progress/*.json을 읽는다.
"""
import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "08_xgb_reverse"
OLD_OOF = ROOT / "experiments" / "07_diagnosis_first" / "oof"
sys.path.insert(0, str(ROOT / "diagnosis"))
import common  # noqa: E402

common.OUT, common.OOF = OUT, OUT / "oof"
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import progress  # noqa: E402,F401
from common import auc, baseline_logit, load, log, logit, save_oof  # noqa: E402,F401

OOF = common.OOF
ORIG = ROOT / "data" / "original" / "files" / "employee_attrition_hr_2026.csv"


@contextmanager
def _lock():
    """병렬로 도는 실험들이 같은 기록 파일을 동시에 고쳐 서로의 결과를 지우지 않게 한다."""
    path, t = OUT / ".lock", time.time()
    while True:
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL))
            break
        except (FileExistsError, PermissionError):
            if time.time() - t > 10:          # 멈춘 프로세스가 남긴 잠금은 10초 뒤 무시한다
                break
            time.sleep(0.02)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def record(*args, **values):
    with _lock():
        common.record(*args, **values)


def _edit(name, change):
    with _lock():
        _write(name, change)


def _write(name, change):
    path = OUT / name
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def stage(key, status, result=None):
    """단계 상태를 바꾼다. status: 대기 / 진행 중 / 완료

    사용자가 정한 순서를 지킨다: 앞 단계가 모두 끝나야 다음 단계를 시작할 수 있다. 병렬 실행은 한 단계 안에서만 한다.
    """
    def change(plan):
        before = plan["stages"][:[s["key"] for s in plan["stages"]].index(key)]
        left = [s["title"] for s in before if s["status"] != "완료"]
        if status != "대기" and left:
            raise RuntimeError(f"앞 단계가 끝나지 않아 '{key}'를 시작할 수 없습니다: {left}")
        s = next(s for s in plan["stages"] if s["key"] == key)
        s["status"] = status
        s["at"] = f"{datetime.now():%m-%d %H:%M}"
        if result:
            s["result"] = result
    _edit("plan.json", change)


def require(key):
    """이 단계가 '진행 중'일 때만 실행한다. 각 스크립트가 맨 처음에 부른다."""
    if os.environ.get("BASELINE_REBUILD"):        # python baseline.py --rebuild 가 끝난 단계를 다시 만들 때
        return
    plan = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
    now_on = [s["key"] for s in plan["stages"] if s["status"] == "진행 중"]
    if key not in now_on:
        raise SystemExit(f"지금은 {now_on} 단계입니다. '{key}' 단계의 작업은 차례가 되어야 실행합니다.")


def hypothesis(hid, **values):
    def change(rows):
        next(h for h in rows if h["id"] == hid).update(values, at=f"{datetime.now():%m-%d %H:%M}")
    _edit("hypotheses.json", change)


def now(text, why=""):
    """화면 맨 위의 '지금 하는 일'. 학습이 아닌 분석을 할 때도 반드시 바꾼다."""
    (OUT / "activity.json").write_text(json.dumps({"text": text, "why": why}, ensure_ascii=False), encoding="utf-8")


def decide(what, why, kind=None):
    """결정과 근거를 화면에 남긴다. 진행 방식을 바꿨으면 kind="방식 변경"으로 남겨 첫 화면에 보이게 한다."""
    with open(OUT / "decisions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": f"{datetime.now():%m-%d %H:%M}", "what": what, "why": why, "kind": kind}, ensure_ascii=False) + "\n")


def load_oof(key):
    """key: base(기준 CatBoost), v2, 또는 08/07 폴더의 oof 파일 이름. logit으로 돌려준다."""
    if key == "base":
        return baseline_logit()
    if key == "v2":
        from step4_combine_lib import production
        return production("V2")
    path = OOF / f"{key}.npy"
    return np.load(path if path.exists() else OLD_OOF / f"{key}.npy").astype(float)


def encode_effect(key_tr, g, h, key_new, lam):
    """키 값마다 남은 오차의 합을 수축해서 더할 보정값(logit)으로 바꾼다."""
    G, H = np.bincount(key_tr, g), np.bincount(key_tr, h)
    e = G / (H + lam)
    return np.where(key_new < len(e), e[np.minimum(key_new, len(e) - 1)], 0.0)


def codes(*cols):
    """여러 열의 값 조합을 0부터 시작하는 정수로."""
    out = pd.factorize(cols[0])[0].astype(np.int64)
    for c in cols[1:]:
        f = pd.factorize(c)[0].astype(np.int64)
        out = pd.factorize(out * (f.max() + 1) + f)[0].astype(np.int64)
    return out
