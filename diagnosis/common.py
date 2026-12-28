"""진단 우선 방식의 공통 도구.

- Fold: 기준 CatBoost와 같은 5-Fold (seed 42)를 쓴다.
- 봉인 구간: 행의 30%(seed 777). 설계하는 동안에는 나머지 70%(개발 구간)의 OOF 점수만 본다.
  봉인 구간 점수는 oof 파일에서 언제든 계산할 수 있지만, 최종 확인 때 lockbox.py로 한 번만 연다.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "07_diagnosis_first"
OOF = OUT / "oof"
BASELINE = ROOT / "experiments" / "04_catboost_baseline"
TARGET = "attrition"


def load():
    """(train 원본 열, y, fold 0~4, 개발 구간 표시, 수치형 열, 범주형 열)"""
    tr = pd.read_csv(ROOT / "data" / "train.csv")
    base = pd.read_csv(BASELINE / "oof_predictions.csv")
    assert np.array_equal(tr["id"].to_numpy(), base["id"].to_numpy())
    y = base["y_true"].to_numpy(np.float64)
    fold = base["fold"].to_numpy() - 1
    dev = np.random.default_rng(777).random(len(tr)) >= 0.3
    X = tr.drop(columns=["id", TARGET])
    X["uses_ai_tools_at_work"] = X["uses_ai_tools_at_work"].astype(str)
    num = [c for c in X.columns if X[c].dtype.kind in "if"]
    cat = [c for c in X.columns if c not in num]
    return X, y, fold, dev, num, cat


def auc(y, s):
    r = rankdata(s)
    n1 = y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def baseline_logit():
    return logit(pd.read_csv(BASELINE / "oof_predictions.csv")["pred"].to_numpy())


def save_oof(name, z):
    OOF.mkdir(parents=True, exist_ok=True)
    np.save(OOF / f"{name}.npy", np.asarray(z, dtype=np.float32))


def log(message):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {message}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "diagnosis.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def record(section, name, **values):
    """화면이 읽는 results.json에 결과 한 줄을 남긴다."""
    path = OUT / "results.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data.setdefault(section, {})[name] = {**values, "at": f"{datetime.now():%m-%d %H:%M}"}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
