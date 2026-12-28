"""가설 → 측정 → (가능성이 있으면) 본 학습 → 채점을 가설 목록이 빌 때까지 반복한다.

가설 목록: experiments/06_feature_discovery/recursive/hypotheses.json
  Feature 하나에 고유한 가설 하나. 측정 전에 적고, 결과와 배운 점을 같은 항목에 남긴다.
  다음 세대 가설은 이 파일에 새 항목(parent 지정)으로 추가한 뒤 다시 실행한다.

사용: python feature_validation/recursive.py
  status가 '대기'인 항목은 새 정보(C1)·난이도(C2)를 재고, 최고점이 90점을 넘을 수 있으면 운영 설정으로
  5-Fold 학습해 채점한다. 상태는 단계마다 파일에 저장하므로 중단 후 다시 실행해도 이어진다.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analyze  # noqa: E402
import run_queue  # noqa: E402
import score  # noqa: E402

ROOT = score.ROOT
DIR = score.OUT / "recursive"
REGISTRY = DIR / "hypotheses.json"
PASS_OVER = 90          # 90점을 '넘어야' 합격 (사용자 지시 문구 기준)


def load() -> list:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def update(hid: str, **values) -> None:
    """파일을 다시 읽고 한 항목만 바꾼다 (실행 중에 추가한 가설을 덮어쓰지 않기 위해)."""
    rows = load()
    for r in rows:
        if r["id"] == hid:
            r.update(values)
            r["updated"] = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
    tmp = REGISTRY.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, REGISTRY)


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} | {msg}"
    print(line, flush=True)
    with open(DIR / "recursive.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def lookup_r2(X: pd.DataFrame, target: np.ndarray) -> tuple[float, str]:
    """원본 열 하나의 값을 조회표로 써서(학습 80%의 값별 평균) holdout 20%를 복원한 R² 가운데 최댓값.

    CatBoost 회귀는 소득처럼 값이 많은 열의 '값마다 다른 규칙'을 외우지 못해, 소득 값에 뜻 없는
    난수를 붙인 열도 새 정보로 잘못 쟀다. 열 하나만으로 정해지는 값은 이 검사에서 R²가 1에 가깝다.
    """
    hold = np.random.default_rng(0).random(len(X)) < 0.2
    t = pd.Series(target)
    prior = t[~hold].mean()
    best = (0.0, "-")
    for column in X.columns:
        table = t[~hold].groupby(X[column].to_numpy()[~hold]).mean()
        pred = pd.Series(X[column].to_numpy()[hold]).map(table).fillna(prior).to_numpy()
        r2 = float(1.0 - np.mean((target[hold] - pred) ** 2) / np.var(target[hold]))
        if r2 > best[0]:
            best = (r2, column)
    return best


class Measurer:
    def __init__(self):
        self.train, self.X, self.y, self.categorical = score.load_frame()
        base = pd.read_csv(analyze.DEFAULT_BASELINE / "oof_predictions.csv")
        assert np.array_equal(base["id"].to_numpy(), self.train["id"].to_numpy())
        p = base["pred"].clip(1e-7, 1 - 1e-7).to_numpy()
        self.logit, self.fold = np.log(p / (1 - p)), base["fold"].to_numpy()
        self.X_lgb = self.X.copy()
        for c in self.categorical:
            self.X_lgb[c] = self.X_lgb[c].astype("category")
        cache = json.loads((score.ANALYSIS / "c1c2.json").read_text(encoding="utf-8"))
        self.orig_auc = cache["residual"]["_orig27"]

    def run(self, h: dict) -> dict:
        hid, name = h["id"], h["feature"]
        update(hid, status="새 정보 측정 중")
        values = score.feature_values(self.train, name)
        numeric = values.dtype.kind in "if"
        codes = values.astype(float) if numeric else pd.Series(pd.factorize(values)[0].astype(float))
        r2 = max(score.reconstruction_r2(self.X, self.categorical, codes.to_numpy()),
                 lookup_r2(self.X, codes.to_numpy())[0])
        c1 = score.c1_points(r2)
        update(hid, status="난이도 측정 중", r2=r2, C1=c1)
        Xc = self.X_lgb.copy()
        Xc[name] = values.astype(float).to_numpy() if numeric else values.astype("category")
        delta = score.residual_auc(Xc, self.y, self.logit, self.fold) - self.orig_auc
        c2 = score.c2_points(delta)
        max_total = c1 + c2 + 50
        update(hid, residual_delta=delta, C2=c2, max_total=max_total)
        log(f"{hid} {name}: R2={r2:.4f} (C1 {c1}) 잔차 {delta:+.6f} (C2 {c2}) 최고 {max_total}")
        return {"max_total": max_total, "delta": delta}


def train_and_score(h: dict) -> None:
    hid, name = h["id"], h["feature"]
    run_root = DIR / "runs" / hid
    run_root.mkdir(parents=True, exist_ok=True)
    done = run_queue.completed_dir(run_root)
    if not done:
        update(hid, status="본 학습 중", train_started=f"{datetime.now():%Y-%m-%d %H:%M:%S}")
        for d in run_root.glob("catboost_cv_*"):
            d.rename(d.with_name(f"_incomplete_{datetime.now():%H%M%S}_" + d.name))
        cmd = [sys.executable, str(ROOT / "run_catboost.py"), "--out-root", str(run_root), "--tag", hid,
               "--features", name]
        t = time.perf_counter()
        with open(run_root / "console.txt", "a", encoding="utf-8") as f:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        log(f"{hid} 학습 종료 코드 {rc}, {time.perf_counter() - t:,.0f}초")
        done = run_queue.completed_dir(run_root)
        if not done:
            update(hid, status="학습 실패", result="확인필요")
            return
    problems = run_queue.check_config(done, [name], 42)
    if problems:
        update(hid, status="학습 설정 불일치", result="확인필요", learned="; ".join(problems))
        return

    baseline = analyze.load_run(analyze.DEFAULT_BASELINE, ROOT / "experiments", "baseline")
    null_rows = [analyze.compare(n, "null", analyze.load_run(path, score.OUT, n), baseline, None, True, [feat],
                                 expected_cv_seed=42) for n, feat, path in score.NULL_RUNS]
    null = analyze.null_baseline(null_rows)
    t = analyze.load_run(run_root, score.OUT, hid)
    row = analyze.compare(hid, "candidate", t, baseline, null, True, [name], expected_cv_seed=42)
    if row["status"] != "완료" or row["input_issues"]:
        update(hid, status="확인필요", result="확인필요", learned=str(row.get("note", row["input_issues"])))
        return
    now = next(r for r in load() if r["id"] == hid)
    c3 = score.c3_points(row, null)
    total = now["C1"] + now["C2"] + c3
    result = "합격" if total > PASS_OVER else "불합격"
    update(hid, status="채점 완료", C3=c3, total=total, result=result, oof_auc=t["oof_auc"],
           delta_oof=row["delta_oof"], folds_up=row["n_positive"], delong_p=row["delong"]["p_one_sided"])
    log(f"{hid} {name}: OOF {row['delta_oof']:+.6f}, Fold {row['n_positive']}/5, "
        f"p={row['delong']['p_one_sided']:.3g}, C3 {c3}, 합계 {total} -> {result}")


def main() -> None:
    run_queue.keep_awake()
    DIR.mkdir(parents=True, exist_ok=True)
    measurer = None
    while True:
        rows = load()
        h = next((r for r in rows if r["status"] in ("대기", "새 정보 측정 중", "난이도 측정 중")), None)
        if h is not None:          # 측정을 먼저 모두 끝내고, 신호가 큰 후보부터 학습한다
            measurer = measurer or Measurer()
            m = measurer.run(h)
            if m["max_total"] > PASS_OVER:
                update(h["id"], status="학습 대기")
            else:
                update(h["id"], status="측정에서 탈락", result="불합격")
            continue
        ready = [r for r in rows if r["status"] in ("학습 대기", "본 학습 중")]
        if not ready:
            break
        train_and_score(max(ready, key=lambda r: (r["status"] == "본 학습 중", r["residual_delta"])))
        if any(r.get("result") == "합격" for r in load()):
            log("90점 초과 후보가 나와 멈춥니다. 분할을 바꾼 재확인이 다음 단계입니다.")
            break
    log("[가설 목록 처리 끝]")


if __name__ == "__main__":
    main()
