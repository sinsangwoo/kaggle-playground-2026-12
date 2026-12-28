"""3단계: Feature 밖의 여지. 부스팅 설정, 원본 행 추가, 얕은 CatBoost.

반복 수는 학습 Fold 안에서 떼어 둔 5%로 정한다 (검증 Fold로 멈추지 않음).
진행상황은 progress.Job으로 남기고, Fold가 끝날 때마다 예측을 저장해 중단해도 이어진다.
사용: python diagnosis/step3_model_side.py <이름> [<이름> ...]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from common import OOF, ROOT, auc, baseline_logit, load, log, record, save_oof
from progress import CatBoostProgress, Job, lightgbm_progress

X, y, fold, dev, num, cat = load()
base = baseline_logit()
o = pd.read_csv(ROOT / "data/original/files/employee_attrition_hr_2026.csv")
Xo = o[list(X.columns)].copy()
Xo["uses_ai_tools_at_work"] = Xo["uses_ai_tools_at_work"].astype(str)
yo = (o["attrition"] == "Yes").to_numpy(float)
test = pd.read_csv(ROOT / "data/test.csv")[list(X.columns)]
test["uses_ai_tools_at_work"] = test["uses_ai_tools_at_work"].astype(str)
n = len(y)

# 이름: (표시, 잎 수, 원본 행 추가, 소득 값을 범주로 추가)
LGB = {
    "lgb7": ("LightGBM 잎 7", 7, False, False),
    "lgb31": ("LightGBM 잎 31", 31, False, False),
    "lgb7_orig": ("LightGBM 잎 7 + 원본 5,000행", 7, True, False),
    "lgb7_income": ("LightGBM 잎 7 + 소득 값 범주", 7, False, True),
}
# 이름: (표시, 깊이, 소득 Feature 추가)
CAT = {
    "cat_d3": ("CatBoost 깊이 3", 3, False),
    "cat_d3_income": ("CatBoost 깊이 3 + 소득 Feature", 3, True),
}


def lgb_fold(key, A, B, T, fit_i, stop_i, va_i, job, k):
    title, leaves, add_orig, income_cat = LGB[key]
    if add_orig:
        fit_i = np.concatenate([fit_i, np.arange(n, len(A))])
    params = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=leaves, min_data_in_leaf=200,
                  feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, cat_smooth=20,
                  num_threads=8, verbose=-1, seed=42)
    m = lgb.train(params, lgb.Dataset(A.iloc[fit_i], T[fit_i]), 6000,
                  valid_sets=[lgb.Dataset(A.iloc[stop_i], T[stop_i])],
                  callbacks=[lgb.early_stopping(150, verbose=False), lightgbm_progress(job)])
    return m.predict(A.iloc[va_i], raw_score=True), m.predict(B, raw_score=True), m.best_iteration


def cat_fold(key, A, B, T, cats, fit_i, stop_i, va_i, job, k):
    depth = CAT[key][1]
    m = CatBoostClassifier(iterations=8000, depth=depth, learning_rate=0.08, l2_leaf_reg=5.0, random_seed=42,
                           eval_metric="AUC", od_type="Iter", od_wait=200, verbose=0, thread_count=8,
                           allow_writing_files=False)
    m.fit(Pool(A.iloc[fit_i], T[fit_i], cat_features=cats), eval_set=Pool(A.iloc[stop_i], T[stop_i], cat_features=cats),
          use_best_model=True, callbacks=[CatBoostProgress(job)])
    raw = lambda F: m.predict(Pool(F, cat_features=cats), prediction_type="RawFormulaVal")
    return raw(A.iloc[va_i]), raw(B), m.tree_count_


def run(key):
    boosting = key in LGB
    title = (LGB if boosting else CAT)[key][0]
    A, B, cats = pd.concat([X, Xo], ignore_index=True), test.copy(), list(cat)
    income_cat = LGB[key][3] if boosting else False
    for F in (A, B):
        if income_cat:
            F["income_value"] = F["monthly_income"]
        if not boosting and CAT[key][2]:
            F["income_mod1000"] = (F["monthly_income"] % 1000).astype(str)
            F["income_value_cat"] = F["monthly_income"].astype(str)
    if boosting:
        for c in cat + (["income_value"] if income_cat else []):
            A[c] = A[c].astype("category")
            B[c] = pd.Categorical(B[c], categories=A[c].cat.categories)
    elif CAT[key][2]:
        cats += ["income_mod1000", "income_value_cat"]
    T = np.concatenate([y, yo])
    job = Job(key, title, folds=5, max_iter=6000 if boosting else 8000)
    out, out_test, t = np.zeros(n), np.zeros(len(test)), time.time()
    for k in range(5):
        va_i = np.flatnonzero(fold == k)
        saved = OOF / "folds" / f"{key}_{k}.npz"
        job.start_fold(k + 1)
        if saved.exists():
            part = np.load(saved)
            pred, pred_test = part["pred"], part["test"]
        else:
            tr = np.flatnonzero(fold != k)
            stop = np.random.default_rng(k).random(len(tr)) < 0.05
            if boosting:
                pred, pred_test, trees = lgb_fold(key, A, B, T, tr[~stop], tr[stop], va_i, job, k)
            else:
                pred, pred_test, trees = cat_fold(key, A, B, T, cats, tr[~stop], tr[stop], va_i, job, k)
            job.data["iteration"] = int(trees)
            saved.parent.mkdir(parents=True, exist_ok=True)
            np.savez(saved, pred=pred.astype(np.float32), test=pred_test.astype(np.float32))
        out[va_i] = pred
        out_test += pred_test / 5
        a, b = auc(y[va_i], out[va_i]), auc(y[va_i], base[va_i])
        job.end_fold(k + 1, a, b)
        log(f"{title} Fold {k + 1}/5 AUC {a:.6f} (기준 {b:.6f}, 반복 {job.data['iteration']})")
    save_oof(key, out)
    save_oof(f"{key}_test", out_test)
    half = auc(y[dev], (base[dev] + out[dev]) / 2)
    d = auc(y[dev], out[dev]) - auc(y[dev], base[dev])
    log(f"{title}: 단독 {d:+.6f}, CatBoost와 반반 {half - auc(y[dev], base[dev]):+.6f}, {time.time() - t:.0f}초")
    record("model", title, delta=d, blend=half - auc(y[dev], base[dev]))
    job.finish()


for key in sys.argv[1:]:
    if not (OOF / f"{key}_test.npy").exists():
        try:
            run(key)
        except BaseException:
            path = OOF.parent / "progress" / f"{key}.json"
            if path.exists():
                path.write_text(path.read_text(encoding="utf-8").replace('"status": "running"', '"status": "failed"'),
                                encoding="utf-8")
            raise
