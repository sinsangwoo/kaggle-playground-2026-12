"""Feature 후보 평가표 계산 (experiments/06_feature_discovery/PROTOCOL.md).

사용:
    python feature_validation/score.py measure   # C1(복원 R²)·C2(잔차 ΔAUC) 측정, 결과는 analysis/c1c2.json에 캐시
    python feature_validation/score.py table     # C3(운영 설정 CatBoost 실행 비교)까지 합쳐 평가표 작성
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "feature_validation"))

import analyze  # noqa: E402
from catboost_pipeline.config import DataConfig  # noqa: E402
from catboost_pipeline.data import split_feature_types  # noqa: E402
from catboost_pipeline.features import FEATURES, FOLD_FEATURES  # noqa: E402

OUT = ROOT / "experiments" / "06_feature_discovery"
PREV = ROOT / "experiments" / "05_feature_validation"
ANALYSIS = OUT / "analysis"
PASS_SCORE = 90

# 후보: (표시 이름, 구성 Feature, 운영 설정 실행 폴더)
CANDIDATES = [
    ("F11", ["burnout_minus_engagement"], PREV / "stage1" / "F11"),
    ("F12", ["strain_balance_index"], PREV / "stage1" / "F12"),
    ("F20", ["burnout_to_support_ratio"], PREV / "stage1" / "F20"),
    ("F21", ["overtime_unbuffered"], PREV / "stage1" / "F21"),
    ("F04", ["avg_years_per_company"], PREV / "stage1" / "F04"),
    ("F03", ["job_change_rate"], PREV / "stage1b" / "F03"),
    ("F05", ["promo_stagnation_ratio"], PREV / "stage1b" / "F05"),
    ("F15", ["ai_risk_z_within_role"], PREV / "stage1b" / "F15"),
    ("CC018", ["dept_x_ai_tools"], PREV / "stage1b" / "CC018"),
    ("V1", ["income_mod1000"], OUT / "digit" / "V1"),
    ("V2", ["income_mod1000", "income_value_cat"], OUT / "digit" / "V2"),
    ("V3", ["income_mod500"], OUT / "develop" / "V3"),
    ("V4", ["income_mod1000", "income_mod200"], OUT / "develop" / "V4"),
]
# 원본 열의 복사·범주 결합: 복원 R²를 1로 본다 (PROTOCOL C1)
EXACT_COPIES = {"income_value_cat", "dept_x_ai_tools"}
# 묶음 후보의 추가 조건 (PROTOCOL "묶음 후보"): 적힌 후보보다 OOF가 높고 DeLong 단측 p<0.05여야 인정한다
BUNDLE_OVER = {"V4": "V1"}
BUNDLE_ALPHA = 0.05
NULL_RUNS = [
    ("null_F11", "null_perm_burnout_minus_engagement", PREV / "stage1" / "null_F11"),
    ("null_F20", "null_perm_burnout_to_support_ratio", PREV / "stage1" / "null_F20"),
    ("null_CC018", "null_perm_dept_x_ai_tools", PREV / "stage1b" / "null_CC018"),
    ("null_mod1000", "null_perm_income_mod1000", OUT / "digit" / "null_mod1000"),
]


# ---------------------------------------------------------------- C1·C2 측정

def load_frame():
    cfg = DataConfig()
    train = pd.read_csv(cfg.train_path)
    numeric, categorical = split_feature_types(train, cfg)
    y = train[cfg.target_col].map(cfg.target_mapping).to_numpy()
    X = train[numeric + categorical].copy()
    for c in categorical:
        X[c] = X[c].astype(str)
    return train, X, y, categorical


def feature_values(train: pd.DataFrame, name: str) -> pd.Series:
    if name in FOLD_FEATURES:   # 타깃을 쓰지 않는 그룹 통계: 측정용으로는 전체 Train 통계를 쓴다
        fit, transform = FOLD_FEATURES[name]
        return transform(train, fit(train))
    return FEATURES[name](train)


def reconstruction_r2(X: pd.DataFrame, categorical, target: np.ndarray) -> float:
    from catboost import CatBoostRegressor, Pool
    rng = np.random.default_rng(0)
    hold = rng.random(len(X)) < 0.2
    model = CatBoostRegressor(iterations=500, depth=6, random_seed=42, verbose=0,
                              allow_writing_files=False, thread_count=4)
    model.fit(Pool(X[~hold], target[~hold], cat_features=categorical))
    pred = model.predict(Pool(X[hold], cat_features=categorical))
    t = target[hold]
    return float(1.0 - np.mean((t - pred) ** 2) / np.var(t))


def residual_auc(X: pd.DataFrame, y: np.ndarray, base_logit: np.ndarray, fold: np.ndarray) -> float:
    """기준 OOF logit에서 시작하는 LightGBM을 같은 5-Fold로 덧붙였을 때의 OOF AUC."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    params = dict(objective="binary", learning_rate=0.02, num_leaves=15, min_data_in_leaf=200,
                  metric="auc", cat_smooth=20, verbose=-1, num_threads=4, seed=42)
    score = np.zeros(len(y))
    for k in np.unique(fold):
        tr, va = fold != k, fold == k
        dtr = lgb.Dataset(X[tr], y[tr], init_score=base_logit[tr])
        dva = lgb.Dataset(X[va], y[va], init_score=base_logit[va], reference=dtr)
        m = lgb.train(params, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        score[va] = base_logit[va] + m.predict(X[va], raw_score=True)
    return float(roc_auc_score(y, score))


def measure() -> None:
    train, X, y, categorical = load_frame()
    base = pd.read_csv(analyze.DEFAULT_BASELINE / "oof_predictions.csv")
    assert np.array_equal(base["id"].to_numpy(), train["id"].to_numpy())
    p = base["pred"].clip(1e-7, 1 - 1e-7).to_numpy()
    logit, fold = np.log(p / (1 - p)), base["fold"].to_numpy()

    cache_path = ANALYSIS / "c1c2.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {"r2": {}, "residual": {}}

    def save():
        ANALYSIS.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    X_lgb = X.copy()
    for c in categorical:
        X_lgb[c] = X_lgb[c].astype("category")
    if "_orig27" not in cache["residual"]:
        cache["residual"]["_orig27"] = residual_auc(X_lgb, y, logit, fold)
        save()

    for label, members, _ in CANDIDATES:
        for name in members:
            if name in cache["r2"]:
                continue
            if name in EXACT_COPIES:
                cache["r2"][name] = 1.0
            else:
                values = feature_values(train, name).astype(float).to_numpy()
                cache["r2"][name] = reconstruction_r2(X, categorical, values)
            print(f"C1 {name}: R2={cache['r2'][name]:.4f}", flush=True)
            save()
        if label not in cache["residual"]:
            Xc = X_lgb.copy()
            for name in members:
                v = feature_values(train, name)
                Xc[name] = v.astype("category") if v.dtype.kind not in "if" else v.astype(float)
            cache["residual"][label] = residual_auc(Xc, y, logit, fold)
            print(f"C2 {label}: residual AUC={cache['residual'][label]:.6f} "
                  f"(delta {cache['residual'][label] - cache['residual']['_orig27']:+.6f})", flush=True)
            save()


# ---------------------------------------------------------------- 점수

def c1_points(r2: float) -> int:
    for limit, pts in ((0.5, 25), (0.8, 20), (0.9, 15), (0.95, 10), (0.99, 5)):
        if r2 <= limit:
            return pts
    return 0


def c2_points(delta: float) -> int:
    if delta >= 0.0001:
        return 25
    if delta >= 0.0000611:
        return 18
    return 8 if delta > 0.00002 else 0


def c3_points(row: dict, null: dict) -> int:
    pts = 15 if row["cond1_all_folds_positive"] else 0
    pts += 10 if row["delta_oof"] > null["NULL_ABS_OOF"] else 0
    pts += 5 if row["delta_mean"] > null["NULL_ABS_MEAN"] else 0
    pts += 15 if row["cond4_delong_p_lt_alpha"] else 0
    pts += 5 if row["delta_oof"] >= 0.0001 else 0
    return pts


def table() -> None:
    cache = json.loads((ANALYSIS / "c1c2.json").read_text(encoding="utf-8"))
    baseline = analyze.load_run(analyze.DEFAULT_BASELINE, ROOT / "experiments", "baseline")
    null_rows = [analyze.compare(n, "null", analyze.load_run(path, OUT, n), baseline, None, True, [feat],
                                 expected_cv_seed=42) for n, feat, path in NULL_RUNS]
    null = analyze.null_baseline(null_rows)
    if not null["available"]:
        raise SystemExit(f"가짜 Feature 기준선을 만들 수 없습니다: {null['reason']}")

    rows = []
    for label, members, path in CANDIDATES:
        t = analyze.load_run(path, OUT, label)
        row = analyze.compare(label, "candidate", t, baseline, null, True, members, expected_cv_seed=42)
        r2s = [cache["r2"][m] for m in members]
        c1 = float(np.mean([c1_points(r) for r in r2s]))
        d_res = cache["residual"][label] - cache["residual"]["_orig27"]
        c2 = c2_points(d_res)
        out = {"candidate": label, "features": ",".join(members), "r2_reconstruct": "/".join(f"{r:.3f}" for r in r2s),
               "C1": c1, "residual_delta_auc": d_res, "C2": c2}
        if row["status"] != "완료" or row["input_issues"]:
            out.update({"C3": None, "total": None, "result": row["status"] if row["status"] != "완료" else "확인필요",
                        "note": row.get("note", "")})
        else:
            c3 = c3_points(row, null)
            total = c1 + c2 + c3
            out.update({"folds_up": row["n_positive"], "delta_oof": row["delta_oof"], "delta_mean": row["delta_mean"],
                        "delong_p": row["delong"]["p_one_sided"], "oof_auc": t["oof_auc"], "C3": c3, "total": total,
                        "result": "합격" if total >= PASS_SCORE else "불합격", "note": ""})
            if label in BUNDLE_OVER and out["result"] == "합격":
                ref_label = BUNDLE_OVER[label]
                ref_path = next(p for n, _, p in CANDIDATES if n == ref_label)
                vs = analyze.compare(label, "candidate", t, analyze.load_run(ref_path, OUT, ref_label), None, True,
                                     members, expected_cv_seed=42)
                p = vs["delong"]["p_one_sided"]
                out.update({"vs_ref": ref_label, "vs_ref_delta_oof": vs["delta_oof"], "vs_ref_delong_p": p})
                if not (vs["delta_oof"] > 0 and p < BUNDLE_ALPHA):
                    out.update({"result": "불합격",
                                "note": f"점수는 {total:.0f}점이지만 {ref_label}보다 확실히 낫지 않음 "
                                        f"(OOF {vs['delta_oof']:+.6f}, p={p:.3f}, 조건 p<{BUNDLE_ALPHA})"})
        rows.append(out)

    df = pd.DataFrame(rows)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    df.to_csv(ANALYSIS / "scorecard.csv", index=False, encoding="utf-8-sig")
    (ANALYSIS / "scorecard.json").write_text(json.dumps(
        {"null": {k: null[k] for k in ("NULL_ABS_OOF", "NULL_ABS_MEAN", "sources")}, "rows": rows},
        ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"가짜 Feature 문턱: ΔOOF {null['NULL_ABS_OOF']:.7f}, Fold 평균 {null['NULL_ABS_MEAN']:.7f}")
    print(df.drop(columns=["features", "note"]).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["measure", "table"])
    {"measure": measure, "table": table}[ap.parse_args().step]()
