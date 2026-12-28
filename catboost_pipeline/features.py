"""파생 Feature 정의 (2026-12-21 Feature 검증 실험용).

출처: discovery/mission_a_domain_discovery/feature_candidates.csv 의 '계산 방식' 칸.
여기 있는 Feature는 모두 한 행의 원본 값만으로 계산한다. 다른 행이나 타깃을 보지 않으므로
Fold별로 통계를 맞출(fit) 필요가 없고, Train/Valid/Test에 같은 식을 그대로 적용한다.

null_perm_<이름> 은 검증용 가짜 Feature다. 해당 Feature 값을 고정 seed로 행 순서만 섞어
타깃과의 관계를 끊는다. "의미 없는 Feature를 하나 더 넣었을 때 AUC가 얼마나 흔들리는가"를 재는 기준선이다.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, Iterable, List

import numpy as np
import pandas as pd

FeatureFn = Callable[[pd.DataFrame], pd.Series]


def _burnout_minus_engagement(df: pd.DataFrame) -> pd.Series:
    # F11: burnout_score - engagement_score
    return df["burnout_score"] - df["engagement_score"]


def _strain_balance_index(df: pd.DataFrame) -> pd.Series:
    # F12: burnout_score - 0.5 * (engagement_score + work_life_balance_score)
    return df["burnout_score"] - 0.5 * (df["engagement_score"] + df["work_life_balance_score"])


def _burnout_to_support_ratio(df: pd.DataFrame) -> pd.Series:
    # F20: burnout_score / clip(manager_support_score, lower=1.0)
    return df["burnout_score"] / df["manager_support_score"].clip(lower=1.0)


def _overtime_unbuffered(df: pd.DataFrame) -> pd.Series:
    # F21: overtime_hours_per_week / clip(manager_support_score, lower=1.0)
    return df["overtime_hours_per_week"] / df["manager_support_score"].clip(lower=1.0)


def _avg_years_per_company(df: pd.DataFrame) -> pd.Series:
    # F04: total_working_years / (num_prior_companies + 1.0)
    return df["total_working_years"] / (df["num_prior_companies"] + 1.0)


def _job_change_rate(df: pd.DataFrame) -> pd.Series:
    # F03: num_prior_companies / clip(total_working_years, lower=1.0)
    return df["num_prior_companies"] / df["total_working_years"].clip(lower=1.0)


def _promo_stagnation_ratio(df: pd.DataFrame) -> pd.Series:
    # F05: clip(years_since_promotion / clip(years_at_company, lower=0.5), 0.0, 1.0)
    return (df["years_since_promotion"] / df["years_at_company"].clip(lower=0.5)).clip(0.0, 1.0)


def _dept_x_ai_tools(df: pd.DataFrame) -> pd.Series:
    # Mission B CC_018: department x uses_ai_tools_at_work 를 하나의 범주로 합친 열
    return df["department"].astype(str) + "|" + df["uses_ai_tools_at_work"].astype(str)


def _income_mod1000(df: pd.DataFrame) -> pd.Series:
    # monthly_income 끝 세 자리. CatBoost는 수치형을 최대 254구간으로 묶어 자릿수 패턴을 볼 수 없다
    return (df["monthly_income"] % 1000).astype(str)


def _income_mod500(df: pd.DataFrame) -> pd.Series:
    # monthly_income을 500으로 나눈 나머지. 끝 세 자리보다 기존 변수로 복원하기 어렵다 (PROTOCOL.md 추가 후보)
    return (df["monthly_income"] % 500).astype(str)


def _income_mod200(df: pd.DataFrame) -> pd.Series:
    # monthly_income을 200으로 나눈 나머지 (PROTOCOL.md 묶음 후보)
    return (df["monthly_income"] % 200).astype(str)


def _income_value_cat(df: pd.DataFrame) -> pd.Series:
    # monthly_income의 정확한 값을 범주로 (CatBoost의 타깃 통계 인코딩 대상이 되게 함)
    return df["monthly_income"].astype(str)


# ---------------- 원본 데이터(외부 5,000행)를 쓰는 Feature (2026-12-28, 가설은 recursive/hypotheses.json) ----------------
# 출처: Kaggle uditjain13/employee-attrition-and-hr-analytics-2026. 대회 행의 타깃은 쓰지 않는다.
ORIG_PATH = Path(__file__).resolve().parent.parent / "data" / "original" / "files" / "employee_attrition_hr_2026.csv"


@lru_cache(maxsize=1)
def _orig() -> pd.DataFrame:
    o = pd.read_csv(ORIG_PATH)
    o["y"] = (o["attrition"] == "Yes").astype(int)
    return o


@lru_cache(maxsize=1)
def _orig_model_columns():
    cols = [c for c in _orig().columns if c not in ("employee_id", "attrition", "y")]
    cats = [c for c in cols if _orig()[c].dtype.kind not in "if"]
    return cols, cats


def _orig_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols, cats = _orig_model_columns()
    X = df[cols].copy()
    for c in cats:
        X[c] = X[c].astype(str)
    return X


def _fit_orig_model(rows: np.ndarray):
    from catboost import CatBoostClassifier, Pool
    cols, cats = _orig_model_columns()
    o = _orig().iloc[rows]
    model = CatBoostClassifier(iterations=600, depth=4, learning_rate=0.02, l2_leaf_reg=5.0, random_seed=42,
                               verbose=0, allow_writing_files=False, thread_count=4)
    model.fit(Pool(_orig_frame(o), o["y"], cat_features=cats))
    return model


@lru_cache(maxsize=1)
def _orig_full_model():
    return _fit_orig_model(np.arange(len(_orig())))


@lru_cache(maxsize=1)
def _orig_oof_risk() -> np.ndarray:
    """원본 행마다, 그 행을 빼고 학습한 모델의 예측 위험 (라벨을 그대로 옮기지 않기 위해 5-Fold)."""
    o = _orig()
    cols, cats = _orig_model_columns()
    part = np.random.default_rng(42).integers(0, 5, len(o))
    risk = np.zeros(len(o))
    for k in range(5):
        model = _fit_orig_model(np.flatnonzero(part != k))
        risk[part == k] = model.predict_proba(_orig_frame(o[part == k]))[:, 1]
    return risk


def _by_income(df: pd.DataFrame, table: pd.Series, fill: float) -> pd.Series:
    return df["monthly_income"].map(table).fillna(fill).astype(float)


def _orig_label_same_income(df: pd.DataFrame) -> pd.Series:
    o = _orig()
    prior = float(o["y"].mean())
    g = o.groupby("monthly_income")["y"].agg(["sum", "size"])
    return _by_income(df, (g["sum"] + 2.0 * prior) / (g["size"] + 2.0), prior)


def _orig_risk_same_income(df: pd.DataFrame) -> pd.Series:
    o = _orig()
    table = pd.Series(_orig_oof_risk(), index=o["monthly_income"].to_numpy()).groupby(level=0).mean()
    return _by_income(df, table, float(o["y"].mean()))


def _orig_count_same_income(df: pd.DataFrame) -> pd.Series:
    return _by_income(df, _orig()["monthly_income"].value_counts(), 0.0)


def _orig_label_income_window(df: pd.DataFrame, k: int = 50) -> pd.Series:
    o = _orig().sort_values(["monthly_income", "employee_id"])
    inc = o["monthly_income"].to_numpy()
    cum = np.concatenate([[0], np.cumsum(o["y"].to_numpy())])
    pos = np.searchsorted(inc, df["monthly_income"].to_numpy())
    lo = np.clip(pos - k // 2, 0, len(inc) - k)
    return pd.Series((cum[lo + k] - cum[lo]) / k, index=df.index)


def _orig_model_pred(df: pd.DataFrame) -> pd.Series:
    return pd.Series(_orig_full_model().predict_proba(_orig_frame(df))[:, 1], index=df.index)


FEATURES: Dict[str, FeatureFn] = {
    "orig_label_same_income": _orig_label_same_income,
    "orig_risk_same_income": _orig_risk_same_income,
    "orig_count_same_income": _orig_count_same_income,
    "orig_label_income_window": _orig_label_income_window,
    "orig_model_pred": _orig_model_pred,
    "income_mod1000": _income_mod1000,                       # 자릿수 (2026-12-27)
    "income_mod500": _income_mod500,                         # 자릿수 (2026-12-28)
    "income_mod200": _income_mod200,
    "income_value_cat": _income_value_cat,                   # 정확한 값 (2026-12-27)
    "burnout_minus_engagement": _burnout_minus_engagement,   # F11
    "strain_balance_index": _strain_balance_index,           # F12
    "burnout_to_support_ratio": _burnout_to_support_ratio,   # F20
    "overtime_unbuffered": _overtime_unbuffered,             # F21
    "avg_years_per_company": _avg_years_per_company,         # F04
    "job_change_rate": _job_change_rate,                     # F03
    "promo_stagnation_ratio": _promo_stagnation_ratio,       # F05
    "dept_x_ai_tools": _dept_x_ai_tools,                     # CC_018 (범주형)
}

# 범주형으로 다룰 Feature (CatBoost cat_features로 넘긴다)
CATEGORICAL_FEATURES = {"dept_x_ai_tools", "income_mod1000", "income_mod500", "income_mod200", "income_value_cat"}


# ---------------- Fold별로 통계를 맞춰야 하는 Feature ----------------
# 학습 Fold의 행만으로 통계를 구하고(fit), 그 통계를 학습·검증·Test 행에 똑같이 적용한다(transform).
# 타깃은 쓰지 않는다. 검증 Fold와 Test의 값이 통계에 섞이지 않도록 trainer가 Fold마다 호출한다.

def _fit_ai_risk_z(train_X: pd.DataFrame) -> Dict[str, pd.Series]:
    # F15: mean/std(perceived_ai_job_risk | job_role). std는 Mission A와 같은 pandas 기본값(ddof=1)
    g = train_X.groupby("job_role")["perceived_ai_job_risk"]
    return {"mean": g.mean(), "std": g.std().replace(0, np.nan)}


def _transform_ai_risk_z(X: pd.DataFrame, state: Dict[str, pd.Series]) -> pd.Series:
    role = X["job_role"]
    mean = role.map(state["mean"])
    std = role.map(state["std"])
    if mean.isna().any() or std.isna().any():
        missing = sorted(set(role[mean.isna() | std.isna()]))
        raise ValueError(f"학습 Fold에 없거나 표준편차가 0인 직무가 있습니다: {missing}")
    return (X["perceived_ai_job_risk"] - mean) / std


FOLD_FEATURES = {
    "ai_risk_z_within_role": (_fit_ai_risk_z, _transform_ai_risk_z),   # F15
}

NULL_PREFIX = "null_perm_"
# 가짜 Feature 섞기용 seed. Train과 Test는 서로 다른 seed로 섞는다.
NULL_SEED_TRAIN = 20261221
NULL_SEED_TEST = 20261222


def validate_names(names: Iterable[str]) -> List[str]:
    names = list(names)
    unknown = []
    for n in names:
        base = n[len(NULL_PREFIX):] if n.startswith(NULL_PREFIX) else n
        if base not in FEATURES and not (base == n and n in FOLD_FEATURES):
            unknown.append(n)
    if unknown:
        raise ValueError(f"알 수 없는 Feature: {unknown}. 사용 가능: {sorted(FEATURES)} (또는 {NULL_PREFIX}<이름>)")
    if len(set(names)) != len(names):
        raise ValueError(f"Feature 이름이 중복되었습니다: {names}")
    return names


def add_features(df: pd.DataFrame, names: Iterable[str], seed: int) -> pd.DataFrame:
    """df에 파생 Feature 열을 추가한 사본을 돌려준다. 원본 열은 바꾸지 않는다."""
    names = validate_names(names)
    out = df.copy()
    for i, n in enumerate(names):
        if n in FOLD_FEATURES:
            continue   # Fold마다 trainer가 계산한다
        base = n[len(NULL_PREFIX):] if n.startswith(NULL_PREFIX) else n
        if base in CATEGORICAL_FEATURES:
            values = FEATURES[base](df).astype(str).to_numpy()
            if n.startswith(NULL_PREFIX):
                values = values[np.random.default_rng(seed + i).permutation(len(values))]
            out[n] = values
            continue
        if n.startswith(NULL_PREFIX):
            values = FEATURES[base](df).to_numpy(dtype=float)
            rng = np.random.default_rng(seed + i)
            out[n] = values[rng.permutation(len(values))]
        else:
            out[n] = FEATURES[n](df).astype(float)
        if not np.isfinite(out[n].to_numpy()).all():
            raise ValueError(f"Feature {n}에 유한하지 않은 값이 있습니다.")
    return out


def is_categorical(name: str) -> bool:
    base = name[len(NULL_PREFIX):] if name.startswith(NULL_PREFIX) else name
    return base in CATEGORICAL_FEATURES


def add_fold_features(X_tr: pd.DataFrame, X_va: pd.DataFrame, X_te: pd.DataFrame, names: List[str],
                      insert_at: int):
    """Fold별 Feature를 학습 Fold 통계로 계산해 세 표의 같은 위치(insert_at)에 끼워 넣은 사본을 돌려준다."""
    X_tr, X_va, X_te = X_tr.copy(), X_va.copy(), X_te.copy()
    for j, n in enumerate(names):
        fit, transform = FOLD_FEATURES[n]
        state = fit(X_tr)
        for frame in (X_tr, X_va, X_te):
            col = transform(frame, state).astype(float)
            if not np.isfinite(col.to_numpy()).all():
                raise ValueError(f"Fold Feature {n}에 유한하지 않은 값이 있습니다.")
            frame.insert(insert_at + j, n, col.to_numpy())
    return X_tr, X_va, X_te
