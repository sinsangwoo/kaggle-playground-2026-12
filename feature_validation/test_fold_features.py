"""Fold별 Feature(F15 ai_risk_z_within_role)가 학습 Fold 통계만 쓰는지 확인하는 시험.

1) 전체 Train으로 fit 하면 Mission A 정의((x - mean(x|role)) / std(x|role), ddof=1)와 같은 값이 나오는지
2) 검증·Test 행의 값을 바꿔도 학습 Fold 통계(=검증·Test에 적용되는 값의 기준)가 변하지 않는지
3) 학습 Fold 통계가 실제로 학습 행만의 평균·표준편차와 같은지
사용: python feature_validation/test_fold_features.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from catboost_pipeline.features import FOLD_FEATURES, add_fold_features  # noqa: E402

df = pd.read_csv(ROOT / "data" / "train.csv", nrows=60000)
y = (df["attrition"] == "Yes").astype(int).to_numpy()
X = df[["perceived_ai_job_risk", "job_role", "age"]].copy()
X["job_role"] = X["job_role"].astype(str)
fit, transform = FOLD_FEATURES["ai_risk_z_within_role"]

# 1) Mission A 정의와 일치
ref = (X["perceived_ai_job_risk"] - X.groupby("job_role")["perceived_ai_job_risk"].transform("mean")) \
    / X.groupby("job_role")["perceived_ai_job_risk"].transform("std")
got = transform(X, fit(X))
assert np.allclose(ref.to_numpy(), got.to_numpy(), rtol=0, atol=1e-12), "Mission A 정의와 다름"
print("1) 전체 fit 값이 Mission A 정의와 같음: 최대 차이", float(np.max(np.abs(ref - got))))

tr, va = next(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
X_tr, X_va, X_te = X.iloc[tr], X.iloc[va], X.iloc[va].iloc[:5000]
a_tr, a_va, a_te = add_fold_features(X_tr, X_va, X_te, ["ai_risk_z_within_role"], insert_at=1)

# 2) 검증·Test 값을 크게 바꿔도 학습 Fold 쪽 결과와, 같은 원본 값에 적용되는 변환이 바뀌지 않아야 함
X_va2 = X_va.copy(); X_va2["perceived_ai_job_risk"] = X_va2["perceived_ai_job_risk"] * 100 + 999
X_te2 = X_te.copy(); X_te2["perceived_ai_job_risk"] = -X_te2["perceived_ai_job_risk"]
b_tr, b_va, _ = add_fold_features(X_tr, X_va2, X_te2, ["ai_risk_z_within_role"], insert_at=1)
assert np.array_equal(a_tr["ai_risk_z_within_role"].to_numpy(), b_tr["ai_risk_z_within_role"].to_numpy())
st = fit(X_tr)
expect_va2 = (X_va2["perceived_ai_job_risk"] - X_va2["job_role"].map(st["mean"])) / X_va2["job_role"].map(st["std"])
assert np.allclose(b_va["ai_risk_z_within_role"].to_numpy(), expect_va2.to_numpy(), atol=1e-12)
print("2) 검증·Test 값을 바꿔도 학습 Fold 값과 통계가 그대로임")

# 3) 학습 Fold 통계 = 학습 행만의 평균·표준편차 (전체 Train 통계와는 다름)
full = fit(X)
print("3) 학습 Fold 평균과 전체 평균의 최대 차이:", float((st["mean"] - full["mean"]).abs().max()),
      "| 학습 Fold 평균이 학습 행만으로 계산됨:",
      bool(np.allclose(st["mean"], X_tr.groupby("job_role")["perceived_ai_job_risk"].mean())))
# 열 위치: insert_at 위치에 들어가는지
assert list(a_tr.columns) == ["perceived_ai_job_risk", "ai_risk_z_within_role", "job_role", "age"]
print("열 위치 확인:", list(a_va.columns))
print("모든 시험 통과")
