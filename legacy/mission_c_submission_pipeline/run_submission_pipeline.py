"""Mission C — Kaggle Submission Pipeline 실행 스크립트.

흐름:
    데이터 로드 -> 입력 점검(컬럼·자료형·ID·결측·미관측 범주)
    -> 전처리 fit(Train 전체만) -> 모델 학습(Train 전체)
    -> Test 확률 예측 -> submission.csv 작성 -> 디스크에서 다시 읽어 검증
    -> run_metadata.json / verification_report.md / submission_history.jsonl 기록

사용법:
    python run_submission_pipeline.py                       # 기본 모델(logreg_baseline)
    python run_submission_pipeline.py --model lightgbm_diagnostic
    python run_submission_pipeline.py --list-models
    python run_submission_pipeline.py --unknown-policy ignore
    python run_submission_pipeline.py --compare-with runs/<이전 실행>/submission.csv

원칙:
    - 이 스크립트는 모델 선택(Validation)을 하지 않는다. 선택된 모델을 Train 전체로
      재학습해 Test를 예측하는 단계만 담당한다.
    - Test 데이터의 통계량은 어떤 전처리 fit에도 쓰이지 않는다.
    - Kaggle 자동 제출/업로드를 하지 않는다. 파일 생성까지만 수행한다.
    - 검증을 하나라도 통과하지 못하면 status를 "failed_verification"으로 기록하고
      파일 이름을 submission_FAILED_VERIFICATION.csv로 바꿔 정상 산출물과 구분한다.

[재구성 기록 — 2026-12-20]
이 파일은 2026-12-20 20:38:10 시점에 0바이트로 비어 있는 상태로 발견되었다(원인 미확인).
남아 있던 runs/*/run_metadata.json·verification_report.md의 항목 구조를 기준으로 다시 작성했고,
재구성본이 이전 실행과 같은 예측을 내는지 --compare-with 옵션으로 대조할 수 있게 했다.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
import uuid
import warnings
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from submission_config import MODEL_REGISTRY, ModelSpec, PipelineConfig  # noqa: E402


class SubmissionPipelineError(RuntimeError):
    """단계 정보를 포함한 파이프라인 오류."""

    def __init__(self, stage: str, message: str, detail: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(f"[{stage}] {message}")
        self.stage = stage
        self.detail = detail or {}


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _save_json(data: Dict[str, Any], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)


def _env_info() -> Dict[str, str]:
    import joblib
    import sklearn

    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }
    try:
        import lightgbm

        info["lightgbm"] = lightgbm.__version__
    except ImportError:
        info["lightgbm"] = "not installed"
    return info


# ---------------------------------------------------------------------------
# 1. 데이터 로드 및 입력 점검
# ---------------------------------------------------------------------------
def load_data(cfg: PipelineConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for p in (cfg.data.train_path, cfg.data.test_path, cfg.data.sample_submission_path):
        if not Path(p).exists():
            raise SubmissionPipelineError("데이터 로드", f"파일이 없습니다: {p}")
    train = pd.read_csv(cfg.data.train_path)
    test = pd.read_csv(cfg.data.test_path)
    sample = pd.read_csv(cfg.data.sample_submission_path)
    return train, test, sample


def inspect_inputs(
    train: pd.DataFrame, test: pd.DataFrame, sample: pd.DataFrame, cfg: PipelineConfig
) -> Dict[str, Any]:
    d = cfg.data
    id_col, target_col = d.id_col, d.target_col

    if id_col not in train or id_col not in test or id_col not in sample:
        raise SubmissionPipelineError("입력 점검", f"ID 컬럼 '{id_col}'이 일부 파일에 없습니다.")
    if target_col not in train:
        raise SubmissionPipelineError("입력 점검", f"Train에 Target 컬럼 '{target_col}'이 없습니다.")
    if list(sample.columns) != list(d.submission_columns):
        raise SubmissionPipelineError(
            "입력 점검",
            f"Sample Submission 컬럼이 예상과 다릅니다: {list(sample.columns)}",
        )

    diff_tr = [c for c in train.columns if c not in test.columns]
    diff_te = [c for c in test.columns if c not in train.columns]
    if diff_tr != [target_col] or diff_te:
        raise SubmissionPipelineError(
            "입력 점검",
            "Train/Test 컬럼 차이가 Target 하나가 아닙니다.",
            {"train_minus_test": diff_tr, "test_minus_train": diff_te},
        )

    feature_cols = [c for c in test.columns if c != id_col]
    if cfg.selected_feature_cols is not None:
        missing = [c for c in cfg.selected_feature_cols if c not in feature_cols]
        if missing:
            raise SubmissionPipelineError("입력 점검", f"선택된 Feature가 데이터에 없습니다: {missing}")
        feature_cols = list(cfg.selected_feature_cols)

    dtype_diff = [
        {"col": c, "train": str(train[c].dtype), "test": str(test[c].dtype)}
        for c in feature_cols
        if str(train[c].dtype) != str(test[c].dtype)
    ]
    bool_cols = [c for c in feature_cols if train[c].dtype == bool]
    obj_cols = [
        c for c in feature_cols
        if train[c].dtype == object or str(train[c].dtype) in ("string", "str", "category")
    ]
    if d.treat_bool_as_categorical:
        categorical_cols = obj_cols + bool_cols
    else:
        categorical_cols = obj_cols
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]
    non_numeric_left = [c for c in numeric_cols if not pd.api.types.is_numeric_dtype(train[c])]
    if non_numeric_left:
        raise SubmissionPipelineError("입력 점검", f"수치형으로 분류할 수 없는 컬럼: {non_numeric_left}")

    # ID 무결성
    tr_id, te_id, sa_id = train[id_col], test[id_col], sample[id_col]
    id_integrity = {
        "id_col": id_col,
        "train_id_dtype": str(tr_id.dtype),
        "test_id_dtype": str(te_id.dtype),
        "sample_id_dtype": str(sa_id.dtype),
        "train_id_range": [int(tr_id.min()), int(tr_id.max())],
        "test_id_range": [int(te_id.min()), int(te_id.max())],
        "sample_id_range": [int(sa_id.min()), int(sa_id.max())],
        "train_id_missing": int(tr_id.isna().sum()),
        "test_id_missing": int(te_id.isna().sum()),
        "sample_id_missing": int(sa_id.isna().sum()),
        "train_id_duplicates": int(tr_id.duplicated().sum()),
        "test_id_duplicates": int(te_id.duplicated().sum()),
        "sample_id_duplicates": int(sa_id.duplicated().sum()),
        "train_test_id_overlap": int(np.intersect1d(tr_id.values, te_id.values).size),
        "test_vs_sample_length_match": bool(len(te_id) == len(sa_id)),
        "test_vs_sample_set_match": bool(set(te_id.tolist()) == set(sa_id.tolist())),
        "test_vs_sample_order_exact_match": bool(
            len(te_id) == len(sa_id) and np.array_equal(te_id.values, sa_id.values)
        ),
    }
    if id_integrity["test_id_missing"] or id_integrity["test_id_duplicates"]:
        raise SubmissionPipelineError("입력 점검", "Test ID에 결측 또는 중복이 있습니다.", id_integrity)
    if not id_integrity["test_vs_sample_set_match"]:
        raise SubmissionPipelineError("입력 점검", "Test ID 집합과 Sample Submission ID 집합이 다릅니다.")

    # 결측·무한값
    tr_missing = {c: int(v) for c, v in train[feature_cols].isna().sum().items() if v > 0}
    te_missing = {c: int(v) for c, v in test[feature_cols].isna().sum().items() if v > 0}
    tr_inf = {
        c: int(np.isinf(train[c].to_numpy(dtype=float)).sum())
        for c in numeric_cols if np.isinf(train[c].to_numpy(dtype=float)).any()
    }
    te_inf = {
        c: int(np.isinf(test[c].to_numpy(dtype=float)).sum())
        for c in numeric_cols if np.isinf(test[c].to_numpy(dtype=float)).any()
    }

    # 미관측 범주
    unseen: Dict[str, Any] = {}
    total_unseen_rows = 0
    unseen_row_mask = np.zeros(len(test), dtype=bool)
    for c in categorical_cols:
        tr_vals = train[c].astype(str)
        te_vals = test[c].astype(str)
        tr_set, te_set = set(tr_vals.unique()), set(te_vals.unique())
        unseen_vals = sorted(te_set - tr_set)
        mask = te_vals.isin(unseen_vals).to_numpy()
        unseen_row_mask |= mask
        unseen[c] = {
            "train_nunique": len(tr_set),
            "test_nunique": len(te_set),
            "train_categories": sorted(tr_set),
            "unseen_in_test": unseen_vals,
            "unseen_test_row_count": int(mask.sum()),
            "present_in_train_only": sorted(tr_set - te_set),
        }
    total_unseen_rows = int(unseen_row_mask.sum())

    return {
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "sample_submission_shape": list(sample.shape),
        "train_columns": list(train.columns),
        "test_columns": list(test.columns),
        "column_diff_train_minus_test": diff_tr,
        "column_diff_test_minus_train": diff_te,
        "dtype_differences_train_vs_test": dtype_diff,
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "bool_cols": bool_cols,
        "id_integrity": id_integrity,
        "missing_values": {
            "train_missing_by_col": tr_missing,
            "test_missing_by_col": te_missing,
            "target_missing": int(train[target_col].isna().sum()),
        },
        "infinite_values": {"train_inf_by_col": tr_inf, "test_inf_by_col": te_inf},
        "unknown_category_policy": d.unknown_category_policy,
        "total_unseen_test_rows": total_unseen_rows,
        "categorical_unseen_check": unseen,
    }


def encode_target(train: pd.DataFrame, cfg: PipelineConfig) -> Tuple[np.ndarray, Dict[str, Any]]:
    raw = train[cfg.data.target_col]
    observed = sorted(raw.astype(str).unique().tolist())
    expected = sorted(cfg.data.target_mapping.keys())
    if observed != expected:
        raise SubmissionPipelineError(
            "Target 인코딩", f"Target 값이 예상과 다릅니다. 관측={observed}, 예상={expected}"
        )
    y = raw.astype(str).map(cfg.data.target_mapping).to_numpy(dtype=np.int64)
    info = {
        "mapping": cfg.data.target_mapping,
        "positive_count": int(y.sum()),
        "negative_count": int((y == 0).sum()),
        "positive_ratio": round(float(y.mean()), 8),
    }
    return y, info


# ---------------------------------------------------------------------------
# 2. 전처리 + 모델 (family별 빌더) — fit은 Train 전체에서만 수행
# ---------------------------------------------------------------------------
def _to_categorical_frame(
    df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str],
    categories: Dict[str, List[str]],
) -> pd.DataFrame:
    """수치형은 그대로, 범주형은 Train에서 정한 categories로 고정한 Categorical로 변환.

    Train에 없던 값은 Categorical 규칙상 NaN이 된다. 정책이 'error'이면
    이 함수에 오기 전에 inspect_inputs 결과로 실행을 중단한다.
    """
    out = df[numeric_cols].copy()
    for c in categorical_cols:
        out[c] = pd.Categorical(df[c].astype(str), categories=categories[c])
    return out[numeric_cols + categorical_cols]


class FittedModel:
    """family와 무관하게 fit / predict_proba(양성 확률) 인터페이스를 통일한 래퍼."""

    def __init__(self, spec: ModelSpec, numeric_cols: List[str], categorical_cols: List[str],
                 unknown_policy: str) -> None:
        self.spec = spec
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols
        self.unknown_policy = unknown_policy
        self.categories: Dict[str, List[str]] = {}
        self.model: Any = None
        self.details: Dict[str, Any] = {}

    def _prep_cat_str(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.numeric_cols + self.categorical_cols].copy()
        for c in self.categorical_cols:
            X[c] = X[c].astype(str)
        return X

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "FittedModel":
        fam = self.spec.family
        if fam == "sklearn_linear":
            from sklearn.compose import ColumnTransformer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import OneHotEncoder, StandardScaler

            handle = "error" if self.unknown_policy == "error" else "ignore"
            pre = ColumnTransformer(
                [
                    ("num", StandardScaler(), self.numeric_cols),
                    ("cat", OneHotEncoder(drop="first", handle_unknown=handle, sparse_output=True),
                     self.categorical_cols),
                ],
                remainder="drop",
            )
            self.model = Pipeline([("preprocess", pre), ("model", LogisticRegression(**self.spec.params))])
            Xp = self._prep_cat_str(X)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.model.fit(Xp, y)
            lr = self.model.named_steps["model"]
            self.details = {
                "n_iter": int(np.max(lr.n_iter_)),
                "converged": bool(np.max(lr.n_iter_) < self.spec.params.get("max_iter", 100)),
                "transformed_dim": int(self.model.named_steps["preprocess"].transform(Xp.head(1)).shape[1]),
                "fit_warnings": [f"{w.category.__name__}: {w.message}" for w in caught],
            }
        elif fam in ("lightgbm", "sklearn_hgb"):
            self.categories = {c: sorted(X[c].astype(str).unique().tolist()) for c in self.categorical_cols}
            Xc = _to_categorical_frame(X, self.numeric_cols, self.categorical_cols, self.categories)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                if fam == "lightgbm":
                    import lightgbm as lgb

                    self.model = lgb.LGBMClassifier(**self.spec.params)
                    self.model.fit(Xc, y)
                else:
                    from sklearn.ensemble import HistGradientBoostingClassifier

                    self.model = HistGradientBoostingClassifier(categorical_features="from_dtype",
                                                                **self.spec.params)
                    self.model.fit(Xc, y)
            self.details = {
                "transformed_dim": int(Xc.shape[1]),
                "train_categories": self.categories,
                "fit_warnings": [f"{w.category.__name__}: {w.message}" for w in caught],
            }
            if fam == "lightgbm":
                self.details["n_trees"] = int(self.model.booster_.num_trees())
        else:
            raise SubmissionPipelineError("모델 학습", f"지원하지 않는 family: {fam}")
        return self

    def predict_proba_pos(self, X: pd.DataFrame) -> np.ndarray:
        fam = self.spec.family
        if fam == "sklearn_linear":
            proba = self.model.predict_proba(self._prep_cat_str(X))
            classes = list(self.model.named_steps["model"].classes_)
        else:
            Xc = _to_categorical_frame(X, self.numeric_cols, self.categorical_cols, self.categories)
            # 이중 방어선: Categorical 변환에서 새로 생긴 NaN = Train에 없던 범주
            new_nan = {
                c: int((Xc[c].isna() & X[c].notna()).sum())
                for c in self.categorical_cols if (Xc[c].isna() & X[c].notna()).any()
            }
            if new_nan and self.unknown_policy == "error":
                raise SubmissionPipelineError(
                    "예측", f"Train에 없던 범주가 Categorical 변환 중 NaN이 되었습니다: {new_nan}", new_nan)
            self.details["predict_unseen_to_nan"] = new_nan
            proba = self.model.predict_proba(Xc)
            classes = list(self.model.classes_)
        if 1 not in classes:
            raise SubmissionPipelineError("예측", f"양성 클래스(1)가 모델 classes_에 없습니다: {classes}")
        return np.asarray(proba[:, classes.index(1)], dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. 제출 파일 검증 (디스크에서 다시 읽어 확인)
# ---------------------------------------------------------------------------
def verify_submission(path: Path, test: pd.DataFrame, sample: pd.DataFrame,
                      cfg: PipelineConfig, train_pos_ratio: float) -> Dict[str, Any]:
    id_col = cfg.data.id_col
    pred_col = cfg.data.submission_columns[1]
    sub = pd.read_csv(path)
    pred_raw = sub[pred_col] if pred_col in sub else pd.Series(dtype=float)
    pred_num = pd.to_numeric(pred_raw, errors="coerce")
    non_numeric = int((pred_num.isna() & pred_raw.notna()).sum())
    finite = np.isfinite(pred_num.to_numpy(dtype=float))
    n_unique = int(pred_num.nunique())

    checks = {
        "column_names_and_order_exact": list(sub.columns) == list(cfg.data.submission_columns),
        "row_count_matches_test": len(sub) == len(test),
        "row_count_matches_sample": len(sub) == len(sample),
        "id_no_missing": bool(sub[id_col].notna().all()) if id_col in sub else False,
        "id_no_duplicates": bool(not sub[id_col].duplicated().any()) if id_col in sub else False,
        "id_set_matches_sample": set(sub[id_col].tolist()) == set(sample[id_col].tolist()),
        "id_order_matches_sample": len(sub) == len(sample)
        and np.array_equal(sub[id_col].values, sample[id_col].values),
        "id_order_matches_test": len(sub) == len(test)
        and np.array_equal(sub[id_col].values, test[id_col].values),
        "pred_is_numeric_dtype": bool(pd.api.types.is_numeric_dtype(pred_raw)),
        "pred_no_missing": bool(pred_raw.notna().all()) and len(pred_raw) > 0,
        "pred_no_non_numeric_values": non_numeric == 0,
        "pred_no_infinite_values": bool(finite[pred_num.notna().to_numpy()].all()),
        "pred_in_0_1_range": bool(((pred_num >= 0) & (pred_num <= 1)).all()),
        "pred_is_continuous_probability_not_binary": not set(pred_num.dropna().unique()).issubset({0.0, 1.0}),
        "pred_is_not_constant": n_unique > 1,
    }
    # Test 순서가 Sample 순서와 원래 달랐던 경우에는 id_order_matches_test를 강제하지 않는다
    # (제출 파일은 Sample 순서를 따르도록 정렬하기 때문). 이 경우 판단 근거를 남긴다.
    test_sample_same_order = np.array_equal(test[id_col].values, sample[id_col].values)
    required = dict(checks)
    if not test_sample_same_order:
        required.pop("id_order_matches_test")

    q = pred_num.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
    summary = {
        "min": round(float(pred_num.min()), 8),
        "q01": round(float(q.loc[0.01]), 8),
        "q25": round(float(q.loc[0.25]), 8),
        "median": round(float(q.loc[0.5]), 8),
        "mean": round(float(pred_num.mean()), 8),
        "std": round(float(pred_num.std()), 8),
        "q75": round(float(q.loc[0.75]), 8),
        "q99": round(float(q.loc[0.99]), 8),
        "max": round(float(pred_num.max()), 8),
        "train_actual_pos_ratio": round(train_pos_ratio, 8),
        "abs_diff_mean_prob_vs_train_rate": round(abs(float(pred_num.mean()) - train_pos_ratio), 8),
    }
    return {
        "all_passed": bool(all(required.values())),
        "checks": {k: bool(v) for k, v in checks.items()},
        "checks_not_required": [k for k in checks if k not in required],
        "file_path": str(path),
        "file_size_bytes": path.stat().st_size,
        "submission_shape": list(sub.shape),
        "columns": list(sub.columns),
        "id_missing_count": int(sub[id_col].isna().sum()) if id_col in sub else -1,
        "id_duplicate_count": int(sub[id_col].duplicated().sum()) if id_col in sub else -1,
        "pred_missing_count": int(pred_raw.isna().sum()),
        "pred_non_numeric_count": non_numeric,
        "pred_infinite_count": int((~finite & pred_num.notna().to_numpy()).sum()),
        "pred_unique_values": n_unique,
        "prediction_summary": summary,
        "head_3": sub.head(3).to_dict(orient="records"),
        "tail_3": sub.tail(3).to_dict(orient="records"),
    }


def compare_with_previous(new_path: Path, old_path: Path, id_col: str, pred_col: str) -> Dict[str, Any]:
    """이전 실행의 submission.csv와 예측값을 대조한다 (재현성 확인용)."""
    new, old = pd.read_csv(new_path), pd.read_csv(old_path)
    merged = new.merge(old, on=id_col, suffixes=("_new", "_old"), how="outer", indicator=True)
    both = merged[merged["_merge"] == "both"]
    diff = (both[f"{pred_col}_new"] - both[f"{pred_col}_old"]).abs()
    corr = float(np.corrcoef(both[f"{pred_col}_new"], both[f"{pred_col}_old"])[0, 1]) if len(both) > 1 else None
    return {
        "previous_file": str(old_path),
        "rows_new": len(new), "rows_old": len(old),
        "ids_only_in_new": int((merged["_merge"] == "left_only").sum()),
        "ids_only_in_old": int((merged["_merge"] == "right_only").sum()),
        "max_abs_diff": float(diff.max()) if len(diff) else None,
        "mean_abs_diff": float(diff.mean()) if len(diff) else None,
        "n_diff_gt_1e-9": int((diff > 1e-9).sum()),
        "pearson_corr": corr,
    }


# ---------------------------------------------------------------------------
# 4. 보고서
# ---------------------------------------------------------------------------
def write_verification_report(meta: Dict[str, Any], path: Path) -> None:
    v = meta.get("verification") or {}
    ins = meta.get("input_inspection") or {}
    spec = meta["model_spec"]
    lines = [
        f"# Kaggle Submission Pipeline 검증 보고서 — `{meta['run_id']}`",
        "",
        f"- **상태**: `{meta['status']}`",
        f"- **실행 시각**: {meta['timestamp']}",
        f"- **사용 모델**: `{spec['key']}` — {spec['display_name']}",
        f"- **참고 안내**: {spec['reference_holdout_note']}",
        "- **주의**: 최종 모델은 아직 확정되지 않았으며, 본 실행은 **전체 Train 데이터 재학습 → "
        "Test 확률 예측 → 로컬 제출 파일 생성** 과정이다. Kaggle 자동 제출/업로드는 수행하지 않았다.",
        "",
        "## 1. 데이터 및 미관측 범주 점검",
        "",
    ]
    if ins:
        idi = ins["id_integrity"]
        lines += [
            f"- Train 크기: `{ins['train_shape'][0]:,}행 × {ins['train_shape'][1]}열`",
            f"- Test 크기: `{ins['test_shape'][0]:,}행 × {ins['test_shape'][1]}열`",
            f"- Sample Submission 크기: `{ins['sample_submission_shape'][0]:,}행 × {ins['sample_submission_shape'][1]}열`",
            f"- Train - Test 컬럼 차이: `{ins['column_diff_train_minus_test']}`",
            f"- Test - Train 컬럼 차이: `{ins['column_diff_test_minus_train']}`",
            f"- Train/Test ID 중첩 건수: `{idi['train_test_id_overlap']}`",
            f"- Test vs Sample ID 순서 완전 일치: `{idi['test_vs_sample_order_exact_match']}`",
            f"- 자료형 불일치 컬럼: `{ins['dtype_differences_train_vs_test']}`",
            f"- 미관측 범주 처리 정책: `{ins['unknown_category_policy']}`",
            f"- Test 내 미관측 범주 총 행 수: `{ins['total_unseen_test_rows']}`",
            "",
            "| 범주형/bool 컬럼 | Train 고유값 수 | Test 고유값 수 | Test 미관측 범주 | 미관측 행 수 |",
            "|---|---:|---:|---|---:|",
        ]
        for c, u in ins["categorical_unseen_check"].items():
            lines.append(
                f"| `{c}` | {u['train_nunique']} | {u['test_nunique']} | "
                f"{', '.join(u['unseen_in_test']) or '없음'} | {u['unseen_test_row_count']} |"
            )
    fd = meta.get("model_fit_details") or {}
    lines += [
        "",
        "## 2. 모델 및 전처리 설정",
        "",
        f"- **전처리**: {spec['preprocessing_note']}",
        f"- **모델 파라미터**: `{json.dumps(spec['params'], ensure_ascii=False)}`",
    ]
    if ins:
        lines.append(
            f"- **사용 Feature 수**: {len(ins['feature_cols'])}개 "
            f"(수치형 {len(ins['numeric_cols'])} / 범주형·bool {len(ins['categorical_cols'])})"
        )
    if fd:
        lines.append(f"- **변환 후 행렬 차원**: `{fd.get('transformed_dim')}`")
        if "converged" in fd:
            lines.append(f"- **수렴 여부**: `{fd['converged']}` (반복 {fd['n_iter']}회)")
        if "n_trees" in fd:
            lines.append(f"- **학습된 트리 수**: `{fd['n_trees']}`")
    lines.append(f"- **총 실행 시간**: `{meta['timings'].get('total_elapsed_sec', 'N/A')}초`")
    if v:
        s = v["prediction_summary"]
        lines += [
            "",
            "## 3. 생성된 submission.csv 요약",
            "",
            f"- **파일 경로**: `{v['file_path']}`",
            f"- **파일 크기**: `{v['file_size_bytes']:,} bytes`",
            f"- **형태**: `{v['submission_shape'][0]:,}행 × {v['submission_shape'][1]}열` (`{v['columns']}`)",
            f"- **고유 예측 확률 개수**: `{v['pred_unique_values']:,}`",
            "",
            "| 통계량 | 값 |",
            "|---|---:|",
        ]
        labels = {
            "min": "최솟값 (min)", "q01": "1% 분위 (q01)", "q25": "25% 분위 (q25)",
            "median": "중앙값 (median)", "mean": "평균 (mean)", "std": "표준편차 (std)",
            "q75": "75% 분위 (q75)", "q99": "99% 분위 (q99)", "max": "최댓값 (max)",
            "train_actual_pos_ratio": "Train 실제 퇴사율 (참고)",
            "abs_diff_mean_prob_vs_train_rate": "\\|평균 예측 확률 - Train 퇴사율\\|",
        }
        for k, lab in labels.items():
            lines.append(f"| {lab} | {s[k]:.8f} |")
        lines += [
            "",
            "## 4. 제출 파일 검증 체크리스트",
            "",
            f"- **전체 통과 여부**: **{'PASS' if v['all_passed'] else 'FAIL'}**",
            "- 검증은 메모리의 DataFrame이 아니라 **디스크에 기록된 CSV를 다시 읽어서** 수행했다.",
            "",
            "| 검증 항목 | 결과 |",
            "|---|---|",
        ]
        for k, ok in v["checks"].items():
            note = " (필수 아님: Test 원본 순서가 Sample과 달라 Sample 순서로 정렬)" if k in v["checks_not_required"] else ""
            lines.append(f"| `{k}` | {'PASS' if ok else 'FAIL'}{note} |")
    cmp_ = meta.get("comparison_with_previous")
    if cmp_:
        lines += [
            "",
            "## 5. 이전 실행과의 예측 대조 (재현성 확인)",
            "",
            f"- 비교 대상: `{cmp_['previous_file']}`",
            f"- 행 수 (신규/이전): `{cmp_['rows_new']:,}` / `{cmp_['rows_old']:,}`",
            f"- 한쪽에만 있는 ID 수 (신규/이전): `{cmp_['ids_only_in_new']}` / `{cmp_['ids_only_in_old']}`",
            f"- 최대 절대 차이: `{cmp_['max_abs_diff']}`",
            f"- 평균 절대 차이: `{cmp_['mean_abs_diff']}`",
            f"- 차이가 1e-9를 넘는 행 수: `{cmp_['n_diff_gt_1e-9']:,}`",
            f"- 피어슨 상관계수: `{cmp_['pearson_corr']}`",
        ]
    lines += ["", f"발생 경고 수: `{len(meta['warnings'])}건` | 발생 오류 수: `{len(meta['errors'])}건`"]
    for w in meta["warnings"]:
        lines.append(f"- 경고: {w}")
    for e in meta["errors"]:
        lines.append(f"- 오류: {e}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. 메인
# ---------------------------------------------------------------------------
def run(model_key: str, unknown_policy: Optional[str], compare_with: Optional[Path]) -> int:
    t0 = time.time()
    cfg = PipelineConfig()
    if unknown_policy:
        from dataclasses import replace

        cfg = replace(cfg, data=replace(cfg.data, unknown_category_policy=unknown_policy))
    if model_key not in MODEL_REGISTRY:
        print(f"[오류] 알 수 없는 모델 키: {model_key}. 사용 가능: {list(MODEL_REGISTRY)}")
        return 2
    spec = MODEL_REGISTRY[model_key]

    run_id = f"sub_{datetime.now():%Y%m%d_%H%M%S}_{model_key}_{uuid.uuid4().hex[:6]}"
    run_dir = cfg.output.runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)  # 기존 실행 폴더를 절대 재사용하지 않음
    sub_path = run_dir / cfg.output.submission_filename

    meta: Dict[str, Any] = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "status": "running",
        "code_version_note": "2026-12-20 재구성본 (원본 소스가 0바이트로 발견되어 재작성)",
        "environment": _env_info(),
        "model_spec": asdict(spec),
        "data_config": {
            "train_path": cfg.data.train_path,
            "test_path": cfg.data.test_path,
            "sample_submission_path": cfg.data.sample_submission_path,
            "id_col": cfg.data.id_col,
            "target_col": cfg.data.target_col,
            "treat_bool_as_categorical": cfg.data.treat_bool_as_categorical,
            "unknown_category_policy": cfg.data.unknown_category_policy,
        },
        "training_mode": "full_train_refit_for_test_inference",
        "kaggle_auto_submit": False,
        "warnings": [],
        "errors": [],
        "timings": {},
        "output_paths": {"run_dir": run_dir},
    }
    timings = meta["timings"]

    def tick(name: str, start: float) -> float:
        timings[name] = round(time.time() - start, 4)
        return time.time()

    print(f"[Mission C] run_id={run_id}  model={model_key}  policy={cfg.data.unknown_category_policy}")
    try:
        t = time.time()
        train, test, sample = load_data(cfg)
        t = tick("data_load_sec", t)
        ins = inspect_inputs(train, test, sample, cfg)
        meta["input_inspection"] = ins
        t = tick("input_inspection_sec", t)
        print(f"  Train {ins['train_shape']}  Test {ins['test_shape']}  Sample {ins['sample_submission_shape']}"
              f"  미관측 범주 행 수={ins['total_unseen_test_rows']}")
        if ins["dtype_differences_train_vs_test"]:
            meta["warnings"].append(f"Train/Test 자료형 불일치: {ins['dtype_differences_train_vs_test']}")
        if ins["total_unseen_test_rows"] > 0:
            if cfg.data.unknown_category_policy == "error":
                raise SubmissionPipelineError(
                    "미관측 범주 점검",
                    f"Test에 Train에 없는 범주가 {ins['total_unseen_test_rows']}행 있습니다. "
                    "--unknown-policy ignore로 명시적으로 허용하기 전에는 진행하지 않습니다.",
                    {c: u["unseen_in_test"] for c, u in ins["categorical_unseen_check"].items() if u["unseen_in_test"]},
                )
            meta["warnings"].append(
                f"미관측 범주 {ins['total_unseen_test_rows']}행을 정책 'ignore'로 처리 "
                "(OHE=전부 0, Categorical=NaN)"
            )
        if ins["missing_values"]["train_missing_by_col"] or ins["missing_values"]["test_missing_by_col"]:
            meta["warnings"].append(f"결측값 존재: {ins['missing_values']}")

        y, tinfo = encode_target(train, cfg)
        meta["target_info"] = tinfo
        feats = ins["feature_cols"]

        t = time.time()
        fm = FittedModel(spec, ins["numeric_cols"], ins["categorical_cols"], cfg.data.unknown_category_policy)
        fm.fit(train[feats], y)
        t = tick("model_fit_sec", t)  # 전처리 fit 포함 (모두 Train 전체 기준)
        meta["model_fit_details"] = fm.details
        for w in fm.details.get("fit_warnings", []):
            meta["warnings"].append(f"학습 경고: {w}")
        print(f"  학습 완료 ({timings['model_fit_sec']}s)  details="
              f"{ {k: v for k, v in fm.details.items() if k not in ('train_categories', 'fit_warnings')} }")

        proba = fm.predict_proba_pos(test[feats])
        t = tick("test_predict_sec", t)
        if len(proba) != len(test):
            raise SubmissionPipelineError("예측", "예측 개수가 Test 행 수와 다릅니다.")

        # Sample Submission의 ID 순서를 기준으로 정렬 (ID ↔ 예측 대응은 test의 ID로 고정)
        pred_by_id = pd.Series(proba, index=test[cfg.data.id_col].values)
        out = pd.DataFrame({
            cfg.data.id_col: sample[cfg.data.id_col].values,
            cfg.data.submission_columns[1]: pred_by_id.reindex(sample[cfg.data.id_col].values).values,
        })
        out.to_csv(sub_path, index=False)
        t = tick("write_csv_sec", t)

        ver = verify_submission(sub_path, test, sample, cfg, tinfo["positive_ratio"])
        meta["verification"] = ver
        t = tick("verification_sec", t)
        if compare_with is not None:
            meta["comparison_with_previous"] = compare_with_previous(
                sub_path, compare_with, cfg.data.id_col, cfg.data.submission_columns[1])
        if ver["all_passed"]:
            meta["status"] = "completed"
        else:
            meta["status"] = "failed_verification"
            failed = [k for k, ok in ver["checks"].items() if not ok and k not in ver["checks_not_required"]]
            meta["errors"].append(f"제출 파일 검증 실패 항목: {failed}")
            bad = run_dir / "submission_FAILED_VERIFICATION.csv"
            sub_path.rename(bad)
            sub_path = bad
    except Exception as exc:  # 실패도 기록을 남긴다
        meta["status"] = "failed"
        stage = getattr(exc, "stage", "unknown")
        meta["errors"].append({"stage": stage, "message": str(exc),
                               "detail": getattr(exc, "detail", {}), "traceback": traceback.format_exc()})
        print(f"[실패] {exc}")

    timings["total_elapsed_sec"] = round(time.time() - t0, 4)
    meta["output_paths"].update({
        "submission_csv": sub_path if sub_path.exists() else None,
        "metadata_json": run_dir / cfg.output.metadata_filename,
        "verification_report_md": run_dir / cfg.output.verification_report_filename,
    })
    _save_json(meta, run_dir / cfg.output.metadata_filename)
    write_verification_report(meta, run_dir / cfg.output.verification_report_filename)

    v = meta.get("verification") or {}
    s = v.get("prediction_summary") or {}
    hist = {
        "run_id": run_id, "timestamp": meta["timestamp"], "model_key": model_key,
        "status": meta["status"], "all_passed": v.get("all_passed", False),
        "train_rows": (meta.get("input_inspection") or {}).get("train_shape", [None])[0],
        "test_rows": (meta.get("input_inspection") or {}).get("test_shape", [None])[0],
        "pred_min": s.get("min"), "pred_mean": s.get("mean"), "pred_max": s.get("max"),
        "total_elapsed_sec": timings["total_elapsed_sec"],
        "submission_csv": str(sub_path) if sub_path.exists() else None,
        "code_version_note": meta["code_version_note"],
    }
    with open(cfg.output.history_root / cfg.output.history_filename, "a", encoding="utf-8") as f:
        f.write(json.dumps(hist, ensure_ascii=False, default=_json_default) + "\n")

    print(f"[Mission C] status={meta['status']}  all_passed={v.get('all_passed')}  "
          f"pred[min/mean/max]={s.get('min')}/{s.get('mean')}/{s.get('max')}  "
          f"total={timings['total_elapsed_sec']}s")
    if meta.get("comparison_with_previous"):
        c = meta["comparison_with_previous"]
        print(f"  이전 실행 대비 max|Δ|={c['max_abs_diff']}  상관={c['pearson_corr']}")
    print(f"  산출물: {run_dir}")
    return 0 if meta["status"] == "completed" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Mission C — Kaggle submission.csv 생성 파이프라인")
    ap.add_argument("--model", default=PipelineConfig().default_model_key, help="MODEL_REGISTRY 키")
    ap.add_argument("--unknown-policy", choices=["error", "ignore"], default=None,
                    help="Test 미관측 범주 처리 정책 (기본: 설정 파일값 'error')")
    ap.add_argument("--compare-with", type=Path, default=None,
                    help="예측값을 대조할 이전 실행의 submission.csv 경로")
    ap.add_argument("--list-models", action="store_true", help="등록된 모델 목록 출력")
    args = ap.parse_args()
    if args.list_models:
        for k, s in MODEL_REGISTRY.items():
            print(f"- {k} [{s.family}] {s.display_name}: {s.description}")
        return 0
    return run(args.model, args.unknown_policy, args.compare_with)


if __name__ == "__main__":
    sys.exit(main())
