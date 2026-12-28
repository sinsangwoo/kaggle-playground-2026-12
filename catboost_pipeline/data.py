"""데이터 로드·점검·CatBoost 입력 변환."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import DataConfig
from .features import FOLD_FEATURES, NULL_SEED_TEST, NULL_SEED_TRAIN, add_features, is_categorical


class DataValidationError(RuntimeError):
    """입력 데이터가 기대 스키마와 다를 때 발생한다."""


@dataclass
class PreparedData:
    """학습·예측에 쓰는 정리된 데이터 묶음."""

    X: pd.DataFrame
    y: np.ndarray
    train_ids: np.ndarray
    X_test: pd.DataFrame
    test_ids: np.ndarray
    sample: pd.DataFrame
    numeric_cols: List[str]
    categorical_cols: List[str]
    report: Dict[str, Any]
    # 학습 Fold 통계로 Fold마다 계산할 Feature (trainer가 수치형 뒤·범주형 앞에 끼워 넣는다)
    fold_features: List[str] = field(default_factory=list)

    @property
    def feature_cols(self) -> List[str]:
        return self.numeric_cols + self.categorical_cols


def _is_text(series: pd.Series) -> bool:
    return series.dtype == object or str(series.dtype) in ("string", "str", "category")


def split_feature_types(train: pd.DataFrame, cfg: DataConfig) -> Tuple[List[str], List[str]]:
    """원본 Feature를 수치형과 범주형(문자열·bool)으로 나눈다. 순서는 원본 컬럼 순서를 따른다."""
    feature_cols = [c for c in train.columns if c not in (cfg.id_col, cfg.target_col)]
    text_cols = [c for c in feature_cols if _is_text(train[c])]
    bool_cols = [c for c in feature_cols if train[c].dtype == bool]
    categorical = text_cols + (bool_cols if cfg.treat_bool_as_categorical else [])
    numeric = [c for c in feature_cols if c not in categorical]
    return numeric, categorical


def to_catboost_frame(df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str]) -> pd.DataFrame:
    """CatBoost 입력 형태로 변환한다. 범주형은 문자열로 바꿔 cat_features로 넘긴다."""
    out = df[numeric_cols + categorical_cols].copy()
    for c in categorical_cols:
        out[c] = out[c].astype(str)
    return out


def load_and_prepare(cfg: DataConfig, nrows: Optional[int] = None) -> PreparedData:
    """CSV를 읽고 스키마·ID·결측·타깃·미관측 범주를 점검한 뒤 CatBoost 입력으로 변환한다.

    nrows를 주면 Train만 앞에서부터 잘라 읽는다(빠른 동작 확인용). Test와 제출 샘플은 항상 전체를 쓴다.
    """
    for p in (cfg.train_path, cfg.test_path, cfg.sample_submission_path):
        if not p.exists():
            raise DataValidationError(f"파일이 없습니다: {p}")

    train = pd.read_csv(cfg.train_path, nrows=nrows)
    test = pd.read_csv(cfg.test_path)
    sample = pd.read_csv(cfg.sample_submission_path)

    problems: List[str] = []
    if cfg.target_col not in train.columns:
        problems.append(f"Train에 타깃 컬럼 '{cfg.target_col}'이 없습니다.")
    expected_test_cols = [c for c in train.columns if c != cfg.target_col]
    if list(test.columns) != expected_test_cols:
        problems.append(
            f"Test 컬럼이 Train(타깃 제외)과 다릅니다. Train={expected_test_cols}, Test={list(test.columns)}"
        )
    if list(sample.columns) != list(cfg.submission_columns):
        problems.append(f"제출 샘플 컬럼이 {list(cfg.submission_columns)}와 다릅니다: {list(sample.columns)}")
    for name, df in (("Train", train), ("Test", test)):
        if df[cfg.id_col].duplicated().any():
            problems.append(f"{name} ID 중복 {int(df[cfg.id_col].duplicated().sum())}건")
    if problems:
        raise DataValidationError(" / ".join(problems))

    unknown_targets = sorted(set(train[cfg.target_col].astype(str)) - set(cfg.target_mapping))
    if unknown_targets:
        raise DataValidationError(f"타깃에 매핑되지 않은 값이 있습니다: {unknown_targets}")
    y = train[cfg.target_col].astype(str).map(cfg.target_mapping).to_numpy(dtype=np.int64)

    numeric_cols, categorical_cols = split_feature_types(train, cfg)
    feature_cols = numeric_cols + categorical_cols

    missing_train = int(train[feature_cols].isna().sum().sum())
    missing_test = int(test[feature_cols].isna().sum().sum())

    unseen: Dict[str, List[str]] = {}
    for c in categorical_cols:
        new_values = sorted(set(test[c].astype(str)) - set(train[c].astype(str)))
        if new_values:
            unseen[c] = new_values
    if unseen and cfg.unknown_category_policy == "error":
        raise DataValidationError(f"Test에 Train에서 보지 못한 범주가 있습니다: {unseen}")

    # 제출 파일은 sample_submission의 ID 순서를 따른다
    test_order_matches_sample = bool(np.array_equal(test[cfg.id_col].values, sample[cfg.id_col].values))
    if set(test[cfg.id_col]) != set(sample[cfg.id_col]):
        raise DataValidationError("Test ID 집합과 제출 샘플 ID 집합이 다릅니다.")

    extra = list(cfg.extra_features)
    if extra:
        # 한 행의 값만으로 계산하는 Feature라 Train/Test에 같은 식을 따로 적용한다 (타깃·다른 행을 보지 않음)
        train = add_features(train, extra, seed=NULL_SEED_TRAIN)
        test = add_features(test, extra, seed=NULL_SEED_TEST)
        row_wise = [n for n in extra if n not in FOLD_FEATURES]
        numeric_cols = numeric_cols + [n for n in row_wise if not is_categorical(n)]
        categorical_cols = categorical_cols + [n for n in row_wise if is_categorical(n)]

    report = {
        "extra_features": extra,
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "sample_shape": list(sample.shape),
        "train_nrows_limit": nrows,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "missing_values_train_features": missing_train,
        "missing_values_test_features": missing_test,
        "positive_count": int(y.sum()),
        "positive_ratio": float(y.mean()),
        "unseen_test_categories": unseen,
        "unknown_category_policy": cfg.unknown_category_policy,
        "test_order_matches_sample": test_order_matches_sample,
    }

    return PreparedData(
        X=to_catboost_frame(train, numeric_cols, categorical_cols),
        y=y,
        train_ids=train[cfg.id_col].to_numpy(),
        X_test=to_catboost_frame(test, numeric_cols, categorical_cols),
        test_ids=test[cfg.id_col].to_numpy(),
        sample=sample,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        report=report,
        fold_features=[n for n in extra if n in FOLD_FEATURES],
    )
