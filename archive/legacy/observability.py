"""Mission 01 — 한국어 중심 ML Observability 및 시각화 모듈.

데이터 관측, 전처리 관측, 학습 관측, 평가 관측(한글 시각화 5종),
오류 추적, 실험 기록 및 한국어 보고서 생성을 담당한다.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


class PipelineObservabilityError(RuntimeError):
    """발생 단계와 원인을 명시하는 파이프라인 오류."""

    def __init__(self, stage: str, message: str, detail: Optional[Dict[str, Any]] = None) -> None:
        self.stage = stage
        self.detail = detail or {}
        super().__init__(f"[{stage}] {message}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "error_type": type(self).__name__,
            "message": str(self),
            "detail": self.detail,
        }


def configure_korean_font(preferred_fonts: Sequence[str]) -> str:
    """matplotlib 한글 폰트를 설정하고 실제 선택된 폰트 이름을 반환한다."""
    installed = {f.name for f in fm.fontManager.ttflist}
    selected = None
    for font_name in preferred_fonts:
        if font_name in installed:
            selected = font_name
            break

    if selected is not None:
        plt.rcParams["font.family"] = selected
    else:
        # fallback 없이 경고만 남길 수 있도록 기본값 반환
        selected = plt.rcParams.get("font.family", ["DejaVu Sans"])[0]

    plt.rcParams["axes.unicode_minus"] = False
    return str(selected)


def _json_default(obj: Any) -> Any:
    """JSON 직렬화 보조 함수."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return str(val)
        return val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    raise TypeError(f"JSON 직렬화 불가 타입: {type(obj)}")


def validate_data_path(file_path: Path, stage: str = "데이터 로드") -> None:
    """데이터 파일 경로 존재 여부를 명시적으로 검증한다."""
    if not file_path.exists():
        raise PipelineObservabilityError(
            stage=stage,
            message=f"데이터 파일을 찾을 수 없습니다: {file_path}",
            detail={"path": str(file_path)},
        )
    if not file_path.is_file():
        raise PipelineObservabilityError(
            stage=stage,
            message=f"지정한 경로가 파일이 아닙니다: {file_path}",
            detail={"path": str(file_path)},
        )


def validate_schema(
    df: pd.DataFrame,
    expected_columns: Sequence[str],
    id_col: str,
    target_col: str,
    stage: str = "스키마 검증",
) -> Dict[str, Any]:
    """실제 컬럼 구성을 기대 스키마와 비교하고 불일치 시 오류를 발생시킨다."""
    actual_cols = list(df.columns)
    expected_set = set(expected_columns)
    actual_set = set(actual_cols)

    missing_cols = sorted(expected_set - actual_set)
    unexpected_cols = sorted(actual_set - expected_set)

    if missing_cols or unexpected_cols:
        raise PipelineObservabilityError(
            stage=stage,
            message=(
                f"예상과 다른 컬럼 구성이 감지되었습니다. "
                f"누락={missing_cols}, 예상 외={unexpected_cols}"
            ),
            detail={
                "missing_columns": missing_cols,
                "unexpected_columns": unexpected_cols,
                "actual_columns": actual_cols,
            },
        )

    if id_col not in actual_set:
        raise PipelineObservabilityError(
            stage=stage,
            message=f"ID 컬럼('{id_col}')이 데이터에 없습니다.",
        )
    if target_col not in actual_set:
        raise PipelineObservabilityError(
            stage=stage,
            message=f"타깃 컬럼('{target_col}')이 데이터에 없습니다.",
        )

    return {
        "n_columns": len(actual_cols),
        "columns_match_expected": True,
        "missing_columns": missing_cols,
        "unexpected_columns": unexpected_cols,
    }


def split_feature_types(
    df: pd.DataFrame,
    id_col: str,
    target_col: str,
    treat_bool_as_categorical: bool = True,
    explicit_numeric_cols: Optional[Sequence[str]] = None,
    explicit_categorical_cols: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[str], List[str]]:
    """입력 컬럼을 수치형 / 범주형 / 불리언 목록으로 명확히 분리한다.

    반환값: (numeric_cols, categorical_cols, bool_cols)
    treat_bool_as_categorical=True일 때 bool 컬럼은 categorical_cols에도 포함된다.
    """
    feature_cols = [c for c in df.columns if c not in (id_col, target_col)]

    if explicit_numeric_cols is not None or explicit_categorical_cols is not None:
        num_cols = list(explicit_numeric_cols or [])
        cat_cols = list(explicit_categorical_cols or [])
        covered = set(num_cols) | set(cat_cols)
        overlap = set(num_cols) & set(cat_cols)
        if overlap:
            raise PipelineObservabilityError(
                stage="변수 유형 분리",
                message=f"수치형과 범주형에 중복 지정된 컬럼이 있습니다: {sorted(overlap)}",
            )
        uncovered = sorted(set(feature_cols) - covered)
        if uncovered:
            raise PipelineObservabilityError(
                stage="변수 유형 분리",
                message=f"명시적 변수 목록에서 누락된 컬럼이 있습니다: {uncovered}",
            )
        bool_cols = [c for c in feature_cols if pd.api.types.is_bool_dtype(df[c])]
        return num_cols, cat_cols, bool_cols

    num_cols: List[str] = []
    cat_cols: List[str] = []
    bool_cols: List[str] = []

    for col in feature_cols:
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            bool_cols.append(col)
            if treat_bool_as_categorical:
                cat_cols.append(col)
            else:
                num_cols.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            num_cols.append(col)
        else:
            cat_cols.append(col)

    return num_cols, cat_cols, bool_cols


def encode_and_validate_target(
    y_raw: pd.Series,
    target_mapping: Dict[str, int],
    stage: str = "타깃 인코딩",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """타깃 변수를 명시 매핑으로 변환하고 예상 외 클래스/결측치를 감지한다."""
    raw_dtype = str(y_raw.dtype)
    if y_raw.isna().any():
        n_na = int(y_raw.isna().sum())
        raise PipelineObservabilityError(
            stage=stage,
            message=f"타깃 컬럼에 결측치가 {n_na:,}건 존재합니다.",
            detail={"missing_target_count": n_na},
        )

    observed_values = sorted(y_raw.unique().tolist(), key=str)
    expected_values = sorted(target_mapping.keys(), key=str)
    unexpected = sorted(set(observed_values) - set(expected_values), key=str)
    missing_classes = sorted(set(expected_values) - set(observed_values), key=str)

    if unexpected:
        raise PipelineObservabilityError(
            stage=stage,
            message=f"예상하지 못한 타깃 클래스가 발견되었습니다: {unexpected}",
            detail={"observed": observed_values, "expected": expected_values},
        )
    if missing_classes:
        raise PipelineObservabilityError(
            stage=stage,
            message=f"기대한 타깃 클래스가 데이터에 없습니다: {missing_classes}",
            detail={"observed": observed_values, "expected": expected_values},
        )

    try:
        y_encoded = y_raw.map(target_mapping).to_numpy(dtype=np.int64)
    except Exception as exc:
        raise PipelineObservabilityError(
            stage=stage,
            message=f"타깃 자료형 변환(int64)에 실패했습니다: {exc}",
            detail={"raw_dtype": raw_dtype, "mapping": target_mapping},
        ) from exc

    class_order = [
        {"raw_label": k, "encoded_value": v, "count": int((y_encoded == v).sum())}
        for k, v in sorted(target_mapping.items(), key=lambda item: item[1])
    ]

    info = {
        "raw_dtype": raw_dtype,
        "observed_raw_values": observed_values,
        "mapping": dict(target_mapping),
        "class_order": class_order,
    }
    return y_encoded, info


def profile_dataset(
    df: pd.DataFrame,
    file_path: Path,
    id_col: str,
    target_col: str,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    bool_cols: Sequence[str],
    prior_baseline: Dict[str, Any],
) -> Dict[str, Any]:
    """원본 데이터의 구조·품질·기초통계·사전 진단 대비 차이를 관측한다."""
    n_rows, n_cols = df.shape
    non_id_cols = [c for c in df.columns if c != id_col]

    # DataFrame 복사 없이 중복 체크
    dup_full = int(df.duplicated().sum())
    dup_no_id = int(df.duplicated(subset=non_id_cols).sum())

    # 컬럼별 결측치 / 자료형 / 고유값
    col_profiles: List[Dict[str, Any]] = []
    missing_total = 0
    for col in df.columns:
        miss_cnt = int(df[col].isna().sum())
        missing_total += miss_cnt
        col_profiles.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "missing_count": miss_cnt,
                "missing_ratio": round(miss_cnt / n_rows, 8) if n_rows else 0.0,
                "nunique": int(df[col].nunique(dropna=False)),
            }
        )

    # 수치형 무한대 값 점검 (컬럼별 검사로 메모리 절약)
    numeric_inf_counts: Dict[str, int] = {}
    for col in numeric_cols:
        arr = df[col].to_numpy(dtype=np.float64, copy=False)
        inf_cnt = int(np.isinf(arr).sum())
        if inf_cnt > 0:
            numeric_inf_counts[col] = inf_cnt

    # 수치형 기초 통계량
    num_stats_df = df[list(numeric_cols)].describe(percentiles=[0.25, 0.5, 0.75]).T
    numeric_summary: Dict[str, Dict[str, float]] = {}
    for col, row in num_stats_df.iterrows():
        numeric_summary[str(col)] = {
            "count": int(row["count"]),
            "mean": round(float(row["mean"]), 6),
            "std": round(float(row["std"]), 6),
            "min": round(float(row["min"]), 6),
            "q25": round(float(row["25%"]), 6),
            "median": round(float(row["50%"]), 6),
            "q75": round(float(row["75%"]), 6),
            "max": round(float(row["max"]), 6),
        }

    # 범주형(bool 포함) 고유값 개수 및 빈도
    categorical_summary: Dict[str, Dict[str, Any]] = {}
    for col in categorical_cols:
        vc = df[col].value_counts(dropna=False)
        categorical_summary[col] = {
            "dtype": str(df[col].dtype),
            "is_bool": col in bool_cols,
            "nunique": int(len(vc)),
            "values": [
                {
                    "value": str(k),
                    "count": int(v),
                    "ratio": round(float(v) / n_rows, 6),
                }
                for k, v in vc.items()
            ],
        }

    # 타깃 분포
    target_vc = df[target_col].value_counts(dropna=False)
    target_summary = [
        {
            "class_value": str(k),
            "count": int(v),
            "ratio": round(float(v) / n_rows, 6),
            "ratio_pct": round(float(v) / n_rows * 100.0, 4),
        }
        for k, v in target_vc.items()
    ]
    target_ratio_map = {str(k): float(v) / n_rows for k, v in target_vc.items()}

    # 사전 조사 정보와 실제 실행 결과 비교
    discrepancies: List[Dict[str, Any]] = []
    if n_rows != prior_baseline.get("n_rows"):
        discrepancies.append(
            {
                "item": "행 개수",
                "prior": prior_baseline.get("n_rows"),
                "actual": n_rows,
            }
        )
    if n_cols != prior_baseline.get("n_cols"):
        discrepancies.append(
            {
                "item": "열 개수",
                "prior": prior_baseline.get("n_cols"),
                "actual": n_cols,
            }
        )
    if missing_total != prior_baseline.get("missing_total"):
        discrepancies.append(
            {
                "item": "전체 결측치 수",
                "prior": prior_baseline.get("missing_total"),
                "actual": missing_total,
            }
        )
    if dup_full != prior_baseline.get("duplicate_rows_full"):
        discrepancies.append(
            {
                "item": "전체 열 기준 중복 행 수",
                "prior": prior_baseline.get("duplicate_rows_full"),
                "actual": dup_full,
            }
        )

    actual_yes = target_ratio_map.get("Yes")
    prior_yes = prior_baseline.get("target_yes_ratio")
    if actual_yes is not None and prior_yes is not None:
        if abs(actual_yes - float(prior_yes)) >= 0.0005:
            discrepancies.append(
                {
                    "item": "이탈자(Yes) 비율",
                    "prior": prior_yes,
                    "actual": round(actual_yes, 6),
                }
            )

    # 사전 설명에 명시되지 않았던 실제 자료형 특이사항 기록
    dtype_notes = [
        f"타깃 컬럼('{target_col}')은 정수 0/1이 아닌 문자열('{df[target_col].dtype}') 값 {list(target_vc.index.astype(str))}으로 저장되어 있음.",
    ]
    if bool_cols:
        dtype_notes.append(
            f"불리언(bool) 컬럼 {list(bool_cols)}은 pandas에서 수치형으로 오분류될 수 있어 범주형으로 명시 분리함."
        )
    str_cols = [c for c in categorical_cols if str(df[c].dtype) == "str"]
    if str_cols:
        dtype_notes.append(
            f"pandas {pd.__version__} 환경에서 문자열 컬럼({len(str_cols)}개)의 dtype이 'object'가 아닌 'str'로 로드됨."
        )

    return {
        "file_name": file_path.name,
        "file_path": str(file_path.resolve()),
        "file_size_bytes": int(file_path.stat().st_size),
        "n_rows": n_rows,
        "n_cols": n_cols,
        "memory_usage_mb": round(float(df.memory_usage(deep=True).sum()) / (1024**2), 2),
        "missing_total": missing_total,
        "duplicate_rows_full": dup_full,
        "duplicate_rows_excl_id": dup_no_id,
        "numeric_inf_counts": numeric_inf_counts,
        "target_dtype": str(df[target_col].dtype),
        "target_distribution": target_summary,
        "column_profiles": col_profiles,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "prior_survey_comparison": {
            "prior_baseline": prior_baseline,
            "discrepancies": discrepancies,
            "dtype_notes": dtype_notes,
        },
    }


def build_numeric_scaling_stats(
    X_train_num: pd.DataFrame,
    X_val_num: pd.DataFrame,
    scaler: Any,
    numeric_cols: Sequence[str],
) -> Dict[str, Any]:
    """수치형 변수의 스케일링 전후 통계량을 Train과 Validation 각각 기록한다."""
    train_scaled = scaler.transform(X_train_num)
    val_scaled = scaler.transform(X_val_num)

    rows: List[Dict[str, Any]] = []
    for idx, col in enumerate(numeric_cols):
        tr_raw = X_train_num[col].to_numpy(dtype=np.float64, copy=False)
        va_raw = X_val_num[col].to_numpy(dtype=np.float64, copy=False)
        tr_sc = train_scaled[:, idx]
        va_sc = val_scaled[:, idx]

        rows.append(
            {
                "column": col,
                "scaler_mean_fit_on_train": round(float(scaler.mean_[idx]), 6),
                "scaler_scale_fit_on_train": round(float(scaler.scale_[idx]), 6),
                "train_before_mean": round(float(np.mean(tr_raw)), 6),
                "train_before_std": round(float(np.std(tr_raw)), 6),
                "train_before_min": round(float(np.min(tr_raw)), 6),
                "train_before_max": round(float(np.max(tr_raw)), 6),
                "train_after_mean": round(float(np.mean(tr_sc)), 6),
                "train_after_std": round(float(np.std(tr_sc)), 6),
                "train_after_min": round(float(np.min(tr_sc)), 6),
                "train_after_max": round(float(np.max(tr_sc)), 6),
                "val_before_mean": round(float(np.mean(va_raw)), 6),
                "val_before_std": round(float(np.std(va_raw)), 6),
                "val_after_mean": round(float(np.mean(va_sc)), 6),
                "val_after_std": round(float(np.std(va_sc)), 6),
            }
        )

    del train_scaled, val_scaled
    return {"n_numeric_features": len(numeric_cols), "features": rows}


def build_categorical_encoding_summary(
    encoder: Any,
    categorical_cols: Sequence[str],
    bool_cols: Sequence[str],
    ohe_drop: Optional[str],
) -> Dict[str, Any]:
    """범주형 인코딩 결과(원본 변수별 생성 컬럼 수, 제거된 기준 범주)를 정리한다."""
    items: List[Dict[str, Any]] = []
    total_encoded_cols = 0

    for idx, col in enumerate(categorical_cols):
        cats = [str(c) for c in encoder.categories_[idx]]
        drop_idx = None
        dropped_cat = None
        if encoder.drop_idx_ is not None and encoder.drop_idx_[idx] is not None:
            drop_idx = int(encoder.drop_idx_[idx])
            dropped_cat = cats[drop_idx]
        kept_cats = [c for i, c in enumerate(cats) if i != drop_idx]
        total_encoded_cols += len(kept_cats)

        items.append(
            {
                "column": col,
                "is_bool": col in bool_cols,
                "n_categories_total": len(cats),
                "categories": cats,
                "drop_option": ohe_drop,
                "dropped_reference_category": dropped_cat,
                "n_encoded_columns": len(kept_cats),
                "kept_categories": kept_cats,
            }
        )

    return {
        "n_categorical_source_features": len(categorical_cols),
        "n_encoded_columns_total": total_encoded_cols,
        "features": items,
    }


def map_encoded_features_to_original(
    preprocessor: Any,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    bool_cols: Sequence[str],
) -> List[Dict[str, Any]]:
    """최종 모델 입력 피처 순서를 원본 변수와 1:1 연결한 메타데이터 목록을 만든다."""
    mappings: List[Dict[str, Any]] = []
    num_set = set(numeric_cols)
    bool_set = set(bool_cols)

    # ColumnTransformer 구성 순서: ("numeric", StandardScaler, numeric_cols), ("categorical", OneHotEncoder, categorical_cols)
    for col in numeric_cols:
        mappings.append(
            {
                "feature_index": len(mappings),
                "encoded_name": f"numeric__{col}",
                "original_column": col,
                "feature_group": "numeric",
                "category_value": None,
                "reference_category": None,
                "transform": "StandardScaler (Train 평균·표준편차 기준 z-점수)",
            }
        )

    ohe = preprocessor.named_transformers_["categorical"]
    for idx, col in enumerate(categorical_cols):
        cats = [str(c) for c in ohe.categories_[idx]]
        drop_idx = None
        ref_cat = None
        if ohe.drop_idx_ is not None and ohe.drop_idx_[idx] is not None:
            drop_idx = int(ohe.drop_idx_[idx])
            ref_cat = cats[drop_idx]

        group = "bool_as_categorical" if col in bool_set else "categorical"
        for cat_i, cat_val in enumerate(cats):
            if cat_i == drop_idx:
                continue
            mappings.append(
                {
                    "feature_index": len(mappings),
                    "encoded_name": f"categorical__{col}_{cat_val}",
                    "original_column": col,
                    "feature_group": group,
                    "category_value": cat_val,
                    "reference_category": ref_cat,
                    "transform": f"OneHotEncoder (기준 범주: {ref_cat})" if ref_cat is not None else "OneHotEncoder (전체 더미)",
                }
            )

    # Sanity check against sklearn get_feature_names_out()
    sklearn_names = list(preprocessor.get_feature_names_out())
    if len(sklearn_names) != len(mappings):
        raise PipelineObservabilityError(
            stage="전처리 매핑 검증",
            message=(
                f"인코딩 피처 수 불일치: sklearn={len(sklearn_names)}, "
                f"매핑={len(mappings)}"
            ),
            detail={"numeric_count": len(num_set)},
        )

    for i, sk_name in enumerate(sklearn_names):
        mappings[i]["sklearn_feature_name"] = sk_name

    return mappings


def build_coefficient_table(
    model: Any,
    feature_mappings: Sequence[Dict[str, Any]],
) -> Tuple[pd.DataFrame, float]:
    """Logistic Regression 계수 및 절편을 원본 변수 정보와 결합한 DataFrame으로 반환한다."""
    coefs = model.coef_.ravel()
    intercept = float(model.intercept_[0])

    if len(coefs) != len(feature_mappings):
        raise PipelineObservabilityError(
            stage="계수 추출",
            message=f"모델 계수 개수({len(coefs)})와 매핑 피처 수({len(feature_mappings)})가 일치하지 않습니다.",
        )

    rows: List[Dict[str, Any]] = []
    for meta, coef in zip(feature_mappings, coefs):
        coef_f = float(coef)
        if meta["feature_group"] == "numeric":
            unit_note = "표준편차 1 증가당 로그오즈 변화"
        elif meta["reference_category"] is not None:
            unit_note = f"기준 범주('{meta['reference_category']}') 대비 로그오즈 변화"
        else:
            unit_note = "해당 범주 여부(0→1)당 로그오즈 변화"

        rows.append(
            {
                "original_column": meta["original_column"],
                "feature_group": meta["feature_group"],
                "category_value": meta["category_value"] if meta["category_value"] is not None else "",
                "reference_category": meta["reference_category"] if meta["reference_category"] is not None else "",
                "sklearn_feature_name": meta["sklearn_feature_name"],
                "coefficient": coef_f,
                "abs_coefficient": abs(coef_f),
                "odds_ratio_exp_coef": float(np.exp(np.clip(coef_f, -50, 50))),
                "direction": "양(+) — 이탈 확률 증가 방향" if coef_f > 0 else ("음(-) — 이탈 확률 감소 방향" if coef_f < 0 else "0"),
                "interpretation_unit": unit_note,
            }
        )

    coef_df = pd.DataFrame(rows).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    coef_df.insert(0, "abs_rank", np.arange(1, len(coef_df) + 1))
    return coef_df, intercept


def validate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    model_classes: np.ndarray,
    expected_classes: Sequence[int] = (0, 1),
    stage: str = "예측값 검증",
) -> None:
    """예측 길이, 클래스 구성, NaN/Inf, 확률 범위를 엄격하게 검증한다."""
    if tuple(model_classes.tolist()) != tuple(expected_classes):
        raise PipelineObservabilityError(
            stage=stage,
            message=f"모델 클래스 순서가 예상과 다릅니다: actual={model_classes.tolist()}, expected={list(expected_classes)}",
        )

    if len(y_true) != len(y_prob) or len(y_true) != len(y_pred):
        raise PipelineObservabilityError(
            stage=stage,
            message=(
                f"실제 타깃과 예측값의 길이가 일치하지 않습니다: "
                f"y_true={len(y_true)}, y_prob={len(y_prob)}, y_pred={len(y_pred)}"
            ),
        )

    if np.isnan(y_prob).any() or np.isinf(y_prob).any():
        n_nan = int(np.isnan(y_prob).sum())
        n_inf = int(np.isinf(y_prob).sum())
        raise PipelineObservabilityError(
            stage=stage,
            message=f"예측 확률에 NaN({n_nan}건) 또는 무한대({n_inf}건)가 포함되었습니다.",
            detail={"nan_count": n_nan, "inf_count": n_inf},
        )

    if (y_prob < 0.0).any() or (y_prob > 1.0).any():
        raise PipelineObservabilityError(
            stage=stage,
            message=(
                f"예측 확률이 [0, 1] 범위를 벗어났습니다: "
                f"min={float(y_prob.min())}, max={float(y_prob.max())}"
            ),
        )

    unexpected_true = sorted(set(np.unique(y_true).tolist()) - set(expected_classes))
    if unexpected_true:
        raise PipelineObservabilityError(
            stage=stage,
            message=f"실제 타깃에 예상 외 클래스가 포함되었습니다: {unexpected_true}",
        )


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    positive_label_name: str,
    negative_label_name: str,
) -> Dict[str, Any]:
    """공식 지표 ROC-AUC 및 보조 분류 지표를 계산한다."""
    y_pred = (y_prob >= threshold).astype(np.int64)

    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        if math.isnan(roc_auc) or math.isinf(roc_auc):
            raise ValueError(f"ROC-AUC 값이 유효하지 않습니다: {roc_auc}")
    except Exception as exc:
        raise PipelineObservabilityError(
            stage="평가 지표 계산 (ROC-AUC)",
            message=f"ROC-AUC 계산에 실패했습니다: {exc}",
        ) from exc

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    accuracy = float((y_true == y_pred).mean())

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[f"{negative_label_name}(0)", f"{positive_label_name}(1)"],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[f"{negative_label_name}(0)", f"{positive_label_name}(1)"],
        digits=4,
        zero_division=0,
    )

    prob_stats = {
        "mean": round(float(np.mean(y_prob)), 6),
        "std": round(float(np.std(y_prob)), 6),
        "min": round(float(np.min(y_prob)), 6),
        "q05": round(float(np.quantile(y_prob, 0.05)), 6),
        "q25": round(float(np.quantile(y_prob, 0.25)), 6),
        "median": round(float(np.median(y_prob)), 6),
        "q75": round(float(np.quantile(y_prob, 0.75)), 6),
        "q95": round(float(np.quantile(y_prob, 0.95)), 6),
        "max": round(float(np.max(y_prob)), 6),
    }

    return {
        "official_metric_name": "ROC-AUC",
        "roc_auc": roc_auc,
        "auxiliary_threshold": threshold,
        "precision_pos": precision,
        "recall_pos": recall,
        "f1_pos": f1,
        "accuracy": accuracy,
        "confusion_matrix": {
            "labels": [f"{negative_label_name}(0)", f"{positive_label_name}(1)"],
            "matrix": cm.tolist(),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
        "predicted_probability_stats": prob_stats,
        "y_pred_binary_counts": {
            "pred_0_count": int((y_pred == 0).sum()),
            "pred_1_count": int((y_pred == 1).sum()),
            "pred_1_ratio": round(float((y_pred == 1).mean()), 6),
        },
    }


def generate_evaluation_plots(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metrics: Dict[str, Any],
    coef_df: pd.DataFrame,
    plots_dir: Path,
    top_n_coef: int,
    dpi: int,
    preferred_fonts: Sequence[str],
) -> Dict[str, Any]:
    """한국어 제목·축 이름·범례를 포함한 평가 시각화 PNG 5종을 생성한다."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    selected_font = configure_korean_font(preferred_fonts)

    roc_auc = metrics["roc_auc"]
    threshold = metrics["auxiliary_threshold"]
    cm = np.array(metrics["confusion_matrix"]["matrix"], dtype=np.int64)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    paths: Dict[str, str] = {}

    # 1. ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot(fpr, tpr, color="#1f77b4", lw=2.2, label=f"Logistic Regression (AUC = {roc_auc:.5f})")
    ax.plot([0, 1], [0, 1], color="#7f7f7f", lw=1.3, linestyle="--", label="무작위 기준선 (AUC = 0.50000)")
    ax.set_title("ROC 곡선 — Validation 세트 (공식 지표: ROC-AUC)", fontsize=13, pad=12)
    ax.set_xlabel("위양성률 (FPR: 비이탈자 중 이탈로 예측한 비율)", fontsize=11)
    ax.set_ylabel("진양성률 (TPR / 재현율: 이탈자 중 이탈로 예측한 비율)", fontsize=11)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    p1 = plots_dir / "01_roc_curve.png"
    fig.savefig(p1, dpi=dpi)
    plt.close(fig)
    paths["roc_curve"] = str(p1)

    # 2. Confusion Matrix
    fig, ax = plt.subplots(figsize=(7.8, 5.8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("실제 클래스 내 비율", fontsize=10)
    tick_labels = ["비이탈 (No / 0)", "이탈 (Yes / 1)"]
    ax.set_xticks([0, 1], labels=tick_labels, fontsize=10.5)
    ax.set_yticks([0, 1], labels=tick_labels, fontsize=10.5)
    ax.set_xlabel(f"예측 클래스 (보조 임계값 = {threshold:.2f})", fontsize=11, labelpad=8)
    ax.set_ylabel("실제 클래스", fontsize=11, labelpad=8)
    ax.set_title(f"혼동 행렬 (Confusion Matrix) — Validation (n={len(y_true):,})", fontsize=13, pad=12)

    for i in range(2):
        for j in range(2):
            pct = cm_norm[i, j] * 100
            txt_color = "white" if cm_norm[i, j] > 0.55 else "#1a1a1a"
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}건\n({pct:.2f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=11.5,
                fontweight="bold",
            )
    fig.tight_layout()
    p2 = plots_dir / "02_confusion_matrix.png"
    fig.savefig(p2, dpi=dpi, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    paths["confusion_matrix"] = str(p2)

    # 3. 실제 클래스별 예측 확률 분포
    prob_no = y_prob[y_true == 0]
    prob_yes = y_prob[y_true == 1]
    bins = np.linspace(0.0, 1.0, 51)

    fig, ax = plt.subplots(figsize=(8.2, 5.5))
    ax.hist(
        prob_no,
        bins=bins,
        density=True,
        alpha=0.52,
        color="#2a9d8f",
        label=f"실제 비이탈 No (n={len(prob_no):,}, 평균={prob_no.mean():.3f})",
    )
    ax.hist(
        prob_yes,
        bins=bins,
        density=True,
        alpha=0.52,
        color="#e76f51",
        label=f"실제 이탈 Yes (n={len(prob_yes):,}, 평균={prob_yes.mean():.3f})",
    )
    ax.axvline(threshold, color="#264653", linestyle="--", lw=1.6, label=f"분류 임계값 ({threshold:.2f})")
    ax.axvline(prob_no.mean(), color="#1f7a6f", linestyle=":", lw=1.6, label=f"비이탈 평균 ({prob_no.mean():.3f})")
    ax.axvline(prob_yes.mean(), color="#b5442a", linestyle=":", lw=1.6, label=f"이탈 평균 ({prob_yes.mean():.3f})")
    ax.set_title("실제 클래스별 예측 퇴사 확률 분포 (밀도 기준)", fontsize=13, pad=12)
    ax.set_xlabel("예측 퇴사 확률 (P(attrition = Yes))", fontsize=11)
    ax.set_ylabel("확률 밀도", fontsize=11)
    ax.set_xlim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=9.2)
    fig.tight_layout()
    p3 = plots_dir / "03_prob_dist_by_class.png"
    fig.savefig(p3, dpi=dpi)
    plt.close(fig)
    paths["prob_dist_by_class"] = str(p3)

    # 4. 전체 예측 확률 히스토그램
    mean_prob = float(y_prob.mean())
    actual_pos_rate = float(y_true.mean())
    fig, ax = plt.subplots(figsize=(8.2, 5.5))
    ax.hist(
        y_prob,
        bins=bins,
        color="#457b9d",
        edgecolor="white",
        linewidth=0.4,
        alpha=0.88,
        label=f"전체 Validation 예측 확률 (n={len(y_prob):,})",
    )
    ax.axvline(mean_prob, color="#e63946", linestyle="-", lw=1.8, label=f"평균 예측 확률 ({mean_prob:.4f})")
    ax.axvline(actual_pos_rate, color="#f4a261", linestyle=":", lw=2.0, label=f"실제 이탈 비율 ({actual_pos_rate:.4f})")
    ax.axvline(threshold, color="#264653", linestyle="--", lw=1.6, label=f"보조 분류 임계값 ({threshold:.2f})")
    ax.set_title("전체 Validation 예측 퇴사 확률 히스토그램", fontsize=13, pad=12)
    ax.set_xlabel("예측 퇴사 확률 (P(attrition = Yes))", fontsize=11)
    ax.set_ylabel("샘플 수 (건)", fontsize=11)
    ax.set_xlim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=9.5)
    fig.tight_layout()
    p4 = plots_dir / "04_prob_histogram.png"
    fig.savefig(p4, dpi=dpi)
    plt.close(fig)
    paths["prob_histogram"] = str(p4)

    # 5. 모델 계수 방향과 크기 (절댓값 상위 N개)
    plot_df = coef_df.head(top_n_coef).iloc[::-1].copy()
    labels: List[str] = []
    for _, row in plot_df.iterrows():
        if row["feature_group"] == "numeric":
            labels.append(f"[수치] {row['original_column']}")
        else:
            ref = f" (기준: {row['reference_category']})" if row["reference_category"] else ""
            tag = "불리언" if row["feature_group"] == "bool_as_categorical" else "범주"
            labels.append(f"[{tag}] {row['original_column']}={row['category_value']}{ref}")

    colors = ["#e76f51" if c > 0 else "#2a9d8f" for c in plot_df["coefficient"]]
    fig_h = max(7.0, 0.30 * len(plot_df) + 2.2)
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    bars = ax.barh(labels, plot_df["coefficient"], color=colors, alpha=0.9)
    ax.axvline(0.0, color="#333333", lw=1.0)

    # 양/음 범례용 더미 핸들
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#e76f51", label="양(+) 계수 — 이탈 확률 증가 방향"),
        Patch(facecolor="#2a9d8f", label="음(-) 계수 — 이탈 확률 감소 방향"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=9.5)

    for bar, val in zip(bars, plot_df["coefficient"]):
        offset = 0.008 if val >= 0 else -0.008
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}", va="center", ha=ha, fontsize=7.8)

    ax.set_title(
        f"Logistic Regression 모델 계수 방향 및 크기 (절댓값 상위 {len(plot_df)} / 전체 {len(coef_df)}개)",
        fontsize=12.5,
        pad=12,
    )
    ax.set_xlabel("회귀 계수 (로그오즈 변화량; 수치형은 표준편차 1 증가, 범주형은 기준 범주 대비)", fontsize=10)
    ax.set_ylabel("원본 변수 / 인코딩 범주", fontsize=10.5)
    x_pad = float(plot_df["abs_coefficient"].max()) * 0.16
    ax.set_xlim(float(plot_df["coefficient"].min()) - x_pad, float(plot_df["coefficient"].max()) + x_pad)
    ax.grid(axis="x", alpha=0.25)
    fig.text(
        0.5,
        0.005,
        "주의: 계수는 스케일링·원-핫 인코딩 기준의 선형 연관성 지표이며 인과관계를 의미하지 않습니다.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    p5 = plots_dir / "05_model_coefficients.png"
    fig.savefig(p5, dpi=dpi)
    plt.close(fig)
    paths["model_coefficients"] = str(p5)

    return {"selected_korean_font": selected_font, "plot_paths": paths}


def save_json(data: Dict[str, Any], path: Path) -> None:
    """UTF-8 JSON 파일을 깔끔하게 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)


def append_experiment_history(record: Dict[str, Any], history_path: Path) -> None:
    """이전 실험을 덮어쓰지 않고 JSONL 이력 파일 끝에 추가한다."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    summary_line = {
        "experiment_id": record.get("experiment_id"),
        "timestamp": record.get("timestamp"),
        "status": record.get("status"),
        "data_file": record.get("data_file_info", {}).get("file_name"),
        "split_config": record.get("split_config"),
        "model_config": record.get("model_config"),
        "val_roc_auc": record.get("metrics", {}).get("roc_auc"),
        "precision_pos": record.get("metrics", {}).get("precision_pos"),
        "recall_pos": record.get("metrics", {}).get("recall_pos"),
        "f1_pos": record.get("metrics", {}).get("f1_pos"),
        "total_elapsed_sec": record.get("timings", {}).get("total_elapsed_sec"),
        "warning_count": len(record.get("warnings", [])),
        "error_count": len(record.get("errors", [])),
        "experiment_dir": record.get("output_paths", {}).get("experiment_dir"),
    }
    with history_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary_line, ensure_ascii=False, default=_json_default) + "\n")


def write_markdown_report(
    record: Dict[str, Any],
    data_profile: Dict[str, Any],
    prep_summary: Dict[str, Any],
    coef_df: pd.DataFrame,
    report_path: Path,
) -> None:
    """실험 디렉터리 내부에 한국어 요약 보고서(report.md)를 저장한다."""
    metrics = record["metrics"]
    cm = metrics["confusion_matrix"]
    split = record["split_info"]
    train_obs = record["training_observability"]
    timings = record["timings"]
    warnings_list = record["warnings"]
    errors_list = record["errors"]
    discrepancies = data_profile["prior_survey_comparison"]["discrepancies"]
    dtype_notes = data_profile["prior_survey_comparison"]["dtype_notes"]

    top_pos = coef_df[coef_df["coefficient"] > 0].head(10)
    top_neg = coef_df[coef_df["coefficient"] < 0].head(10)

    def _coef_rows(sub_df: pd.DataFrame) -> str:
        lines = []
        for _, r in sub_df.iterrows():
            feat = (
                r["original_column"]
                if r["feature_group"] == "numeric"
                else f"{r['original_column']}={r['category_value']} (기준: {r['reference_category'] or '없음'})"
            )
            lines.append(
                f"| {int(r['abs_rank'])} | `{feat}` | {r['feature_group']} | {r['coefficient']:+.6f} | {r['odds_ratio_exp_coef']:.4f} |"
            )
        return "\n".join(lines)

    warn_block = (
        "\n".join(f"- `{w['category']}` ({w['stage']}): {w['message']}" for w in warnings_list)
        if warnings_list
        else "- 없음"
    )
    err_block = (
        "\n".join(f"- `{e['stage']}`: {e['message']}" for e in errors_list)
        if errors_list
        else "- 없음"
    )
    disc_block = (
        "\n".join(
            f"- {d['item']}: 사전={d['prior']}, 실제={d['actual']}"
            for d in discrepancies
        )
        if discrepancies
        else "- 수치상 차이 없음 (행·열 수, 결측치, 중복, 이탈자 비율 일치)"
    )
    note_block = "\n".join(f"- {n}" for n in dtype_notes)

    content = f"""# Mission 01 실험 결과 요약 보고서

- **실험 ID**: `{record['experiment_id']}`
- **실행 시각**: `{record['timestamp']}`
- **상태**: `{record['status']}`
- **모델**: `{train_obs['model_name']}` (solver=`{record['model_config']['solver']}`, C=`{record['model_config']['C']}`, max_iter=`{record['model_config']['max_iter']}`, class_weight=`{record['model_config']['class_weight']}`)

## 1. 공식 평가 지표 및 보조 지표 (Validation 세트)

| 지표 | 값 | 구분 |
| :--- | ---: | :--- |
| **ROC-AUC** | **{metrics['roc_auc']:.6f}** | **대회 공식 지표** |
| Precision (`Yes`) | {metrics['precision_pos']:.6f} | 보조 지표 (임계값 {metrics['auxiliary_threshold']:.2f}) |
| Recall (`Yes`) | {metrics['recall_pos']:.6f} | 보조 지표 (임계값 {metrics['auxiliary_threshold']:.2f}) |
| F1-score (`Yes`) | {metrics['f1_pos']:.6f} | 보조 지표 (임계값 {metrics['auxiliary_threshold']:.2f}) |
| Accuracy | {metrics['accuracy']:.6f} | 보조 지표 (임계값 {metrics['auxiliary_threshold']:.2f}) |

### Confusion Matrix (임계값 {metrics['auxiliary_threshold']:.2f})

| 실제 \\ 예측 | 비이탈 (No / 0) | 이탈 (Yes / 1) |
| :--- | ---: | ---: |
| **비이탈 (No / 0)** | {cm['tn']:,} | {cm['fp']:,} |
| **이탈 (Yes / 1)** | {cm['fn']:,} | {cm['tp']:,} |

### Classification Report

```text
{metrics['classification_report_text']}
```

## 2. 데이터 및 분할 요약

- **파일**: `{data_profile['file_path']}` ({data_profile['n_rows']:,}행 × {data_profile['n_cols']}열, 메모리 {data_profile['memory_usage_mb']:.2f} MB)
- **결측치 총합**: {data_profile['missing_total']:,}건 / **중복 행**: 전체 {data_profile['duplicate_rows_full']:,}건, id 제외 {data_profile['duplicate_rows_excl_id']:,}건
- **Train 분할**: {split['train_rows']:,}행 (`Yes`: {split['train_pos_count']:,}건, {split['train_pos_ratio'] * 100:.4f}%)
- **Validation 분할**: {split['val_rows']:,}행 (`Yes`: {split['val_pos_count']:,}건, {split['val_pos_ratio'] * 100:.4f}%)

### 사전 조사 대비 차이 및 자료형 특이사항
{disc_block}
{note_block}

## 3. 전처리 및 학습 관측

- **수치형 변수**: {prep_summary['n_numeric_features']}개 (`StandardScaler`, Train fit 전용)
- **범주형 변수**: {prep_summary['n_categorical_source_features']}개 (문자열 6개 + bool 1개 → `OneHotEncoder(drop='first')` → {prep_summary['n_encoded_columns_total']}개 컬럼)
- **최종 모델 입력 차원**: **{prep_summary['final_feature_dimension']}차원**
- **수렴 여부**: `{train_obs['converged']}` (반복 횟수 `n_iter_={train_obs['n_iter']}` / `max_iter={train_obs['max_iter']}`)
- **절편 (intercept)**: `{train_obs['intercept']:+.6f}`
- **소요 시간**: 전체 `{timings['total_elapsed_sec']:.2f}초` (전처리 fit `{timings['preprocessor_fit_sec']:.2f}초`, 모델 학습 `{timings['model_fit_sec']:.2f}초`, 예측 `{timings['predict_sec']:.2f}초`)

## 4. 주요 모델 계수 (비인과적 선형 연관성)

> 주의: 수치형 계수는 표준편차 1 증가당 로그오즈 변화량이며, 범주형 계수는 제거된 기준 범주 대비 로그오즈 변화량입니다. 계수만으로 인과관계를 해석할 수 없습니다.

### 양(+) 방향 상위 10개 (이탈 확률 증가 방향)
| 전체순위 | 변수 / 범주 | 그룹 | 계수 | 오즈비 exp(coef) |
| ---: | :--- | :--- | ---: | ---: |
{_coef_rows(top_pos)}

### 음(-) 방향 상위 10개 (이탈 확률 감소 방향)
| 전체순위 | 변수 / 범주 | 그룹 | 계수 | 오즈비 exp(coef) |
| ---: | :--- | :--- | ---: | ---: |
{_coef_rows(top_neg)}

## 5. 경고 및 오류 기록

### 경고
{warn_block}

### 오류
{err_block}

## 6. 생성 시각화 파일 (`plots/`)
- `01_roc_curve.png` — ROC 곡선 (AUC 표시)
- `02_confusion_matrix.png` — 혼동 행렬
- `03_prob_dist_by_class.png` — 실제 클래스별 예측 확률 분포
- `04_prob_histogram.png` — 전체 예측 확률 히스토그램
- `05_model_coefficients.png` — 모델 계수 방향 및 크기
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(content, encoding="utf-8")
