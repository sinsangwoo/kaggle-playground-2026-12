"""Mission 01 — Logistic Regression Baseline 및 ML Observability 설정 파일.

모든 주요 경로, 분할 설정, 전처리 옵션, 모델 하이퍼파라미터, 관측 기준을
이 파일 한 곳에서 명시적으로 관리한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


PROJECT_DIR = Path(__file__).resolve().parents[2]  # archive/legacy/ 의 두 단계 위 = 프로젝트 루트


@dataclass(frozen=True)
class DataConfig:
    """데이터 경로 및 스키마 기대값."""

    train_path: Path = PROJECT_DIR / "data" / "train.csv"
    test_path: Path = PROJECT_DIR / "data" / "test.csv"
    id_col: str = "id"
    target_col: str = "attrition"
    # 타깃 문자열 -> 이진 정수 명시 매핑 (클래스 순서: 0=No, 1=Yes)
    target_mapping: Dict[str, int] = field(
        default_factory=lambda: {"No": 0, "Yes": 1}
    )
    positive_label_name: str = "Yes"
    negative_label_name: str = "No"
    expected_columns: Tuple[str, ...] = (
        "id",
        "age",
        "job_level",
        "monthly_income",
        "stock_option_level",
        "salary_hike_pct",
        "years_at_company",
        "total_working_years",
        "years_since_promotion",
        "num_prior_companies",
        "commute_minutes",
        "overtime_hours_per_week",
        "business_travel_days_per_year",
        "training_hours",
        "manager_support_score",
        "burnout_score",
        "engagement_score",
        "work_life_balance_score",
        "performance_rating",
        "last_review_score",
        "perceived_ai_job_risk",
        "gender",
        "marital_status",
        "education_level",
        "department",
        "job_role",
        "work_mode",
        "uses_ai_tools_at_work",
        "attrition",
    )
    # 사전 조사에서 확인된 기준 정보 (실행 시 실제 결과와 비교하여 차이를 기록)
    prior_survey_baseline: Dict[str, object] = field(
        default_factory=lambda: {
            "n_rows": 699_689,
            "n_cols": 29,
            "missing_total": 0,
            "duplicate_rows_full": 0,
            "target_yes_ratio": 0.1779,
            "target_no_ratio": 0.8221,
        }
    )


@dataclass(frozen=True)
class SplitConfig:
    """Stratified Train / Validation 분할 설정."""

    val_size: float = 0.2
    random_state: int = 42
    stratify: bool = True


@dataclass(frozen=True)
class PreprocessingConfig:
    """전처리 설정 (사용자 승인값 반영)."""

    # bool 컬럼(uses_ai_tools_at_work)을 수치형과 분리해 범주형과 동일하게 원-핫 인코딩
    treat_bool_as_categorical: bool = True
    numeric_scaler: str = "StandardScaler"
    categorical_encoder: str = "OneHotEncoder"
    ohe_drop: Optional[str] = "first"
    ohe_handle_unknown: str = "error"
    ohe_sparse_output: bool = True
    # 명시적 컬럼 목록 (None이면 자료형 기준으로 자동 분리 후 기록)
    explicit_numeric_cols: Optional[List[str]] = None
    explicit_categorical_cols: Optional[List[str]] = None


@dataclass(frozen=True)
class ModelConfig:
    """Logistic Regression 설정 (사용자 승인값 반영)."""

    model_name: str = "LogisticRegression"
    solver: str = "lbfgs"
    C: float = 1.0
    max_iter: int = 1000
    class_weight: Optional[str] = None
    random_state: int = 42
    tol: float = 1e-4


@dataclass(frozen=True)
class EvaluationConfig:
    """평가 및 시각화 설정."""

    # 공식 대회 지표는 ROC-AUC이며, 아래 임계값은 Confusion Matrix 등 보조 지표용
    classification_threshold: float = 0.5
    top_n_coefficients_plot: int = 30
    figure_dpi: int = 150
    preferred_korean_fonts: Tuple[str, ...] = (
        "Malgun Gothic",
        "NanumGothic",
        "Noto Sans KR",
    )


@dataclass(frozen=True)
class OutputConfig:
    """실험 산출물 저장 경로 설정."""

    experiments_root: Path = PROJECT_DIR / "experiments"
    history_filename: str = "experiment_history.jsonl"


@dataclass(frozen=True)
class BaselineConfig:
    """전체 Baseline 파이프라인 설정 묶음."""

    run_label: str = "logreg_baseline"
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def get_default_config() -> BaselineConfig:
    """기본 설정 객체를 반환한다."""
    return BaselineConfig()
