"""Mission C — Kaggle Submission Pipeline 설정 및 모델 레지스트리.

특정 모델에 종속되지 않도록 모델 설정(ModelSpec)과 전처리·검증 정책을
분리해 관리한다. 기존 baseline_config.py의 경로·컬럼 정의를 재사용하며
기존 파일은 수정하지 않는다.

[재구성 기록 — 2026-12-20]
이 파일은 2026-12-20 20:38:10 시점에 0바이트로 비어 있는 상태로 발견되었다
(원인 미확인). 아래 내용은 남아 있던 다음 근거로 재구성했다.
  - __pycache__/submission_config.cpython-313.pyc 의 상수·이름 목록
  - runs/sub_20261220_202450_logreg_baseline_5a572a/run_metadata.json
  - runs/sub_20261220_202524_lightgbm_diagnostic_f8a697/run_metadata.json
모델 파라미터와 정책 기본값은 위 기록과 동일하게 맞췄다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

PROJECT_DIR = Path(__file__).resolve().parents[2]
MISSION_C_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class SubmissionDataConfig:
    """학습·테스트·제출 샘플 데이터 경로 및 스키마 설정."""

    train_path: Path = PROJECT_DIR / "data" / "train.csv"
    test_path: Path = PROJECT_DIR / "data" / "test.csv"
    sample_submission_path: Path = PROJECT_DIR / "data" / "sample_submission.csv"
    id_col: str = "id"
    target_col: str = "attrition"
    target_mapping: Dict[str, int] = field(default_factory=lambda: {"No": 0, "Yes": 1})
    submission_columns: Tuple[str, ...] = ("id", "attrition")
    # bool 컬럼(uses_ai_tools_at_work)을 범주형과 동일하게 취급 (Baseline과 동일)
    treat_bool_as_categorical: bool = True
    # Test에 Train에서 보지 못한 범주가 나타났을 때의 처리 정책
    #   "error"  : 실행을 중단하고 미관측 범주 목록을 보고한다 (기본값, 조용한 변환 금지)
    #   "ignore" : OHE는 해당 범주를 전부 0으로, LightGBM/HGB는 결측(NaN)으로 처리하고
    #              영향 행 수를 run_metadata.json에 기록한다
    unknown_category_policy: Literal["error", "ignore"] = "error"


@dataclass(frozen=True)
class ModelSpec:
    """모델 독립적 설정 명세.

    NOTE: 여기에 등록된 어떤 모델도 아직 최종 우승 모델로 확정된 것이 아니다.
    최종 모델 선택은 추가 검증 결과를 바탕으로 사용자가 직접 결정한다.
    """

    key: str
    family: Literal["sklearn_linear", "lightgbm", "sklearn_hgb"]
    display_name: str
    description: str
    params: Dict[str, Any]
    preprocessing_note: str
    reference_holdout_note: str


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "logreg_baseline": ModelSpec(
        key="logreg_baseline",
        family="sklearn_linear",
        display_name="Logistic Regression (Baseline)",
        description="기존 Baseline 설정과 동일한 선형 모델 (초기 파이프라인 작동 검증용)",
        params={
            "solver": "lbfgs",
            "C": 1.0,
            "max_iter": 1000,
            "class_weight": None,
            "tol": 1e-4,
            "random_state": 42,
        },
        preprocessing_note=(
            "StandardScaler(수치형, Train 전용 fit) + OneHotEncoder(범주형 및 bool, "
            "drop='first', handle_unknown=<정책>)"
        ),
        reference_holdout_note=(
            "단일 Stratified 80:20 Holdout 참고치 ROC-AUC=0.831354 (주의: 본 파이프라인은 "
            "전체 Train으로 재학습하므로 Holdout 점수를 그대로 Test 점수로 해석하지 말 것)"
        ),
    ),
    "lightgbm_diagnostic": ModelSpec(
        key="lightgbm_diagnostic",
        family="lightgbm",
        display_name="LightGBM (Diagnostic Config)",
        description=(
            "기존 진단 실험(EXP-2C)과 동일한 설정의 GBDT 모델 "
            "(최종 우승 모델로 확정된 것이 아님 — 별도 실행 옵션)"
        ),
        params={
            "n_estimators": 500,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        },
        preprocessing_note=(
            "수치형 원본 유지 + 범주형/bool을 Train 기준 categories의 pandas.Categorical로 "
            "변환 (미관측 범주 발생 시 unknown_category_policy 적용)"
        ),
        reference_holdout_note=(
            "단일 Stratified 80:20 Holdout 참고치 ROC-AUC=0.835142 (주의: 단일 분할 결과이며 "
            "최종 모델 우위 확정 아님. 전체 Train 재학습본)"
        ),
    ),
}


@dataclass(frozen=True)
class SubmissionOutputConfig:
    """실행 산출물 저장 설정 (이전 실행을 절대 덮어쓰지 않음)."""

    runs_root: Path = MISSION_C_DIR / "runs"
    history_filename: str = "submission_history.jsonl"
    history_root: Path = MISSION_C_DIR
    submission_filename: str = "submission.csv"
    metadata_filename: str = "run_metadata.json"
    verification_report_filename: str = "verification_report.md"


@dataclass(frozen=True)
class PipelineConfig:
    """Mission C 전체 파이프라인 설정."""

    data: SubmissionDataConfig = field(default_factory=SubmissionDataConfig)
    output: SubmissionOutputConfig = field(default_factory=SubmissionOutputConfig)
    default_model_key: str = "logreg_baseline"
    available_models: List[str] = field(default_factory=lambda: list(MODEL_REGISTRY.keys()))
    # None이면 원본 Feature 27개 전체 사용. (Feature 후보 채택은 별도 단계 — 여기서 자동 추가하지 않음)
    selected_feature_cols: Optional[List[str]] = None
