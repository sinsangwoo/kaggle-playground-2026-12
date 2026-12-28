"""CatBoost K-Fold 학습·제출 파이프라인 설정.

최종 모델은 CatBoostClassifier로 확정되었다(2026-12-21, 비선형 3종 비교 결과
`experiments/03_model_comparison` 근거). 경로·분할·모델·로깅 설정을
이 파일 한 곳에서 관리한다. 실행 시 이 설정 전체가 run_metadata.json에 기록된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple

PROJECT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DataConfig:
    """데이터 경로와 스키마."""

    train_path: Path = PROJECT_DIR / "data" / "train.csv"
    test_path: Path = PROJECT_DIR / "data" / "test.csv"
    sample_submission_path: Path = PROJECT_DIR / "data" / "sample_submission.csv"
    id_col: str = "id"
    target_col: str = "attrition"
    target_mapping: Dict[str, int] = field(default_factory=lambda: {"No": 0, "Yes": 1})
    submission_columns: Tuple[str, ...] = ("id", "attrition")
    # bool 컬럼(uses_ai_tools_at_work)은 범주형으로 취급해 CatBoost cat_features로 넘긴다
    treat_bool_as_categorical: bool = True
    # Test에 Train에서 보지 못한 범주가 있을 때: "error"면 중단, "warn"이면 경고 후 진행
    # (CatBoost는 미관측 범주를 처리할 수 있지만 조용히 넘어가지 않도록 기본은 중단)
    unknown_category_policy: str = "error"
    # 원본 Feature 뒤에 덧붙일 파생 Feature 이름 (catboost_pipeline/features.py). 빈 값이면 원본 27개만 쓴다
    extra_features: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CVConfig:
    """K-Fold 교차검증 설정."""

    n_splits: int = 5
    shuffle: bool = True
    random_state: int = 42
    stratified: bool = True


@dataclass(frozen=True)
class CatBoostConfig:
    """CatBoostClassifier 하이퍼파라미터.

    비교 실험(iterations=500, lr=0.05)에서는 500회 시점에도 Validation AUC가 오르고 있었다.
    그래서 반복 상한을 넉넉히 두고 Fold별 Validation으로 조기 종료한다.
    """

    iterations: int = 4000
    learning_rate: float = 0.08
    depth: int = 6
    l2_leaf_reg: float = 3.0
    loss_function: str = "Logloss"
    # skip_train~false: 학습 데이터 AUC도 매 반복 계산 (실시간 로그의 Training AUC용)
    eval_metric: str = "AUC:hints=skip_train~false"
    random_seed: int = 42
    thread_count: int = -1
    early_stopping_rounds: int = 200
    use_best_model: bool = True

    def to_model_params(self) -> Dict[str, Any]:
        """CatBoostClassifier 생성자에 넘길 인자."""
        return {
            "iterations": self.iterations,
            "learning_rate": self.learning_rate,
            "depth": self.depth,
            "l2_leaf_reg": self.l2_leaf_reg,
            "loss_function": self.loss_function,
            "eval_metric": self.eval_metric,
            "random_seed": self.random_seed,
            "thread_count": self.thread_count,
            "use_best_model": self.use_best_model,
            "early_stopping_rounds": self.early_stopping_rounds,
            "verbose": 0,
            "allow_writing_files": False,
        }


@dataclass(frozen=True)
class LoggingConfig:
    """실시간 학습 로그 설정."""

    # 사람이 읽는 로그 파일에 표 한 줄을 남기는 반복 간격 (CSV 이력은 매 반복 기록)
    log_every: int = 50
    # live_status.json 스냅샷을 갱신하는 반복 간격
    status_every: int = 10
    log_filename: str = "training.log"
    status_filename: str = "live_status.json"
    # 학습 완료 후 분석 항목 (매 반복 계산하지 않음)
    top_feature_importance: int = 27
    prediction_hist_bins: int = 10


@dataclass(frozen=True)
class OutputConfig:
    """산출물 저장 설정. 실행마다 새 폴더를 만들고 이전 실행을 덮어쓰지 않는다."""

    experiments_root: Path = PROJECT_DIR / "experiments"
    run_prefix: str = "catboost_cv"
    history_filename: str = "catboost_runs_history.jsonl"
    submission_filename: str = "submission.csv"


@dataclass(frozen=True)
class PipelineConfig:
    """전체 파이프라인 설정 묶음."""

    model_name: str = "CatBoostClassifier"
    data: DataConfig = field(default_factory=DataConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    catboost: CatBoostConfig = field(default_factory=CatBoostConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
