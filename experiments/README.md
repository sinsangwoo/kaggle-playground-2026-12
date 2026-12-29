# 실험 폴더 안내

번호는 실험을 진행한 순서입니다. 전체 내용을 한 번에 보려면 [`../EXPERIMENT_REPORT.md`](../EXPERIMENT_REPORT.md)를 먼저 읽어 주세요.

| 폴더 | 내용 | 결론 | 2026-12-28 정리 전 이름 |
|---|---|---|---|
| [`01_logreg_baseline/`](01_logreg_baseline/) | Logistic Regression 기준 모델 2회 | Holdout AUC 0.831354 | `exp_20261220_171010_…`, `exp_20261220_171111_…` |
| [`02_diagnostic_suite/`](02_diagnostic_suite/) | 정규화·교호항·임계값 진단 | 2차 교호항 +0.001358 | `diagnostic_suite_20261220_181547` |
| [`03_model_comparison/`](03_model_comparison/) | LogReg·Random Forest·LightGBM·CatBoost 비교 | CatBoost 선택 | `nonlinear_comparison_20261221_002634` |
| [`04_catboost_baseline/`](04_catboost_baseline/) | CatBoost 5-Fold 기준 실행 | OOF AUC 0.835760 | `catboost_cv_20261221_114235_1de7a8` |
| [`05_feature_validation/`](05_feature_validation/) | 도메인·통계 후보 9개 검증 | 9개 모두 탈락 | `feature_validation_20261221` |
| [`06_feature_discovery/`](06_feature_discovery/) | 평가표(90점) 기준 Feature 발굴과 재귀 발전 | 90점 초과 없음, V2는 OOF 상승 | `feature_discovery_20261227` |
| [`07_diagnosis_first/`](07_diagnosis_first/) | 잃는 점수를 원인별로 분해한 뒤 조합 설계 | 최종 조합 | `diagnosis_first_20261228` |
| [`08_xgb_reverse/`](08_xgb_reverse/REPORT.md) | XGBoost, 합성 과정 역추적, 효과 분리와 앙상블 | 새 최종 조합 (OOF AUC 0.836804) | |

`catboost_runs_history.jsonl`, `experiment_history.jsonl`은 학습 스크립트가 이어서 적는 실행 이력입니다.

과거 실행의 기록 파일(`run_metadata.json`, `training.log` 등)에 적힌 폴더 경로는 정리 전 이름 그대로입니다.

저장소에는 데이터, 학습된 모델, 행 단위 예측 파일을 올리지 않습니다([`../.gitignore`](../.gitignore)). 다시 만들려면 `data/`를 채운 뒤 해당 스크립트를 실행하면 됩니다.
