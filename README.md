# Kaggle Playground 2026-12 — Employee Attrition (ROC-AUC)

전체 과정과 결과는 [실험보고서](EXPERIMENT_REPORT.md)에, 실험 폴더 설명은 [experiments/README.md](experiments/README.md)에 있습니다.

## 기준 (baseline, 2026-12-29부터)

**앞으로의 실험은 모두 이 조합과 비교합니다.** 구성과 점수는 [`baseline.json`](baseline.json)에 있습니다.

```powershell
python baseline.py             # 저장된 예측으로 점수 확인
python baseline.py --rebuild   # 없는 예측만 학습해서 채움
python baseline.py --submit    # 기준의 제출 파일 만들기
```

새 예측은 `from baseline import compare; compare(예측_logit)`으로 비교합니다. 05~08단계 보고서의 점수는 당시 기준이던 CatBoost(OOF AUC 0.835760)와 비교한 값입니다.

XGBoost와 신규 Feature(소득 토큰 보정)를 더한 네 모델의 평균입니다. OOF AUC는 0.836804로, 이전 조합(0.836494)보다 높습니다. 30% 구간에서도 +0.00031(95% 구간 +0.00021 ~ +0.00041) 높았습니다. Kaggle 공개 리더보드 점수는 0.83799입니다(2026-12-29 제출, 이전 0.83770).
자세한 내용은 [08단계 보고서](experiments/08_xgb_reverse/REPORT.md)에 있습니다. 실험 과정은 `open_dashboard.bat`을 두 번 눌러 화면으로 볼 수 있습니다.

## 이전 조합 (2026-12-28)

CatBoost + 소득 Feature, CatBoost 깊이 3 + 소득 Feature, LightGBM 잎 7의 예측을 같은 가중치로 평균합니다.
OOF AUC는 0.835760(기준 CatBoost)에서 0.836494로 올랐습니다. Kaggle 공개 리더보드 점수는 0.83770입니다(2026-12-29 제출).

## 처음의 기준 모델: CatBoostClassifier (2026-12-21 ~ 12-28)

근거: `experiments/03_model_comparison/comparison_report.md`
(단일 Holdout에서 CatBoost Val AUC 0.835631 > LightGBM 0.835142 > LogReg 0.831354,
Train-Val 격차도 가장 작음).

## 실행

```powershell
python run_catboost.py              # 기본 설정으로 5-Fold 학습 → submission.csv 생성
python run_catboost.py --smoke      # 빠른 동작 확인 (Train 2만 행, 3-Fold, 300회)
python run_catboost.py --learning-rate 0.05 --iterations 6000 --tag lr005

# 파생 Feature를 덧붙여 학습 (catboost_pipeline/features.py에 정의된 이름, 쉼표 구분). 기본값은 원본 27개만 사용
python run_catboost.py --features avg_years_per_company --tag f04
# 지금까지 OOF가 가장 높은 조합: 소득 끝 세 자리 + 소득 값 범주 (experiments/06_feature_discovery/REPORT.md)
python run_catboost.py --features income_mod1000,income_value_cat --tag v2
# 분할 seed와 결과 폴더 위치 바꾸기
python run_catboost.py --cv-seed 2027 --out-root experiments\my_test

# 중단된 실행 이어서 하기 (원래와 같은 옵션으로). model.cbm과 training_history.csv가 있는 Fold는 재학습하지 않음
python run_catboost.py --resume experiments\catboost_cv_<시각>_<id>
```

재개할 때는 저장된 모델의 하이퍼파라미터가 현재 설정과 같은지, 다시 계산한 Validation AUC가
학습 중 기록한 최고값과 같은지(같은 데이터 분할인지) 확인하고, 다르면 중단한다.
프로세스가 강제 종료되면(메모리 부족 등) `finally` 블록도 실행되지 않으므로 ④ 최종 결과가 로그에 남지 않는다.
이때 `live_status.json`의 `state`는 `training`으로 남아 있다.

학습 중 진행 상황 보기:

```powershell
Get-Content experiments\catboost_cv_<시각>_<id>\training.log -Wait -Tail 30
```

## 구조

```
baseline.json, baseline.py       지금의 기준: 구성, 점수, 비교·재생성·제출 파일
run_catboost.py                 CatBoost 단독 학습 진입점 (CLI 옵션 → 설정 덮어쓰기)
data/                           train.csv, test.csv, sample_submission.csv
catboost_pipeline/
  config.py                     경로·K-Fold·CatBoost 하이퍼파라미터·로깅 설정 (한 곳에서 관리)
  data.py                       데이터 로드, 스키마·ID·타깃·미관측 범주 점검, CatBoost 입력 변환
  live_logger.py                실시간 학습 로그 (CatBoost 콜백, 로그 파일, live_status.json)
  trainer.py                    K-Fold 학습 → OOF 평가 → Test 예측 평균 → 제출 파일 → 최종 요약
  analysis.py                   학습 완료 후 분석 (Feature Importance, 예측 분포·보정표)
  submission.py                 제출 파일 작성과 디스크 재검증
xgb_study/                      08단계: XGBoost, 합성 과정 역추적, 효과 분리와 앙상블, 실시간 화면
diagnosis/                      07단계: 손실 분해, 조합, 30% 구간 확인, 제출 파일 (08단계도 common.py, progress.py를 쓴다)
feature_validation/             05·06단계: 실행 큐(run_queue.py), 판정(analyze.py), 평가표(score.py)
experiments/
  01_ ~ 08_                     실험 단계별 결과 (experiments/README.md)
  catboost_cv_<시각>_<id>/       run_catboost.py를 실행할 때마다 새로 생기는 폴더 (이전 결과를 덮어쓰지 않음)
submissions/                    제출 파일 (저장소에는 올리지 않음)
archive/                        끝난 단계. 다시 쓰지 않는 코드와 산출물
  discovery/                    Feature 후보 탐색 (mission_a, mission_b, ab_integration)
  legacy/                       CatBoost 확정 전의 스크립트
open_dashboard.bat              두 번 누르면 실시간 화면이 열린다 (http://127.0.0.1:8765)
```

### 실험 폴더 산출물

| 파일 | 내용 |
| :--- | :--- |
| `training.log` | 사람이 읽는 실시간 로그. ③ 설정·환경 → ①② Fold별 반복 표 → 학습 후 분석 → ④ 최종 결과 순서 |
| `live_status.json` | 현재 Fold·반복·진행률·잔여 시간·최신 지표 스냅샷 (10회마다 교체) |
| `fold_<k>/model.cbm` | Fold별 모델 (저장 후 다시 불러와 예측 일치 확인) |
| `fold_<k>/training_history.csv` | Fold별 매 반복 지표 (학습/검증 AUC·Loss, 반복 시간, 최고 기록) |
| `fold_results.csv` | Fold별 최종 요약 |
| `oof_predictions.csv` / `test_predictions.csv` | OOF 예측, Fold별 Test 예측과 평균 |
| `feature_importance.csv` | Fold 평균 PredictionValuesChange 중요도 |
| `prediction_distribution.csv` / `prediction_calibration.csv` | 예측 확률 구간 분포, OOF 10분위 보정표 |
| `submission.csv` | 제출 파일 (검증 실패 시 `submission_FAILED_VERIFICATION.csv`) |
| `run_metadata.json` | 설정·환경·Fold별 결과·최종 결과·오류·경고·모델 저장 상태 전체 |

### 로그 설계 원칙

- 학습 중 핵심 지표(매 반복): 진행률, 경과·잔여 시간, 반복 시간, 학습/검증 AUC·Loss, 최고 검증 AUC와 그 반복.
  사람이 읽는 표에는 `log_every`(기본 50)회마다 한 줄, CSV에는 매 반복 기록한다.
- 학습 완료 후 분석(한 번만): Feature Importance, 예측 분포. 매 반복 계산하지 않는다.
- Training AUC 열은 CatBoost 내부 learn 지표다(Ordered 방식으로 계산되어 최종 모델로 다시 예측한 값과 다를 수 있음).
  최종 결과의 Training AUC는 최종 모델로 학습 Fold를 다시 예측해 계산한다.
- 오류가 나도 `finally`에서 ④ 최종 결과 섹션과 `run_metadata.json`을 남긴다.

## archive/

| 파일·폴더 | 역할 |
| :--- | :--- |
| `archive/legacy/baseline_config.py`, `train_baseline.py`, `observability.py` | Logistic Regression Baseline (Mission 01) |
| `archive/legacy/run_diagnostic_experiments.py` | 진단 실험 묶음 |
| `archive/legacy/run_nonlinear_comparison.py` | LightGBM·CatBoost·Random Forest 비교 (최종 모델 선정 근거) |
| `archive/legacy/mission_c_submission_pipeline/` | 모델 공용 제출 파이프라인 (LogReg·LightGBM, 전체 Train 재학습 방식) |
| `archive/legacy/REORG_20261227.md` | 2026-12-27 폴더 이동 기록과 수정 전 코드 백업 안내 |
| `archive/discovery/mission_a_domain_discovery/`, `mission_b_statistical_discovery/`, `ab_integration/` | 도메인·통계 기반 후보 탐색 |

데이터 경로는 `catboost_pipeline/config.py`(CatBoost)와 `archive/legacy/baseline_config.py`(이전 스크립트)에서 `data/`를 가리킨다.
