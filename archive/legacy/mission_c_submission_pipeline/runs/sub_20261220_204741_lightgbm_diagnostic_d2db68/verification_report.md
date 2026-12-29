# Kaggle Submission Pipeline 검증 보고서 — `sub_20261220_204741_lightgbm_diagnostic_d2db68`

- **상태**: `completed`
- **실행 시각**: 2026-12-20T20:47:41
- **사용 모델**: `lightgbm_diagnostic` — LightGBM (Diagnostic Config)
- **참고 안내**: 단일 Stratified 80:20 Holdout 참고치 ROC-AUC=0.835142 (주의: 단일 분할 결과이며 최종 모델 우위 확정 아님. 전체 Train 재학습본)
- **주의**: 최종 모델은 아직 확정되지 않았으며, 본 실행은 **전체 Train 데이터 재학습 → Test 확률 예측 → 로컬 제출 파일 생성** 과정이다. Kaggle 자동 제출/업로드는 수행하지 않았다.

## 1. 데이터 및 미관측 범주 점검

- Train 크기: `699,689행 × 29열`
- Test 크기: `299,867행 × 28열`
- Sample Submission 크기: `299,867행 × 2열`
- Train - Test 컬럼 차이: `['attrition']`
- Test - Train 컬럼 차이: `[]`
- Train/Test ID 중첩 건수: `0`
- Test vs Sample ID 순서 완전 일치: `True`
- 자료형 불일치 컬럼: `[]`
- 미관측 범주 처리 정책: `error`
- Test 내 미관측 범주 총 행 수: `0`

| 범주형/bool 컬럼 | Train 고유값 수 | Test 고유값 수 | Test 미관측 범주 | 미관측 행 수 |
|---|---:|---:|---|---:|
| `gender` | 4 | 4 | 없음 | 0 |
| `marital_status` | 3 | 3 | 없음 | 0 |
| `education_level` | 4 | 4 | 없음 | 0 |
| `department` | 8 | 8 | 없음 | 0 |
| `job_role` | 25 | 25 | 없음 | 0 |
| `work_mode` | 3 | 3 | 없음 | 0 |
| `uses_ai_tools_at_work` | 2 | 2 | 없음 | 0 |

## 2. 모델 및 전처리 설정

- **전처리**: 수치형 원본 유지 + 범주형/bool을 Train 기준 categories의 pandas.Categorical로 변환 (미관측 범주 발생 시 unknown_category_policy 적용)
- **모델 파라미터**: `{"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31, "random_state": 42, "n_jobs": -1, "verbose": -1}`
- **사용 Feature 수**: 27개 (수치형 20 / 범주형·bool 7)
- **변환 후 행렬 차원**: `27`
- **학습된 트리 수**: `500`
- **총 실행 시간**: `44.3159초`

## 3. 생성된 submission.csv 요약

- **파일 경로**: `C:\Github_public\kaggle-playground\2026-12\mission_c_submission_pipeline\runs\sub_20261220_204741_lightgbm_diagnostic_d2db68\submission.csv`
- **파일 크기**: `8,373,941 bytes`
- **형태**: `299,867행 × 2열` (`['id', 'attrition']`)
- **고유 예측 확률 개수**: `299,867`

| 통계량 | 값 |
|---|---:|
| 최솟값 (min) | 0.00110034 |
| 1% 분위 (q01) | 0.00395656 |
| 25% 분위 (q25) | 0.03453614 |
| 중앙값 (median) | 0.10136298 |
| 평균 (mean) | 0.17799839 |
| 표준편차 (std) | 0.19183773 |
| 75% 분위 (q75) | 0.25977966 |
| 99% 분위 (q99) | 0.77966003 |
| 최댓값 (max) | 0.95334572 |
| Train 실제 퇴사율 (참고) | 0.17791762 |
| \|평균 예측 확률 - Train 퇴사율\| | 0.00008077 |

## 4. 제출 파일 검증 체크리스트

- **전체 통과 여부**: **PASS**
- 검증은 메모리의 DataFrame이 아니라 **디스크에 기록된 CSV를 다시 읽어서** 수행했다.

| 검증 항목 | 결과 |
|---|---|
| `column_names_and_order_exact` | PASS |
| `row_count_matches_test` | PASS |
| `row_count_matches_sample` | PASS |
| `id_no_missing` | PASS |
| `id_no_duplicates` | PASS |
| `id_set_matches_sample` | PASS |
| `id_order_matches_sample` | PASS |
| `id_order_matches_test` | PASS |
| `pred_is_numeric_dtype` | PASS |
| `pred_no_missing` | PASS |
| `pred_no_non_numeric_values` | PASS |
| `pred_no_infinite_values` | PASS |
| `pred_in_0_1_range` | PASS |
| `pred_is_continuous_probability_not_binary` | PASS |
| `pred_is_not_constant` | PASS |

## 5. 이전 실행과의 예측 대조 (재현성 확인)

- 비교 대상: `runs\sub_20261220_202524_lightgbm_diagnostic_f8a697\submission.csv`
- 행 수 (신규/이전): `299,867` / `299,867`
- 한쪽에만 있는 ID 수 (신규/이전): `0` / `0`
- 최대 절대 차이: `0.0`
- 평균 절대 차이: `0.0`
- 차이가 1e-9를 넘는 행 수: `0`
- 피어슨 상관계수: `1.0`

발생 경고 수: `0건` | 발생 오류 수: `0건`
