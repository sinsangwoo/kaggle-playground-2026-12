# Mission 01 실험 결과 요약 보고서

- **실험 ID**: `exp_20261220_171010_logreg_baseline_b4e5b8`
- **실행 시각**: `2026-12-20T17:10:10`
- **상태**: `completed`
- **모델**: `LogisticRegression` (solver=`lbfgs`, C=`1.0`, max_iter=`1000`, class_weight=`None`)

## 1. 공식 평가 지표 및 보조 지표 (Validation 세트)

| 지표 | 값 | 구분 |
| :--- | ---: | :--- |
| **ROC-AUC** | **0.831354** | **대회 공식 지표** |
| Precision (`Yes`) | 0.636286 | 보조 지표 (임계값 0.50) |
| Recall (`Yes`) | 0.298912 | 보조 지표 (임계값 0.50) |
| F1-score (`Yes`) | 0.406744 | 보조 지표 (임계값 0.50) |
| Accuracy | 0.844867 | 보조 지표 (임계값 0.50) |

### Confusion Matrix (임계값 0.50)

| 실제 \ 예측 | 비이탈 (No / 0) | 이탈 (Yes / 1) |
| :--- | ---: | ---: |
| **비이탈 (No / 0)** | 110,787 | 4,254 |
| **이탈 (Yes / 1)** | 17,455 | 7,442 |

### Classification Report

```text
              precision    recall  f1-score   support

       No(0)     0.8639    0.9630    0.9108    115041
      Yes(1)     0.6363    0.2989    0.4067     24897

    accuracy                         0.8449    139938
   macro avg     0.7501    0.6310    0.6588    139938
weighted avg     0.8234    0.8449    0.8211    139938

```

## 2. 데이터 및 분할 요약

- **파일**: `C:\Github_public\kaggle-playground\2026-12\train.csv` (699,689행 × 29열, 메모리 187.08 MB)
- **결측치 총합**: 0건 / **중복 행**: 전체 0건, id 제외 0건
- **Train 분할**: 559,751행 (`Yes`: 99,590건, 17.7918%)
- **Validation 분할**: 139,938행 (`Yes`: 24,897건, 17.7915%)

### 사전 조사 대비 차이 및 자료형 특이사항
- 수치상 차이 없음 (행·열 수, 결측치, 중복, 이탈자 비율 일치)
- 타깃 컬럼('attrition')은 정수 0/1이 아닌 문자열('str') 값 ['No', 'Yes']으로 저장되어 있음.
- 불리언(bool) 컬럼 ['uses_ai_tools_at_work']은 pandas에서 수치형으로 오분류될 수 있어 범주형으로 명시 분리함.
- pandas 3.0.2 환경에서 문자열 컬럼(6개)의 dtype이 'object'가 아닌 'str'로 로드됨.

## 3. 전처리 및 학습 관측

- **수치형 변수**: 20개 (`StandardScaler`, Train fit 전용)
- **범주형 변수**: 7개 (문자열 6개 + bool 1개 → `OneHotEncoder(drop='first')` → 42개 컬럼)
- **최종 모델 입력 차원**: **62차원**
- **수렴 여부**: `True` (반복 횟수 `n_iter_=[30]` / `max_iter=1000`)
- **절편 (intercept)**: `-2.005239`
- **소요 시간**: 전체 `25.30초` (전처리 fit `4.05초`, 모델 학습 `4.60초`, 예측 `0.05초`)

## 4. 주요 모델 계수 (비인과적 선형 연관성)

> 주의: 수치형 계수는 표준편차 1 증가당 로그오즈 변화량이며, 범주형 계수는 제거된 기준 범주 대비 로그오즈 변화량입니다. 계수만으로 인과관계를 해석할 수 없습니다.

### 양(+) 방향 상위 10개 (이탈 확률 증가 방향)
| 전체순위 | 변수 / 범주 | 그룹 | 계수 | 오즈비 exp(coef) |
| ---: | :--- | :--- | ---: | ---: |
| 1 | `burnout_score` | numeric | +0.604054 | 1.8295 |
| 8 | `work_mode=Onsite (기준: Hybrid)` | categorical | +0.257429 | 1.2936 |
| 9 | `perceived_ai_job_risk` | numeric | +0.223558 | 1.2505 |
| 10 | `years_since_promotion` | numeric | +0.206990 | 1.2300 |
| 16 | `overtime_hours_per_week` | numeric | +0.130053 | 1.1389 |
| 18 | `num_prior_companies` | numeric | +0.102406 | 1.1078 |
| 19 | `education_level=PhD (기준: Bachelors)` | categorical | +0.100864 | 1.1061 |
| 34 | `age` | numeric | +0.040970 | 1.0418 |
| 36 | `job_role=Product Researcher (기준: Account Executive)` | categorical | +0.039774 | 1.0406 |
| 41 | `training_hours` | numeric | +0.031464 | 1.0320 |

### 음(-) 방향 상위 10개 (이탈 확률 감소 방향)
| 전체순위 | 변수 / 범주 | 그룹 | 계수 | 오즈비 exp(coef) |
| ---: | :--- | :--- | ---: | ---: |
| 2 | `engagement_score` | numeric | -0.523981 | 0.5922 |
| 3 | `job_role=Support Team Lead (기준: Account Executive)` | categorical | -0.396272 | 0.6728 |
| 4 | `job_role=Customer Success Manager (기준: Account Executive)` | categorical | -0.357698 | 0.6993 |
| 5 | `job_role=Support Specialist (기준: Account Executive)` | categorical | -0.339383 | 0.7122 |
| 6 | `department=Sales (기준: Customer Support)` | categorical | -0.289750 | 0.7485 |
| 7 | `manager_support_score` | numeric | -0.287626 | 0.7500 |
| 11 | `salary_hike_pct` | numeric | -0.192298 | 0.8251 |
| 12 | `department=Marketing (기준: Customer Support)` | categorical | -0.159706 | 0.8524 |
| 13 | `department=Operations (기준: Customer Support)` | categorical | -0.153795 | 0.8574 |
| 14 | `department=Finance (기준: Customer Support)` | categorical | -0.138624 | 0.8706 |

## 5. 경고 및 오류 기록

### 경고
- 없음

### 오류
- 없음

## 6. 생성 시각화 파일 (`plots/`)
- `01_roc_curve.png` — ROC 곡선 (AUC 표시)
- `02_confusion_matrix.png` — 혼동 행렬
- `03_prob_dist_by_class.png` — 실제 클래스별 예측 확률 분포
- `04_prob_histogram.png` — 전체 예측 확률 히스토그램
- `05_model_coefficients.png` — 모델 계수 방향 및 크기
