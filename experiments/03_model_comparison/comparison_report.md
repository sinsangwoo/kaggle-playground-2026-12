# 비선형 모델 3종 비교 및 일반화 안정성 분석 보고서

- **실험 디렉터리**: `experiments/nonlinear_comparison_20261221_002634`
- **실행 스크립트**: `run_nonlinear_comparison.py` (기존 프로젝트 파일·결과·이력 미수정)
- **실행 시각**: `2026-12-21T00:26:34` ~ 약 `455.36초` 소요 (전체 경고 0건, 오류 0건)
- **비교 대상**: `LightGBM`, `CatBoost`, `Random Forest` (기존 `Logistic Regression` Baseline 및 `HistGradientBoosting` 진단 결과와 동일 조건 비교)
- **문서 성격**: 최종 모델 선정을 자동 확정하지 않으며, 사용자가 직접 결정할 수 있도록 실험 근거와 한계를 정리한 분석 보고서입니다.

---

## A. 실험 환경

### A-1. 실행 환경 및 라이브러리 버전

| 항목 | 값 |
| :--- | :--- |
| OS / Platform | `Windows-11-10.0.26300-SP0` (12 논리 코어, RAM 15.71 GB) |
| Python | `3.13.12` |
| pandas / numpy / scipy | `3.0.2` / `2.4.4` / `1.17.1` |
| scikit-learn | `1.8.0` |
| lightgbm | `4.6.0` |
| catboost | `1.2.10` |
| matplotlib / joblib | `3.10.8` / `1.5.3` |
| 한글 시각화 폰트 | `Malgun Gothic` |

### A-2. 데이터 및 분할 통제 조건

| 항목 | 내용 |
| :--- | :--- |
| 학습 데이터 | `train.csv` — `699,689행 × 29열` (결측치 0건, 중복 0건) |
| 테스트 데이터 | `test.csv` — `299,867행 × 28열` (결측치 0건, 전체/ID제외 중복 0건, `Train ∩ Test` ID 중복 0건) |
| 타깃 매핑 | `attrition`: `{"No": 0, "Yes": 1}` (기존 Baseline 동일) |
| 입력 Feature | **기존 원본 Feature 27개 고정** (신규 Feature 미추가): 수치형 20개 + 문자열 범주형 6개 + 불리언 범주형 1개(`uses_ai_tools_at_work`) |
| 데이터 분할 | `train_test_split(test_size=0.2, random_state=42, stratify=y)` |
| 분할 크기 / 양성 비율 | Train: `559,751행` (`Yes=99,590`, `17.7918%`) / Validation: `139,938행` (`Yes=24,897`, `17.7915%`) |
| 누수 방지 | 모든 전처리는 `X_train` 전용 fit. 조기 종료(`early_stopping`) 및 `use_best_model` 미사용. Validation 기반 하이퍼파라미터 튜닝 없음. |

### A-3. 기존 기록과의 정합성 검증

| 기존 기준 항목 | 프로젝트 기존 기록 | 본 실험 재검증 결과 | 비고 |
| :--- | ---: | ---: | :--- |
| Logistic Regression (`exp_20261220_171111_logreg_baseline_34c42e`) | `0.831354` | `0.831354` (`0.8313536198...`) | ID 순서·`y_true`·예측값 완전 일치 |
| HistGradientBoosting (`diagnostic_suite_20261220_181547` `EXP-2B`) | `0.835123` | 참고치 그대로 인용 (모델 미저장) | 동일 분할(`random_state=42`)·동일 원본 27개 피처 확인 |
| LightGBM (`diagnostic_suite_20261220_181547` `EXP-2C`) | `0.835142` | `0.835142` (`0.8351423646...`) | **차이 `0.000000` (완전 재현)** |

### A-4. 모델별 전처리 및 하이퍼파라미터 설정

> 각 모델의 고유 기능을 불필요하게 제거하지 않았으며, 모델 간 전처리 차이를 투명하게 기록합니다.

| 모델 | 수치형 처리 (20개) | 범주형/불리언 처리 (7개) | 최종 입력 차원 | 주요 하이퍼파라미터 (사전 고정) |
| :--- | :--- | :--- | ---: | :--- |
| **Logistic Regression** (기존 Baseline) | `StandardScaler` (Train fit) | `OneHotEncoder(drop='first', handle_unknown='error')` | 62 | `solver='lbfgs'`, `C=1.0`, `max_iter=1000`, `tol=1e-4`, `class_weight=None`, `random_state=42` |
| **HistGradientBoosting** (기존 참고 `EXP-2B`) | 원본 유지 (passthrough) | `OrdinalEncoder(handle_unknown='error')` + 네이티브 범주형 지정 | 27 | `max_iter=300`, `learning_rate=0.05`, `max_leaf_nodes=31`, `early_stopping=False`, `random_state=42` |
| **LightGBM** (`4.6.0`) | 원본 유지 (passthrough) | Train 기준 categories의 `pandas.Categorical` + 네이티브 범주 분할 | 27 | `n_estimators=500`, `learning_rate=0.05`, `num_leaves=31`, `random_state=42`, `n_jobs=-1`, `verbose=-1` (`EXP-2C` 완전 동일) |
| **CatBoost** (`1.2.10`) | 원본 유지 (passthrough) | `astype(str)` 변환 후 `cat_features` 전달 (고유 Ordered Target Statistics·자동 범주 조합 유지) | 27 | `iterations=500`, `learning_rate=0.05`, `depth=6`, `loss_function='Logloss'`, `eval_metric='AUC'`, `use_best_model=False`, `random_seed=42`, `thread_count=-1` (내부 자동 설정: `grow_policy='SymmetricTree'`, `one_hot_max_size=2`, `max_ctr_complexity=4`, `l2_leaf_reg=3`, `random_strength=1`, `border_count=254`, `boosting_type='Plain'`) |
| **Random Forest** (`sklearn 1.8.0`) | 원본 유지 (`float32`) | `OneHotEncoder(drop=None, handle_unknown='ignore', sparse_output=False)` (트리 분할 대칭성을 위해 전체 범주 더미 유지) | 69 | `n_estimators=200`, `max_depth=16`, `min_samples_leaf=10`, `max_features='sqrt'`, `bootstrap=True`, `oob_score=True`, `n_jobs=-1`, `random_state=42` |

> **설정 공정성 참고**:
> - `LightGBM(num_leaves=31)`은 비대칭 leaf-wise 트리(최대 31리프)이며, `CatBoost(depth=6)`는 대칭(oblivious) 트리(최대 2⁶=64리프, 동일 레벨 공유 조건)입니다. 두 설정 모두 라이브러리 기본 구조의 대표 초기값이며 동일 리프 수로 인위적 억압을 하지 않았습니다.
> - `Random Forest`의 `max_depth=16, min_samples_leaf=10`은 `559,751행` 대용량 데이터와 `15.71 GB RAM` 환경에서 과도한 메모리 점유 및 극단적 암기를 피하기 위해 학습 전에 고정한 초기값이며, Validation 기반 튜닝 결과는 아닙니다. (기본값 `max_depth=None, min_samples_leaf=1` 대비 사전 제약이 있음을 명시합니다.)

---

## B. 전체 성능 비교

### B-1. Validation 및 Train 핵심 성능 표 (공식 지표: ROC-AUC)

| 모델 | Train ROC-AUC | **Val ROC-AUC** | Train-Val 격차 | vs LogReg (ΔAUC) | Val LogLoss | Val PR-AUC | Val Brier | 학습 시간 (s) | Val 예측 (s) | 모델 크기 (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (기존) | 0.831075 | **0.831354** | -0.000278 | +0.000000 | 0.355548 | 0.530941 | 0.111260 | 4.45 | 0.046 | 0.007 |
| HistGradientBoosting (참고) | 미기록 | **0.835123** | 미기록 | +0.003770 | 0.351666 | 0.538491 | 0.110068 | 40.02 | 미기록 | 미저장 |
| **LightGBM** | 0.850581 | **0.835142** | **+0.015439** | **+0.003789** | 0.351624 | 0.538688 | 0.110048 | 31.38 | 0.690 | 1.699 |
| **CatBoost** | 0.838374 | **0.835631** | **+0.002743** | **+0.004277** | **0.351107** | **0.540331** | **0.109884** | 180.26 | 0.057 | 0.572 |
| **Random Forest** | 0.892135 | **0.830785** | **+0.061350** | **-0.000569** | 0.356691 | 0.530616 | 0.111475 | 102.38 | 1.415 | 256.169 |

### B-2. 보조 분류 지표 (임계값 = 0.50, 공식 지표는 ROC-AUC)

| 모델 | Val Accuracy | Val Precision | Val Recall | Val F1 | Train Accuracy | Train F1 | Val 예측 ≥ 0.50 비율 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (기존) | 0.844867 | 0.636286 | 0.298912 | 0.406744 | 0.844702 | 0.406027 | 8.36% |
| HistGradientBoosting (참고) | 0.845996 | 0.633201 | 0.319436 | 0.424647 | 미기록 | 미기록 | 미기록 |
| LightGBM | 0.846268 | 0.633840 | 0.321846 | 0.426916 | 0.851191 | 0.445403 | 9.03% |
| CatBoost | 0.846539 | 0.641686 | 0.311242 | 0.419171 | 0.848479 | 0.427087 | 8.63% |
| Random Forest | 0.844088 | 0.660415 | 0.254569 | 0.367484 | 0.865821 | 0.464482 | 6.86% |

> `Random Forest`의 Recall(0.2546)·F1(0.3675)이 낮은 이유는 예측 확률이 중앙값/사전확률 쪽으로 수축되어(`std=0.1691`, `max=0.8846`, ≥0.50 비율 `6.86%`) 고정 임계값 0.50을 넘는 샘플 자체가 적기 때문입니다.

### B-3. Paired Stratified Bootstrap ROC-AUC 차이 검정 (`B=200`, `random_state=42`)

| 비교 쌍 (`A - B`) | 점 추정 차이 | Bootstrap 평균 | 95% 신뢰구간 | `P(A > B)` | 95% CI가 0 배제? |
| :--- | ---: | ---: | :---: | ---: | :---: |
| `lightgbm - baseline_logreg` | +0.003789 | +0.003714 | `[+0.002989, +0.004408]` | 1.000 | 예 |
| `catboost - baseline_logreg` | +0.004277 | +0.004228 | `[+0.003687, +0.004776]` | 1.000 | 예 |
| `baseline_logreg - random_forest` | +0.000569 | +0.000609 | `[-0.000131, +0.001347]` | 0.945 | **아니오** |
| **`catboost - lightgbm`** | **+0.000488** | **+0.000514** | **`[+0.000124, +0.000879]`** | **1.000** | **예** |
| `lightgbm - random_forest` | +0.004358 | +0.004322 | `[+0.003698, +0.005031]` | 1.000 | 예 |
| `catboost - random_forest` | +0.004846 | +0.004836 | `[+0.004344, +0.005347]` | 1.000 | 예 |

- 현재 단일 Holdout 분할 내 리샘플링 불확실성을 고려했을 때, `CatBoost > LightGBM > Logistic Regression ≈ Random Forest` 순서가 확인됩니다. 단, `CatBoost - LightGBM`의 `+0.000488` 차이는 리샘플링 기준으로는 일관되나 절대 크기는 작은 편이며, **단일 분할(seed=42) 결과**라는 한계가 있습니다.

### B-4. 학습 과정 관측 (ML Observability) 요약

| 모델 | 관찰 가능 항목 | 관찰 불가 항목 | 종료 조건 / 조기종료 | 곡선상 최고 Validation ROC-AUC 시점 |
| :--- | :--- | :--- | :--- | :--- |
| **LightGBM** | 매 반복(1~500) train/val AUC & binary_logloss, split/gain 중요도, 총 트리 수, warnings | 개별 샘플의 leaf-wise 분할 이력 전체 | `n_estimators=500` 도달 / 조기종료 미사용 | **step=331** (`Val AUC=0.835179`, `Train=0.845664`) → step 500에서 `-0.000037` 소폭 하락 |
| **CatBoost** | 주기별(25 step) train/val ROC-AUC & LogLoss(`staged_predict_proba`), PredictionValuesChange 중요도, 내부 자동 CTR 설정, 총 트리 수, warnings | `fit()` 도중 실시간 CTR 조합 생성 로그, 개별 조합의 target statistic 기여도 | `iterations=500` 도달 / `use_best_model=False`, 조기종료 미사용 | **step=500** (`Val AUC=0.835631`, `Train=0.838374`) — **500회에서도 완만히 상승 지속** |
| **Random Forest** | OOB Accuracy(`0.844116`)·OOB ROC-AUC(`0.830186`)·OOB LogLoss(`0.356859`), 트리 수 누적(10~200) 배깅 수렴 곡선, 트리 깊이(평균 16.0, 최대 16)·리프 수(평균 8,112.1), Gini 중요도, warnings | 부스팅과 같은 반복별 잔차 감소 로그, 순차적 early stopping 시점 | `n_estimators=200` 도달 (병렬 독립 트리 배깅) | **step=200** (`Val AUC=0.830785`, `Train=0.892135`) — 150→200 구간 `+0.000100`으로 거의 포화 |

- **LightGBM 과적합 추이** (`training_history.csv`):
  - step 100: Train `0.836699` / Val `0.833692` (gap `+0.003007`)
  - step 200: Train `0.841314` / Val `0.835106` (gap `+0.006208`)
  - step 331 (Val 최고): Train `0.845664` / Val `0.835179` (gap `+0.010485`, LogLoss 최저 `0.351580`)
  - step 500 (최종): Train `0.850581` / Val `0.835142` (gap **`+0.015439`**, LogLoss `0.351624`)
- **CatBoost 과적합 추이** (`training_history.csv`):
  - step 100: Train `0.833269` / Val `0.832771` (gap `+0.000498`)
  - step 300: Train `0.836471` / Val `0.835006` (gap `+0.001465`)
  - step 500 (최종): Train `0.838374` / Val `0.835631` (gap **`+0.002743`**, LogLoss `0.351107`)

---

## C. 모델별 강점 및 약점 (이론적 특성 vs 실제 관찰 구분)

### C-1. LightGBM

- **실제 관찰된 강점**:
  1. **비선형·상호작용 학습 효과**: 선형 Logistic Regression(`0.831354`) 대비 `+0.003789`, 2차 다항식 `Poly2`(`0.832712`, 기존 진단 `EXP-2A`) 대비 `+0.002431` 상승. `burnout_score` Q5(`>5.0`), `engagement_score` Q1(`<=5.5`), `perceived_ai_job_risk` 전 구간 등 주요 수치 구간에서 LogReg 및 RF를 일관되게 상회.
  2. **빠른 학습 속도 및 실용적 모델 크기**: `31.38초`(CatBoost 대비 약 5.7배 빠름, RF 대비 약 3.3배 빠름), 모델 크기 `1.70 MB`.
  3. **상위 변수 집중(gain 기준)**: `burnout_score` (`38.28%`), `engagement_score` (`36.88%`), `manager_support_score` (`4.04%`), `salary_hike_pct` (`3.67%`), `years_since_promotion` (`3.26%`). (주의: `05_feature_importance_comparison.png`에 표시된 **split 횟수 비율**에서는 `job_role`이 10.78%로 가장 높으나, 실제 분할 이득(gain) 기여는 `1.83%`입니다.)
- **실제 관찰된 약점**:
  1. **반복 후반부 과적합 진행**: step 331(`Val AUC=0.835179`, `gap=+0.010485`) 이후 step 500까지 `Train AUC`는 `+0.004917` 더 상승했으나 `Val AUC`는 `-0.000037` 정체/소폭 하락, 최종 gap **`+0.015439`** (CatBoost의 5.6배).
  2. **일부 희소 꼬리 구간 불안정성**: `engagement_score > P99`(`n=1,170`, **`n_pos=10`**, 저표본 플래그)에서 `0.743793`으로 LogReg(`0.768103`)·CatBoost(`0.814052`)보다 낮았으나, 양성 10건뿐이므로 통계적 신뢰도는 낮음. `manager_support_score P95~P99`(`n=6,770`, `n_pos=213`)에서도 `0.790941`로 LogReg(`0.799725`)·CatBoost(`0.805726`) 대비 소폭 열위.
- **이론적 약점 (이번 데이터에서 심각하게 발현되지 않음)**:
  - leaf-wise 깊은 비대칭 분할로 인한 고카디널리티 범주/희소 노이즈 민감성 및 학습 범위 밖 평탄(flat) 외삽 한계. 현재 `Train-Test` 분포 변화가 미미하고 범위 이탈 행이 3건(0.0010%)뿐이라 실제 대규모 성능 훼손 여부는 본 데이터에서 확인되지 않음.

### C-2. CatBoost

- **실제 관찰된 강점**:
  1. **최고 Validation ROC-AUC 및 최저 과적합 격차**: `Val AUC=0.835631`, `Train-Val gap=+0.002743` (LightGBM 대비 5.6배, RF 대비 22.4배 작음). `LogLoss`(`0.351107`), `PR-AUC`(`0.540331`), `Brier`(`0.109884`) 모두 최고.
  2. **500회 시점에도 완만한 상승 여력**: step 25→500 전 구간에서 `Val AUC`와 `Val LogLoss`가 단조 개선됨 (초기 `iterations=500` 제약으로 인해 추가 반복 시 추가 개선 가능성 존재 — 단, 본 실험에서는 튜닝하지 않음).
  3. **범주형·조합 및 꼬리 구간에서의 안정적 우위**:
     - `department` 8개 중 7개, `work_mode` 3개 모두(`Remote`: `+0.001250`, `Onsite`: `+0.000646`, `Hybrid`: `+0.000247`)에서 LightGBM 상회.
     - `department × work_mode`에서 특히 `Human Resources | Remote`(`n=947, n_pos=104`, `+0.006159`), `Operations | Remote`(`+0.003700`), `Research & Development | Onsite`(`+0.002965`) 등 소규모~중규모 조합에서 강점.
     - `job_role` 25개 중 `HR Business Partner`(`+0.002807`), `Product Researcher`(`+0.002796`), `Content Strategist`(`+0.002778`), `Growth Manager`(`+0.002060`)에서 우위. (반대로 `Financial Analyst`: `-0.001598`, `Research Scientist`: `-0.001394`, `Marketing Specialist`: `-0.001106`에서는 LightGBM이 우위.)
     - 수치형 꼬리 구간에서도 `burnout_score P01~P05`(`0.740778` vs LGB `0.726121`), `engagement_score < P01`(`0.692518` vs `0.685310`), `manager_support_score P95~P99`(`0.805726` vs `0.790941`)에서 우위.
  4. **가장 빠른 추론 속도와 최소 트리 모델 크기**: Val 예측 `0.057초`, 모델 크기 `0.57 MB` (대칭 트리 구조의 이점).
  5. **기존 선형 모델과의 예측 일관성**: `Logistic Regression`과 상관계수(`Pearson=0.9832, Spearman=0.9866`)가 세 모델 중 가장 높아 과도한 노이즈 추종 없이 비선형 잔차를 학습한 정황이 관찰됨.
- **실제 관찰된 약점**:
  1. **가장 긴 학습 시간**: `180.26초` (LightGBM `31.38초` 대비 약 5.7배). CPU 환경에서 Ordered Target Statistics 및 범주 조합 연산 비용이 큼.
  2. **합성 극단값 경계 프로브의 상대적 보수성**: `burnout_score=10.0`(타 변수 중앙값 고정 합성 입력)에서 CatBoost 예측은 `0.4161`로 LogReg(`0.6487`)·LightGBM(`0.6008`)보다 낮음 (실제 데이터에서 `burnout_score` 고구간 + 타 변수 중앙값 조합의 희소성 및 대칭 트리 구조 영향 가능).
- **미관측/희소 범주 관찰 및 이론적 약점**:
  - **단일 범주형 컬럼 7개** 모두 Test 내 미관측 범주 **0개** (단일 범주 기준 영향 미발생).
  - **범주 조합(`department × job_role`)**: 전체 Train(`699,689행`)에서 44개 조합이 존재하나 Test(`299,867행`)에는 Train에 없던 **6개 조합(각 1행, 총 6행 = 0.0020%)**이 관찰됨 (`Engineering | Accountant`, `Engineering | Sales Development Rep`, `Finance | Account Executive`, `Finance | Program Manager`, `Marketing | R&D Manager`, `Research & Development | Program Manager`). Validation 분할에서도 Train 분할에 없던 조합 3개(각 1행)가 존재했으나, 3건 모두 단일 클래스라 AUC 계산 불가(`NaN`).
  - 이론적으로 Ordered Target Statistics(`max_ctr_complexity=4` 자동 설정)가 강하게 동작하는 조합이 Test에서 미관측/급변할 경우 노이즈가 유입될 수 있으나, 현재 실제 Test의 단일 범주 미관측은 0건, 조합 미관측은 전체의 0.002%로 매우 작음.

### C-3. Random Forest

- **실제 관찰된 강점**:
  1. **배깅에 따른 안정적 수렴**: 트리 수 `10 → 25 → 50 → 100 → 150 → 200` 증가 시 `Val AUC`가 `0.8228 → 0.8279 → 0.8294 → 0.8303 → 0.8307 → 0.8308`로 단조 개선되었으며, `OOB AUC`(`0.830186`)가 `Val AUC`(`0.830785`)와 매우 근접하게 일치.
  2. **극단적 이상 예측 억제(이론적 배깅 특성)**: 예측 확률 범위가 `[0.00258, 0.88457]`로 보수적.
- **실제 관찰된 약점**:
  1. **심각한 과적합 격차**: `Train AUC=0.892135` vs `Val AUC=0.830785` → **격차 `+0.061350`** (`max_depth=16, min_samples_leaf=10` 제약을 걸었음에도 평균 리프 수 `8,112개`로 매우 복잡한 트리가 형성됨). `Val ROC-AUC`는 기존 선형 Logistic Regression(`0.831354`)보다도 `-0.000569` 낮음 (단, Paired Bootstrap 95% CI가 0을 포함하므로 통계적 열위 확정은 불가).
  2. **확률 보정 및 분리력 저하**: `Val LogLoss=0.356691`, `Val Brier=0.111475`로 4개 모델 중 최악. 실제 퇴사자 평균 예측(`0.3557`)과 잔류자 평균 예측(`0.1390`) 격차가 `0.2166`에 불과 (LGB `0.2493`, CB `0.2473`, LogReg `0.2430`). **특히 `max_features='sqrt'`(69개 중 8개) 설정으로 인해, OHE로 확장된 49개 범주형 더미와 비교해 핵심 수치형 변수(`burnout_score`, `engagement_score`)가 분할 후보에서 자주 탈락하여 신호가 희석·수축**되는 구조적 한계가 관찰됨.
  3. **매우 큰 모델 크기와 느린 예측**: 모델 크기 **`256.17 MB`** (CatBoost의 **448배**, LightGBM의 **151배**), Val 예측 `1.42초`(CatBoost 대비 25배).
  4. **수치형 양 끝단/합성 경계에서의 강한 축소**: `burnout_score=10.0`(타 변수 중앙값 고정 합성 프로브)에서 `0.2081`에 그쳐 LogReg(`0.6487`)·LightGBM(`0.6008`)·CatBoost(`0.4161`) 대비 극단 구간 민감도가 현저히 낮음.

### C-4. 외삽(Extrapolation) 한계 분석 — 실제 관찰 vs 이론적 구조 구분

#### 1) 실제 Test 데이터에서의 학습 범위 이탈 여부 점검

전체 `train.csv`(`699,689행`) 및 80% `X_train` 분할(`559,751행`)의 최솟값~최댓값을 기준으로 `test.csv`(`299,867행`)를 전수 검사한 결과, **수치형 20개 중 단 2개 변수에서 총 3행(0.0010%)만** 상한을 초과했습니다 (하한 미만 이탈은 0건).

| 변수명 | Train `[min, max]` | Test `[min, max]` | 하한 미만 건수 | 상한 초과 건수 | Test 비율 | 해당 Test ID (실제 값) |
| :--- | :---: | :---: | ---: | ---: | ---: | :--- |
| `overtime_hours_per_week` | `[0.0, 34.8]` | `[0.0, 34.9]` | 0 | **1건** | 0.0003% | `id=803508` (`34.9`) |
| `monthly_income` | `[1500.0, 21073.0]` | `[1500.0, 21609.0]` | 0 | **2건** | 0.0007% | `id=936927`, `id=953138` (`21609.0`) |
| 나머지 수치형 18개 | 동일 또는 내부 | Train 범위 내부 | 0 | **0건** | 0.0000% | 없음 |

> 해당 3행의 모델별 예측 확률 참고(정답 Label 없음, 우열 판정 불가):
> - `id=803508` (`ot=34.9, burn=7.1, eng=4.1`): LGB `0.9127` / CB `0.9161` / RF `0.8504`
> - `id=936927` (`inc=21609, burn=2.7, eng=8.0`): LGB `0.0054` / CB `0.0109` / RF `0.0433`
> - `id=953138` (`inc=21609, burn=4.4, eng=4.5`): LGB `0.5046` / CB `0.4634` / RF `0.3736`

#### 2) 구조적 외삽 한계 (세 트리 모델 공통 vs Logistic Regression)

- **합성 경계 프로브 결과** (`plots/07_extrapolation_boundary_probe.png`, `extrapolation_boundary_probe.csv`):
  - `burnout_score`를 `10.0`(Train max) → `12.7`(+30% span)로 외삽하면:
    - **Logistic Regression**: `0.6487 → 0.8597` (로그오즈 선형 외삽 지속)
    - **LightGBM**: `0.6008 → 0.6008` (**완전 평탄**)
    - **CatBoost**: `0.4161 → 0.4161` (**완전 평탄**)
    - **Random Forest**: `0.2081 → 0.2081` (**완전 평탄**)
  - `engagement_score`, `monthly_income`, `years_since_promotion` 모두 동일한 평탄 포화 현상 확인.
- **핵심 결론**: 외삽 불가(평탄 출력)는 **Random Forest만의 단점이 아니라 LightGBM, CatBoost를 포함한 모든 결정 트리 기반 모델에 동일하게 적용되는 이론적·구조적 한계**입니다. 단, 이번 데이터셋의 실제 Test에서는 학습 범위 이탈 행이 전체의 **`0.0010%`(3건 / 299,867건)**뿐이므로, **현재 데이터에서는 외삽 한계가 실질적 Test ROC-AUC 차이를 유발하는 핵심 요인이라는 근거가 없습니다.**

---

## D. Train-Test 분포 차이 분석

내부 분할의 우연한 변동 폭을 기준으로 삼기 위해, `Train(699,689) vs Test(299,867)` 차이를 **`X_train(80%) vs X_val(20%)` 노이즈 기준선**과 함께 비교했습니다 (`plots/06_train_test_shift_summary.png`).

### D-1. 수치형 변수 (20개) 분포 차이

- **최대 PSI**: `0.000084` (`manager_support_score`) — 참고 기준선(Train vs Val 최대 `0.000128`)보다 작으며, 통상적인 분포 변화 경계치(`0.10`)의 **1,000분의 1 이하** 수준.
- **최대 |SMD|**: `0.003662` (표준편차의 0.37% 수준).
- **최대 KS 통계량**: `0.002669` (`years_at_company`) — Train vs Val 기준선 최대(`0.002802`)와 사실상 동일.

| PSI 상위 5개 변수 | Train 평균 | Test 평균 | SMD | KS (Train-Test) | KS (Train-Val 기준) | PSI (Train-Test) | PSI (Train-Val 기준) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `manager_support_score` | 6.7099 | 6.7113 | +0.0008 | 0.00149 | 0.00241 | 0.000084 | 0.000105 |
| `engagement_score` | 6.5865 | 6.5849 | -0.0013 | 0.00104 | 0.00222 | 0.000075 | 0.000069 |
| `years_at_company` | 6.7615 | 6.7687 | +0.0023 | 0.00267 | 0.00140 | 0.000071 | 0.000035 |
| `commute_minutes` | 31.5159 | 31.5268 | +0.0006 | 0.00186 | 0.00163 | 0.000063 | 0.000069 |
| `training_hours` | 22.6029 | 22.5728 | -0.0032 | 0.00241 | 0.00221 | 0.000062 | 0.000079 |

### D-2. 범주형 변수 (7개) 및 조합 분포 차이

- **단일 범주형 7개**: 모두 Test 내 미관측 범주 **0건**, 누락 범주 **0건**.
  - 최대 TVD: `0.004099` (`job_role`, Train vs Val 기준선 `0.005212`보다 작음).
  - 최대 PSI: `0.000153` (`job_role`, Train vs Val 기준선 `0.000182`보다 작음).
  - 최대 개별 범주 비율 차이: `0.139%p` (`gender`).
- **주요 2원 범주 조합**:
  - `department × work_mode`: 미관측 0건, TVD `0.003880` (기준선 `0.004926`).
  - `job_role × work_mode`: 미관측 0건, TVD `0.007246` (기준선 `0.009108`).
  - `department × job_role`: TVD `0.004125` (기준선 `0.005237`), Train 미관측 조합 **6개(각 1행, 총 6행 = 0.0020%)**.

### D-3. 수치형 변수 간 상관관계(`Pearson r`) 변화

- 190개 전체 수치형 변수 쌍 기준:
  - 최대 `|Δr|`: **`0.005558`** (`total_working_years ~ num_prior_companies`: `0.2552 → 0.2608`) vs Train-Val 기준선 최대 `0.008072`.
  - 평균 `|Δr|`: **`0.001590`** vs Train-Val 기준선 평균 `0.002216`.
  - Frobenius 노름 차이: `0.0388` vs Train-Val 기준선 `0.0558`.

### D-4. Validation vs Test 예측 확률 분포 및 모델 간 일치도

- 모든 모델에서 Validation과 Test 예측 평균·표준편차·분위수가 거의 동일하게 재현됩니다 (`plots/10_inter_model_diff_and_val_test_probs.png`).
  - LightGBM: Val 평균 `0.17752` (`std=0.19158`) / Test 평균 `0.17794` (`std=0.19196`)
  - CatBoost: Val 평균 `0.17754` (`std=0.18965`) / Test 평균 `0.17796` (`std=0.19006`)
  - Random Forest: Val 평균 `0.17759` (`std=0.16907`) / Test 평균 `0.17798` (`std=0.16940`)
  - Logistic Regression: Val 평균 `0.17765` (`std=0.18998`) / Test 평균 `0.17808` (`std=0.19044`)
- 모델 간 순위 상관(Spearman) 역시 Val과 Test에서 소수 셋째 자리까지 일치:
  - `LightGBM vs CatBoost`: Val `0.9923` / Test `0.9923` (평균 절대 차이 `0.0147`, 0.50 임계값 불일치 `1.35%`)
  - `LightGBM vs Random Forest`: Val `0.9762` / Test `0.9763` (평균 절대 차이 `0.0296`)
  - `CatBoost vs Random Forest`: Val `0.9850` / Test `0.9851` (평균 절대 차이 `0.0251`)
  - 가장 불일치가 큰 하위 그룹은 3개 쌍 공통으로 `work_mode=Onsite`(이탈률 `24.14%`로 높은 구간) 및 소규모 직무(`Product Researcher`, `HR Business Partner`)였습니다.

---

## E. 일반화 안정성 분석

### E-1. 내부 검증 결과가 Test에서도 유지될 것으로 기대할 수 있는 근거

1. **공변량(입력 Feature) 분포가 사실상 i.i.d. 수준**: 수치형 20개 PSI(최대 `0.000084`), KS, SMD, 범주형 7개 TVD(최대 `0.0041`), 수치형 쌍 상관계수 변화(평균 `0.0016`) 모두 내부 80:20 분할 노이즈 기준선 이하이거나 유사한 크기입니다.
2. **외삽 및 미관측 범주 노출이 극히 적음**: 학습 범위 이탈 행은 3건(`0.0010%`), 단일 범주 미관측은 0건, 2원 조합(`department × job_role`) 미관측은 6건(`0.0020%`).
3. **Train-Val 과적합 격차와 모델 안정성**:
   - `CatBoost`는 `gap=+0.002743`으로 가장 작고 `step=500`까지 단조 개선되어, 비선형 모델 중 가장 보수적이고 안정적인 일반화 곡선을 보입니다.
   - `LightGBM`도 `step=331` 이후 평탄화되지만 `gap=+0.015439`로 CatBoost보다 과적합 폭이 큽니다. (실제 사용 시 반복 횟수 또는 정규화 조정 여지가 존재함을 시사.)
   - `Random Forest`는 `gap=+0.061350`으로 가장 크며 `Val AUC`도 가장 낮습니다.

### E-2. 확인할 수 없는 사항 (명시적 한계)

1. **Test 정답 Label 부재**: Test ROC-AUC는 계산할 수 없으며, 공변량 분포가 유사하다고 해서 **조건부 분포 `P(attrition | X)`의 변화(Concept Drift)가 없다는 사실은 입증할 수 없습니다.**
2. **단일 Holdout 분할 한계**: 이번 비교는 `random_state=42` 단일 80:20 분할 결과입니다. `CatBoost - LightGBM`의 `+0.000488` 우위가 다른 분할(예: K-Fold CV)에서도 동일하게 유지되는지는 아직 검증하지 않았습니다.
3. **Kaggle 리더보드 점수 미확정**: Public/Private 리더보드 순위 및 성능 격차는 실제 제출·평가 전까지 확정할 수 없습니다.
4. **전체 Train 재학습 시의 변화**: 실제 제출 시 전체 `699,689행`으로 재학습하면 트리 수·규제·범주 통계량이 소폭 달라질 수 있으며, 본 보고서의 수치는 80% 학습 기준입니다.

---

## F. 종합 비교

| 평가 항목 | Logistic Regression (기존) | LightGBM | CatBoost | Random Forest |
| :--- | :--- | :--- | :--- | :--- |
| **내부 검증 ROC-AUC** | 0.831354 | 0.835142 (`+0.003789`) | **0.835631** (`+0.004277`) | 0.830785 (`-0.000569`) |
| **확률 품질 (LogLoss / Brier)** | 0.355548 / 0.111260 | 0.351624 / 0.110048 | **0.351107 / 0.109884** | 0.356691 / 0.111475 |
| **과적합 정도 (Train-Val AUC gap)** | **-0.000278** (없음) | +0.015439 (중간, step 331 이후 정체) | **+0.002743** (낮음, step 500 상승 중) | +0.061350 (높음) |
| **Train-Test 분포 변화 취약성** | 낮음 (단, 선형 외삽 과신 위험) | 중간 (평탄 외삽, 미관측 시 결측 처리) | 중간 (평탄 외삽, CTR 조합 변화 가능) | 중간~높음 (평탄 외삽, 경계 구간 확률 수축) |
| **범주형 변수 처리 능력** | 기준 범주 대비 선형 오프셋 | 네이티브 범주 분할 (양호) | **Ordered Target Statistics + 자동 조합** (본 데이터에서 가장 유리) | OHE 확장 시 `sqrt` 샘플링 희석 발생 |
| **수치형 비선형 관계 학습** | 불가 (단조 선형) | **우수** (비대칭 분할) | **우수** (대칭 분할, 꼬리 구간 안정) | 제한적 (확률 수축 및 과적합 동시 발생) |
| **학습 시간** | **4.45초** | 31.38초 | 180.26초 | 102.38초 |
| **Val 예측 시간 / 모델 크기** | **0.046초 / 0.007 MB** | 0.690초 / 1.70 MB | **0.057초 / 0.57 MB** | 1.415초 / 256.17 MB |
| **재현성 및 관측 가능성** | 높음 (계수·수렴 완전 관측) | 높음 (EXP-2C 완전 재현, 매 반복 로그) | 높음 (주기별 로그, 단 CPU 시간 큼) | 높음 (OOB 관측, 단 메모리 부담 큼) |

---

## G. 최종 판단을 위한 요약

현재까지 확보된 **단일 80:20 Holdout + Train-Test 분포 분석 근거**를 종합하면 다음과 같습니다.

1. **CatBoost**는 현재 초기 설정 기준 **가장 높은 Val ROC-AUC(`0.835631`)**, **최저 LogLoss(`0.351107`)**, **가장 작은 과적합 격차(`+0.002743`)**, **가장 빠른 추론(`0.057초`) 및 최소 모델 크기(`0.57 MB`)**를 기록했으며, `step=500`에서도 검증 성능이 아직 상승 중이었습니다. 범주형·조합 구간과 수치형 꼬리 구간에서도 전반적으로 가장 고른 성능을 보였습니다. **유일한 명확한 단점은 학습 시간(`180.26초`)**입니다.
2. **LightGBM**은 `CatBoost` 대비 ROC-AUC가 `-0.000488` 낮지만 **학습 시간이 약 5.7배 빠르고(`31.38초`)** 기존 `EXP-2C`와 `0.000000` 오차로 재현되었습니다. 다만 `step=331` 이후 과적합 격차가 `+0.015439`까지 벌어졌으므로, 추후 사용 시 반복 횟수/정규화 조정 여지가 있습니다. 또한 `LightGBM`과 `CatBoost`의 예측 순위 상관이 `0.9923`으로 매우 높으면서도 `Financial Analyst`·`Research Scientist` 등 일부 직무에서는 서로 강점이 엇갈렸습니다.
3. **Random Forest**는 현재 초기 설정(`max_depth=16, min_samples_leaf=10, max_features='sqrt', OHE`)에서 **가장 큰 과적합(`+0.061350`)**, **가장 낮은 Val ROC-AUC(`0.830785`, LogReg보다 소폭 낮음)**, **가장 큰 모델 크기(`256.17 MB`)**, **뚜렷한 확률 수축**을 보여 현재 조건에서는 두 GBDT 모델보다 불리합니다.
4. **일반화 관점**: 실제 Test는 Train과 공변량 분포가 사실상 동일한 수준(`PSI ≤ 0.000084`, 외삽 행 `0.0010%`, 단일 범주 미관측 `0건`)이어서 내부 검증에서 확인된 모델 특성 차이가 극단적으로 뒤집힐 만한 **분포상 징후는 관찰되지 않았습니다.** 다만 **Test 정답 Label 부재 및 단일 Holdout 한계** 때문에 최종 리더보드 성능은 단정할 수 없습니다.

> **최종 모델 선정은 자동으로 수행하지 않았습니다.**
> 기존 Baseline 및 제출 파이프라인 파일은 모두 그대로 보존되어 있습니다. 위 근거를 검토하신 뒤 다음 단계(예: K-Fold CV로 `CatBoost` vs `LightGBM` 우위 재검증, 특정 모델 선택, 앙상블 검토 등)를 결정해 주시면 진행하겠습니다.

---

## 생성 산출물 목록

- `comparison_table.csv` / `comparison_summary.json` / `comparison_history.jsonl`
- `lightgbm/` (`experiment_record.json`, `training_history.csv`, `feature_importance.csv`, `validation_predictions.csv`, `test_predictions.csv`, `model.joblib`, `model.txt`)
- `catboost/` (`experiment_record.json`, `training_history.csv`, `feature_importance.csv`, `validation_predictions.csv`, `test_predictions.csv`, `model.cbm`)
- `random_forest/` (`experiment_record.json`, `training_history.csv`, `feature_importance.csv`, `feature_importance_encoded.csv`, `validation_predictions.csv`, `test_predictions.csv`, `model.joblib`)
- `train_test_distribution/` (`numeric_distribution_shift.csv`, `categorical_distribution_shift.csv`, `categorical_summary.csv`, `categorical_combo_shift.csv`, `correlation_shift_pairs.csv`, `distribution_shift_summary.json`, `extrapolation_boundary_probe.csv`, `val_vs_test_prediction_dist.csv`, `inter_model_agreement.json`)
- `subgroup_analysis/` (`numeric_bin_performance.csv`, `categorical_group_performance.csv`, `categorical_combo_performance.csv`, `disagreement_by_group.csv`, `paired_bootstrap_auc_diff.json`)
- `plots/` (한글 시각화 10종: `01`~`10`)
