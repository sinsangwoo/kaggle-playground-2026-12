# Feature Discovery & Submission Pipeline — 통합 보고서

- 작성일: 2026-12-20 (일)
- 대상: Kaggle Playground Series 2026-12 (Predicting Employee Attrition, 지표 ROC-AUC)
- 범위: Mission A(도메인 기반 후보) · Mission B(통계 기반 후보) · A/B 통합 · Mission C(제출 파이프라인)
- 이 보고서의 모든 숫자는 실제 실행 산출물(CSV·JSON·로그)에서 옮겼습니다. 추정은 "추정"이라고 표시했습니다.

## 0. 작업 시작 시 발견한 상태와 조치 (중요)

이번 세션을 시작할 때(2026-12-20 20:39경) 세 Mission 폴더가 이미 있었습니다. 지시문은 새로 구현하는 것처럼 읽혔지만, 기존 결과를 먼저 확인한다는 원칙에 따라 상태를 점검했습니다.

| Mission | 발견 상태 | 조치 |
|---|---|---|
| A | 보고서·CSV 2개·시각화 5개·`run_summary.json` 완비 (20:32 생성) | 다시 실행하지 않음. 산출물 구조만 점검 |
| B | 1~3단계 CSV만 있음. 상호작용·중복 CSV, 시각화, 보고서 없음 (스크립트가 4단계 도중 멈춘 것으로 추정) | 부분 산출물을 `_partial_outputs_backup_20261220_2028/`에 백업한 뒤 `run_mission_b.py`를 수정 없이 재실행 (12분 10초, 오류 없음). 재실행된 1~3단계 CSV 9개는 백업본과 숫자가 모두 같음(최대 차이 0.0) |
| C | 실행 결과 2건(`runs/`)은 있으나 **`run_submission_pipeline.py`, `submission_config.py`가 0바이트** (수정 시각 20:38:10) | 남은 `.pyc` 상수 목록과 `run_metadata.json`으로 코드를 재구성. 재구성본의 예측이 이전 실행과 **완전히 같음**을 확인 (LR·LightGBM 모두 최대 절대 차이 0.0, 상관 1.0) |

- 0바이트가 된 원인은 확인하지 못했습니다(UNKNOWN). 이 세션이 시작되기 약 1분 전의 일입니다. 세션 시작 시 세션 목록에서 확인된 다른 Claude 세션은 이 프로젝트와 무관한 세션 하나(대기 상태)뿐이었습니다.
- 기존 Baseline·Diagnostic 실험 파일(`experiments/`, `train_baseline.py`, `run_diagnostic_experiments.py`, `observability.py`, `baseline_config.py`)은 건드리지 않았습니다.

---

## Part 1. Mission A 결과 — 도메인 지식 기반

산출물: `mission_a_domain_discovery/` (`mission_a_report.md`, `domain_hypotheses.csv`, `feature_candidates.csv`, `plots/01~05`, `run_mission_a.py`)

### 탐색한 도메인 가설 (10개)

| ID | 주제 | 파생 후보 |
|---|---|---|
| H01 | 직장 이동 경험 / 경력 안정성 | F01~F04 |
| H02 | 승진 정체 | F05, F06 |
| H03 | 직급·부서 대비 상대 보상 | F07~F10 |
| H04 | 업무 부담·번아웃·워라밸·몰입도 | F11~F13 |
| H05 | AI 대체 위험 인식과 직무·도구 활용 | F14, F15 |
| H06 | 통근·출장·근무형태 물리적 부담 | F16, F17 |
| H07 | 성과-보상 괴리 | F18, F19 |
| H08 | 상사 지원의 완충 효과 | F20, F21 |
| H09 | 경력 대비 연령·직급 속도 | F22, F23 |
| H10 | 교육 투자·장기 인센티브 결합 | F24 |

각 가설은 `domain_hypotheses.csv`에서 **사회적 상식 기반 가설 / 실제 데이터에서 확인된 관계 / 아직 검증되지 않은 추론** 세 칸으로 나뉘어 있습니다.

### 발견한 후보와 근거 (24개 중 요점)

- 단변량 구분력이 최고 구성 변수보다 커진 후보(채택 근거가 아니라 관찰값):
  - `F11 burnout_minus_engagement` AUC 0.8126 (최고 구성 변수 대비 AUC 강도 +0.0341), 단 `burnout_score`와 Spearman 0.884로 중복 가능성 높음
  - `F12 strain_balance_index` AUC 0.8042 (+0.0257), 중복 가능성 매우 높음(0.945)
  - `F20 burnout_to_support_ratio` AUC 0.7994 (+0.0210)
  - `F21 overtime_unbuffered` AUC 0.7282 (+0.0146)
  - `F04 avg_years_per_company` AUC 0.4607 (강도 +0.0138)
- 나머지 다수 후보(F01, F02, F07~F09, F22~F24 등)는 단변량 AUC 강도가 0.02 미만이고 구성 변수보다 약했습니다.
- 그룹 통계 기반 후보(F07, F08, F09, F15, F18, F19)는 Target을 쓰지 않았지만, 실제 학습에 쓸 때는 **Train fold에서 fit → Valid/Test에 transform** 해야 합니다.

### 미확인 사항

1. **`overview.txt.txt`, `Dataset-Description.txt.txt`가 프로젝트 폴더에 없습니다.** 모든 컬럼 의미는 이름 기준 해석입니다.
2. `num_prior_companies == 0`인 99,111명 중 97.53%가 `total_working_years - years_at_company > 0`입니다. "현 직장 제외 이전 직장 수"라는 정의가 맞는지 확인할 수 없어, F03·F04는 정의에 따라 의미가 달라집니다.
3. 논리적으로 맞지 않는 행: `years_at_company > total_working_years` 2,065행, `years_since_promotion > years_at_company` 876행, 원격근무인데 통근시간 > 0 125,003행. 합성 데이터 노이즈인지 정의 차이인지 미확인입니다.

---

## Part 2. Mission B 결과 — 통계적 방법 기반

산출물: `mission_b_statistical_discovery/` (`mission_b_report.md`, `feature_relationships.csv`, `interaction_candidates.csv`, `redundancy_analysis.csv`, `nonlinear_analysis.csv` 외 CSV 8개, `plots/01~05`, `run_mission_b.py`, `write_mission_b_report.py`)

### 수행한 통계 분석

| 분석 | 방법 | 규모 |
|---|---|---|
| 개별 Feature ↔ Target | Cohen's d·ROC-AUC·MI(수치형), 카이제곱·Cramér's V·5-fold CV AUC(범주형) | 27개 |
| Feature ↔ Feature | Pearson/Spearman, Cramér's V, 상관비 η | 351쌍 |
| 비선형 | 선형 vs 이차 vs 구간 로지스틱 비교 | 수치형 20개 |
| 상호작용 | 가법 모형 대비 상호작용 모형의 우도비 G, ΔAUC, 이차항 통제 후 G | 351쌍 전수, 전체 699,689행 |
| 정보 중복 | VIF, R², 고상관 쌍의 잔차 AUC | 수치형 20개 |
| 다중검정 | Benjamini-Hochberg FDR | 전 검정 |

### 발견한 변수 관계

- 단변량 구분력: `engagement_score`(AUC 강도 0.7785), `burnout_score`(0.7784), `manager_support_score`(0.7136), `work_life_balance_score`(0.6812), `overtime_hours_per_week`(0.6643) 순입니다. `gender`·`marital_status`·`education_level`·`uses_ai_tools_at_work`는 0.5007~0.5024로 단독 구분력이 사실상 없습니다.
- 비선형: 단변량 기준으로 '약한 비단조/굴곡'으로 분류된 변수는 `years_since_promotion` 하나뿐이며 효과도 ΔAUC +0.0025로 작습니다. 나머지 19개는 선형 근사로 분류됐습니다.

### 상호작용 후보

- 351쌍 중 가능성 '높음' 1쌍, '중간' 42쌍, '낮음' 308쌍입니다.
- '높음' 1쌍: `department × uses_ai_tools_at_work` (CC_018, ΔAUC +0.00154, G=35.4, df=7).
- **가장 큰 in-sample ΔAUC도 0.00154입니다.** 상호작용 하나가 성능을 크게 바꿀 근거는 약합니다.
- 지시문 예시 조합의 판정:
  - `burnout_score × engagement_score`: 낮음(이차 비선형 혼동 의심). 통제 전 G=673.6 → 이차항 통제 후 42.8, ΔAUC −0.00015
  - `overtime_hours_per_week × work_life_balance_score`: 중간. 이차항 통제 후 G=324.2, ΔAUC +0.00039
  - `job_level × monthly_income`: 낮음(이차 비선형 혼동 의심). 통제 후 G=0.7

### 중복 정보

- 강한 상관: `years_at_company`~`total_working_years` r=0.817, `age`~`total_working_years` 0.767, `job_level`~`monthly_income` 0.761, `job_level`~`years_at_company` 0.718.
- 최대 VIF는 `total_working_years` 5.52, 상관행렬 조건수 37.56입니다. 경력·연령·직급·소득 묶음을 조합한 파생 Feature는 원본 정보를 반복할 가능성이 큽니다.
- `department`와 `job_role`의 Cramér's V는 0.99994로, 직무가 사실상 부서를 결정합니다.

### 통계적 한계

1. N≈70만이라 극소 효과도 q값이 작게 나옵니다. q값을 성능 개선 근거로 쓰지 않았습니다.
2. 상호작용·비선형 ΔAUC는 in-sample 값입니다. 일부 '중간' 후보는 우도는 좋아졌지만 in-sample AUC는 오히려 내려갔습니다(예: NN_101 ΔAUC −0.00017).
3. 상호작용은 로지스틱의 곱셈 항·범주별 기울기 형태로만 쟀습니다. 트리 모델이 잡는 임계형 상호작용은 다 드러나지 않습니다.
4. 수치형 MI는 층화 표본 100,000행(seed=42)으로 계산했습니다.

---

## Part 3. A/B 통합

산출물: `ab_integration/` (`build_ab_integration.py`, `ab_integrated_candidates.csv`, `ab_integration_summary.json`)

**통합 규칙** (두 Mission이 모두 끝난 뒤 실행했고, 각 Mission의 분석 중에는 서로의 산출물을 읽지 않았습니다):
- B 후보는 B가 스스로 붙인 라벨로 골랐습니다: 상호작용 가능성 '높음'·'중간' 43쌍 + 비선형 분류 1개. 통합 단계에서 새 임계값을 만들지 않았습니다.
- B의 변수 쌍이 A 후보의 사용 컬럼에 모두 들어 있으면 "A+B(공통)"로 묶었습니다. **이것은 같은 변수 조합을 가리켰다는 뜻이지, 같은 수식이나 같은 효과를 확인했다는 뜻이 아닙니다.**
- 순위는 매기지 않았습니다. 정렬은 출처 → ID 순서입니다.

| 출처 | 개수 |
|---|---:|
| A+B(공통) | 10 |
| A만 | 14 |
| B만 | 36 |
| 합계 | 60 |

### 양쪽에서 공통으로 가리킨 후보 (10)

| 통합 ID | A 후보 | B 근거 | 한계 |
|---|---|---|---|
| I01, I02 | F01 `prior_years`, F02 `tenure_share` | NN_086 `years_at_company×total_working_years` 중간, ΔAUC +0.00057, G=149.1 | 두 원본 r=0.817로 중복 큼. A 단변량 AUC 강도는 원본보다 약함 |
| I03, I04 | F03 `job_change_rate`, F04 `avg_years_per_company` | NN_101 `total_working_years×num_prior_companies` 중간, G=49.3, ΔAUC −0.00017 | `num_prior_companies` 정의 미확인. in-sample AUC는 하락 |
| I05 | F06 `promo_gap_per_level` | NN_025 `job_level×years_since_promotion` 중간, ΔAUC +0.00042 | A 평가: `years_since_promotion`과 Spearman 0.901 |
| I06 | F09 `income_z_dept_level` | NC_018 `monthly_income×department` 중간, ΔAUC +0.00038 | B는 부서 기준만 봤고 A는 부서×직급 그룹 기준 |
| I07 | F12 `strain_balance_index` | NN_181 `engagement_score×work_life_balance_score` 중간, G=389.2, ΔAUC −0.00014 | B 쌍은 A 수식의 일부(3개 변수 중 2개)만 해당 |
| I08 | F15 `ai_risk_z_within_role` | NC_138 `perceived_ai_job_risk×job_role` 중간, ΔAUC +0.00051, G=201.4 | A 평가: 원본과 Spearman 0.914 |
| I09 | F21 `overtime_unbuffered` | NN_148 `overtime×manager_support` 중간, G=40.2, ΔAUC −0.00012 | A 평가: 원본과 Spearman 0.918 |
| I10 | F23 `implied_career_start_age` | NN_006 `age×total_working_years` 중간, ΔAUC +0.00051 | 두 원본 r=0.767, A 평가: `age`와 Spearman 0.828 |

### A에서만 발견한 후보 (14)

F05, F07, F08, F10, F11, F13, F14, F16, F17, F18, F19, F20, F22, F24.
- 특히 단변량 구분력이 가장 컸던 **F11 `burnout_minus_engagement`, F20 `burnout_to_support_ratio`는 B의 상호작용 후보와 겹치지 않았습니다.** 해당 쌍(`burnout×engagement`)은 B에서 '곱셈형 상호작용 약함'으로 나왔습니다. 그래서 F11의 구분력은 **차이(가법 결합)에서 오는 것으로 보이며(INFERENCE)**, 가법 결합은 선형 모형이 원본 두 변수로 이미 표현할 수 있으므로 모델에 넣었을 때 추가 정보가 있는지는 CV로 확인해야 합니다.

### B에서만 발견한 후보 (36)

- 범주형×범주형 2쌍: `department × uses_ai_tools_at_work`(유일한 '높음'), `job_role × uses_ai_tools_at_work`
- 수치형×범주형 13쌍: 수치형 변수의 효과가 `job_role`·`department`·`work_mode`·`uses_ai_tools_at_work`에 따라 기울기가 다른 경우 (예: `overtime_hours_per_week × job_role`, `work_life_balance_score × work_mode`)
- 수치형×수치형 20쌍: `overtime × work_life_balance`, `engagement × performance_rating`, `salary_hike × performance_rating` 등
- 비선형: `years_since_promotion` 구간 변환 1개
- A는 AI 위험 인식을 `job_role` 안에서 표준화(F15)했지만, `uses_ai_tools_at_work`와 부서·직무의 결합은 B만 찾았습니다.

전체 근거·한계·추가 검증 필요 여부는 `ab_integration/ab_integrated_candidates.csv`의 행마다 A·B 근거 칸에 따로 보존돼 있습니다.

---

## Part 4. Submission Pipeline (Mission C)

### 구현된 파일

| 파일 | 역할 |
|---|---|
| `mission_c_submission_pipeline/submission_config.py` | 경로·정책·모델 레지스트리(`logreg_baseline`, `lightgbm_diagnostic`). 모델 비종속 구조 |
| `mission_c_submission_pipeline/run_submission_pipeline.py` | 로드 → 입력 점검 → Train 전체 fit → Test 예측 → 저장 → 디스크 재로딩 검증 → 기록 |
| `mission_c_submission_pipeline/submission_history.jsonl` | 실행 이력 (추가 기록만, 덮어쓰기 없음) |
| `mission_c_submission_pipeline/runs/<run_id>/` | 실행마다 새 폴더: `submission.csv`, `run_metadata.json`, `verification_report.md` |

### 실행 방법

```bash
cd mission_c_submission_pipeline
python run_submission_pipeline.py --list-models
python run_submission_pipeline.py                              # 기본: logreg_baseline
python run_submission_pipeline.py --model lightgbm_diagnostic
python run_submission_pipeline.py --unknown-policy ignore       # 미관측 범주를 명시적으로 허용할 때만
python run_submission_pipeline.py --compare-with runs/<이전 run>/submission.csv
```

### 주요 처리 방식

- 전처리 fit은 Train 전체에서만 합니다. LR: `StandardScaler` + `OneHotEncoder(drop='first')`. LightGBM: Train에서 정한 범주 목록으로 고정한 `pandas.Categorical`.
- 미관측 범주 정책 기본값은 `error`입니다. Test에 Train에 없는 범주가 있으면 실행을 멈추고 목록을 기록합니다. `ignore`로 바꾸면 OHE는 전부 0, Categorical은 결측으로 처리하고 영향 행 수를 기록합니다.
- 제출 파일의 ID 순서는 Sample Submission을 따르고, ID와 예측의 대응은 Test의 ID로 고정합니다.
- 검증은 메모리의 표가 아니라 **디스크에 쓴 CSV를 다시 읽어서** 15개 항목을 확인합니다. 하나라도 실패하면 상태를 `failed_verification`으로 기록하고 파일명을 `submission_FAILED_VERIFICATION.csv`로 바꿉니다.
- Kaggle 자동 제출·업로드는 하지 않습니다.

### 사용한 모델과 생성된 submission.csv

| run_id | 모델 | 검증 | 예측 min / mean / max | 소요 | 이전 실행 대비 |
|---|---|---|---|---|---|
| `sub_20261220_204449_logreg_baseline_c8c532` | Logistic Regression | 15/15 PASS | 0.00082668 / 0.17804933 / 0.99037828 | 23.0초 | 최대 차이 0.0 |
| `sub_20261220_204741_lightgbm_diagnostic_d2db68` | LightGBM (EXP-2C 설정) | 15/15 PASS | 0.00110034 / 0.17799839 / 0.95334572 | 44.3초 | 최대 차이 0.0 |

- 경로: `mission_c_submission_pipeline/runs/<run_id>/submission.csv` (299,867행 × 2열, `id,attrition`)
- 데이터 점검: Train 699,689×29, Test 299,867×28, Train/Test ID 중첩 0, Test와 Sample의 ID 순서 완전 일치, 결측 0, 미관측 범주 0행.
- 중간 실행 `sub_20261220_204528_lightgbm_diagnostic_45263d`도 PASS입니다. 이 실행 뒤 이중 방어선을 추가하고 다시 돌린 것이 위 표의 LightGBM 실행입니다.
- 실패 경로 시험(표본 데이터, 임시 폴더): 미관측 범주 10행 주입 시 두 모델 모두 `error` 정책에서 중단되고 `ignore` 정책에서 유한한 확률을 냅니다. 결측·범위 밖·0/1 이진값·ID 중복·순서 뒤바뀜·컬럼명 오류 파일은 모두 FAIL로 판정됐고 정상 파일만 PASS였습니다.

### 남은 문제

1. 두 모델 모두 Holdout 참고치는 **단일 80:20 분할** 결과입니다(LR 0.831354, LightGBM 0.835142). 이 파이프라인은 모델 선택(Validation)을 하지 않습니다. 최종 모델은 CV 등 추가 검증 후 사용자가 정해야 합니다.
2. Feature 후보는 파이프라인에 넣지 않았습니다(`selected_feature_cols=None`, 원본 27개). 후보를 쓰려면 Train fold 기준 fit 구조를 추가해야 합니다.
3. 재구성 코드는 이전 실행과 예측이 같음을 확인했지만, 원래 소스와 글자 단위로 같은지는 확인할 수 없습니다.

---

## Part 5. 전체 작업 요약

### 실제 완료된 작업
- Mission A: 기존 산출물 점검(재실행 없음). 가설 10개·후보 24개.
- Mission B: 중단된 스크립트 재실행 완료, `mission_b_report.md` 작성(작성기 `write_mission_b_report.py` 별도 추가). 상호작용 351쌍·중복·비선형·시각화 5개.
- A/B 통합: 60개 통합 후보(A+B 10, A만 14, B만 36), 출처·근거 보존.
- Mission C: 코드 재구성, LR·LightGBM 제출 파일 생성, 15개 검증 통과, 이전 실행과 예측 동일성 확인, 실패 경로 시험.

### 실패한 작업
- 없음.

### 미완성 작업
- Feature 후보의 실제 성능 검증(CV)은 지시 범위 밖이라 하지 않았습니다.
- 프로젝트 폴더가 git 저장소가 아니어서, 0바이트가 되기 전의 원래 소스를 되돌릴 방법이 없습니다.

### 발견된 오류·이상
1. Mission C 소스 2개가 0바이트(원인 UNKNOWN). 재구성으로 해결.
2. Mission B 첫 실행이 상호작용 단계 이전에 멈춤(원인 UNKNOWN, 로그 없음). 재실행으로 해결.
3. 데이터 정합성 이상: 근속 > 총경력 2,065행, 승진 경과 > 근속 876행, 이전 직장 0인데 다른 경력 연수 > 0 96,667행.
4. 작업 중 제가 Mission B 보고서 초안에 `overtime × work_life_balance`가 상위에 없다고 잘못 썼다가, 수치를 대조해 '중간' 후보로 고쳤습니다. 최종 보고서는 고친 값입니다.

### 사용자 결정이 필요한 사항
1. **데이터 정의 문서**: `overview.txt.txt`, `Dataset-Description.txt.txt`를 프로젝트에 넣어 주시면 `num_prior_companies` 정의와 정합성 이상의 해석을 확정할 수 있습니다.
2. **최종 모델 선택 방식**: 단일 Holdout 대신 Stratified K-fold CV로 LR·LightGBM(필요하면 HistGB)을 비교할지 정해 주셔야 합니다.
3. **후보 검증 범위**: 60개 통합 후보 중 어떤 묶음을 CV로 검증할지(예: A+B 10개 우선, 또는 A의 F11·F20처럼 단변량 신호가 큰 후보 우선) 정해 주셔야 합니다.
4. **미관측 범주 정책**: 현재 Test에는 미관측 범주가 없어 `error`로 문제없지만, 앞으로 다른 데이터에 쓸 때 기본값을 유지할지 정해 주셔야 합니다.
5. **Kaggle 제출**: 생성된 두 파일 중 어느 것을 제출할지, 제출 자체를 할지는 사용자가 결정합니다(자동 제출하지 않음).
