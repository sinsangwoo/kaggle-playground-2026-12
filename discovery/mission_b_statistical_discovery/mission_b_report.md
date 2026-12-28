# Mission B — 통계적 방법 기반 Feature 후보 발굴 보고서

> **원칙과 범위**
> - `train.csv`(699,689행)만 사용했습니다. `test.csv`·`sample_submission.csv`·Mission A 산출물은 읽지 않았습니다.
> - 퇴사(Yes) 124,487명 / 잔류(No) 575,202명, 퇴사율 17.7918%.
> - `id`는 Feature 후보에서 제외하고 누수 점검에만 사용했습니다.
> - 다중검정 보정: Benjamini-Hochberg FDR (q-value, plus log10-space BH to avoid underflow).
> - 표본이 약 70만 행이라 아주 작은 효과도 p값이 0에 가깝게 나옵니다. 그래서 **유의성(q값)보다 효과 크기(AUC 변화량, Cohen's d, Cramér's V)를 먼저 보고**, 유의하다는 사실을 성능 개선의 근거로 쓰지 않습니다.
> - 상관·연관은 인과관계가 아닙니다. 이 단계는 후보 발굴이며, 후보의 채택과 우선순위 확정은 하지 않습니다.
> - 상호작용·비선형 분석의 AUC 변화량은 **학습 데이터 안에서 잰 값(in-sample)**입니다. 실제 예측 성능 개선 여부는 교차검증(CV)으로 따로 확인해야 합니다.
> - 이 보고서는 `write_mission_b_report.py`가 기존 산출물 숫자만 옮겨 작성했습니다.

---

## 1. 수행한 분석과 사용한 통계량

| 분석 | 통계량 | 무엇을 측정하는가 |
|---|---|---|
| ① 개별 Feature ↔ Target (수치형) | Cohen's d, Welch t, ROC-AUC, Pearson/Spearman, 상호정보량(MI) | 퇴사자·잔류자 평균 차이의 크기(d), 그 값 하나만으로 두 집단을 얼마나 잘 가르는지(AUC), 단조·비선형 관련성(MI) |
| ① 개별 Feature ↔ Target (범주형) | 카이제곱, Cramér's V, 범주별 퇴사율 차, 5-fold CV AUC | 범주에 따라 퇴사율이 얼마나 달라지는지. CV AUC는 범주별 퇴사율을 fold 밖에서 계산해 과대평가를 막은 값 |
| ② 수치형 ↔ 수치형 | Pearson r, Spearman ρ | 직선 관계(r)와 순위 기준 단조 관계(ρ)의 세기 |
| ② 범주형 ↔ 범주형 | Cramér's V (카이제곱 기반) | 두 범주 변수가 서로 얼마나 연관되는지 (0=무관, 1=완전 결정) |
| ② 수치형 ↔ 범주형 | 상관비 η (ANOVA 기반) | 범주에 따라 수치형 평균이 얼마나 갈리는지 |
| ③ 비선형 | 구간별 퇴사율, 선형 vs 이차 vs 구간 로지스틱 모형 비교(LLR G, ΔAUC) | 선형 항 하나로 설명되지 않는 굴곡·임계 패턴이 있는지 |
| ④ 상호작용 (351쌍 전수) | 가법 모형 대비 상호작용 모형의 우도비 G, ΔAUC, 이차항 통제 후 G | 한 변수의 효과가 다른 변수 값에 따라 달라지는지. 이차항 통제는 '각자의 곡률'을 상호작용으로 착각하는 경우를 걸러냄 |
| ⑤ 정보 중복 | VIF, 다른 19개 수치형으로 설명되는 R², 고상관 쌍의 잔차 AUC | 한 변수가 다른 변수들로 이미 설명되는지, 겹치는 부분을 빼고도 Target 정보가 남는지 |

- `id` 누수 점검: {"n_unique": 699689, "min_id": 0, "max_id": 699688, "pearson_r": -0.000774113725276038, "pearson_p": 0.5172921817212552, "spearman_rho": -0.0007741137252760406, "spearman_p": 0.517292181721267, "roc_auc": 0.4994156850518314, "decile_rate_min": 0.17516579007546307, "decile_rate_max": 0.1802512541268276, "decile_rate_range": 0.0050854640513645355, "decile_rates": [0.178965, 0.179051, 0.17795, 0.178265, 0.176564, 0.175166, 0.180251, 0.17675, 0.17815, 0.178065]}

## 2. 개별 Feature와 Target의 관계 (27개)

> AUC 강도 = max(AUC, 1−AUC). 0.5면 그 변수 하나로는 구분력이 없다는 뜻입니다.

| Feature | 유형 | AUC 강도 | 효과 크기 | MI(nats) | 강도 라벨 | FDR q | 방향/범주별 퇴사율 |
|---|---|---|---|---|---|---|---|
| engagement_score | numeric | 0.7785 | d=-1.071 | - | 큼(\|d\|≥0.80) | 0.00e+00 | 음(-) (값↑ → 퇴사율↓) |
| burnout_score | numeric | 0.7784 | d=1.065 | - | 큼(\|d\|≥0.80) | 0.00e+00 | 양(+) (값↑ → 퇴사율↑) |
| manager_support_score | numeric | 0.7136 | d=-0.794 | - | 중간(\|d\|≥0.50) | 0.00e+00 | 음(-) (값↑ → 퇴사율↓) |
| work_life_balance_score | numeric | 0.6812 | d=-0.676 | - | 중간(\|d\|≥0.50) | 0.00e+00 | 음(-) (값↑ → 퇴사율↓) |
| overtime_hours_per_week | numeric | 0.6643 | d=0.648 | - | 중간(\|d\|≥0.50) | 0.00e+00 | 양(+) (값↑ → 퇴사율↑) |
| performance_rating | numeric | 0.6245 | d=-0.505 | 0.01807 | 중간(\|d\|≥0.50) | 0.00e+00 | 음(-) (값↑ → 퇴사율↓) |
| salary_hike_pct | numeric | 0.6227 | d=-0.448 | - | 작음(\|d\|≥0.20) | 0.00e+00 | 음(-) (값↑ → 퇴사율↓) |
| years_since_promotion | numeric | 0.5859 | d=0.321 | - | 작음(\|d\|≥0.20) | 0.00e+00 | 양(+) (값↑ → 퇴사율↑) |
| perceived_ai_job_risk | numeric | 0.5785 | d=0.278 | - | 작음(\|d\|≥0.20) | 0.00e+00 | 양(+) (값↑ → 퇴사율↑) |
| work_mode | categorical | 0.5781 | V=0.114 | 0.00662 | 약함(V≥0.05) | 0.00e+00 | 퇴사율 0.113(Remote)~0.238(Onsite) |
| commute_minutes | numeric | 0.5729 | d=0.268 | - | 작음(\|d\|≥0.20) | 0.00e+00 | 양(+) (값↑ → 퇴사율↑) |
| last_review_score | numeric | 0.5650 | d=-0.235 | - | 작음(\|d\|≥0.20) | 0.00e+00 | 음(-) (값↑ → 퇴사율↓) |
| monthly_income | numeric | 0.5407 | d=-0.141 | - | 매우 작음(\|d\|≥0.05) | 0.00e+00 | 음(-) (값↑ → 퇴사율↓) |
| job_level | numeric | 0.5384 | d=-0.138 | 0.00141 | 매우 작음(\|d\|≥0.05) | 0.00e+00 | 음(-) (값↑ → 퇴사율↓) |
| years_at_company | numeric | 0.5341 | d=-0.110 | - | 매우 작음(\|d\|≥0.05) | 4.52e-274 | 음(-) (값↑ → 퇴사율↓) |
| total_working_years | numeric | 0.5255 | d=-0.082 | - | 매우 작음(\|d\|≥0.05) | 3.87e-152 | 음(-) (값↑ → 퇴사율↓) |
| age | numeric | 0.5249 | d=-0.087 | 0.00077 | 매우 작음(\|d\|≥0.05) | 1.12e-174 | 음(-) (값↑ → 퇴사율↓) |
| num_prior_companies | numeric | 0.5243 | d=0.090 | 0.00063 | 매우 작음(\|d\|≥0.05) | 6.43e-175 | 양(+) (값↑ → 퇴사율↑) |
| job_role | categorical | 0.5160 | V=0.024 | 0.00029 | 매우 약함(V≥0.01) | 1.04e-70 | 퇴사율 0.158(Engineering Manager)~0.192(Account Executive) |
| training_hours | numeric | 0.5128 | d=0.044 | 0.00027 | 무시할 수준(\|d\|<0.05) | 6.79e-46 | 양(+) (값↑ → 퇴사율↑) |
| stock_option_level | numeric | 0.5107 | d=-0.038 | 0.00012 | 무시할 수준(\|d\|<0.05) | 1.33e-33 | 음(-) (값↑ → 퇴사율↓) |
| department | categorical | 0.5076 | V=0.012 | 0.00007 | 매우 약함(V≥0.01) | 1.57e-17 | 퇴사율 0.173(Engineering)~0.186(Sales) |
| business_travel_days_per_year | numeric | 0.5069 | d=0.027 | 0.00009 | 무시할 수준(\|d\|<0.05) | 4.32e-18 | 양(+) (값↑ → 퇴사율↑) |
| marital_status | categorical | 0.5024 | V=0.006 | 0.00002 | 거의 없음(V<0.01) | 4.08e-06 | 퇴사율 0.176(Married)~0.185(Divorced) |
| education_level | categorical | 0.5021 | V=0.004 | 0.00001 | 거의 없음(V<0.01) | 2.96e-03 | 퇴사율 0.175(PhD)~0.181(High School) |
| gender | categorical | 0.5017 | V=0.006 | 0.00002 | 거의 없음(V<0.01) | 2.54e-05 | 퇴사율 0.149(Prefer not to say)~0.180(Non-binary) |
| uses_ai_tools_at_work | bool_as_categorical | 0.5007 | V=0.002 | 0.00000 | 거의 없음(V<0.01) | 7.81e-02 | 퇴사율 0.177(True)~0.179(False) |

**해석**: 구분력은 `engagement_score`·`burnout_score`(AUC 강도 약 0.78)가 가장 크고, 그다음이 `manager_support_score`·`work_life_balance_score`·`overtime_hours_per_week`입니다. 인구통계 범주(`gender`·`marital_status`·`education_level`)와 `uses_ai_tools_at_work`는 단독 구분력이 0.50~0.503으로 사실상 없습니다. 이 순서는 기존 Diagnostic의 Permutation Importance 상위 목록과 대체로 같은 방향입니다(같은 데이터이므로 독립적 확인은 아닙니다).

## 3. Feature와 Feature 사이의 관계

### 3.1 수치형 ↔ 수치형 상위 12쌍 (|주 지표| 기준)

| feature_1 | feature_2 | metric_primary_name | metric_primary_value | metric_secondary_name | metric_secondary_value | strength_label |
|---|---|---|---|---|---|---|
| years_at_company | total_working_years | pearson_r | 0.8167 | spearman_rho | 0.7866 | 강함(\|val\|≥0.50) |
| age | total_working_years | pearson_r | 0.7669 | spearman_rho | 0.7582 | 강함(\|val\|≥0.50) |
| job_level | monthly_income | pearson_r | 0.7613 | spearman_rho | 0.7644 | 강함(\|val\|≥0.50) |
| job_level | years_at_company | pearson_r | 0.7179 | spearman_rho | 0.7209 | 강함(\|val\|≥0.50) |
| age | job_level | pearson_r | 0.6623 | spearman_rho | 0.6452 | 강함(\|val\|≥0.50) |
| manager_support_score | engagement_score | pearson_r | 0.6594 | spearman_rho | 0.6493 | 강함(\|val\|≥0.50) |
| job_level | total_working_years | pearson_r | 0.655 | spearman_rho | 0.6556 | 강함(\|val\|≥0.50) |
| age | years_at_company | pearson_r | 0.6418 | spearman_rho | 0.6114 | 강함(\|val\|≥0.50) |
| overtime_hours_per_week | work_life_balance_score | pearson_r | -0.6242 | spearman_rho | -0.5828 | 강함(\|val\|≥0.50) |
| monthly_income | years_at_company | pearson_r | 0.6139 | spearman_rho | 0.6224 | 강함(\|val\|≥0.50) |
| burnout_score | work_life_balance_score | pearson_r | -0.5904 | spearman_rho | -0.5635 | 강함(\|val\|≥0.50) |
| burnout_score | engagement_score | pearson_r | -0.5834 | spearman_rho | -0.566 | 강함(\|val\|≥0.50) |

### 3.2 범주형 ↔ 범주형 Cramér's V 상위 6쌍

| feature_1 | feature_2 | cramers_v |
|---|---|---|
| department | job_role | 0.9999 |
| job_role | uses_ai_tools_at_work | 0.2806 |
| department | uses_ai_tools_at_work | 0.2788 |
| education_level | job_role | 0.0381 |
| education_level | department | 0.0335 |
| job_role | work_mode | 0.0308 |

- `department`와 `job_role`은 직무가 부서 안에 묶여 있는 구조라 연관이 매우 큽니다(상호작용 분석에서도 한쪽이 다른 쪽을 상당 부분 결정함).

### 3.3 수치형 ↔ 범주형 상관비 η 상위 8쌍

| feature_1 | feature_2 | metric_primary_name | metric_primary_value | strength_label |
|---|---|---|---|---|
| business_travel_days_per_year | job_role | eta | 0.9382 | 강함(η≥0.50) |
| business_travel_days_per_year | department | eta | 0.9381 | 강함(η≥0.50) |
| commute_minutes | work_mode | eta | 0.8144 | 강함(η≥0.50) |
| monthly_income | job_role | eta | 0.4457 | 중간(η≥0.30) |
| job_level | job_role | eta | 0.4156 | 중간(η≥0.30) |
| perceived_ai_job_risk | job_role | eta | 0.3869 | 중간(η≥0.30) |
| perceived_ai_job_risk | department | eta | 0.3824 | 중간(η≥0.30) |
| years_at_company | job_role | eta | 0.2959 | 약함(η≥0.10) |

## 4. 비선형 관계

> 선형 로지스틱 대비 구간(bin) 모형·이차 모형의 in-sample AUC 변화량입니다. 음수는 구간화가 오히려 정보를 잃었다는 뜻입니다.

| feature | pattern_class | pearson_r | spearman_rho | delta_auc_quad | delta_auc_bin | g_bin_vs_lin | fdr_q_bin_vs_lin | bin_rate_min | bin_rate_max |
|---|---|---|---|---|---|---|---|---|---|
| years_since_promotion | 약한 비단조/굴곡(Mild Non-monotonic) | 0.12193 | 0.11391 | 0.0 | 0.00246 | 865.3997 | 0.0 | 0.12576 | 0.28872 |
| years_at_company | 선형 근사(Linear/Near-linear) | -0.04187 | -0.0452 | 0.00033 | 0.00084 | 312.64762 | 0.0 | 0.14827 | 0.20643 |
| business_travel_days_per_year | 거의 무관계(Flat/Weak) | 0.0105 | 0.00923 | 0.0 | 0.00069 | 15.01076 | 0.0652 | 0.17398 | 0.18674 |
| training_hours | 선형 근사(Linear/Near-linear) | 0.01701 | 0.01703 | 0.0 | 0.00056 | 32.93066 | 0.00014 | 0.16597 | 0.19088 |
| perceived_ai_job_risk | 선형 근사(Linear/Near-linear) | 0.10576 | 0.10397 | 0.0 | 0.00055 | 348.01281 | 0.0 | 0.10039 | 0.24603 |
| age | 선형 근사(Linear/Near-linear) | -0.03329 | -0.03296 | 0.0 | 0.00048 | 70.7864 | 0.0 | 0.1493 | 0.19709 |
| total_working_years | 선형 근사(Linear/Near-linear) | -0.03143 | -0.03379 | 0.0 | 0.0004 | 165.55332 | 0.0 | 0.15847 | 0.1963 |
| stock_option_level | 선형 근사(Linear/Near-linear) | -0.0144 | -0.01514 | 0.0 | 0.00016 | 19.5836 | 0.00014 | 0.16853 | 0.18459 |
| num_prior_companies | 선형 근사(Linear/Near-linear) | 0.03433 | 0.03345 | 0.0 | 4e-05 | 68.93368 | 0.0 | 0.14286 | 0.27778 |
| performance_rating | 선형 근사(Linear/Near-linear) | -0.18956 | -0.19 | 0.0 | 0.0 | 86.58326 | 0.0 | 0.05555 | 0.4106 |
| job_level | 선형 근사(Linear/Near-linear) | -0.05279 | -0.05295 | 0.0 | 0.0 | 10.00184 | 0.0371 | 0.14198 | 0.21401 |
| monthly_income | 선형 근사(Linear/Near-linear) | -0.05378 | -0.05394 | -0.0 | -0.00044 | 0.0 | 1.0 | 0.14165 | 0.21146 |
| commute_minutes | 선형 근사(Linear/Near-linear) | 0.10202 | 0.0966 | 0.0 | -0.00045 | 0.0 | 1.0 | 0.11055 | 0.23269 |
| last_review_score | 선형 근사(Linear/Near-linear) | -0.08937 | -0.08623 | 0.0 | -0.00078 | 0.0 | 1.0 | 0.12365 | 0.24865 |
| salary_hike_pct | 선형 근사(Linear/Near-linear) | -0.16877 | -0.16262 | 0.0 | -0.00206 | 0.0 | 1.0 | 0.09571 | 0.32763 |
| overtime_hours_per_week | 선형 근사(Linear/Near-linear) | 0.24053 | 0.21769 | -0.0 | -0.00304 | 0.0 | 1.0 | 0.06762 | 0.38188 |
| burnout_score | 선형 근사(Linear/Near-linear) | 0.37729 | 0.36894 | 0.0 | -0.00325 | 0.0 | 1.0 | 0.01729 | 0.51786 |
| work_life_balance_score | 선형 근사(Linear/Near-linear) | -0.25016 | -0.24019 | 0.0 | -0.00327 | 0.0 | 1.0 | 0.04865 | 0.37578 |
| manager_support_score | 선형 근사(Linear/Near-linear) | -0.29046 | -0.28304 | 0.0 | -0.00344 | 0.0 | 1.0 | 0.03814 | 0.42481 |
| engagement_score | 선형 근사(Linear/Near-linear) | -0.37897 | -0.36908 | 0.0 | -0.00364 | 0.0 | 1.0 | 0.01576 | 0.52212 |

**해석**: 선형 항으로 거의 다 설명되지 않는 패턴은 `years_since_promotion` 하나만 '약한 비단조/굴곡'으로 분류됐고, 그 효과도 ΔAUC 약 0.0025로 작습니다. 나머지는 선형 근사로 충분하다는 결과입니다. 단, 이것은 단변량 로지스틱 기준이며 다른 변수와 함께 넣었을 때의 비선형성은 측정하지 않았습니다.

## 5. 변수 간 상호작용 후보 (351쌍 전수 탐색)

- 수치형×수치형 190쌍, 수치형×범주형 140쌍, 범주형×범주형 21쌍을 전체 699,689행으로 평가했습니다.
- 분류 라벨은 `run_mission_b.py`가 FDR q값·G·ΔAUC·이차항 통제 결과로 정한 것입니다.

| 상호작용 가능성 | 쌍 수 |
|---|---|
| 낮음(비유의) | 230 |
| 낮음(효과 극소) | 58 |
| 중간(이차항 통제 후 유의 유지, 효과 소폭) | 26 |
| 낮음(이차 비선형 혼동 의심) | 20 |
| 중간(범주별 기울기 차이 존재, 효과 소폭) | 15 |
| 높음(비선형 셀 효과 뚜렷) | 1 |
| 중간(효과 소폭) | 1 |

### 5.1 가능성 '높음'·'중간' 후보 43개

| candidate_id | interaction_type | feature_1 | feature_2 | delta_auc | llr_g_stat | df | fdr_q_global | quad_ctrl_g_stat | quad_ctrl_delta_auc | interaction_possibility |
|---|---|---|---|---|---|---|---|---|---|---|
| CC_018 | cat_x_cat | department | uses_ai_tools_at_work | +0.00154 | 35.44 | 7 | 4.50e-05 | - | - | 높음(비선형 셀 효과 뚜렷) |
| CC_020 | cat_x_cat | job_role | uses_ai_tools_at_work | +0.00094 | 47.87 | 24 | 9.58e-03 | - | - | 중간(효과 소폭) |
| NC_084 | num_x_cat | business_travel_days_per_year | uses_ai_tools_at_work | +0.00090 | 15.09 | 1 | 4.45e-04 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NN_057 | num_x_num | stock_option_level | total_working_years | +0.00068 | 38.93 | 1 | 3.28e-09 | 32.21 | +0.00061 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_042 | num_x_num | monthly_income | years_since_promotion | +0.00065 | 57.5 | 1 | 3.40e-13 | 79.89 | +0.00043 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_086 | num_x_num | years_at_company | total_working_years | +0.00057 | 149.1 | 1 | 4.56e-33 | 57.95 | +0.00057 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_007 | num_x_num | age | years_since_promotion | +0.00052 | 48.47 | 1 | 3.01e-11 | 60.47 | +0.00034 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NC_019 | num_x_cat | monthly_income | job_role | +0.00052 | 91.48 | 24 | 5.75e-09 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NN_006 | num_x_num | age | total_working_years | +0.00051 | 98.92 | 1 | 3.30e-22 | 14.46 | +0.00022 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NC_138 | num_x_cat | perceived_ai_job_risk | job_role | +0.00051 | 201.44 | 24 | 8.04e-29 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NC_137 | num_x_cat | perceived_ai_job_risk | department | +0.00047 | 163.14 | 7 | 1.07e-30 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NN_025 | num_x_num | job_level | years_since_promotion | +0.00042 | 35.6 | 1 | 1.67e-08 | 63.13 | +0.00046 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NC_054 | num_x_cat | years_since_promotion | job_role | +0.00039 | 61.32 | 24 | 1.89e-04 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NC_018 | num_x_cat | monthly_income | department | +0.00038 | 66.74 | 7 | 5.75e-11 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NN_003 | num_x_num | age | stock_option_level | +0.00032 | 25.25 | 1 | 2.71e-06 | 19.18 | +0.00037 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NC_075 | num_x_cat | overtime_hours_per_week | job_role | +0.00031 | 225.97 | 24 | 1.59e-33 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NN_182 | num_x_num | engagement_score | performance_rating | +0.00031 | 607.21 | 1 | 3.17e-132 | 373.78 | +0.00039 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_083 | num_x_num | salary_hike_pct | performance_rating | +0.00029 | 98.69 | 1 | 3.57e-22 | 115.52 | +0.00011 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_162 | num_x_num | business_travel_days_per_year | perceived_ai_job_risk | +0.00029 | 87.5 | 1 | 8.98e-20 | 108.28 | +0.00028 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NC_074 | num_x_cat | overtime_hours_per_week | department | +0.00027 | 197.58 | 7 | 8.19e-38 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NC_012 | num_x_cat | job_level | job_role | +0.00021 | 44.47 | 24 | 2.19e-02 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NN_001 | num_x_num | age | job_level | +0.00019 | 7.38 | 1 | 2.16e-02 | 12.51 | +0.00060 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NC_033 | num_x_cat | salary_hike_pct | job_role | +0.00017 | 91.9 | 24 | 4.99e-09 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NN_151 | num_x_num | overtime_hours_per_week | work_life_balance_score | +0.00015 | 1182.91 | 1 | 5.55e-257 | 324.22 | +0.00039 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_079 | num_x_num | salary_hike_pct | manager_support_score | +0.00011 | 138.41 | 1 | 9.46e-31 | 143.57 | +0.00019 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_081 | num_x_num | salary_hike_pct | engagement_score | +0.00009 | 207.51 | 1 | 1.29e-45 | 210.02 | +0.00021 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_173 | num_x_num | manager_support_score | performance_rating | +0.00008 | 540.06 | 1 | 1.07e-117 | 370.42 | +0.00040 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NC_117 | num_x_cat | work_life_balance_score | job_role | +0.00008 | 95.8 | 24 | 1.21e-09 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NC_116 | num_x_cat | work_life_balance_score | department | +0.00003 | 67.66 | 7 | 3.84e-11 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NC_104 | num_x_cat | burnout_score | work_mode | +0.00003 | 100.3 | 2 | 1.94e-21 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NN_183 | num_x_num | engagement_score | last_review_score | +0.00002 | 109.58 | 1 | 1.64e-24 | 71.46 | +0.00007 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_142 | num_x_num | commute_minutes | work_life_balance_score | +0.00001 | 216.59 | 1 | 1.47e-47 | 78.1 | +0.00010 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_174 | num_x_num | manager_support_score | last_review_score | -0.00002 | 92.53 | 1 | 7.51e-21 | 72.05 | +0.00009 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NC_118 | num_x_cat | work_life_balance_score | work_mode | -0.00002 | 160.25 | 2 | 2.94e-34 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NN_150 | num_x_num | overtime_hours_per_week | engagement_score | -0.00011 | 378.18 | 1 | 1.21e-82 | 159.71 | +0.00012 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_148 | num_x_num | overtime_hours_per_week | manager_support_score | -0.00012 | 40.2 | 1 | 1.75e-09 | 98.53 | +0.00006 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_181 | num_x_num | engagement_score | work_life_balance_score | -0.00014 | 389.21 | 1 | 5.38e-85 | 150.62 | +0.00013 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NC_076 | num_x_cat | overtime_hours_per_week | work_mode | -0.00014 | 116.71 | 2 | 6.36e-25 | - | - | 중간(범주별 기울기 차이 존재, 효과 소폭) |
| NN_172 | num_x_num | manager_support_score | work_life_balance_score | -0.00015 | 91.75 | 1 | 1.08e-20 | 95.26 | +0.00007 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_101 | num_x_num | total_working_years | num_prior_companies | -0.00017 | 49.33 | 1 | 2.00e-11 | 144.02 | +0.00073 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_152 | num_x_num | overtime_hours_per_week | performance_rating | -0.00020 | 162.54 | 1 | 6.14e-36 | 95.56 | +0.00004 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_185 | num_x_num | work_life_balance_score | performance_rating | -0.00022 | 168.09 | 1 | 3.99e-37 | 102.13 | +0.00007 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_136 | num_x_num | commute_minutes | overtime_hours_per_week | -0.00037 | 252.54 | 1 | 2.32e-55 | 172.95 | +0.00012 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |

**해석**:
- 가장 큰 in-sample ΔAUC도 0.00154입니다. 상호작용을 넣어도 AUC가 0.002 미만으로만 오른다는 뜻이라, 개별 상호작용 하나가 성능을 크게 바꿀 근거는 약합니다.
- 지시문 예시 조합 `burnout_score × engagement_score`: `NN_176` ΔAUC=-0.00015, G=673.6, 이차항 통제 후 G=42.8·ΔAUC=+0.00005 → **낮음(이차 비선형 혼동 의심)** (351쌍 중 ΔAUC 순위 342위)
- 지시문 예시 조합 `overtime_hours_per_week × work_life_balance_score`: `NN_151` ΔAUC=+0.00015, G=1182.9, 이차항 통제 후 G=324.2·ΔAUC=+0.00039 → **중간(이차항 통제 후 유의 유지, 효과 소폭)** (351쌍 중 ΔAUC 순위 49위)
- 지시문 예시 조합 `job_level × monthly_income`: `NN_020` ΔAUC=-0.00001, G=10.7, 이차항 통제 후 G=0.7·ΔAUC=-0.00000 → **낮음(이차 비선형 혼동 의심)** (351쌍 중 ΔAUC 순위 257위)
- 위 결과에서 '이차 비선형 혼동 의심'은 통제 전 G가 컸던 이유가 두 변수 각각의 곡률이었고, 이를 통제하면 상호작용 효과가 거의 남지 않는다는 뜻입니다. 이는 **곱셈형 상호작용**이 약하다는 관찰일 뿐이며, 합·차 같은 가법 결합의 유용성과는 별개입니다(선형 모형은 가법 결합을 이미 표현합니다).
- 범주형×범주형 상위 쌍 중 '낮음(비유의)'으로 분류된 쌍(예: `education_level × job_role`)은 ΔAUC가 커 보여도 자유도(df)가 커서 우연히 생길 수 있는 수준으로 판정된 것입니다.

### 5.2 이차항 통제 전후 비교 (수치형×수치형, G 상위 8쌍)

> 통제 전 G가 크다가 통제 후 급감하면, 상호작용이 아니라 각 변수의 곡률이 섞여 보였던 것으로 해석합니다.

| candidate_id | feature_1 | feature_2 | llr_g_stat | quad_ctrl_g_stat | delta_auc | quad_ctrl_delta_auc | pair_association_value | interaction_possibility |
|---|---|---|---|---|---|---|---|---|
| NN_177 | burnout_score | work_life_balance_score | 1260.62045 | 60.41578 | 0.0 | 3e-05 | -0.59035 | 낮음(이차 비선형 혼동 의심) |
| NN_151 | overtime_hours_per_week | work_life_balance_score | 1182.90573 | 324.22353 | 0.00015 | 0.00039 | -0.62422 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_149 | overtime_hours_per_week | burnout_score | 1046.35044 | 53.98229 | -5e-05 | 2e-05 | 0.55349 | 낮음(이차 비선형 혼동 의심) |
| NN_176 | burnout_score | engagement_score | 673.58598 | 42.77873 | -0.00015 | 5e-05 | -0.58342 | 낮음(이차 비선형 혼동 의심) |
| NN_182 | engagement_score | performance_rating | 607.2111 | 373.77726 | 0.00031 | 0.00039 | 0.40306 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_173 | manager_support_score | performance_rating | 540.05873 | 370.41855 | 8e-05 | 0.0004 | 0.27335 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |
| NN_171 | manager_support_score | engagement_score | 517.07101 | 39.13521 | -1e-05 | 4e-05 | 0.65936 | 낮음(이차 비선형 혼동 의심) |
| NN_181 | engagement_score | work_life_balance_score | 389.2147 | 150.61756 | -0.00014 | 0.00013 | 0.31843 | 중간(이차항 통제 후 유의 유지, 효과 소폭) |

## 6. 정보 중복

- 다중공선성 요약: `{"correlation_matrix_condition_number": 37.56141659200687, "max_vif": 5.51735908213909, "max_vif_feature": "total_working_years", "n_vif_ge_5": 1, "n_vif_ge_10": 0, "n_high_corr_pairs_ge_030": 26}`

### 6.1 수치형 Feature별 VIF와 R² (다른 19개로 설명되는 비율)

| feature_1 | vif | ols_r2 | top_predictors_std_beta | target_auc_strength_f1 | target_auc_strength_residual | redundancy_flag |
|---|---|---|---|---|---|---|
| total_working_years | 5.5174 | 0.8188 | years_at_company(+0.551); age(+0.420); num_prior_companies(+0.224) | 0.5255 | 0.5067 | 주의(VIF≥5) |
| years_at_company | 4.0654 | 0.754 | total_working_years(+0.748); job_level(+0.285); num_prior_companies(-0.156) | 0.5341 | 0.5059 | 다소 높음(VIF≥2.5) |
| job_level | 3.6753 | 0.7279 | monthly_income(+0.455); years_at_company(+0.315); age(+0.224) | 0.5384 | 0.5163 | 다소 높음(VIF≥2.5) |
| age | 2.9704 | 0.6633 | total_working_years(+0.780); job_level(+0.278); years_at_company(-0.212) | 0.5249 | 0.5085 | 다소 높음(VIF≥2.5) |
| monthly_income | 2.6531 | 0.6231 | job_level(+0.630); perceived_ai_job_risk(-0.154); years_at_company(+0.068) | 0.5407 | 0.5132 | 다소 높음(VIF≥2.5) |
| engagement_score | 2.5181 | 0.6029 | manager_support_score(+0.477); burnout_score(-0.343); performance_rating(+0.145) | 0.7785 | 0.5721 | 다소 높음(VIF≥2.5) |
| burnout_score | 2.3807 | 0.58 | engagement_score(-0.363); overtime_hours_per_week(+0.268); work_life_balance_score(-0.253) | 0.7784 | 0.5839 | 양호(VIF<2.5) |
| work_life_balance_score | 2.0184 | 0.5046 | overtime_hours_per_week(-0.441); burnout_score(-0.299); commute_minutes(-0.174) | 0.6812 | 0.5115 | 양호(VIF<2.5) |
| overtime_hours_per_week | 1.8769 | 0.4672 | work_life_balance_score(-0.474); burnout_score(+0.340); commute_minutes(-0.128) | 0.6643 | 0.5245 | 양호(VIF<2.5) |
| manager_support_score | 1.8077 | 0.4468 | engagement_score(+0.664); overtime_hours_per_week(+0.106); burnout_score(-0.044) | 0.7136 | 0.5516 | 양호(VIF<2.5) |
| performance_rating | 1.3062 | 0.2344 | engagement_score(+0.279); last_review_score(+0.245); burnout_score(-0.119) | 0.6245 | 0.5021 | 양호(VIF<2.5) |
| num_prior_companies | 1.2798 | 0.2186 | total_working_years(+0.966); years_at_company(-0.496); age(-0.400) | 0.5243 | 0.5199 | 양호(VIF<2.5) |
| salary_hike_pct | 1.2756 | 0.2161 | years_since_promotion(-0.402); engagement_score(+0.173); manager_support_score(+0.021) | 0.6227 | 0.5371 | 양호(VIF<2.5) |
| years_since_promotion | 1.2648 | 0.2093 | salary_hike_pct(-0.406); years_at_company(+0.152); total_working_years(+0.065) | 0.5859 | 0.5416 | 양호(VIF<2.5) |
| stock_option_level | 1.2494 | 0.1996 | job_level(+0.382); years_at_company(+0.057); age(+0.042) | 0.5107 | 0.5067 | 양호(VIF<2.5) |
| commute_minutes | 1.1421 | 0.1244 | work_life_balance_score(-0.308); burnout_score(+0.215); overtime_hours_per_week(-0.211) | 0.5729 | 0.5052 | 양호(VIF<2.5) |
| perceived_ai_job_risk | 1.1085 | 0.0979 | monthly_income(-0.368); job_level(+0.220); burnout_score(+0.147) | 0.5785 | 0.5374 | 양호(VIF<2.5) |
| last_review_score | 1.1014 | 0.092 | performance_rating(+0.291); engagement_score(+0.014); burnout_score(-0.012) | 0.565 | 0.5164 | 양호(VIF<2.5) |
| business_travel_days_per_year | 1.0234 | 0.0229 | monthly_income(-0.168); job_level(+0.137); overtime_hours_per_week(+0.069) | 0.5069 | 0.5189 | 양호(VIF<2.5) |
| training_hours | 1.0025 | 0.0025 | total_working_years(-0.020); job_level(-0.014); work_life_balance_score(-0.012) | 0.5128 | 0.5069 | 양호(VIF<2.5) |

### 6.2 상관 |r| ≥ 0.30 쌍과 잔차의 Target 정보

| feature_1 | feature_2 | pearson_r | spearman_rho | target_auc_strength_f1 | target_auc_strength_residual | redundancy_flag | notes |
|---|---|---|---|---|---|---|---|
| years_at_company | total_working_years | 0.8167 | 0.7866 | 0.5341 | 0.5206 | 매우 강한 상관(\|r\|≥0.70) | 원래maxAUC=0.5341; 잔차AUC=0.5206(r=-0.0281); 차이(years_at_company-total_working_years) AUC=0.5047(r=+0.0044); 비율(years_at_company/(total_working_years+1)) AUC=0.5185(r=-0.0209) |
| age | total_working_years | 0.7669 | 0.7582 | 0.5249 | 0.5084 | 매우 강한 상관(\|r\|≥0.70) | 원래maxAUC=0.5255; 잔차AUC=0.5084(r=-0.0143); 차이(age-total_working_years) AUC=0.5162(r=-0.0214); 비율(age/(total_working_years+1)) AUC=0.5152(r=+0.0108) |
| job_level | monthly_income | 0.7613 | 0.7644 | 0.5384 | 0.514 | 매우 강한 상관(\|r\|≥0.70) | 원래maxAUC=0.5407; 잔차AUC=0.5140(r=-0.0183); 차이(job_level-monthly_income) AUC=0.5407(r=+0.0538); 비율(job_level/(monthly_income+1)) AUC=0.5102(r=-0.0127) |
| job_level | years_at_company | 0.7179 | 0.7209 | 0.5384 | 0.525 | 매우 강한 상관(\|r\|≥0.70) | 원래maxAUC=0.5384; 잔차AUC=0.5250(r=-0.0326); 차이(job_level-years_at_company) AUC=0.5256(r=+0.0303); 비율(job_level/(years_at_company+1)) AUC=0.5070(r=-0.0045) |
| age | job_level | 0.6623 | 0.6452 | 0.5249 | 0.5008 | 강한 상관(\|r\|≥0.50) | 원래maxAUC=0.5384; 잔차AUC=0.5008(r=+0.0022); 차이(age-job_level) AUC=0.5211(r=-0.0283); 비율(age/(job_level+1)) AUC=0.5275(r=+0.0376) |
| manager_support_score | engagement_score | 0.6594 | 0.6493 | 0.7136 | 0.5408 | 강한 상관(\|r\|≥0.50) | 원래maxAUC=0.7785; 잔차AUC=0.5408(r=-0.0540); 차이(manager_support_score-engagement_score) AUC=0.5129(r=+0.0194); 비율(manager_support_score/(engagement_score+1)) AUC=0.5231(r=-0.0281) |
| job_level | total_working_years | 0.655 | 0.6556 | 0.5384 | 0.5321 | 강한 상관(\|r\|≥0.50) | 원래maxAUC=0.5384; 잔차AUC=0.5321(r=-0.0426); 차이(job_level-total_working_years) AUC=0.5181(r=+0.0221); 비율(job_level/(total_working_years+1)) AUC=0.5183(r=-0.0112) |
| age | years_at_company | 0.6418 | 0.6114 | 0.5249 | 0.5061 | 강한 상관(\|r\|≥0.50) | 원래maxAUC=0.5341; 잔차AUC=0.5061(r=-0.0084); 차이(age-years_at_company) AUC=0.5145(r=-0.0197); 비율(age/(years_at_company+1)) AUC=0.5247(r=+0.0133) |
| overtime_hours_per_week | work_life_balance_score | -0.6242 | -0.5828 | 0.6643 | 0.5672 | 강한 상관(\|r\|≥0.50) | 원래maxAUC=0.6812; 잔차AUC=0.5672(r=+0.1080); 차이(overtime_hours_per_week-work_life_balance_score) AUC=0.6820(r=+0.2605); 비율(overtime_hours_per_week/(work_life_balance_score+1)) AUC=0.6782(r=+0.2546) |
| monthly_income | years_at_company | 0.6139 | 0.6224 | 0.5407 | 0.5263 | 강한 상관(\|r\|≥0.50) | 원래maxAUC=0.5407; 잔차AUC=0.5263(r=-0.0356); 차이(monthly_income-years_at_company) AUC=0.5407(r=-0.0538); 비율(monthly_income/(years_at_company+1)) AUC=0.5001(r=-0.0004) |
| burnout_score | work_life_balance_score | -0.5904 | -0.5635 | 0.7784 | 0.7105 | 강한 상관(\|r\|≥0.50) | 원래maxAUC=0.7784; 잔차AUC=0.7105(r=+0.2845); 차이(burnout_score-work_life_balance_score) AUC=0.7648(r=+0.3605); 비율(burnout_score/(work_life_balance_score+1)) AUC=0.7729(r=+0.3710) |
| burnout_score | engagement_score | -0.5834 | -0.566 | 0.7784 | 0.6402 | 강한 상관(\|r\|≥0.50) | 원래maxAUC=0.7785; 잔차AUC=0.6402(r=+0.1923); 차이(burnout_score-engagement_score) AUC=0.8126(r=+0.4249); 비율(burnout_score/(engagement_score+1)) AUC=0.8094(r=+0.4386) |
| monthly_income | total_working_years | 0.5753 | 0.5828 | 0.5407 | 0.5323 | 강한 상관(\|r\|≥0.50) | 원래maxAUC=0.5407; 잔차AUC=0.5323(r=-0.0436); 차이(monthly_income-total_working_years) AUC=0.5407(r=-0.0538); 비율(monthly_income/(total_working_years+1)) AUC=0.5121(r=-0.0059) |
| age | monthly_income | 0.5586 | 0.5526 | 0.5249 | 0.5031 | 강한 상관(\|r\|≥0.50) | 원래maxAUC=0.5407; 잔차AUC=0.5031(r=-0.0039); 차이(age-monthly_income) AUC=0.5407(r=+0.0538); 비율(age/(monthly_income+1)) AUC=0.5294(r=+0.0395) |
| overtime_hours_per_week | burnout_score | 0.5535 | 0.5105 | 0.6643 | 0.5143 | 강한 상관(\|r\|≥0.50) | 원래maxAUC=0.7784; 잔차AUC=0.5143(r=+0.0381); 차이(overtime_hours_per_week-burnout_score) AUC=0.5665(r=+0.1130); 비율(overtime_hours_per_week/(burnout_score+1)) AUC=0.5423(r=+0.0457) |
| job_level | stock_option_level | 0.444 | 0.4378 | 0.5384 | 0.5381 | 중간 상관(\|r\|≥0.30 또는 \|ρ\|≥0.30) | 원래maxAUC=0.5384; 잔차AUC=0.5381(r=-0.0518); 차이(job_level-stock_option_level) AUC=0.5308(r=-0.0430); 비율(job_level/(stock_option_level+1)) AUC=0.5209(r=-0.0269) |
| salary_hike_pct | years_since_promotion | -0.422 | -0.4033 | 0.6227 | 0.5951 | 중간 상관(\|r\|≥0.30 또는 \|ρ\|≥0.30) | 원래maxAUC=0.6227; 잔차AUC=0.5951(r=-0.1294); 차이(salary_hike_pct-years_since_promotion) AUC=0.6278(r=-0.1778); 비율(salary_hike_pct/(years_since_promotion+1)) AUC=0.6123(r=-0.1264) |
| engagement_score | performance_rating | 0.4031 | 0.399 | 0.7785 | 0.741 | 중간 상관(\|r\|≥0.30 또는 \|ρ\|≥0.30) | 원래maxAUC=0.7785; 잔차AUC=0.7410(r=-0.3306); 차이(engagement_score-performance_rating) AUC=0.7372(r=-0.3247); 비율(engagement_score/(performance_rating+1)) AUC=0.7063(r=-0.2813) |
| manager_support_score | burnout_score | -0.3617 | -0.3528 | 0.7136 | 0.6233 | 중간 상관(\|r\|≥0.30 또는 \|ρ\|≥0.30) | 원래maxAUC=0.7784; 잔차AUC=0.6233(r=-0.1652); 차이(manager_support_score-burnout_score) AUC=0.7933(r=-0.3996); 비율(manager_support_score/(burnout_score+1)) AUC=0.7962(r=-0.3227) |
| monthly_income | stock_option_level | 0.3535 | 0.3435 | 0.5407 | 0.539 | 중간 상관(\|r\|≥0.30 또는 \|ρ\|≥0.30) | 원래maxAUC=0.5407; 잔차AUC=0.5390(r=-0.0520); 차이(monthly_income-stock_option_level) AUC=0.5407(r=-0.0538); 비율(monthly_income/(stock_option_level+1)) AUC=0.5164(r=-0.0210) |
| stock_option_level | years_at_company | 0.3402 | 0.3547 | 0.5107 | 0.5005 | 중간 상관(\|r\|≥0.30 또는 \|ρ\|≥0.30) | 원래maxAUC=0.5341; 잔차AUC=0.5005(r=-0.0002); 차이(stock_option_level-years_at_company) AUC=0.5328(r=+0.0403); 비율(stock_option_level/(years_at_company+1)) AUC=0.5006(r=+0.0042) |
| burnout_score | performance_rating | -0.3255 | -0.3227 | 0.7784 | 0.7476 | 중간 상관(\|r\|≥0.30 또는 \|ρ\|≥0.30) | 원래maxAUC=0.7784; 잔차AUC=0.7476(r=+0.3338); 차이(burnout_score-performance_rating) AUC=0.7794(r=+0.3798); 비율(burnout_score/(performance_rating+1)) AUC=0.7797(r=+0.3871) |
| engagement_score | work_life_balance_score | 0.3184 | 0.3025 | 0.7785 | 0.7335 | 중간 상관(\|r\|≥0.30 또는 \|ρ\|≥0.30) | 원래maxAUC=0.7785; 잔차AUC=0.7335(r=-0.3157); 차이(engagement_score-work_life_balance_score) AUC=0.6249(r=-0.1675); 비율(engagement_score/(work_life_balance_score+1)) AUC=0.6452(r=-0.1836) |
| age | stock_option_level | 0.3146 | 0.3128 | 0.5249 | 0.5228 | 중간 상관(\|r\|≥0.30 또는 \|ρ\|≥0.30) | 원래maxAUC=0.5249; 잔차AUC=0.5228(r=-0.0303); 차이(age-stock_option_level) AUC=0.5244(r=-0.0326); 비율(age/(stock_option_level+1)) AUC=0.5000(r=+0.0011) |
| stock_option_level | total_working_years | 0.304 | 0.3193 | 0.5107 | 0.503 | 중간 상관(\|r\|≥0.30 또는 \|ρ\|≥0.30) | 원래maxAUC=0.5255; 잔차AUC=0.5030(r=-0.0051); 차이(stock_option_level-total_working_years) AUC=0.5242(r=+0.0300); 비율(stock_option_level/(total_working_years+1)) AUC=0.5022(r=+0.0019) |
| performance_rating | last_review_score | 0.302 | 0.2957 | 0.6245 | 0.6138 | 중간 상관(\|r\|≥0.30 또는 \|ρ\|≥0.30) | 원래maxAUC=0.6245; 잔차AUC=0.6138(r=-0.1705); 차이(performance_rating-last_review_score) AUC=0.5140(r=-0.0200); 비율(performance_rating/(last_review_score+1)) AUC=0.5972(r=-0.1246) |

**해석**: `total_working_years`·`age`·`years_at_company`·`job_level`·`monthly_income` 묶음이 서로 강하게 겹칩니다. 이 묶음을 조합한 파생 Feature는 기존 원본과 같은 정보를 반복할 가능성이 크므로, 채택 전에 중복도를 반드시 확인해야 합니다.

## 7. 후보 요약 (지시문 §5 필드 형식)

> 전체 351쌍은 `interaction_candidates.csv`, 비선형은 `nonlinear_analysis.csv`, 중복은 `redundancy_analysis.csv`에 같은 필드로 있습니다.

| 후보 ID | 관련 Feature | 측정 방법 | 실제 계산 결과 | 표본 수 | Target과의 관계 | 관계의 강도 | 상호작용 가능성 | 중복 정보 가능성 | 통계적 한계 | 추가 검증 필요 여부 |
|---|---|---|---|---|---|---|---|---|---|---|
| CC_018 | department, uses_ai_tools_at_work | Weighted Binomial Logistic LLR (C(c1)+C(c2) vs Saturated cell model), FULL N=699,689 | G=35.4, ΔAUC=+0.00154 | 699,689 | 단변량 AUC강도: department=0.5076, uses_ai_tools_at_work=0.5007; 결합 base AUC=0.5083 → int AUC=0.5099 (Δ=+0.00154) | 중간 후보(ΔAUC≥0.001 또는 G≥500) | 높음(비선형 셀 효과 뚜렷) | 중간(0.15≤V<0.30) | df=7로 자유도 큼, 소표본 셀(n<50)=0개 과적합 주의 | 예(5-fold CV OOF 검증 필수) |
| CC_020 | job_role, uses_ai_tools_at_work | Weighted Binomial Logistic LLR (C(c1)+C(c2) vs Saturated cell model), FULL N=699,689 | G=47.9, ΔAUC=+0.00094 | 699,689 | 단변량 AUC강도: job_role=0.5160, uses_ai_tools_at_work=0.5007; 결합 base AUC=0.5174 → int AUC=0.5184 (Δ=+0.00094) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(효과 소폭) | 중간(0.15≤V<0.30) | df=24, 소표본 셀(n<50)=0개 | 예(우선순위 중위 CV 검증) |
| NC_084 | business_travel_days_per_year, uses_ai_tools_at_work | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=15.1, ΔAUC=+0.00090 | 699,689 | 단변량 AUC강도: business_travel_days_per_year=0.5069, uses_ai_tools_at_work=0.5007; 결합 base AUC=0.5071 → int AUC=0.5080 (Δ=+0.00090) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 낮음(η<0.30) | 소표본 범주(n<5000)=0개; 효과 크기 작음(ΔAUC=+0.00090) | 예(우선순위 중위 CV 검증) |
| NN_057 | stock_option_level, total_working_years | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=38.9, ΔAUC=+0.00068 | 699,689 | 단변량 AUC강도: stock_option_level=0.5107, total_working_years=0.5255; 결합 base AUC=0.5257 → int AUC=0.5263 (Δ=+0.00068) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 중간(0.30≤\|r\|<0.50) | 효과 크기가 작을 수 있음(이차항 통제 후 G=32.2, ΔAUC=+0.00061); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_042 | monthly_income, years_since_promotion | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=57.5, ΔAUC=+0.00065 | 699,689 | 단변량 AUC강도: monthly_income=0.5407, years_since_promotion=0.5859; 결합 base AUC=0.6005 → int AUC=0.6011 (Δ=+0.00065) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=79.9, ΔAUC=+0.00043); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_086 | years_at_company, total_working_years | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=149.1, ΔAUC=+0.00057 | 699,689 | 단변량 AUC강도: years_at_company=0.5341, total_working_years=0.5255; 결합 base AUC=0.5340 → int AUC=0.5345 (Δ=+0.00057) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 높음(\|r\|≥0.50, 이차항 혼동 주의) | 효과 크기가 작을 수 있음(이차항 통제 후 G=57.9, ΔAUC=+0.00057); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_007 | age, years_since_promotion | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=48.5, ΔAUC=+0.00052 | 699,689 | 단변량 AUC강도: age=0.5249, years_since_promotion=0.5859; 결합 base AUC=0.5952 → int AUC=0.5958 (Δ=+0.00052) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=60.5, ΔAUC=+0.00034); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NC_019 | monthly_income, job_role | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=91.5, ΔAUC=+0.00052 | 699,689 | 단변량 AUC강도: monthly_income=0.5407, job_role=0.5160; 결합 base AUC=0.5426 → int AUC=0.5432 (Δ=+0.00052) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 중간(0.30≤η<0.50) | 소표본 범주(n<5000)=1개; 효과 크기 작음(ΔAUC=+0.00052) | 예(우선순위 중위 CV 검증) |
| NN_006 | age, total_working_years | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=98.9, ΔAUC=+0.00051 | 699,689 | 단변량 AUC강도: age=0.5249, total_working_years=0.5255; 결합 base AUC=0.5267 → int AUC=0.5272 (Δ=+0.00051) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 높음(\|r\|≥0.50, 이차항 혼동 주의) | 효과 크기가 작을 수 있음(이차항 통제 후 G=14.5, ΔAUC=+0.00022); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NC_138 | perceived_ai_job_risk, job_role | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=201.4, ΔAUC=+0.00051 | 699,689 | 단변량 AUC강도: perceived_ai_job_risk=0.5785, job_role=0.5160; 결합 base AUC=0.5840 → int AUC=0.5845 (Δ=+0.00051) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 중간(0.30≤η<0.50) | 소표본 범주(n<5000)=1개; 효과 크기 작음(ΔAUC=+0.00051) | 예(우선순위 중위 CV 검증) |
| NC_137 | perceived_ai_job_risk, department | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=163.1, ΔAUC=+0.00047 | 699,689 | 단변량 AUC강도: perceived_ai_job_risk=0.5785, department=0.5076; 결합 base AUC=0.5831 → int AUC=0.5836 (Δ=+0.00047) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 중간(0.30≤η<0.50) | 소표본 범주(n<5000)=0개; 효과 크기 작음(ΔAUC=+0.00047) | 예(우선순위 중위 CV 검증) |
| NN_025 | job_level, years_since_promotion | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=35.6, ΔAUC=+0.00042 | 699,689 | 단변량 AUC강도: job_level=0.5384, years_since_promotion=0.5859; 결합 base AUC=0.6006 → int AUC=0.6010 (Δ=+0.00042) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=63.1, ΔAUC=+0.00046); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NC_054 | years_since_promotion, job_role | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=61.3, ΔAUC=+0.00039 | 699,689 | 단변량 AUC강도: years_since_promotion=0.5859, job_role=0.5160; 결합 base AUC=0.5889 → int AUC=0.5893 (Δ=+0.00039) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 낮음(η<0.30) | 소표본 범주(n<5000)=1개; 효과 크기 작음(ΔAUC=+0.00039) | 예(우선순위 중위 CV 검증) |
| NC_018 | monthly_income, department | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=66.7, ΔAUC=+0.00038 | 699,689 | 단변량 AUC강도: monthly_income=0.5407, department=0.5076; 결합 base AUC=0.5424 → int AUC=0.5428 (Δ=+0.00038) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 낮음(η<0.30) | 소표본 범주(n<5000)=0개; 효과 크기 작음(ΔAUC=+0.00038) | 예(우선순위 중위 CV 검증) |
| NN_003 | age, stock_option_level | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=25.3, ΔAUC=+0.00032 | 699,689 | 단변량 AUC강도: age=0.5249, stock_option_level=0.5107; 결합 base AUC=0.5251 → int AUC=0.5254 (Δ=+0.00032) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 중간(0.30≤\|r\|<0.50) | 효과 크기가 작을 수 있음(이차항 통제 후 G=19.2, ΔAUC=+0.00037); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NC_075 | overtime_hours_per_week, job_role | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=226.0, ΔAUC=+0.00031 | 699,689 | 단변량 AUC강도: overtime_hours_per_week=0.6643, job_role=0.5160; 결합 base AUC=0.6654 → int AUC=0.6658 (Δ=+0.00031) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 낮음(η<0.30) | 소표본 범주(n<5000)=1개; 효과 크기 작음(ΔAUC=+0.00031) | 예(우선순위 중위 CV 검증) |
| NN_182 | engagement_score, performance_rating | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=607.2, ΔAUC=+0.00031 | 699,689 | 단변량 AUC강도: engagement_score=0.7785, performance_rating=0.6245; 결합 base AUC=0.7804 → int AUC=0.7807 (Δ=+0.00031) | 중간 후보(ΔAUC≥0.001 또는 G≥500) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 중간(0.30≤\|r\|<0.50) | 효과 크기가 작을 수 있음(이차항 통제 후 G=373.8, ΔAUC=+0.00039); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_083 | salary_hike_pct, performance_rating | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=98.7, ΔAUC=+0.00029 | 699,689 | 단변량 AUC강도: salary_hike_pct=0.6227, performance_rating=0.6245; 결합 base AUC=0.6778 → int AUC=0.6781 (Δ=+0.00029) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=115.5, ΔAUC=+0.00011); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_162 | business_travel_days_per_year, perceived_ai_job_risk | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=87.5, ΔAUC=+0.00029 | 699,689 | 단변량 AUC강도: business_travel_days_per_year=0.5069, perceived_ai_job_risk=0.5785; 결합 base AUC=0.5784 → int AUC=0.5787 (Δ=+0.00029) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=108.3, ΔAUC=+0.00028); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NC_074 | overtime_hours_per_week, department | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=197.6, ΔAUC=+0.00027 | 699,689 | 단변량 AUC강도: overtime_hours_per_week=0.6643, department=0.5076; 결합 base AUC=0.6648 → int AUC=0.6651 (Δ=+0.00027) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 낮음(η<0.30) | 소표본 범주(n<5000)=0개; 효과 크기 작음(ΔAUC=+0.00027) | 예(우선순위 중위 CV 검증) |
| NC_012 | job_level, job_role | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=44.5, ΔAUC=+0.00021 | 699,689 | 단변량 AUC강도: job_level=0.5384, job_role=0.5160; 결합 base AUC=0.5419 → int AUC=0.5421 (Δ=+0.00021) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 중간(0.30≤η<0.50) | 소표본 범주(n<5000)=1개; 효과 크기 작음(ΔAUC=+0.00021) | 예(우선순위 중위 CV 검증) |
| NN_001 | age, job_level | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=7.4, ΔAUC=+0.00019 | 699,689 | 단변량 AUC강도: age=0.5249, job_level=0.5384; 결합 base AUC=0.5389 → int AUC=0.5391 (Δ=+0.00019) | 미미(유의하나 효과 극소) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 높음(\|r\|≥0.50, 이차항 혼동 주의) | 효과 크기가 작을 수 있음(이차항 통제 후 G=12.5, ΔAUC=+0.00060); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NC_033 | salary_hike_pct, job_role | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=91.9, ΔAUC=+0.00017 | 699,689 | 단변량 AUC강도: salary_hike_pct=0.6227, job_role=0.5160; 결합 base AUC=0.6243 → int AUC=0.6244 (Δ=+0.00017) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 낮음(η<0.30) | 소표본 범주(n<5000)=1개; 효과 크기 작음(ΔAUC=+0.00017) | 예(우선순위 중위 CV 검증) |
| NN_151 | overtime_hours_per_week, work_life_balance_score | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=1182.9, ΔAUC=+0.00015 | 699,689 | 단변량 AUC강도: overtime_hours_per_week=0.6643, work_life_balance_score=0.6812; 결합 base AUC=0.6942 → int AUC=0.6943 (Δ=+0.00015) | 중간 후보(ΔAUC≥0.001 또는 G≥500) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 높음(\|r\|≥0.50, 이차항 혼동 주의) | 효과 크기가 작을 수 있음(이차항 통제 후 G=324.2, ΔAUC=+0.00039); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_079 | salary_hike_pct, manager_support_score | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=138.4, ΔAUC=+0.00011 | 699,689 | 단변량 AUC강도: salary_hike_pct=0.6227, manager_support_score=0.7136; 결합 base AUC=0.7307 → int AUC=0.7308 (Δ=+0.00011) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=143.6, ΔAUC=+0.00019); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_081 | salary_hike_pct, engagement_score | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=207.5, ΔAUC=+0.00009 | 699,689 | 단변량 AUC강도: salary_hike_pct=0.6227, engagement_score=0.7785; 결합 base AUC=0.7852 → int AUC=0.7853 (Δ=+0.00009) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=210.0, ΔAUC=+0.00021); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_173 | manager_support_score, performance_rating | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=540.1, ΔAUC=+0.00008 | 699,689 | 단변량 AUC강도: manager_support_score=0.7136, performance_rating=0.6245; 결합 base AUC=0.7306 → int AUC=0.7307 (Δ=+0.00008) | 중간 후보(ΔAUC≥0.001 또는 G≥500) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=370.4, ΔAUC=+0.00040); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NC_117 | work_life_balance_score, job_role | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=95.8, ΔAUC=+0.00008 | 699,689 | 단변량 AUC강도: work_life_balance_score=0.6812, job_role=0.5160; 결합 base AUC=0.6821 → int AUC=0.6822 (Δ=+0.00008) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 낮음(η<0.30) | 소표본 범주(n<5000)=1개; 효과 크기 작음(ΔAUC=+0.00008) | 예(우선순위 중위 CV 검증) |
| NC_116 | work_life_balance_score, department | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=67.7, ΔAUC=+0.00003 | 699,689 | 단변량 AUC강도: work_life_balance_score=0.6812, department=0.5076; 결합 base AUC=0.6814 → int AUC=0.6815 (Δ=+0.00003) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 낮음(η<0.30) | 소표본 범주(n<5000)=0개; 효과 크기 작음(ΔAUC=+0.00003) | 예(우선순위 중위 CV 검증) |
| NC_104 | burnout_score, work_mode | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=100.3, ΔAUC=+0.00003 | 699,689 | 단변량 AUC강도: burnout_score=0.7784, work_mode=0.5781; 결합 base AUC=0.7798 → int AUC=0.7798 (Δ=+0.00003) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 낮음(η<0.30) | 소표본 범주(n<5000)=0개; 효과 크기 작음(ΔAUC=+0.00003) | 예(우선순위 중위 CV 검증) |
| NN_183 | engagement_score, last_review_score | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=109.6, ΔAUC=+0.00002 | 699,689 | 단변량 AUC강도: engagement_score=0.7785, last_review_score=0.5650; 결합 base AUC=0.7798 → int AUC=0.7798 (Δ=+0.00002) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=71.5, ΔAUC=+0.00007); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_142 | commute_minutes, work_life_balance_score | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=216.6, ΔAUC=+0.00001 | 699,689 | 단변량 AUC강도: commute_minutes=0.5729, work_life_balance_score=0.6812; 결합 base AUC=0.6837 → int AUC=0.6837 (Δ=+0.00001) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=78.1, ΔAUC=+0.00010); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_174 | manager_support_score, last_review_score | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=92.5, ΔAUC=-0.00002 | 699,689 | 단변량 AUC강도: manager_support_score=0.7136, last_review_score=0.5650; 결합 base AUC=0.7183 → int AUC=0.7183 (Δ=-0.00002) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=72.1, ΔAUC=+0.00009); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NC_118 | work_life_balance_score, work_mode | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=160.2, ΔAUC=-0.00002 | 699,689 | 단변량 AUC강도: work_life_balance_score=0.6812, work_mode=0.5781; 결합 base AUC=0.6885 → int AUC=0.6885 (Δ=-0.00002) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 낮음(η<0.30) | 소표본 범주(n<5000)=0개; 효과 크기 작음(ΔAUC=-0.00002) | 예(우선순위 중위 CV 검증) |
| NN_150 | overtime_hours_per_week, engagement_score | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=378.2, ΔAUC=-0.00011 | 699,689 | 단변량 AUC강도: overtime_hours_per_week=0.6643, engagement_score=0.7785; 결합 base AUC=0.7936 → int AUC=0.7935 (Δ=-0.00011) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=159.7, ΔAUC=+0.00012); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_148 | overtime_hours_per_week, manager_support_score | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=40.2, ΔAUC=-0.00012 | 699,689 | 단변량 AUC강도: overtime_hours_per_week=0.6643, manager_support_score=0.7136; 결합 base AUC=0.7592 → int AUC=0.7590 (Δ=-0.00012) | 미미(유의하나 효과 극소) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=98.5, ΔAUC=+0.00006); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_181 | engagement_score, work_life_balance_score | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=389.2, ΔAUC=-0.00014 | 699,689 | 단변량 AUC강도: engagement_score=0.7785, work_life_balance_score=0.6812; 결합 base AUC=0.7951 → int AUC=0.7950 (Δ=-0.00014) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 중간(0.30≤\|r\|<0.50) | 효과 크기가 작을 수 있음(이차항 통제 후 G=150.6, ΔAUC=+0.00013); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NC_076 | overtime_hours_per_week, work_mode | Logistic LLR (C(cat)+z vs C(cat)+C(cat):z, exact Schur/1D IRLS), FULL N=699,689 | G=116.7, ΔAUC=-0.00014 | 699,689 | 단변량 AUC강도: overtime_hours_per_week=0.6643, work_mode=0.5781; 결합 base AUC=0.6815 → int AUC=0.6813 (Δ=-0.00014) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(범주별 기울기 차이 존재, 효과 소폭) | 낮음(η<0.30) | 소표본 범주(n<5000)=0개; 효과 크기 작음(ΔAUC=-0.00014) | 예(우선순위 중위 CV 검증) |
| NN_172 | manager_support_score, work_life_balance_score | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=91.8, ΔAUC=-0.00015 | 699,689 | 단변량 AUC강도: manager_support_score=0.7136, work_life_balance_score=0.6812; 결합 base AUC=0.7607 → int AUC=0.7605 (Δ=-0.00015) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=95.3, ΔAUC=+0.00007); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_101 | total_working_years, num_prior_companies | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=49.3, ΔAUC=-0.00017 | 699,689 | 단변량 AUC강도: total_working_years=0.5255, num_prior_companies=0.5243; 결합 base AUC=0.5421 → int AUC=0.5419 (Δ=-0.00017) | 미미(유의하나 효과 극소) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=144.0, ΔAUC=+0.00073); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_152 | overtime_hours_per_week, performance_rating | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=162.5, ΔAUC=-0.00020 | 699,689 | 단변량 AUC강도: overtime_hours_per_week=0.6643, performance_rating=0.6245; 결합 base AUC=0.7013 → int AUC=0.7011 (Δ=-0.00020) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=95.6, ΔAUC=+0.00004); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_185 | work_life_balance_score, performance_rating | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=168.1, ΔAUC=-0.00022 | 699,689 | 단변량 AUC강도: work_life_balance_score=0.6812, performance_rating=0.6245; 결합 base AUC=0.7110 → int AUC=0.7108 (Δ=-0.00022) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=102.1, ΔAUC=+0.00007); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |
| NN_136 | commute_minutes, overtime_hours_per_week | Logistic LLR (1+z1+z2 vs +z1*z2) + 이차항 통제 민감도 (1+z1+z2+z1²+z2² vs +z1*z2), FULL N=699,689 | G=252.5, ΔAUC=-0.00037 | 699,689 | 단변량 AUC강도: commute_minutes=0.5729, overtime_hours_per_week=0.6643; 결합 base AUC=0.6769 → int AUC=0.6765 (Δ=-0.00037) | 약한 후보(ΔAUC≥0.0002 또는 G≥50) | 중간(이차항 통제 후 유의 유지, 효과 소폭) | 낮음(\|r\|<0.30) | 효과 크기가 작을 수 있음(이차항 통제 후 G=173.0, ΔAUC=+0.00012); 고차 비선형 혼동 잔존 가능 | 예(우선순위 중위 CV 검증) |

## 8. 통계적 한계

1. **대표본 유의성 인플레이션**: N≈70만이라 효과가 극히 작아도 q값이 작게 나옵니다. q값은 '우연일 가능성이 낮다'는 뜻이지 '쓸모 있다'는 뜻이 아닙니다.
2. **in-sample 평가**: 상호작용·비선형의 ΔAUC는 같은 데이터로 학습·평가한 값입니다. 과적합분이 섞여 있을 수 있으며 CV로 재확인해야 합니다.
3. **모형 형태 의존**: 상호작용은 로지스틱 모형의 곱셈 항(또는 범주별 기울기)으로만 쟀습니다. 트리 모델이 잡는 임계형·국소 상호작용은 이 방식으로 다 드러나지 않습니다.
4. **다중검정**: 351쌍과 27개 단변량 검정에 Benjamini-Hochberg FDR을 적용했습니다. FDR은 발견 중 거짓 비율을 통제할 뿐, 개별 후보의 진위를 보장하지 않습니다.
5. **소표본 범주·셀**: `gender`의 소수 범주, `job_role`×다른 범주의 일부 셀은 표본이 작습니다. 해당 셀의 극단적 퇴사율은 과신하지 않습니다(n_sparse_cells 컬럼 참고).
6. **표본추출**: 수치형 MI(kNN)는 층화 표본 100,000행(seed=42)으로 계산했고, 이산형 정확 MI는 전체 행으로 따로 보고했습니다. 표본 결과를 전체와 같다고 주장하지 않습니다.
7. **데이터 정의 미확인**: `Dataset-Description.txt.txt`가 워크스페이스에 없어 컬럼 의미는 이름 기준 해석입니다.
8. **합성 데이터 가능성**: Playground 데이터는 원본 데이터를 바탕으로 생성된 것으로 알려져 있어, 관계가 실제 조직 현상을 그대로 반영한다고 볼 수 없습니다(이 점은 대회 일반 성격에 근거한 추정입니다).

## 9. 생성 파일

- `run_mission_b.py`
- `univariate_target_stats.csv`
- `categorical_target_breakdown.csv`
- `feature_relationships.csv`
- `numeric_pearson_matrix.csv`
- `numeric_spearman_matrix.csv`
- `cat_cat_cramers_v_matrix.csv`
- `num_cat_eta_matrix.csv`
- `nonlinear_analysis.csv`
- `nonlinear_bins.csv`
- `interaction_candidates.csv`
- `interaction_2d_grids.csv`
- `redundancy_analysis.csv`
- `run_summary.json`
- `plots/01_numeric_correlation_heatmap.png`
- `plots/02_num_cat_eta_heatmap.png`
- `plots/03_top_nonlinear_curves.png`
- `plots/04_top_interaction_heatmaps.png`
- `plots/05_multicollinearity_vif_r2.png`
- `mission_b_report.md` (이 보고서)
- `write_mission_b_report.py` (보고서 작성기)
- `run_log_20261220_rerun.txt` (재실행 로그)
- `_partial_outputs_backup_20261220_2028/` (중단된 첫 실행의 부분 산출물 백업)

- 재실행 소요 시간: 725.22초
