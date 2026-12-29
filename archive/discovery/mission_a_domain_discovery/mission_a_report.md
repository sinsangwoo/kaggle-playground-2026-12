# Mission A — 도메인 지식 기반 Feature 후보 발굴 보고서

> **주의 및 원칙**
> - 본 분석은 `train.csv` (699,689행 × 29열, 결측 0건, 전체 퇴사율 17.7918%)만 사용했습니다. (`test.csv`, `sample_submission.csv`, Mission B 산출물 일체 미접근)
> - `id`는 식별자이므로 제외했고, Target(`attrition`: `No`→0, `Yes`→1)은 파생 Feature 계산에 전혀 사용하지 않았습니다.
> - `overview.txt.txt` 및 `Dataset-Description.txt.txt`가 워크스페이스에 없으므로, 모든 컬럼 정의는 **“정의 문서 미확인 / 데이터 기반 추정”**임을 명시합니다.
> - 상관관계는 인과관계를 의미하지 않으며, 본 단계는 **후보 발굴 단계**이므로 Feature 최종 채택·우선순위 확정은 수행하지 않습니다.

---

## 1. 전체 27개 입력 컬럼 도메인 분류

| 컬럼명 | 도메인 그룹 | 타입 | 데이터 기반 추정 역할 (정의 문서 미확인 포함) |
| --- | --- | --- | --- |
| age | 인구통계/개인 배경 | numeric(int) | 직원 연령(세 추정, 정의 문서 미확인) |
| gender | 인구통계/개인 배경 | categorical(str) | 성별(4개 범주, 소수 범주 존재) |
| marital_status | 인구통계/개인 배경 | categorical(str) | 결혼 상태(3개 범주) |
| education_level | 인구통계/개인 배경 | categorical(str) | 최종 학력(4개 서열형 범주) |
| department | 직무/조직/근무형태 | categorical(str) | 소속 부서(8개 범주) |
| job_role | 직무/조직/근무형태 | categorical(str) | 직무 역할(25개 범주, 일부 부서 중복 존재) |
| job_level | 직무/조직/근무형태 | numeric(int) | 직급 단계(1~5 추정, 숫자가 클수록 상위 직급 추정) |
| work_mode | 직무/조직/근무형태 | categorical(str) | 근무 형태(Hybrid/Onsite/Remote) |
| years_at_company | 경력/이동성 | numeric(float) | 현 직장 근속 연수(년 추정, 정의 문서 미확인) |
| total_working_years | 경력/이동성 | numeric(float) | 총 경력 연수(년 추정, 정의 문서 미확인) |
| years_since_promotion | 경력/이동성 | numeric(float) | 최근 승진 이후 경과 연수(년 추정, 정의 문서 미확인) |
| num_prior_companies | 경력/이동성 | numeric(int) | 이전 직장 수(정의 문서 미확인: 현 직장 제외 여부 및 twy-yac 정합성 점검 필요) |
| monthly_income | 보상/인센티브 | numeric(int) | 월 소득(화폐 단위 미확인, 직급별 단조 증가 확인) |
| stock_option_level | 보상/인센티브 | numeric(int) | 스톡옵션 등급(0~3) |
| salary_hike_pct | 보상/인센티브 | numeric(float) | 급여 인상률(% 추정, 0.0~22.6) |
| overtime_hours_per_week | 업무부담/근무환경 | numeric(float) | 주당 초과근무 시간(시간 추정) |
| commute_minutes | 업무부담/근무환경 | numeric(int) | 통근 시간(분 추정, 편도/왕복 미확인) |
| business_travel_days_per_year | 업무부담/근무환경 | numeric(int) | 연간 출장 일수(이봉 분포 관찰) |
| burnout_score | 정서/지원/역량개발 | numeric(float) | 번아웃 점수(1~10, 높을수록 소진/퇴사율 상승 방향) |
| engagement_score | 정서/지원/역량개발 | numeric(float) | 업무 몰입도 점수(1~10, 높을수록 몰입/퇴사율 하락 방향) |
| work_life_balance_score | 정서/지원/역량개발 | numeric(float) | 워라밸 점수(1~10, 높을수록 양호/퇴사율 하락 방향) |
| manager_support_score | 정서/지원/역량개발 | numeric(float) | 상사 지원 점수(1~10, 높을수록 지원 양호/퇴사율 하락 방향) |
| training_hours | 정서/지원/역량개발 | numeric(int) | 교육 이수 시간(기간 단위 미확인, 0~49) |
| performance_rating | 성과/평가 | numeric(int) | 성과 등급(2~5, 높을수록 고성과 방향) |
| last_review_score | 성과/평가 | numeric(float) | 최근 평가 점수(2.9~10.0, performance_rating과 정적 관계) |
| perceived_ai_job_risk | AI 관련 | numeric(float) | 체감 AI 직무 대체 위험도(1~10, 높을수록 위험 인식 큼) |
| uses_ai_tools_at_work | AI 관련 | boolean | 업무상 AI 도구 사용 여부(True/False) |

---

## 2. 정의 문서 미확인 사항 및 논리적 정합성 점검

### 2.1 주요 경계·모순·소표본 점검 결과
| 점검 조건 | 건수 | 비율(%) | 퇴사율(%) | 전체 대비(%p) | 비고 |
| --- | --- | --- | --- | --- | --- |
| years_at_company > total_working_years | 2,065 | 0.295 | 18.69 | +0.90 | 현 직장 근속이 총 경력을 초과(합성 노이즈/기록 오류 의심) |
| years_at_company == total_working_years | 3,721 | 0.532 | 19.03 | +1.24 | 현 직장 근속과 총 경력이 동일 |
| years_since_promotion > years_at_company | 876 | 0.125 | 26.60 | +8.81 | 승진 경과 기간이 현 직장 근속 초과(전 직장 승진 포함 또는 노이즈 가능) |
| years_since_promotion == years_at_company | 75,904 | 10.848 | 22.32 | +4.53 | 입사 후 승진 없음 추정 또는 동일 값 |
| years_since_promotion > total_working_years | 326 | 0.047 | 25.77 | +7.98 | 승진 경과 기간이 총 경력 초과 |
| years_at_company == 0 | 35,267 | 5.040 | 17.85 | +0.06 | 현 직장 근속 0년(분모 0 방어 필수) |
| total_working_years == 0 | 418 | 0.060 | 13.88 | -3.92 | 총 경력 0년(분모 0 방어 필수) |
| years_since_promotion == 0 | 61,229 | 8.751 | 15.19 | -2.61 | 최근 승진 직후 또는 0년 |
| num_prior_companies == 0 | 99,111 | 14.165 | 16.07 | -1.72 | 이전 직장 수 0(정의상 twy==yac 기대하나 실제 불일치 다수 점검) |
| num_prior_companies == 0 & (twy - yac) > 0 | 96,667 | 13.816 | 16.05 | -1.74 | 이전 직장 0인데 타 경력 연수 양수 |
| age - total_working_years < 18 | 249 | 0.036 | 20.88 | +3.09 | 추정 입직 연령 18세 미만 |
| age - total_working_years < 16 | 51 | 0.007 | 25.49 | +7.70 | 추정 입직 연령 16세 미만 |
| age - total_working_years < 20 | 3,617 | 0.517 | 18.91 | +1.12 | 추정 입직 연령 20세 미만 |
| work_mode == 'Remote' & commute_minutes > 0 | 125,003 | 17.866 | 11.52 | -6.28 | 원격근무이나 통근시간 양수(거주지-사무실 거리 가능) |
| work_mode == 'Remote' & commute_minutes == 0 | 18,065 | 2.582 | 9.50 | -8.29 | 원격근무 & 통근시간 0 |
| overtime_hours_per_week == 0 | 56 | 0.008 | 1.79 | -16.01 | 초과근무 0 |
| business_travel_days_per_year == 0 | 84 | 0.012 | 26.19 | +8.40 | 연간 출장 0일 |
| training_hours == 0 | 15,767 | 2.253 | 15.34 | -2.45 | 교육 시간 0 |
| salary_hike_pct == 0 | 123 | 0.018 | 55.28 | +37.49 | 급여 인상률 0% |
| gender in ['Non-binary', 'Prefer not to say'] | 6,289 | 0.899 | 16.49 | -1.30 | 소수 성별 범주 합계(표본 크기 확인) |
| num_prior_companies >= 6 | 1,316 | 0.188 | 23.63 | +5.84 | 이전 직장 6회 이상 소표본 구간 |
| num_prior_companies >= 7 | 97 | 0.014 | 26.80 | +9.01 | 이전 직장 7회 이상 초소표본 구간 |

### 2.2 `num_prior_companies` vs `prior_years (= total_working_years - years_at_company)` 점검
| num_prior_companies | 표본 수 | 퇴사율(%) | prior_years 중앙값 | prior_years 최소~최대 | prior_years>0 비율(%) | twy 중앙값 | yac 중앙값 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 99,111 | 16.07 | 2.9 | -5.4 ~ 15.2 | 97.53 | 9.8 | 6.6 |
| 1 | 237,675 | 17.04 | 4.3 | -5.1 ~ 16.3 | 99.27 | 11.1 | 7.0 |
| 2 | 216,426 | 17.78 | 5.5 | -3.7 ~ 21.0 | 99.52 | 12.4 | 7.0 |
| 3 | 105,575 | 19.95 | 6.5 | -3.0 ~ 19.2 | 99.59 | 13.4 | 7.0 |
| 4 | 30,247 | 20.95 | 7.4 | -2.5 ~ 21.0 | 99.66 | 14.7 | 7.4 |
| 5 | 9,339 | 20.07 | 7.6 | -6.7 ~ 22.0 | 99.75 | 14.1 | 7.3 |
| 6 | 1,219 | 23.38 | 7.8 | -1.0 ~ 17.6 | 99.26 | 15.0 | 7.3 |
| 7 | 90 | 27.78 | 7.5 | 1.0 ~ 14.6 | 100.00 | 14.0 | 7.7 |
| 8 | 7 | 14.29 | 8.4 | 0.7 ~ 13.0 | 100.00 | 14.0 | 7.2 |

> **관찰 요약(데이터 기반 추정)**
> - `num_prior_companies == 0`인 99,111건 중 **97.53%**가 `total_working_years - years_at_company > 0` (중앙값 2.9년)입니다. 따라서 `num_prior_companies`가 공식적으로 현 직장 제외 이전 직장 수라고 단정하기 어렵거나, 합성 데이터 생성 과정의 노이즈/비정규 경력 포함 가능성이 있습니다.
> - `num_prior_companies >= 7`은 97건(0.014%)에 불과한 초소표본 구간입니다.
> - `years_at_company > total_working_years`가 2,065건, `years_since_promotion > years_at_company`가 876건 관찰되므로 비율 Feature 계산 시 분모 하한 및 클리핑이 필수입니다.
> - `work_mode == 'Remote'`에서도 `commute_minutes > 0`이 125,003건(평균 3.95분, 0분은 12.63%)입니다.
> - `department` × `job_role` 조합은 총 44쌍이며, 복수 부서에 공통 존재하는 직무는 `15`개(Account Executive(2개 부서), Content Strategist(2개 부서), Data Engineer(3개 부서), Finance Manager(2개 부서), Financial Analyst(2개 부서), Marketing Specialist(2개 부서), Operations Analyst(2개 부서), Operations Manager(3개 부서), Product Researcher(2개 부서), Program Manager(3개 부서), QA Engineer(2개 부서), R&D Manager(2개 부서), Recruiter(2개 부서), Research Scientist(2개 부서), Sales Manager(3개 부서))입니다.

---

## 3. 원시 수치형/불리언 컬럼 단변량 기준선 (참고용)

| 원시 컬럼 | Spearman(Target) | 단변량 ROC-AUC | AUC 강도(|AUC-0.5|) |
| --- | --- | --- | --- |
| engagement_score | -0.3691 | 0.2215 | 0.2785 |
| burnout_score | +0.3689 | 0.7784 | 0.2784 |
| manager_support_score | -0.2830 | 0.2864 | 0.2136 |
| work_life_balance_score | -0.2402 | 0.3188 | 0.1812 |
| overtime_hours_per_week | +0.2177 | 0.6643 | 0.1643 |
| performance_rating | -0.1900 | 0.3755 | 0.1245 |
| salary_hike_pct | -0.1626 | 0.3773 | 0.1227 |
| years_since_promotion | +0.1139 | 0.5859 | 0.0859 |
| perceived_ai_job_risk | +0.1040 | 0.5785 | 0.0785 |
| commute_minutes | +0.0966 | 0.5729 | 0.0729 |
| last_review_score | -0.0862 | 0.4350 | 0.0650 |
| monthly_income | -0.0539 | 0.4593 | 0.0407 |
| job_level | -0.0529 | 0.4616 | 0.0384 |
| years_at_company | -0.0452 | 0.4659 | 0.0341 |
| total_working_years | -0.0338 | 0.4745 | 0.0255 |
| age | -0.0330 | 0.4751 | 0.0249 |
| num_prior_companies | +0.0335 | 0.5243 | 0.0243 |
| training_hours | +0.0170 | 0.5129 | 0.0129 |
| stock_option_level | -0.0151 | 0.4893 | 0.0107 |
| business_travel_days_per_year | +0.0092 | 0.5069 | 0.0069 |
| uses_ai_tools_at_work | -0.0021 | 0.4987 | 0.0013 |

---

## 4. 도메인 가설 (총 10개) — 상식 / 관측 / 미검증 구분

### H01. 직장 이동 경험 / 경력 안정성
- **관련 컬럼**: `num_prior_companies, total_working_years, years_at_company` | **연결 후보**: F01, F02, F03, F04
- **[사회적 상식 기반 가설]**: 이전 직장 수가 많거나 연평균 이직 빈도가 높은 직원은 이동 장벽이 낮아 현 직장 퇴사율도 높을 것이다.
- **[실제 데이터에서 확인된 관계]**: F03(job_change_rate) AUC=0.5361, Spearman=+0.0478, 5분위 폭=5.17%p(단조 증가). F04(avg_years_per_company) AUC=0.4607, Spearman=-0.0520. 단, F02(tenure_share)는 AUC=0.4855, Spearman=-0.0192이며 num_prior_companies==0 행(99,111건)의 97.53%에서 twy-yac>0 관찰됨.
- **[반대 증거 및 주의]**: num_prior_companies 정의 문서 미확인으로 현 직장 포함 여부를 단정 불가하며, 0임에도 타 경력 연수가 긴 행이 대다수 존재함. 또한 yac>twy 모순 행이 2,065건(0.295%) 관찰됨.
- **[아직 검증되지 않은 추론]**: 다변량 모델(Tree)에서 근속연수·총경력 단독 대비 이동 빈도 비율(F03/F04)이 CV 로그로스/AUC를 개선하는지 여부와 npc=0의 실제 생성 원인.

### H02. 승진 정체
- **관련 컬럼**: `years_since_promotion, years_at_company, job_level` | **연결 후보**: F05, F06
- **[사회적 상식 기반 가설]**: 승진 없이 보낸 절대 기간 또는 근속 대비 비율이 길수록 성장 정체감으로 퇴사율이 높을 것이다.
- **[실제 데이터에서 확인된 관계]**: 원시 years_since_promotion AUC=0.5859, Spearman=+0.1139. F05(promo_stagnation_ratio) AUC=0.5904, Spearman=+0.1198, 5분위 폭=12.60%p(단조 증가). F06(promo_gap_per_level) AUC=0.5575, Spearman=+0.0762.
- **[반대 증거 및 주의]**: ysp>yac 876건(0.125%), ysp==yac 75,904건(10.848%), yac==0 35,267건(5.040%)으로 신입과 장기 정체자가 ratio=1.0에서 혼재함. 직급이 높을수록 퇴사율이 낮다면 F06 곱셈은 방향이 상쇄될 수 있음.
- **[아직 검증되지 않은 추론]**: 근속기간 층화(예: yac>=3년 이상) 하에서의 실질 승진 정체 효과와, job_level=5(승진 천장)에서의 별도 거동.

### H03. 직급·부서 대비 상대 보상
- **관련 컬럼**: `monthly_income, job_level, department, salary_hike_pct` | **연결 후보**: F07, F08, F09, F10
- **[사회적 상식 기반 가설]**: 같은 직급/부서 동료 대비 보상이 낮으면 형평성 불만으로 퇴사율이 높고, 인상 절대액이 클수록 잔류 유인이 커질 것이다.
- **[실제 데이터에서 확인된 관계]**: 원시 monthly_income AUC=0.4593, Spearman=-0.0539. F07(income_ratio_job_level) AUC=0.4848(강도 0.0152, 최고 구성변수 대비 -0.0255), F08(income_z_job_level) AUC=0.4838, F09(income_z_dept_level) AUC=0.4866, F10(annual_hike_amt_est) AUC=0.3894.
- **[반대 증거 및 주의]**: F07과 F08은 사실상 동일 순위 정보이므로 중복 사용 주의. 원시 monthly_income 자체가 직급별 단계적으로 분포해 상대화 시 강도가 증가하는지 감소하는지 확인 필수.
- **[아직 검증되지 않은 추론]**: Train fold 기준 fit된 직급/부서 상대 보상 지표가 GBDT에 추가되었을 때 실질 CV 성능 개선을 주는지, 혹은 job_role 수준까지 세분화해야 하는지.

### H04. 업무 부담·번아웃·워라밸·몰입도
- **관련 컬럼**: `burnout_score, engagement_score, work_life_balance_score, overtime_hours_per_week` | **연결 후보**: F11, F12, F13
- **[사회적 상식 기반 가설]**: 초과근무가 많고 번아웃이 높으며 몰입도·워라밸이 낮을수록 심리적 소진으로 퇴사율이 크게 상승할 것이다.
- **[실제 데이터에서 확인된 관계]**: 단일 최강군: burnout_score(Spearman=+0.3689), engagement_score(-0.3691), work_life_balance_score(-0.2402), overtime(+0.2177). F11(burnout-engagement) AUC=0.8126(강도 변화 +0.0341), 5분위 폭=45.48%p. F12(strain_balance_index) AUC=0.8042(강도 변화 +0.0257), 5분위 폭=44.45%p. F13(overtime*burnout) AUC=0.7303(강도 변화 -0.0481).
- **[반대 증거 및 주의]**: 인접한 심리 설문 지표들이 서로 강하게 연관되어 있으면 합성 지수가 원시 변수 대비 단순 중복일 수 있으며, 인과 방향(퇴사 결심→몰입 저하 vs 몰입 저하→퇴사)은 횡단면 데이터로 구분 불가.
- **[아직 검증되지 않은 추론]**: 대각선(기울기 있는) 경계선을 선형 결합 Feature(F11/F12)가 축 정렬 분할 트리보다 효율적으로 근사하는지 CV 검증 필요.

### H05. AI 대체 위험 인식과 직무·도구 활용
- **관련 컬럼**: `perceived_ai_job_risk, uses_ai_tools_at_work, job_role, department` | **연결 후보**: F14, F15
- **[사회적 상식 기반 가설]**: AI 대체 위험 인식이 높을수록 퇴사율이 높고, 특히 AI 도구 미활용자 및 특정 고위험 직무에서 그 관계가 더 강할 것이다.
- **[실제 데이터에서 확인된 관계]**: 전체 perceived_ai_job_risk Spearman=+0.1040. uses_ai_tools_at_work=False(n=274,390, 전체 퇴사율 17.89%, Q4-Q1=+10.60%p) vs True(n=425,299, 전체 퇴사율 17.73%, Q4-Q1=+11.01%p). F14(ai_risk_no_tool_flag) AUC=0.5130, F15(ai_risk_z_within_role) AUC=0.5818.
- **[반대 증거 및 주의]**: 직무별 AI 위험도 상위/하위 퇴사율 격차 범위는 +8.85%p(Financial Analyst) ~ +16.97%p(HR Business Partner)로 직무마다 편차 존재. 소표본 경고(Q1 또는 Q4 < 1,000건) 직무: 2개.
- **[아직 검증되지 않은 추론]**: 부서·직무별 평균 AI 위험도 자체의 효과 vs 직무 내 개인 편차(F15)의 효과 분리, 그리고 burnout/engagement를 통제한 후의 순수 AI 위험도 신호.

### H06. 통근·출장·근무형태 물리적 부담
- **관련 컬럼**: `commute_minutes, work_mode, business_travel_days_per_year` | **연결 후보**: F16, F17
- **[사회적 상식 기반 가설]**: 출근/하이브리드 근무의 장거리 통근과 잦은 출장이 겹치면 물리적 피로가 누적되어 퇴사율이 높을 것이다.
- **[실제 데이터에서 확인된 관계]**: 근무형태별 평균 퇴사율: Onsite=23.79%, Hybrid=17.11%, Remote=11.26%. F16(effective_commute_minutes) AUC=0.5725, F17(mobility_burden_index) AUC=0.5531. 출장 이봉 구분: 저빈도(0~12일) 17.57% vs 고빈도(13~38일) 18.33%.
- **[반대 증거 및 주의]**: Remote인데 commute_minutes>0인 행이 125,003건 존재(평균 3.95분). 통근시간 편도/왕복 단위 미확인.
- **[아직 검증되지 않은 추론]**: 출장일수 이봉 분포(0~12일 vs 13~38일)가 특정 직무(Sales 등)를 대리하는지 여부 및 Hybrid vs Onsite 통근 가중치 차이.

### H07. 성과-보상 괴리 (핵심 인재 이탈)
- **관련 컬럼**: `performance_rating, last_review_score, salary_hike_pct, monthly_income, job_level` | **연결 후보**: F18, F19
- **[사회적 상식 기반 가설]**: 평가가 높은데 인상률이나 직급 내 보상이 낮은(과소보상) 직원은 외부 이직 유인이 커서 퇴사율이 높을 것이다.
- **[실제 데이터에서 확인된 관계]**: 원시 performance_rating Spearman=-0.1900, last_review_score=-0.0862(고성과자일수록 전반적 퇴사율 낮음). F18(perf_vs_hike_gap) AUC=0.5414, Spearman=+0.0549. F19(perf_vs_income_z_gap) AUC=0.4645, Spearman=-0.0471.
- **[반대 증거 및 주의]**: 단순 상관계수는 저성과자 이탈 효과(비자발적/부진 이탈 가능)와 방향이 충돌하여 괴리 가설의 부호가 상식과 반대로 나타날 수 있음. 동일 성과 등급 내부에서의 인상률 분위 비교 필수.
- **[아직 검증되지 않은 추론]**: 비자발적 퇴사와 자발적 퇴사가 섞인 데이터에서 고성과 과소보상 그룹의 조건부 이탈 위험이 통계적으로 유의한지 여부.

### H08. 상사 지원의 업무부담·번아웃 완충 효과
- **관련 컬럼**: `manager_support_score, burnout_score, overtime_hours_per_week` | **연결 후보**: F20, F21
- **[사회적 상식 기반 가설]**: 초과근무나 번아웃이 높아도 상사 지원이 충분하면 퇴사율이 완충되고, 지원이 낮으면 퇴사율이 급증할 것이다.
- **[실제 데이터에서 확인된 관계]**: 원시 manager_support_score Spearman=-0.2830. F20(burnout_to_support_ratio) AUC=0.7994(강도 변화 +0.0210), 5분위 폭=43.43%p. F21(overtime_unbuffered) AUC=0.7282(강도 변화 +0.0146), 5분위 폭=33.96%p.
- **[반대 증거 및 주의]**: 비율 지표는 상사 지원 점수가 매우 낮을 때 극단값이 발생함. 번아웃·지원 점수의 상호작용인지 단순 가법적 효과인지 추가 분해 필요.
- **[아직 검증되지 않은 추론]**: 로그 변환된 비율(log(burnout/support)) 또는 차이형 지표가 트리 분할에서 더 안정적으로 작동하는지 여부.

### H09. 경력 대비 연령·직급 속도
- **관련 컬럼**: `age, total_working_years, job_level, education_level` | **연결 후보**: F22, F23
- **[사회적 상식 기반 가설]**: 경력 연수 대비 직급 상승 속도가 빠르거나 입직 연령이 비정상적으로 이르거나 늦으면 퇴사 성향이 다를 것이다.
- **[실제 데이터에서 확인된 관계]**: F22(level_per_career_year) AUC=0.4845, Spearman=-0.0205, 5분위 폭=3.32%p. F23(implied_career_start_age) AUC=0.4838, Spearman=-0.0225. 학력별 추정 입직 연령 중앙값: Bachelors=21.4세, High School=21.6세, Masters=21.6세, PhD=21.1세.
- **[반대 증거 및 주의]**: High School부터 PhD까지 입직 연령 중앙값이 21.1~21.6세로 거의 동일하고 18세 미만도 249건 존재하여 데이터 생성 시 독립/노이즈가 섞였을 가능성이 높음.
- **[아직 검증되지 않은 추론]**: 추정 입직 연령이 실제 데이터 품질 지표(노이즈 플래그)에 가까운지, 아니면 실질적 행동 신호가 있는지 여부.

### H10. 교육 투자·장기 인센티브 결합
- **관련 컬럼**: `stock_option_level, training_hours` | **연결 후보**: F24
- **[사회적 상식 기반 가설]**: 스톡옵션 등급과 교육 시간이 함께 높을수록 조직 정착 및 역량 투자 유인이 커져 퇴사율이 낮을 것이다.
- **[실제 데이터에서 확인된 관계]**: 원시 stock_option_level Spearman=-0.0151 (level 0: 18.46% vs level 3: 17.16%). 원시 training_hours Spearman=+0.0170. F24(stock_training_retention_idx) AUC=0.4958(강도 변화 -0.0087).
- **[반대 증거 및 주의]**: training_hours가 신규 입사자/저성과자 의무교육을 포함한다면 단순 상관이 약하거나 비선형일 수 있음.
- **[아직 검증되지 않은 추론]**: 근속연수 및 직급을 통제한 후에도 교육시간×스톡옵션 결합이 유의한 잔류 신호인지 여부.


---

## 5. 파생 Feature 후보 (총 24개) 요약

> 그룹 통계 기반 후보(`F07`, `F08`, `F09`, `F15`, `F18`, `F19`)는 **Feature만 사용(Target 미사용)**했으며, 추후 CV 평가 시 반드시 **Train fold 기준 fit → Valid/Test transform**으로 적용해야 합니다.

| ID | 후보 이름 | 가설 | AUC | AUC강도(최고구성 대비) | Spearman | 5분위 폭(%p) | 단조성 | 중복 가능성 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F01 | `prior_years` | H01 | 0.4953 | 0.0047 (-0.0294) | -0.0063 | 1.39 | 비단조(U자/역U자/혼합) | 중간(max |Spearman|=0.735, total_working_years) |
| F02 | `tenure_share` | H01 | 0.4855 | 0.0145 (-0.0197) | -0.0192 | 2.81 | 비단조(U자/역U자/혼합) | 중간(max |Spearman|=0.511, years_at_company) |
| F03 | `job_change_rate` | H01 | 0.5361 | 0.0361 (+0.0106) | +0.0478 | 5.17 | 단조 증가 | 높음(max |Spearman|=0.817, num_prior_companies) |
| F04 | `avg_years_per_company` | H01 | 0.4607 | 0.0393 (+0.0138) | -0.0520 | 5.48 | 단조 감소 | 중간(max |Spearman|=0.617, num_prior_companies) |
| F05 | `promo_stagnation_ratio` | H02 | 0.5904 | 0.0904 (+0.0045) | +0.1198 | 12.60 | 단조 증가 | 높음(max |Spearman|=0.843, years_since_promotion) |
| F06 | `promo_gap_per_level` | H02 | 0.5575 | 0.0575 (-0.0284) | +0.0762 | 8.25 | 단조 증가 | 매우 높음(max |Spearman|=0.901, years_since_promotion) |
| F07 | `income_ratio_job_level` | H03 | 0.4848 | 0.0152 (-0.0255) | -0.0201 | 2.13 | 단조 감소 | 중간(max |Spearman|=0.591, monthly_income) |
| F08 | `income_z_job_level` | H03 | 0.4838 | 0.0162 (-0.0245) | -0.0215 | 2.26 | 단조 감소 | 중간(max |Spearman|=0.614, monthly_income) |
| F09 | `income_z_dept_level` | H03 | 0.4866 | 0.0134 (-0.0273) | -0.0177 | 1.88 | 단조 감소 | 낮음(max |Spearman|=0.468, monthly_income) |
| F10 | `annual_hike_amt_est` | H03 | 0.3894 | 0.1106 (-0.0121) | -0.1465 | 16.04 | 단조 감소 | 높음(max |Spearman|=0.779, monthly_income) |
| F11 | `burnout_minus_engagement` | H04 | 0.8126 | 0.3126 (+0.0341) | +0.4142 | 45.48 | 단조 증가 | 높음(max |Spearman|=0.884, burnout_score) |
| F12 | `strain_balance_index` | H04 | 0.8042 | 0.3042 (+0.0257) | +0.4031 | 44.45 | 단조 증가 | 매우 높음(max |Spearman|=0.945, burnout_score) |
| F13 | `overtime_burnout_product` | H04 | 0.7303 | 0.2303 (-0.0481) | +0.3051 | 34.24 | 단조 증가 | 매우 높음(max |Spearman|=0.922, overtime_hours_per_week) |
| F14 | `ai_risk_no_tool_flag` | H05 | 0.5130 | 0.0129 (-0.0655) | +0.0195 | 3.91 | 단조 증가 | 매우 높음(max |Spearman|=0.960, uses_ai_tools_at_work) |
| F15 | `ai_risk_z_within_role` | H05 | 0.5818 | 0.0818 (+0.0034) | +0.1084 | 12.03 | 단조 증가 | 매우 높음(max |Spearman|=0.914, perceived_ai_job_risk) |
| F16 | `effective_commute_minutes` | H06 | 0.5725 | 0.0725 (-0.0004) | +0.0965 | 7.87 | 단조 증가 | 매우 높음(max |Spearman|=0.995, commute_minutes) |
| F17 | `mobility_burden_index` | H06 | 0.5531 | 0.0531 (-0.0198) | +0.0703 | 8.40 | 단조 증가 | 중간(max |Spearman|=0.704, business_travel_days_per_year) |
| F18 | `perf_vs_hike_gap` | H07 | 0.5414 | 0.0415 (-0.0813) | +0.0549 | 6.14 | 단조 증가 | 중간(max |Spearman|=0.684, last_review_score) |
| F19 | `perf_vs_income_z_gap` | H07 | 0.4645 | 0.0355 (-0.0295) | -0.0471 | 5.08 | 단조 감소 | 중간(max |Spearman|=0.694, last_review_score) |
| F20 | `burnout_to_support_ratio` | H08 | 0.7994 | 0.2994 (+0.0210) | +0.3967 | 43.43 | 단조 증가 | 높음(max |Spearman|=0.874, burnout_score) |
| F21 | `overtime_unbuffered` | H08 | 0.7282 | 0.2282 (+0.0146) | +0.3024 | 33.96 | 단조 증가 | 매우 높음(max |Spearman|=0.918, overtime_hours_per_week) |
| F22 | `level_per_career_year` | H09 | 0.4845 | 0.0155 (-0.0229) | -0.0205 | 3.32 | 비단조(U자/역U자/혼합) | 낮음(max |Spearman|=0.426, total_working_years) |
| F23 | `implied_career_start_age` | H09 | 0.4838 | 0.0162 (-0.0093) | -0.0225 | 2.08 | 단조 감소 | 높음(max |Spearman|=0.828, age) |
| F24 | `stock_training_retention_idx` | H10 | 0.4958 | 0.0042 (-0.0087) | -0.0055 | 1.73 | 비단조(U자/역U자/혼합) | 높음(max |Spearman|=0.869, stock_option_level) |

### 단변량 AUC 강도가 최고 구성원시변수보다 가장 크게 증가한 후보 Top 5 (후보 관찰일 뿐 채택 확정 아님)
- `burnout_minus_engagement` (F11, H04): AUC=0.8126, 강도 변화 +0.0341 (vs `engagement_score`), 5분위 폭 45.48%p, 중복 가능성: 높음(max |Spearman|=0.884, burnout_score)
- `strain_balance_index` (F12, H04): AUC=0.8042, 강도 변화 +0.0257 (vs `engagement_score`), 5분위 폭 44.45%p, 중복 가능성: 매우 높음(max |Spearman|=0.945, burnout_score)
- `burnout_to_support_ratio` (F20, H08): AUC=0.7994, 강도 변화 +0.0210 (vs `burnout_score`), 5분위 폭 43.43%p, 중복 가능성: 높음(max |Spearman|=0.874, burnout_score)
- `overtime_unbuffered` (F21, H08): AUC=0.7282, 강도 변화 +0.0146 (vs `manager_support_score`), 5분위 폭 33.96%p, 중복 가능성: 매우 높음(max |Spearman|=0.918, overtime_hours_per_week)
- `avg_years_per_company` (F04, H01): AUC=0.4607, 강도 변화 +0.0138 (vs `total_working_years`), 5분위 폭 5.48%p, 중복 가능성: 중간(max |Spearman|=0.617, num_prior_companies)

---

## 6. 세부 교차 점검 (AI 위험도 / 성과-인상률 괴리)

### 6.1 `perceived_ai_job_risk` × `uses_ai_tools_at_work`
- AI 도구 미사용(`False`): n=274,390, 전체 퇴사율 17.89%, Q1=12.03% → Q4=22.62% (**격차 +10.60%p**)
- AI 도구 사용(`True`): n=425,299, 전체 퇴사율 17.73%, Q1=12.37% → Q4=23.38% (**격차 +11.01%p**)

### 6.2 `perceived_ai_job_risk` × `department`
| 부서 | 표본 수 | 평균 AI 위험도 | 전체 퇴사율(%) | Q1 퇴사율(n) | Q4 퇴사율(n) | Q4-Q1(%p) | 소표본 경고 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Human Resources | 22,188 | 4.90 | 17.78 | 10.69% (5,138) | 25.95% (4,250) | +15.27 | 아니오 |
| Engineering | 227,118 | 4.20 | 17.30 | 12.61% (93,107) | 25.87% (24,727) | +13.26 | 아니오 |
| Operations | 85,939 | 5.02 | 18.04 | 11.37% (18,095) | 24.14% (19,568) | +12.76 | 아니오 |
| Sales | 116,288 | 5.21 | 18.55 | 11.64% (19,990) | 24.04% (30,430) | +12.40 | 아니오 |
| Marketing | 53,289 | 5.41 | 17.71 | 10.45% (7,380) | 22.52% (16,377) | +12.07 | 아니오 |
| Research & Development | 43,357 | 4.04 | 17.62 | 13.73% (20,139) | 25.13% (4,202) | +11.40 | 아니오 |
| Customer Support | 105,227 | 5.90 | 17.74 | 11.03% (10,511) | 20.63% (47,228) | +9.61 | 아니오 |
| Finance | 46,283 | 5.40 | 18.22 | 12.35% (6,374) | 21.53% (14,233) | +9.19 | 아니오 |

### 6.3 `perceived_ai_job_risk` × `job_role` (25개 직무 전체)
| 직무 | 표본 수 | 평균 AI 위험도 | 전체 퇴사율(%) | Q1 퇴사율(n) | Q4 퇴사율(n) | Q4-Q1(%p) | 소표본 경고 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HR Business Partner | 8,827 | 4.99 | 18.94 | 10.65% (1,859) | 27.62% (1,854) | +16.97 | 아니오 |
| Data Engineer | 51,700 | 4.22 | 17.57 | 12.56% (21,006) | 27.08% (5,717) | +14.52 | 아니오 |
| HR Manager | 8,805 | 4.75 | 16.32 | 10.41% (2,344) | 24.84% (1,429) | +14.43 | 아니오 |
| R&D Manager | 12,131 | 3.86 | 16.02 | 13.09% (6,296) | 26.63% (984) | +13.54 | 예 |
| Operations Manager | 29,267 | 4.96 | 17.66 | 11.06% (6,427) | 24.50% (6,355) | +13.44 | 아니오 |
| Software Engineer | 60,258 | 4.30 | 18.01 | 12.91% (23,083) | 26.26% (7,090) | +13.36 | 아니오 |
| Program Manager | 24,661 | 4.91 | 17.63 | 11.32% (5,786) | 24.59% (5,058) | +13.27 | 아니오 |
| Sales Manager | 42,265 | 5.09 | 17.52 | 10.85% (8,199) | 23.85% (9,829) | +12.99 | 아니오 |
| Recruiter | 4,557 | 5.01 | 18.37 | 11.44% (935) | 24.40% (967) | +12.96 | 예 |
| Sales Development Rep | 33,620 | 5.30 | 19.06 | 11.70% (5,221) | 24.59% (9,403) | +12.89 | 아니오 |
| Engineering Manager | 57,141 | 4.04 | 15.79 | 11.75% (25,935) | 24.29% (5,261) | +12.54 | 아니오 |
| QA Engineer | 58,000 | 4.25 | 17.79 | 13.32% (23,077) | 25.69% (6,657) | +12.37 | 아니오 |
| Content Strategist | 14,889 | 5.50 | 18.50 | 10.63% (1,853) | 22.88% (4,904) | +12.25 | 아니오 |
| Growth Manager | 23,309 | 5.33 | 16.78 | 9.99% (3,544) | 22.07% (6,729) | +12.08 | 아니오 |
| Operations Analyst | 32,023 | 5.15 | 18.70 | 11.81% (5,886) | 23.56% (8,157) | +11.75 | 아니오 |
| Marketing Specialist | 15,091 | 5.46 | 18.34 | 11.09% (1,983) | 22.79% (4,744) | +11.69 | 아니오 |
| Account Executive | 40,401 | 5.28 | 19.21 | 12.57% (6,570) | 23.76% (11,197) | +11.18 | 아니오 |
| Research Scientist | 15,487 | 4.11 | 17.93 | 13.64% (6,868) | 24.55% (1,601) | +10.90 | 아니오 |
| Product Researcher | 15,746 | 4.12 | 18.57 | 14.39% (6,976) | 24.77% (1,619) | +10.38 | 아니오 |
| Support Specialist | 37,306 | 6.00 | 18.51 | 10.91% (3,428) | 21.22% (17,666) | +10.31 | 아니오 |
| Accountant | 16,934 | 5.43 | 18.98 | 13.02% (2,250) | 22.41% (5,347) | +9.38 | 아니오 |
| Customer Success Manager | 28,932 | 5.80 | 17.66 | 11.42% (3,075) | 20.75% (12,165) | +9.33 | 아니오 |
| Finance Manager | 13,952 | 5.24 | 17.10 | 11.83% (2,214) | 21.04% (3,708) | +9.20 | 아니오 |
| Support Team Lead | 38,988 | 5.89 | 17.06 | 10.83% (4,008) | 19.96% (17,396) | +9.13 | 아니오 |
| Financial Analyst | 15,399 | 5.50 | 18.40 | 12.14% (1,911) | 20.99% (5,178) | +8.85 | 아니오 |

### 6.4 성과 등급(`performance_rating`) 내부 급여 인상률(`salary_hike_pct`) 분위별 퇴사율
- **저성과(2)**: Q1(낮음): 49.71%(n=2,396) | Q2: 39.77%(n=1,843) | Q3: 37.01%(n=1,524) | Q4(높음): 30.21%(n=1,122)
- **보통(3)**: Q1(낮음): 35.93%(n=80,374) | Q2: 25.67%(n=70,769) | Q3: 21.69%(n=64,827) | Q4(높음): 17.86%(n=57,255)
- **우수(4)**: Q1(낮음): 19.87%(n=92,425) | Q2: 13.02%(n=95,897) | Q3: 9.96%(n=103,182) | Q4(높음): 7.47%(n=108,508)
- **최우수(5)**: Q1(낮음): 9.97%(n=3,549) | Q2: 6.20%(n=4,194) | Q3: 5.00%(n=5,283) | Q4(높음): 3.20%(n=6,541)

---

## 7. 생성된 시각화 파일

1. [01_career_mobility_and_consistency.png](file:///C:/Github_public/kaggle-playground/2026-12/mission_a_domain_discovery/plots/01_career_mobility_and_consistency.png) — 이전 직장 수별 퇴사율 및 경계/정합성 점검 그룹 퇴사율
2. [02_promotion_stagnation.png](file:///C:/Github_public/kaggle-playground/2026-12/mission_a_domain_discovery/plots/02_promotion_stagnation.png) — 승진 경과 연수 구간별 퇴사율 및 근속×승진정체비율 히트맵
3. [03_relative_compensation_by_level.png](file:///C:/Github_public/kaggle-playground/2026-12/mission_a_domain_discovery/plots/03_relative_compensation_by_level.png) — 직급 내 상대 보상 5분위 및 직급×상대보상 히트맵
4. [04_workload_burnout_wlb_support.png](file:///C:/Github_public/kaggle-playground/2026-12/mission_a_domain_discovery/plots/04_workload_burnout_wlb_support.png) — 번아웃×몰입도 및 초과근무×상사지원 분위 히트맵
5. [05_ai_risk_by_role_and_tool.png](file:///C:/Github_public/kaggle-playground/2026-12/mission_a_domain_discovery/plots/05_ai_risk_by_role_and_tool.png) — AI 대체 위험도×도구 활용 여부 및 직무별 상위-하위 퇴사율 격차

---

## 8. 다음 단계 검증 권장 사항 (후보 발굴 이후 절차)
- 단변량 AUC/상관 강도가 낮더라도 **다변량 상호작용(특히 트리 모델에서의 대각선 분할 대체)** 효과는 별도 CV 실험으로만 판단할 수 있습니다.
- 그룹 통계 Feature(`F07~F09`, `F15`, `F18`, `F19`)는 누수 방지를 위해 폴드별 fit 파이프라인으로 구현해야 합니다.
- 중복 가능성이 매우 높은 쌍(예: `F07` vs `F08`)은 동일 모델에 중복 투입하기보다 성능 비교 후 선택적으로 실험할 것을 권장합니다.

*실행 소요 시간: 143.27초*
