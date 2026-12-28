# Feature 검증 프로토콜 (결과를 보기 전에 고정, 2026-12-21 16:35 작성)

이 문서는 1단계 큐를 시작한 직후, 어떤 결과도 나오기 전에 작성했습니다.
아래 기준은 결과를 본 뒤에 바꾸지 않습니다. 바꿔야 할 사정이 생기면 바꾼 이유와 시각을 이 문서 끝에 따로 적습니다.

## 1. 고정 조건

- 모델 설정: `catboost_pipeline/config.py` 기본값 그대로 (lr 0.08, depth 6, l2_leaf_reg 3, iterations 4000, 조기 종료 200, use_best_model, random_seed 42). **검증용으로 학습률 등 어떤 값도 바꾸지 않습니다.**
- 분할: StratifiedKFold 5-Fold, shuffle, random_state 42 (1·2단계). 기준 실행 `experiments/04_catboost_baseline`과 같은 Fold입니다.
- 비교 기준(baseline): 위 기준 실행의 Fold별 Validation AUC와 OOF AUC 0.835760.
- 평가 지표: Fold별 Validation AUC(`fold_results.csv`의 `final_valid_auc`), OOF AUC(`run_metadata.json`).

## 2. 후보 (사용자 지시로 5개로 축소)

경위: 자비스가 먼저 9개(Mission A 파생 후보 24개 중 아래 지표가 양수인 8개 + Mission B가 상호작용 가능성 '높음'으로 표시한 `department × uses_ai_tools_at_work` 1개)를 제안했고, 사용자가 그중 가장 강한 5개만 돌리라고 지시했습니다.

선정 기준: Mission A `feature_candidates.csv`의 `auc_strength_gain_vs_best_comp`(조합 값의 단독 구분력이 구성 원본 변수 중 가장 강한 것보다 얼마나 큰지) 상위 5개.

| ID | 이름 | 식 | gain |
|---|---|---|---:|
| F11 | burnout_minus_engagement | burnout_score − engagement_score | +0.0341 |
| F12 | strain_balance_index | burnout_score − 0.5·(engagement_score + work_life_balance_score) | +0.0257 |
| F20 | burnout_to_support_ratio | burnout_score / clip(manager_support_score, ≥1) | +0.0210 |
| F21 | overtime_unbuffered | overtime_hours_per_week / clip(manager_support_score, ≥1) | +0.0146 |
| F04 | avg_years_per_company | total_working_years / (num_prior_companies + 1) | +0.0138 |

5개 모두 한 행의 원본 값만으로 계산합니다. 타깃과 다른 행을 보지 않으므로 Fold별 fit이 필요 없고, 누수 경로가 구조적으로 없습니다.

## 3. 단계와 통과 기준

기호: Δ_k = (후보 실행 Fold k AUC) − (비교 대상 Fold k AUC), ΔOOF = OOF AUC 차이.

### 0단계 — 재현성 확인
같은 설정으로 Fold 1을 다시 학습해 기준 실행의 Fold 1 AUC(`final_valid_auc` 0.8358884179614371, best iteration 942, 1부터 센 값)와 같은지 봅니다.
- 같으면: 기준 실행의 Fold별 AUC를 그대로 비교 대상으로 씁니다.
- 다르면: 후보 판정을 멈추고, 이 환경에서 기준 실행(5 Fold 전체)을 새로 만들어 비교 대상으로 씁니다. (v2에서 구체화. 실제로는 재현되어 이 경로는 쓰지 않았습니다.)

### 잡음 기준선 — 가짜 Feature 2개
`null_perm_burnout_minus_engagement`, `null_perm_burnout_to_support_ratio`: 후보 값을 고정 seed로 행 순서만 섞어 타깃과의 관계를 끊은 열입니다.
의미 없는 열을 하나 더했을 때 생기는 Δ 범위를 잽니다.
- NULL_OOF = 두 가짜 Feature의 ΔOOF 중 큰 값
- NULL_MEAN = 두 가짜 Feature의 Fold 평균 Δ 중 큰 값

### 1단계 — 후보 하나씩 추가 (5회)
통과 조건 (셋 모두 만족):
1. 5개 Fold 모두 Δ_k > 0 (효과가 없다면 우연히 5개 모두 양수일 확률은 1/32 ≈ 3.1%)
2. ΔOOF > max(NULL_OOF, 0)
3. Fold 평균 Δ > max(NULL_MEAN, 0)

### 2단계 — 조합과 하나씩 빼기 (통과 후보가 2개 이상일 때)
- 통과 후보 전부를 함께 넣은 실행 1회.
- 통과 후보가 3개 이상이면 하나씩 뺀 실행을 후보 수만큼. 각 후보에 대해 Δ_k = (전부 넣은 실행) − (그 후보만 뺀 실행)으로 1단계와 같은 세 조건을 적용합니다. 통과 못 한 후보는 조합에서 뺍니다(빼도 성능이 떨어지지 않는다는 뜻이므로).
- 통과 후보가 2개면 "둘 다 넣은 실행"을 각 단독 실행과 1단계 기준으로 비교합니다.
- 최종 조합은 "전부 넣은 실행"이 기준선 대비 1단계 세 조건을 만족해야 합니다.

### 3단계 — 다른 분할에서 최종 확인
선별에 쓰지 않은 분할 seed 2027로 기준(원본 27개)과 최종 조합을 각각 운영 설정으로 학습합니다.
- 채택 조건: Δ_k > 0이 5개 Fold 중 5개, 그리고 ΔOOF > max(NULL_OOF, 0).
- 3단계를 통과해야만 Feature를 파이프라인 기본값(`DataConfig.extra_features`)에 넣습니다. 통과하지 못하면 기본값을 바꾸지 않습니다.

## 4. 알려진 한계 (미리 적어 둠)

- 조기 종료와 평가를 같은 Validation Fold로 합니다. 기준 실행도 같은 방식이라 비교는 공정하지만, 절대값은 조금 낙관적입니다. 3단계(다른 분할)가 이 낙관을 일부 걸러냅니다.
- 5-Fold 부호 검정은 검정력이 낮습니다. 효과가 아주 작은 Feature는 진짜 효과가 있어도 탈락할 수 있습니다. 이 프로토콜은 "확실히 오르는 것만 넣는다"는 사용자 지시에 맞춰 거짓 채택을 줄이는 쪽으로 설계했습니다.
- 후보를 Mission A 파생 후보 24개 중 5개로 줄인 것은 단변량 지표에 기댄 사전 선별입니다. 제외된 A 후보 19개와 Mission B 상호작용 후보 36개(같은 지표로 순위를 매길 수 없어 이번 순위에 들어가지 않음) 중에 CatBoost에서 도움이 되는 Feature가 있을 수 있습니다.
- 잡음 기준선은 가짜 Feature 2개뿐이라 잡음 분포의 꼬리를 충분히 재지 못합니다.

## 변경 기록

- 2026-12-21 17:05 — 0단계 결과 해석 정정 (통과 기준은 바꾸지 않음).
  `determinism_fold1.json`의 `"identical": false`는 확인 스크립트(`feature_validation/determinism_check.py`, 자비스 작성)가
  서로 다른 정의를 비교해서 나온 값입니다. ① best iteration: CatBoost `get_best_iteration()`은 0부터 세고(941),
  기준 실행의 942는 `trainer.py:240`에서 +1 한 값입니다. ② AUC: 기준 값으로 `best_valid_auc_during_training`(…372)을 넣었는데,
  판정에 쓰는 값은 `final_valid_auc`(…371)입니다. 정의를 맞추면 AUC 차이 0.0, best iteration 942 = 942로 같습니다.
  따라서 "같은 설정은 같은 결과를 재현한다"로 보고, 기준 실행의 Fold별 AUC를 비교 대상으로 그대로 씁니다.
  (판정 스크립트 `analyze.py`는 원래 JSON 값과 정의를 맞춘 비교 `aligned_check`를 함께 기록합니다.)
- 참고: 0단계 Fold 1 재학습은 1,342초가 걸렸습니다. 기준 실행의 Fold 1(700초)보다 약 2배 느립니다. 이 시간에는
  검토 담당 서브에이전트들이 같은 노트북에서 작업하고 있었습니다. 시간 차이는 결과(AUC)에는 영향을 주지 않습니다(재현 확인).

- 2026-12-21 18:35 — **통과 기준 v2 (더 엄격하게만 변경)**. 계기: 독립 검토 담당 서브에이전트가 ① 최소 효과 크기 조건이 없고
  ② 가짜 Feature 2개의 최댓값은 문턱으로 낮다(약 67퍼센타일)고 지적했습니다.
  - **바꾸기 전에 본 결과를 밝힙니다**: 검토 보고에 `null_F11` 결과(ΔOOF −3.73e-5, Fold 평균 Δ −3.69e-5, 양수 Fold 1/5,
    Fold별 Δ +9.38e-5, −9.38e-5, −2.42e-5, −3.94e-5, −1.21e-4)가 들어 있었습니다. **후보 5개의 결과는 하나도 보지 않았습니다**
    (변경 시점에 F11 실행이 진행 중이었고, 완료된 후보 실행은 0건).
  - **v2가 v1보다 엄격하기만 하다는 점**: v2를 통과하는 후보는 v1도 반드시 통과합니다(max|x| ≥ max(x, 0), 조건 추가만 있음).
    따라서 이 변경은 특정 후보를 살리는 방향으로 작용할 수 없습니다.
  - v2 통과 조건 (1·2단계, 넷 모두 만족):
    1. 5개 Fold 모두 Δ_k > 0 (변경 없음. 단, "우연히 1/32"는 Fold 간 독립을 가정한 근사치입니다. 같은 데이터에서 나온 Fold라 완전히 독립은 아닙니다)
    2. ΔOOF > NULL_ABS_OOF = 가짜 Feature들의 |ΔOOF| 중 최댓값 (v1: max(NULL_OOF, 0)). 잡음은 양쪽으로 생기므로 크기(절댓값)를 문턱으로 씁니다.
    3. Fold 평균 Δ > NULL_ABS_MEAN = 가짜 Feature들의 |Fold 평균 Δ| 중 최댓값 (v1: max(NULL_MEAN, 0))
    4. **신규**: 같은 699,689행의 OOF 예측으로 후보와 비교 대상의 AUC를 짝지어 비교하는 DeLong 검정에서 단측 p < 0.01.
       조건 2·3은 "학습이 흔들려서 생기는 잡음", 조건 4는 "평가 표본이 유한해서 생기는 잡음"을 걸러냅니다.
  - 2단계 해석 확정: 하나 빼기에서 탈락한 후보가 있으면, 남은 후보만으로 조합 실행을 **새로 돌리고** 그 결과로 최종 조건을 판정합니다.
  - 3단계: 조건 1·2·4를 적용합니다. 조건 2의 NULL_ABS_OOF는 1단계(seed 42)의 가짜 Feature 값을 빌려 씁니다(seed 2027에서 새로 재지 않음).
  - 재사용 안전장치: 판정 스크립트와 큐는 학습 설정(lr 0.08, depth 6, l2 3, iterations 4000, 조기 종료 200, random_seed 42, nrows 없음)과
    분할 seed·추가 Feature 이름이 기대와 다른 실행을 판정에 쓰지 않습니다.
  - `catboost_pipeline/features.py`는 검증이 끝날 때까지 수정하지 않습니다. 시작 시점 SHA-256:
    `bee93ce5ae267f21454a79e3d3cae4910e7e6c1eef35def71c99264d1bcbabd5` (최종 보고 때 다시 확인).
  - 알려진 한계 추가: 가짜 Feature `null_F20`이 큐의 마지막이라, 후보 5개가 끝나도 그것이 끝나야 최종 판정이 나옵니다.
    이미 돌고 있는 큐의 순서는 바꾸지 않았습니다(바꾸려면 진행 중인 F11 실행을 버려야 함).

---

# 1b단계 — 나머지 후보 4개 (2026-12-22 17:31 작성, 결과를 보기 전)

사용자 지시: "나머지 후보 4개를 같은 방식으로 검증해줘". 9개 제안 중 1단계에서 돌리지 않은 4개입니다.

| ID | 이름 | 식 | 비고 |
|---|---|---|---|
| F03 | job_change_rate | num_prior_companies / clip(total_working_years, ≥1) | 한 행 계산 |
| F05 | promo_stagnation_ratio | clip(years_since_promotion / clip(years_at_company, ≥0.5), 0, 1) | 한 행 계산 |
| F15 | ai_risk_z_within_role | (perceived_ai_job_risk − mean(·\|job_role)) / std(·\|job_role), ddof=1 | **Fold마다 학습 Fold 행으로만 평균·표준편차를 구함** |
| CC_018 | dept_x_ai_tools | department와 uses_ai_tools_at_work를 "부서\|True" 형태의 범주 하나로 합침 | **범주형** (CatBoost cat_features) |

- 설정·분할·비교 대상(기준 실행)·통과 조건 1~4는 v2 그대로입니다.
- **잡음 기준선 보강**: 기존 가짜 Feature 2개는 수치형이라, 범주형 열을 더할 때의 흔들림을 재지 못합니다. 그래서 `null_perm_dept_x_ai_tools`(CC_018 값을 행 순서만 섞은 범주형 열)를 하나 더 돌립니다. NULL_ABS_OOF·NULL_ABS_MEAN은 **세 가짜 Feature(null_F11, null_F20, null_CC018)의 절댓값 중 최댓값**입니다. 1단계보다 문턱이 같거나 높아지는 방향입니다.
- 1b단계에서 통과 후보가 2개 이상이면 2단계(조합·하나씩 빼기), 1개 이상이면 3단계(seed 2027)로 갑니다. 1단계 후보는 모두 탈락했으므로 조합 대상은 1b 통과 후보뿐입니다.
- 코드 변경: `features.py`에 F03·F05·CC_018 식, Fold별 통계 Feature(F15) 처리, 범주형 Feature 처리를 추가했고, `trainer.py`가 Fold마다 F15를 계산합니다. **Feature를 넣지 않은 축소 실행(Train 2만 행, 3-Fold)의 OOF·Test 예측·Fold 결과·중요도가 수정 전과 완전히 같음(최대 차이 0.0)을 확인했습니다.** F15의 Fold 통계 시험은 `feature_validation/test_fold_features.py`(전체 fit 값 = Mission A 정의, 검증·Test 값을 바꿔도 학습 Fold 통계 불변).
- 1단계 5개 식은 바꾸지 않았습니다. 1b 시작 시점 `features.py` SHA-256: `aeb15acee0099921b30998b0a3d9bffe25c69561f34f8259a48c88ce2bd84e8a`.
- **1b 검토 반영 (2026-12-22 17:40, 결과를 보기 전)**. 독립 검토 서브에이전트 판정: 조건부 수용(치명·중요 0건).
  - v2 절의 "`features.py`는 검증이 끝날 때까지 수정하지 않는다"는 약속은 **1단계 검증에 대한 것**이며, 1단계가 끝난 뒤(12-22 09:01) 1b 후보를 넣기 위해 풀었습니다. 1단계 5개 식은 바뀌지 않았습니다.
  - 1b 시작 시점 코드 SHA-256 (1b 최종 보고 때 다시 확인): `trainer.py` `d7a71e4e4bc9a68e19b2376015316ea0d514a5fb61e92571cac4576591b5de0c`, `data.py` `4c16ce71b31b1a45bd8b24dd3307c145da753113904735c51f6d9a9389b1cbc2`, `features.py` `aeb15acee0099921b30998b0a3d9bffe25c69561f34f8259a48c88ce2bd84e8a`. 수정 전 파일은 버전 관리가 없어 남아 있지 않습니다. "Feature 없음 = 수정 전과 같음"의 근거는 축소 실행 비교(차이 0.0, 비교에 쓴 임시 산출물은 지움)와 코드 경로 검토입니다.
  - 알려진 한계 추가: ① 가짜 Feature 3개는 같은 행 섞기 순서(seed 20261221)를 공유하고, null_F11과 null_F20은 원래 값끼리 상관 0.78이라 서로 독립된 잡음 표본이 아닙니다. 잡음 꼬리를 낮게 잴 수 있어 문턱이 느슨해지는 방향이지만, 조건 1(5개 Fold 모두 상승)과 조건 4(DeLong)가 따로 걸러 줍니다. ② 추가한 범주형 열은 Test 미관측 범주 검사를 거치지 않습니다(실측: Train·Test 모두 같은 16개 조합이라 영향 없음). 둘 다 큐 실행 중에는 학습 코드를 바꾸지 않기 위해 고치지 않았습니다.
  - 해석 주의: CC_018은 이미 범주형인 두 열을 합친 것이라 CatBoost가 학습 중 범주 조합을 스스로 만들 수 있습니다. 탈락하면 "상호작용이 없다"가 아니라 "CatBoost에는 중복이다"로 읽습니다.
- **1b 후속 단계의 잡음 기준선 확정 (2026-12-22 17:49, 결과를 보기 전)**: 1b 통과 후보로 2단계(조합·하나씩 빼기)나 3단계(seed 2027)를 돌리면, 조건 2·3의 문턱은 가짜 Feature **3개**(null_F11, null_F20, null_CC018)의 절댓값 최댓값을 씁니다. 현재 `analyze.py`의 stage2·stage3은 2개만 쓰므로, 해당 단계를 돌리기 전에 3개 기준으로 바꾸고 이 결정을 다시 확인합니다.
