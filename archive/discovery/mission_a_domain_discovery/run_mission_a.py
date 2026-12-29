# -*- coding: utf-8 -*-
"""
Mission A — 도메인 지식 기반 Feature 후보 발굴 (Kaggle Playground 2026-12)

절대 원칙:
- train.csv만 사용한다 (test.csv, sample_submission.csv 접근 금지).
- id는 예측 후보에서 제외한다.
- target(attrition)을 파생 Feature 계산에 직접/간접적으로 사용하지 않는다.
- 문서 미확인 컬럼의 의미는 데이터 분포 기반 추정으로 명확히 표기한다.
- 모든 결과 수치는 실제 실행 출력만 기록한다.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------------------
# 경로 및 시각화 설정
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "mission_a_domain_discovery"
PLOT_DIR = OUT_DIR / "plots"
TRAIN_PATH = BASE_DIR.parents[1] / "data" / "train.csv"

OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140


# ---------------------------------------------------------------------------
# 1. 전체 27개 입력 컬럼 분류 (id, attrition 제외)
# ---------------------------------------------------------------------------
COLUMN_TAXONOMY = [
    ("age", "인구통계/개인 배경", "numeric(int)", "직원 연령(세 추정, 정의 문서 미확인)"),
    ("gender", "인구통계/개인 배경", "categorical(str)", "성별(4개 범주, 소수 범주 존재)"),
    ("marital_status", "인구통계/개인 배경", "categorical(str)", "결혼 상태(3개 범주)"),
    ("education_level", "인구통계/개인 배경", "categorical(str)", "최종 학력(4개 서열형 범주)"),
    ("department", "직무/조직/근무형태", "categorical(str)", "소속 부서(8개 범주)"),
    ("job_role", "직무/조직/근무형태", "categorical(str)", "직무 역할(25개 범주, 일부 부서 중복 존재)"),
    ("job_level", "직무/조직/근무형태", "numeric(int)", "직급 단계(1~5 추정, 숫자가 클수록 상위 직급 추정)"),
    ("work_mode", "직무/조직/근무형태", "categorical(str)", "근무 형태(Hybrid/Onsite/Remote)"),
    ("years_at_company", "경력/이동성", "numeric(float)", "현 직장 근속 연수(년 추정, 정의 문서 미확인)"),
    ("total_working_years", "경력/이동성", "numeric(float)", "총 경력 연수(년 추정, 정의 문서 미확인)"),
    ("years_since_promotion", "경력/이동성", "numeric(float)", "최근 승진 이후 경과 연수(년 추정, 정의 문서 미확인)"),
    ("num_prior_companies", "경력/이동성", "numeric(int)", "이전 직장 수(정의 문서 미확인: 현 직장 제외 여부 및 twy-yac 정합성 점검 필요)"),
    ("monthly_income", "보상/인센티브", "numeric(int)", "월 소득(화폐 단위 미확인, 직급별 단조 증가 확인)"),
    ("stock_option_level", "보상/인센티브", "numeric(int)", "스톡옵션 등급(0~3)"),
    ("salary_hike_pct", "보상/인센티브", "numeric(float)", "급여 인상률(% 추정, 0.0~22.6)"),
    ("overtime_hours_per_week", "업무부담/근무환경", "numeric(float)", "주당 초과근무 시간(시간 추정)"),
    ("commute_minutes", "업무부담/근무환경", "numeric(int)", "통근 시간(분 추정, 편도/왕복 미확인)"),
    ("business_travel_days_per_year", "업무부담/근무환경", "numeric(int)", "연간 출장 일수(이봉 분포 관찰)"),
    ("burnout_score", "정서/지원/역량개발", "numeric(float)", "번아웃 점수(1~10, 높을수록 소진/퇴사율 상승 방향)"),
    ("engagement_score", "정서/지원/역량개발", "numeric(float)", "업무 몰입도 점수(1~10, 높을수록 몰입/퇴사율 하락 방향)"),
    ("work_life_balance_score", "정서/지원/역량개발", "numeric(float)", "워라밸 점수(1~10, 높을수록 양호/퇴사율 하락 방향)"),
    ("manager_support_score", "정서/지원/역량개발", "numeric(float)", "상사 지원 점수(1~10, 높을수록 지원 양호/퇴사율 하락 방향)"),
    ("training_hours", "정서/지원/역량개발", "numeric(int)", "교육 이수 시간(기간 단위 미확인, 0~49)"),
    ("performance_rating", "성과/평가", "numeric(int)", "성과 등급(2~5, 높을수록 고성과 방향)"),
    ("last_review_score", "성과/평가", "numeric(float)", "최근 평가 점수(2.9~10.0, performance_rating과 정적 관계)"),
    ("perceived_ai_job_risk", "AI 관련", "numeric(float)", "체감 AI 직무 대체 위험도(1~10, 높을수록 위험 인식 큼)"),
    ("uses_ai_tools_at_work", "AI 관련", "boolean", "업무상 AI 도구 사용 여부(True/False)"),
]


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 10:
        return np.nan
    xs, ys = x[mask], y[mask]
    if np.std(xs) == 0 or np.std(ys) == 0:
        return np.nan
    return float(spearmanr(xs, ys).statistic)


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 10:
        return np.nan
    xs, ys = x[mask], y[mask]
    if np.std(xs) == 0 or np.std(ys) == 0:
        return np.nan
    return float(np.corrcoef(xs, ys)[0, 1])


def safe_auc(y: np.ndarray, score: np.ndarray) -> float:
    mask = np.isfinite(y) & np.isfinite(score)
    if mask.sum() < 10:
        return np.nan
    ys, ss = y[mask], score[mask]
    if len(np.unique(ys)) < 2 or np.std(ss) == 0:
        return np.nan
    return float(roc_auc_score(ys, ss))


def bin_attrition_summary(series: pd.Series, y: np.ndarray, q: int = 5) -> dict[str, Any]:
    s = pd.to_numeric(series, errors="coerce")
    valid = s.notna() & np.isfinite(s)
    sv = s[valid]
    yv = y[valid.to_numpy()]
    if len(sv) == 0:
        return {"bins": [], "min_rate": np.nan, "max_rate": np.nan, "spread_pp": np.nan, "monotonic": "N/A"}

    try:
        bins = pd.qcut(sv, q=q, duplicates="drop")
    except ValueError:
        return {"bins": [], "min_rate": np.nan, "max_rate": np.nan, "spread_pp": np.nan, "monotonic": "N/A"}

    tmp = pd.DataFrame({"bin": bins.astype(str), "y": yv})
    order = [str(cat) for cat in bins.cat.categories]
    grp = tmp.groupby("bin", observed=True)["y"].agg(["count", "mean"]).reindex(order)

    rates = grp["mean"].to_numpy()
    diffs = np.diff(rates)
    if len(diffs) == 0:
        mono = "단일 구간"
    elif np.all(diffs >= -1e-4):
        mono = "단조 증가"
    elif np.all(diffs <= 1e-4):
        mono = "단조 감소"
    else:
        mono = "비단조(U자/역U자/혼합)"

    bin_list = [
        {"bin": idx, "count": int(row["count"]), "attrition_rate": round(float(row["mean"]), 5)}
        for idx, row in grp.iterrows()
    ]
    return {
        "bins": bin_list,
        "min_rate": float(np.nanmin(rates)),
        "max_rate": float(np.nanmax(rates)),
        "spread_pp": float((np.nanmax(rates) - np.nanmin(rates)) * 100.0),
        "monotonic": mono,
    }


def format_bins_compact(bins: list[dict[str, Any]]) -> str:
    if not bins:
        return "구간 산출 불가"
    return " | ".join(
        f"{b['bin']}: {b['attrition_rate']*100:.2f}%(n={b['count']:,})" for b in bins
    )


def compute_consistency_checks(df: pd.DataFrame, y: np.ndarray) -> list[dict[str, Any]]:
    base_rate = float(y.mean())
    rules = [
        ("years_at_company > total_working_years", df["years_at_company"] > df["total_working_years"], "현 직장 근속이 총 경력을 초과(합성 노이즈/기록 오류 의심)"),
        ("years_at_company == total_working_years", df["years_at_company"] == df["total_working_years"], "현 직장 근속과 총 경력이 동일"),
        ("years_since_promotion > years_at_company", df["years_since_promotion"] > df["years_at_company"], "승진 경과 기간이 현 직장 근속 초과(전 직장 승진 포함 또는 노이즈 가능)"),
        ("years_since_promotion == years_at_company", df["years_since_promotion"] == df["years_at_company"], "입사 후 승진 없음 추정 또는 동일 값"),
        ("years_since_promotion > total_working_years", df["years_since_promotion"] > df["total_working_years"], "승진 경과 기간이 총 경력 초과"),
        ("years_at_company == 0", df["years_at_company"] == 0, "현 직장 근속 0년(분모 0 방어 필수)"),
        ("total_working_years == 0", df["total_working_years"] == 0, "총 경력 0년(분모 0 방어 필수)"),
        ("years_since_promotion == 0", df["years_since_promotion"] == 0, "최근 승진 직후 또는 0년"),
        ("num_prior_companies == 0", df["num_prior_companies"] == 0, "이전 직장 수 0(정의상 twy==yac 기대하나 실제 불일치 다수 점검)"),
        ("num_prior_companies == 0 & (twy - yac) > 0", (df["num_prior_companies"] == 0) & ((df["total_working_years"] - df["years_at_company"]) > 0), "이전 직장 0인데 타 경력 연수 양수"),
        ("age - total_working_years < 18", (df["age"] - df["total_working_years"]) < 18, "추정 입직 연령 18세 미만"),
        ("age - total_working_years < 16", (df["age"] - df["total_working_years"]) < 16, "추정 입직 연령 16세 미만"),
        ("age - total_working_years < 20", (df["age"] - df["total_working_years"]) < 20, "추정 입직 연령 20세 미만"),
        ("work_mode == 'Remote' & commute_minutes > 0", (df["work_mode"] == "Remote") & (df["commute_minutes"] > 0), "원격근무이나 통근시간 양수(거주지-사무실 거리 가능)"),
        ("work_mode == 'Remote' & commute_minutes == 0", (df["work_mode"] == "Remote") & (df["commute_minutes"] == 0), "원격근무 & 통근시간 0"),
        ("overtime_hours_per_week == 0", df["overtime_hours_per_week"] == 0, "초과근무 0"),
        ("business_travel_days_per_year == 0", df["business_travel_days_per_year"] == 0, "연간 출장 0일"),
        ("training_hours == 0", df["training_hours"] == 0, "교육 시간 0"),
        ("salary_hike_pct == 0", df["salary_hike_pct"] == 0, "급여 인상률 0%"),
        ("gender in ['Non-binary', 'Prefer not to say']", df["gender"].isin(["Non-binary", "Prefer not to say"]), "소수 성별 범주 합계(표본 크기 확인)"),
        ("num_prior_companies >= 6", df["num_prior_companies"] >= 6, "이전 직장 6회 이상 소표본 구간"),
        ("num_prior_companies >= 7", df["num_prior_companies"] >= 7, "이전 직장 7회 이상 초소표본 구간"),
    ]
    rows = []
    for name, mask, note in rules:
        m = mask.to_numpy()
        cnt = int(m.sum())
        rate = float(y[m].mean()) if cnt > 0 else np.nan
        diff_pp = (rate - base_rate) * 100.0 if cnt > 0 else np.nan
        rows.append(
            {
                "check": name,
                "count": cnt,
                "pct_of_train": round(cnt / len(df) * 100.0, 4),
                "attrition_rate": round(rate, 5) if cnt > 0 else None,
                "diff_vs_overall_pp": round(diff_pp, 2) if cnt > 0 else None,
                "interpretation_note": note,
            }
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    print(f"[Mission A] Loading {TRAIN_PATH} ...")
    df = pd.read_csv(TRAIN_PATH)
    assert df.shape == (699689, 29), f"Unexpected shape: {df.shape}"
    assert "attrition" in df.columns and "id" in df.columns
    y = (df["attrition"] == "Yes").astype(np.int8).to_numpy()
    overall_rate = float(y.mean())
    n_rows = len(df)
    print(f"[Mission A] Loaded {n_rows:,} rows x {df.shape[1]} cols | Overall attrition={overall_rate*100:.4f}% (Yes={int(y.sum()):,}, No={int((1-y).sum()):,})")

    # -----------------------------------------------------------------------
    # 0. 결측치 / 기본 기술통계 / 정합성 점검
    # -----------------------------------------------------------------------
    missing_counts = {c: int(df[c].isna().sum()) for c in df.columns}
    total_missing = sum(missing_counts.values())
    consistency_rows = compute_consistency_checks(df, y)
    print(f"[Mission A] Total missing values: {total_missing}")

    # num_prior_companies vs prior_years 상세
    prior_years_raw = df["total_working_years"] - df["years_at_company"]
    npc_summary_df = (
        df.assign(prior_years=prior_years_raw, y=y)
        .groupby("num_prior_companies")
        .agg(
            count=("y", "size"),
            attrition_rate=("y", "mean"),
            prior_yr_min=("prior_years", "min"),
            prior_yr_median=("prior_years", "median"),
            prior_yr_mean=("prior_years", "mean"),
            prior_yr_max=("prior_years", "max"),
            frac_prior_yr_gt0=("prior_years", lambda s: float((s > 0).mean())),
            frac_prior_yr_eq0=("prior_years", lambda s: float((s == 0).mean())),
            frac_prior_yr_lt0=("prior_years", lambda s: float((s < 0).mean())),
            twy_median=("total_working_years", "median"),
            yac_median=("years_at_company", "median"),
        )
        .reset_index()
    )

    # education_level vs implied start age
    edu_start_age_df = (
        df.assign(start_age=df["age"] - df["total_working_years"], y=y)
        .groupby("education_level")
        .agg(
            count=("y", "size"),
            attrition_rate=("y", "mean"),
            start_age_min=("start_age", "min"),
            start_age_median=("start_age", "median"),
            start_age_mean=("start_age", "mean"),
            start_age_max=("start_age", "max"),
            income_median=("monthly_income", "median"),
        )
        .reset_index()
    )

    # work_mode vs commute_minutes
    wm_commute_df = (
        df.assign(y=y)
        .groupby("work_mode")
        .agg(
            count=("y", "size"),
            attrition_rate=("y", "mean"),
            commute_min=("commute_minutes", "min"),
            commute_median=("commute_minutes", "median"),
            commute_mean=("commute_minutes", "mean"),
            commute_max=("commute_minutes", "max"),
            frac_commute_eq0=("commute_minutes", lambda s: float((s == 0).mean())),
            overtime_mean=("overtime_hours_per_week", "mean"),
            wlb_mean=("work_life_balance_score", "mean"),
        )
        .reset_index()
    )

    # department x job_role check
    dept_role_pairs = int(df.groupby(["department", "job_role"]).size().shape[0])
    shared_roles = (
        df.groupby("job_role")["department"].nunique().loc[lambda s: s > 1].to_dict()
    )

    # -----------------------------------------------------------------------
    # 2. 파생 Feature 계산 (Target 미사용!)
    # -----------------------------------------------------------------------
    print("[Mission A] Computing 24 domain-driven feature candidates (zero target usage)...")
    # Train-only 그룹 통계(Feature만 사용) — 실제 CV 시 Train Fold fit 필요
    lvl_med_inc = df.groupby("job_level")["monthly_income"].transform("median")
    lvl_mean_inc = df.groupby("job_level")["monthly_income"].transform("mean")
    lvl_std_inc = df.groupby("job_level")["monthly_income"].transform("std").replace(0, np.nan)

    dl_mean_inc = df.groupby(["department", "job_level"])["monthly_income"].transform("mean")
    dl_std_inc = df.groupby(["department", "job_level"])["monthly_income"].transform("std").replace(0, np.nan)
    dl_count = df.groupby(["department", "job_level"])["monthly_income"].transform("size")

    role_mean_ai = df.groupby("job_role")["perceived_ai_job_risk"].transform("mean")
    role_std_ai = df.groupby("job_role")["perceived_ai_job_risk"].transform("std").replace(0, np.nan)

    rev_z = (df["last_review_score"] - df["last_review_score"].mean()) / df["last_review_score"].std()
    hike_z = (df["salary_hike_pct"] - df["salary_hike_pct"].mean()) / df["salary_hike_pct"].std()
    inc_z_lvl = (df["monthly_income"] - lvl_mean_inc) / lvl_std_inc
    effective_commute = df["commute_minutes"] * (df["work_mode"] != "Remote").astype(float)

    cand_defs: list[dict[str, Any]] = [
        {
            "id": "F01",
            "name": "prior_years",
            "hypothesis_id": "H01",
            "cols": ["total_working_years", "years_at_company"],
            "formula": "total_working_years - years_at_company (원본; 음수 발생 건수 점검 후 분석 시 0 클리핑 병행 권장)",
            "series": df["total_working_years"] - df["years_at_company"],
            "boundary_note": f"음수(yac>twy) {(df['years_at_company'] > df['total_working_years']).sum():,}건, 0값 {(df['years_at_company'] == df['total_working_years']).sum():,}건",
            "domain_basis": "현 직장 이전 경력이 길수록 외부 직장 경험/네트워크가 풍부하여 이직 시장 접근성이 높거나, 반대로 경력 안정성이 높을 수 있음",
            "limitation": "num_prior_companies==0 행의 97.5%에서도 양수 값이 관찰되어 공식 정의/노이즈 여부 추가 확인 필요",
        },
        {
            "id": "F02",
            "name": "tenure_share",
            "hypothesis_id": "H01",
            "cols": ["years_at_company", "total_working_years"],
            "formula": "clip(years_at_company / clip(total_working_years, lower=0.5), 0.0, 1.0)",
            "series": (df["years_at_company"] / df["total_working_years"].clip(lower=0.5)).clip(0.0, 1.0),
            "boundary_note": f"twy<0.5 클리핑 대상 {(df['total_working_years'] < 0.5).sum():,}건, raw 비율>1.0 {(df['years_at_company'] > df['total_working_years']).sum():,}건",
            "domain_basis": "전체 경력 중 현 직장 비중이 낮을수록 잦은 이동 경향을 보이며, 비중이 높을수록 조직 정착도가 높을 수 있음",
            "limitation": "신입(총 경력 짧음)은 근속이 짧아도 비율이 1.0 근처로 높아 경력 연수와 교란됨",
        },
        {
            "id": "F03",
            "name": "job_change_rate",
            "hypothesis_id": "H01",
            "cols": ["num_prior_companies", "total_working_years"],
            "formula": "num_prior_companies / clip(total_working_years, lower=1.0)",
            "series": df["num_prior_companies"] / df["total_working_years"].clip(lower=1.0),
            "boundary_note": f"twy<1.0 클리핑 대상 {(df['total_working_years'] < 1.0).sum():,}건, npc==0 {(df['num_prior_companies'] == 0).sum():,}건",
            "domain_basis": "연간 직장 이동 횟수가 높을수록(잡호핑 성향) 현 직장에서도 조기 이탈 가능성이 높다는 HR 가설",
            "limitation": "num_prior_companies의 현 직장 포함 여부 미확인; 경력 초기에 분모가 작아 과대 추정 위험",
        },
        {
            "id": "F04",
            "name": "avg_years_per_company",
            "hypothesis_id": "H01",
            "cols": ["total_working_years", "num_prior_companies"],
            "formula": "total_working_years / (num_prior_companies + 1.0) [가정: 현 직장 제외 카운트]",
            "series": df["total_working_years"] / (df["num_prior_companies"] + 1.0),
            "boundary_note": f"분모 0 불가(최소 1); npc>=7 초소표본 {(df['num_prior_companies'] >= 7).sum():,}건",
            "domain_basis": "평균 직장 재직기간이 짧을수록 장기 정착 성향이 낮아 퇴사율이 높을 수 있음",
            "limitation": "num_prior_companies 공식 정의 미확인(현 직장 포함 시 +1 불필요). npc==0에서도 twy-yac>0 다수 존재",
        },
        {
            "id": "F05",
            "name": "promo_stagnation_ratio",
            "hypothesis_id": "H02",
            "cols": ["years_since_promotion", "years_at_company"],
            "formula": "clip(years_since_promotion / clip(years_at_company, lower=0.5), 0.0, 1.0)",
            "series": (df["years_since_promotion"] / df["years_at_company"].clip(lower=0.5)).clip(0.0, 1.0),
            "boundary_note": f"yac<0.5 {(df['years_at_company'] < 0.5).sum():,}건, raw ysp>yac {(df['years_since_promotion'] > df['years_at_company']).sum():,}건, ysp==yac {(df['years_since_promotion'] == df['years_at_company']).sum():,}건",
            "domain_basis": "근속기간 대비 승진 없이 보낸 비율이 높을수록 경력 성장 정체감이 커져 이탈 동인이 강해질 수 있음",
            "limitation": "신규 입사자(yac 작음)는 승진 전이라도 비율이 1.0이 되어 진짜 장기 정체자와 혼재됨",
        },
        {
            "id": "F06",
            "name": "promo_gap_per_level",
            "hypothesis_id": "H02",
            "cols": ["years_since_promotion", "job_level"],
            "formula": "years_since_promotion * job_level",
            "series": df["years_since_promotion"] * df["job_level"],
            "boundary_note": f"ysp==0 {(df['years_since_promotion'] == 0).sum():,}건; 직급 5(최상위 추정)는 구조적으로 승진 여지가 적을 수 있음",
            "domain_basis": "동일한 승진 대기 연수라도 상위 직급에서는 다음 직급 진입 경쟁·정체 스트레스가 다를 수 있음(또는 반대로 고직급은 승진 주기가 원래 김)",
            "limitation": "job_level이 클수록 퇴사율이 낮은지 높은지와 상호작용하므로 단순 곱셈이 신호를 상쇄할 가능성 있음",
        },
        {
            "id": "F07",
            "name": "income_ratio_job_level",
            "hypothesis_id": "H03",
            "cols": ["monthly_income", "job_level"],
            "formula": "monthly_income / median(monthly_income | job_level) [Train-only fit, Target 미사용]",
            "series": df["monthly_income"] / lvl_med_inc,
            "boundary_note": f"직급별 최소 표본 수 {int(df['job_level'].value_counts().min()):,}건(충분); CV 시 Train fold fit 필수",
            "domain_basis": "동일 직급 중앙값 대비 저보상 직원은 내부 공정성 불만으로 퇴사율이 높고, 고보상 직원은 잔류 유인이 큼",
            "limitation": "부서·직무별 시장 임금 차이를 반영하지 못함(예: Engineering vs Customer Support)",
        },
        {
            "id": "F08",
            "name": "income_z_job_level",
            "hypothesis_id": "H03",
            "cols": ["monthly_income", "job_level"],
            "formula": "(monthly_income - mean(income|job_level)) / std(income|job_level) [Train-only fit, Target 미사용]",
            "series": inc_z_lvl,
            "boundary_note": f"직급별 std 범위 [{float(df.groupby('job_level')['monthly_income'].std().min()):.1f}, {float(df.groupby('job_level')['monthly_income'].std().max()):.1f}]; CV 시 Train fold fit 필수",
            "domain_basis": "직급별 임금 분포의 퍼짐을 표준화하여 상대적 위치 차이를 비교",
            "limitation": "income_ratio_job_level과 거의 동일한 정보를 담고 있을 가능성이 높음(중복 주의)",
        },
        {
            "id": "F09",
            "name": "income_z_dept_level",
            "hypothesis_id": "H03",
            "cols": ["monthly_income", "department", "job_level"],
            "formula": "(monthly_income - mean(income|dept,level)) / std(income|dept,level) [Train-only fit, Target 미사용]",
            "series": (df["monthly_income"] - dl_mean_inc) / dl_std_inc,
            "boundary_note": f"(부서, 직급) 40개 그룹 중 최소 표본 수 {int(dl_count.min()):,}건; CV 시 Train fold fit 필수",
            "domain_basis": "직무 성격이 다른 부서 간 임금 격차를 통제해 실질 동료 대비 상대 보상을 측정",
            "limitation": "소표본 부서(HR 등)의 특정 직급에서는 fold 분할 시 분산 추정 변동성 주의",
        },
        {
            "id": "F10",
            "name": "annual_hike_amt_est",
            "hypothesis_id": "H03",
            "cols": ["monthly_income", "salary_hike_pct"],
            "formula": "monthly_income * (salary_hike_pct / 100.0)",
            "series": df["monthly_income"] * (df["salary_hike_pct"] / 100.0),
            "boundary_note": f"salary_hike_pct==0 {(df['salary_hike_pct'] == 0).sum():,}건; 인상 전/후 기준 급여 정의 미확인",
            "domain_basis": "동일한 인상률(%)이라도 체감하는 절대 보상 증가액이 클수록 만족/잔류 유인이 커질 수 있음",
            "limitation": "직급 및 기본 월소득과 강한 공선성이 발생할 수 있으며, 인상률 자체와 별도 신호인지 검증 필요",
        },
        {
            "id": "F11",
            "name": "burnout_minus_engagement",
            "hypothesis_id": "H04",
            "cols": ["burnout_score", "engagement_score"],
            "formula": "burnout_score - engagement_score",
            "series": df["burnout_score"] - df["engagement_score"],
            "boundary_note": "두 지표 모두 관측 범위 1.0~10.0으로 척도 동일 추정(문서 미확인)",
            "domain_basis": "소진은 높고 몰입은 낮은 심리적 괴리(탈진·냉소 상태)가 클수록 자발적 퇴사 의도가 강해짐",
            "limitation": "선형 결합이므로 트리 모델에서 단일 변수 분할로 이미 포착 가능한지, 비대칭 가중치가 더 나은지 CV 검증 필요",
        },
        {
            "id": "F12",
            "name": "strain_balance_index",
            "hypothesis_id": "H04",
            "cols": ["burnout_score", "engagement_score", "work_life_balance_score"],
            "formula": "burnout_score - 0.5 * (engagement_score + work_life_balance_score)",
            "series": df["burnout_score"] - 0.5 * (df["engagement_score"] + df["work_life_balance_score"]),
            "boundary_note": "세 지표 모두 1.0~10.0(work_life_balance 최대 9.9), 결측 없음",
            "domain_basis": "번아웃 부담을 몰입도와 워라밸의 평균 완충 자원과 대조해 순 심리 스트레인을 단일 축으로 요약",
            "limitation": "가중치(0.5, 0.5)는 임의 도메인 가정이며, 지표 간 분산 차이로 실제 기여도가 다를 수 있음",
        },
        {
            "id": "F13",
            "name": "overtime_burnout_product",
            "hypothesis_id": "H04",
            "cols": ["overtime_hours_per_week", "burnout_score"],
            "formula": "overtime_hours_per_week * burnout_score",
            "series": df["overtime_hours_per_week"] * df["burnout_score"],
            "boundary_note": f"overtime==0 {(df['overtime_hours_per_week'] == 0).sum():,}건; 우측 꼬리 극단값 존재(max overtime={df['overtime_hours_per_week'].max():.1f})",
            "domain_basis": "장시간 초과근무와 높은 번아웃이 동시에 발생할 때 퇴사 위험이 승수적으로 증폭될 수 있음",
            "limitation": "번아웃 단독 또는 초과근무 단독 대비 비선형 상호작용 이득이 있는지 CV로 확인 필요",
        },
        {
            "id": "F14",
            "name": "ai_risk_no_tool_flag",
            "hypothesis_id": "H05",
            "cols": ["perceived_ai_job_risk", "uses_ai_tools_at_work"],
            "formula": "perceived_ai_job_risk * (1 - int(uses_ai_tools_at_work))",
            "series": df["perceived_ai_job_risk"] * (~df["uses_ai_tools_at_work"]).astype(float),
            "boundary_note": f"uses_ai_tools_at_work==True {(df['uses_ai_tools_at_work']).sum():,}건(0으로 매핑), False {(~df['uses_ai_tools_at_work']).sum():,}건",
            "domain_basis": "AI 대체 위험을 높게 느끼면서 정작 업무에서 AI 도구를 활용하지 못하는 직원은 적응 불안으로 퇴사율이 높을 수 있음",
            "limitation": "도구 사용자는 모두 0으로 붕괴되므로 AI 도구를 쓰면서 위험도를 높게 느끼는 집단의 차이를 가릴 수 있음",
        },
        {
            "id": "F15",
            "name": "ai_risk_z_within_role",
            "hypothesis_id": "H05",
            "cols": ["perceived_ai_job_risk", "job_role"],
            "formula": "(perceived_ai_job_risk - mean(ai_risk|job_role)) / std(ai_risk|job_role) [Train-only fit, Target 미사용]",
            "series": (df["perceived_ai_job_risk"] - role_mean_ai) / role_std_ai,
            "boundary_note": f"25개 직무 중 최소 표본 수 {int(df['job_role'].value_counts().min()):,}건(Recruiter); CV 시 Train fold fit 필수",
            "domain_basis": "같은 직무 동료 평균보다 유독 AI 대체 위험을 크게 느끼는 개인적 위기감을 포착",
            "limitation": "직무 간 절대 AI 위험도 수준(팀 전체 구조조정 불안) 정보를 제거해버릴 수 있음",
        },
        {
            "id": "F16",
            "name": "effective_commute_minutes",
            "hypothesis_id": "H06",
            "cols": ["commute_minutes", "work_mode"],
            "formula": "commute_minutes * (work_mode != 'Remote')",
            "series": effective_commute,
            "boundary_note": f"Remote이면서 commute_minutes>0인 행 {((df['work_mode'] == 'Remote') & (df['commute_minutes'] > 0)).sum():,}건을 0으로 처리",
            "domain_basis": "원격근무자는 물리적 출퇴근 부담이 거의 없으므로 실제 출근하는 Hybrid/Onsite 직원의 통근 시간만 부담으로 반영",
            "limitation": "Hybrid는 매일 출근하지 않는데 Onsite와 동일 가중(1.0)을 적용함; Remote의 commute_minutes 자체가 잔류 거리 신호일 수도 있음",
        },
        {
            "id": "F17",
            "name": "mobility_burden_index",
            "hypothesis_id": "H06",
            "cols": ["commute_minutes", "work_mode", "business_travel_days_per_year"],
            "formula": "effective_commute_minutes / 60.0 + business_travel_days_per_year / 20.0",
            "series": effective_commute / 60.0 + df["business_travel_days_per_year"] / 20.0,
            "boundary_note": "출장일수는 이봉 분포(약 5~7일 / 20~24일 피크); 환산 가중치(60분, 20일)는 도메인 가정",
            "domain_basis": "일상 통근 부담과 연간 출장 부담이 중첩되면 시간·체력 소모가 누적되어 이탈 가능성이 높아질 수 있음",
            "limitation": "출장이 보상/커리어 기회로 작용하는 직무(Sales 등)에서는 방향이 반대이거나 상쇄될 수 있음",
        },
        {
            "id": "F18",
            "name": "perf_vs_hike_gap",
            "hypothesis_id": "H07",
            "cols": ["last_review_score", "salary_hike_pct"],
            "formula": "z(last_review_score) - z(salary_hike_pct) [Train-only fit, Target 미사용]",
            "series": rev_z - hike_z,
            "boundary_note": "양수=평가 점수 대비 인상률 낮음(과소보상 괴리), 음수=평가 대비 인상률 높음",
            "domain_basis": "높은 평가에도 불구하고 낮은 급여 인상을 받은 직원은 외부 이직 유인이 커질 수 있음(핵심 인재 이탈 가설)",
            "limitation": "실제 데이터에서 저성과자의 퇴사율이 전반적으로 훨씬 높다면 '과소보상 고성과' 효과가 전체 상관계수에서 가려질 수 있음",
        },
        {
            "id": "F19",
            "name": "perf_vs_income_z_gap",
            "hypothesis_id": "H07",
            "cols": ["last_review_score", "monthly_income", "job_level"],
            "formula": "z(last_review_score) - income_z_job_level [Train-only fit, Target 미사용]",
            "series": rev_z - inc_z_lvl,
            "boundary_note": "두 항목 모두 평균 0, 표준편차 1 기반 표준화(직급 내 소득 z-score 사용)",
            "domain_basis": "최근 평가 수준은 높은데 같은 직급 내 급여 위치가 낮은 직원의 보상 불균형 측정",
            "limitation": "근속기간이 짧아 급여가 아직 낮은 고성과 신입과 장기 저보상 직원이 혼합될 수 있음",
        },
        {
            "id": "F20",
            "name": "burnout_to_support_ratio",
            "hypothesis_id": "H08",
            "cols": ["burnout_score", "manager_support_score"],
            "formula": "burnout_score / clip(manager_support_score, lower=1.0)",
            "series": df["burnout_score"] / df["manager_support_score"].clip(lower=1.0),
            "boundary_note": f"manager_support_score 최소 {df['manager_support_score'].min():.1f} (1.0 미만 없음, 분모 0 불가)",
            "domain_basis": "번아웃이 높더라도 상사 지원이 충분하면 완충되지만, 상사 지원마저 낮을 경우 퇴사 위험이 급증한다는 직무요구-자원(JD-R) 가설",
            "limitation": "비율 형태는 분모가 작을 때(1~2점) 값이 급등해 꼬리 분포가 두꺼워짐",
        },
        {
            "id": "F21",
            "name": "overtime_unbuffered",
            "hypothesis_id": "H08",
            "cols": ["overtime_hours_per_week", "manager_support_score"],
            "formula": "overtime_hours_per_week / clip(manager_support_score, lower=1.0)",
            "series": df["overtime_hours_per_week"] / df["manager_support_score"].clip(lower=1.0),
            "boundary_note": f"manager_support_score 최소 {df['manager_support_score'].min():.1f}, overtime==0 {(df['overtime_hours_per_week'] == 0).sum():,}건",
            "domain_basis": "상사 지원이 부족한 상태에서 감당하는 초과근무는 자발적 몰입이 아닌 강제 부담으로 인식되어 퇴사를 촉진할 수 있음",
            "limitation": "비율 분모의 극단값 민감도 존재; log 변환 또는 단순 차감/트리 분할과 비교 필요",
        },
        {
            "id": "F22",
            "name": "level_per_career_year",
            "hypothesis_id": "H09",
            "cols": ["job_level", "total_working_years"],
            "formula": "job_level / clip(total_working_years, lower=1.0)",
            "series": df["job_level"] / df["total_working_years"].clip(lower=1.0),
            "boundary_note": f"total_working_years<1.0 클리핑 대상 {(df['total_working_years'] < 1.0).sum():,}건",
            "domain_basis": "총 경력 연수 대비 직급이 빠르게 상승한(고속 승진) 직원은 만족도 또는 외부 스카우트 유인이 일반 직원과 다를 수 있음",
            "limitation": "직급(1~5)은 상한이 존재하므로 경력이 길수록 기계적으로 값이 낮아지는 천장 효과 발생",
        },
        {
            "id": "F23",
            "name": "implied_career_start_age",
            "hypothesis_id": "H09",
            "cols": ["age", "total_working_years"],
            "formula": "age - total_working_years",
            "series": df["age"] - df["total_working_years"],
            "boundary_note": f"18세 미만 {((df['age'] - df['total_working_years']) < 18).sum():,}건, 16세 미만 {((df['age'] - df['total_working_years']) < 16).sum():,}건, 최솟값 {(df['age'] - df['total_working_years']).min():.1f}",
            "domain_basis": "조기 입직자 vs 늦은 입직자/경력 단절자의 경력 궤적 차이를 포착(연령·경력 결합)",
            "limitation": "학력별 중앙값이 21.1~21.6세로 거의 동일해, 현실적 학력-입직연령 관계가 합성 데이터에서 약하거나 노이즈가 클 가능성 있음",
        },
        {
            "id": "F24",
            "name": "stock_training_retention_idx",
            "hypothesis_id": "H10",
            "cols": ["stock_option_level", "training_hours"],
            "formula": "(stock_option_level + 1.0) * log1p(training_hours)",
            "series": (df["stock_option_level"] + 1.0) * np.log1p(df["training_hours"]),
            "boundary_note": f"stock==0 {(df['stock_option_level'] == 0).sum():,}건(+1 오프셋으로 교육시간 신호 보존), training==0 {(df['training_hours'] == 0).sum():,}건",
            "domain_basis": "장기 보상(스톡옵션)과 역량 개발 투자(교육시간)가 함께 높을수록 조직 정착 유인이 강할 수 있음",
            "limitation": "개별 변수(stock_option_level, training_hours)의 효과가 다를 경우 곱셈 결합이 신호를 희석할 수 있음",
        },
    ]

    # 구성 Feature 및 전체 원시 수치형/불리언 컬럼의 단변량 AUC/상관 캐시
    raw_stats_cache: dict[str, dict[str, float]] = {}
    all_raw_check = list(dict.fromkeys(
        [c for c, _, t, _ in COLUMN_TAXONOMY if t.startswith("numeric") or t == "boolean"]
        + [col for cd in cand_defs for col in cd["cols"]]
    ))
    for c in all_raw_check:
        if c in raw_stats_cache:
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            vals = df[c].astype(float).to_numpy()
            auc_c = safe_auc(y, vals)
            raw_stats_cache[c] = {
                "auc": auc_c,
                "auc_strength": abs(auc_c - 0.5) if np.isfinite(auc_c) else np.nan,
                "spearman": safe_spearman(vals, y),
                "pearson": safe_pearson(vals, y),
            }
        else:
            raw_stats_cache[c] = {"auc": np.nan, "auc_strength": np.nan, "spearman": np.nan, "pearson": np.nan}

    candidate_rows = []
    candidate_details = {}
    for cd in cand_defs:
        s = pd.to_numeric(cd["series"], errors="coerce")
        arr = s.to_numpy(dtype=float)
        n_valid = int(np.isfinite(arr).sum())
        n_miss = int(len(arr) - n_valid)
        sp_r = safe_spearman(arr, y)
        pe_r = safe_pearson(arr, y)
        auc = safe_auc(y, arr)
        auc_str = abs(auc - 0.5) if np.isfinite(auc) else np.nan
        bsum = bin_attrition_summary(s, y, q=5)

        # 구성 Feature 대비 중복성 점검
        max_sp_comp, max_sp_name = 0.0, "-"
        max_pe_comp, max_pe_name = 0.0, "-"
        best_comp_auc_str, best_comp_name = np.nan, "-"
        for col in cd["cols"]:
            if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
                c_arr = df[col].astype(float).to_numpy()
                r_sp = abs(safe_spearman(arr, c_arr))
                r_pe = abs(safe_pearson(arr, c_arr))
                if np.isfinite(r_sp) and r_sp > max_sp_comp:
                    max_sp_comp, max_sp_name = r_sp, col
                if np.isfinite(r_pe) and r_pe > max_pe_comp:
                    max_pe_comp, max_pe_name = r_pe, col
                cs = raw_stats_cache[col]["auc_strength"]
                if np.isfinite(cs) and (not np.isfinite(best_comp_auc_str) or cs > best_comp_auc_str):
                    best_comp_auc_str, best_comp_name = cs, col

        auc_gain = (auc_str - best_comp_auc_str) if (np.isfinite(auc_str) and np.isfinite(best_comp_auc_str)) else np.nan
        if max_sp_comp >= 0.90:
            redundancy_flag = f"매우 높음(max |Spearman|={max_sp_comp:.3f}, {max_sp_name})"
        elif max_sp_comp >= 0.75:
            redundancy_flag = f"높음(max |Spearman|={max_sp_comp:.3f}, {max_sp_name})"
        elif max_sp_comp >= 0.50:
            redundancy_flag = f"중간(max |Spearman|={max_sp_comp:.3f}, {max_sp_name})"
        else:
            redundancy_flag = f"낮음(max |Spearman|={max_sp_comp:.3f}, {max_sp_name})"

        observed_txt = (
            f"n={n_valid:,}, AUC={auc:.4f}(강도 {auc_str:.4f}, 최고 구성변수 {best_comp_name} 대비 {auc_gain:+.4f}), "
            f"Spearman={sp_r:+.4f}, Pearson={pe_r:+.4f}, "
            f"5분위 퇴사율 폭={bsum['spread_pp']:.2f}%p({bsum['monotonic']})"
        )

        # 추가 검증 필요 여부 판단 (채택 확정 아님!)
        if np.isfinite(auc_gain) and auc_gain > 0.005:
            verify_flag = "예 (CV 상호작용/이득 검증 필요)"
        elif max_sp_comp >= 0.90:
            verify_flag = "예 (단일 변수 대체/중복 제거 검토 필요)"
        else:
            verify_flag = "예 (비선형·다변량 CV 기여도 검증 필요)"

        row = {
            "후보 ID": cd["id"],
            "후보 이름": cd["name"],
            "도메인 가설": cd["hypothesis_id"],
            "사용 컬럼": ", ".join(cd["cols"]),
            "계산 방식": cd["formula"],
            "가설의 근거": cd["domain_basis"],
            "데이터에서 관찰된 결과": observed_txt,
            "기존 Feature와의 중복 가능성": redundancy_flag,
            "잠재적 한계": f"{cd['limitation']} | 경계/이상값: {cd['boundary_note']}",
            "추가 검증 필요 여부": verify_flag,
            # 정량 수치 별도 컬럼
            "n_valid": n_valid,
            "n_missing": n_miss,
            "min": round(float(np.nanmin(arr)), 4),
            "p25": round(float(np.nanpercentile(arr, 25)), 4),
            "median": round(float(np.nanmedian(arr)), 4),
            "p75": round(float(np.nanpercentile(arr, 75)), 4),
            "max": round(float(np.nanmax(arr)), 4),
            "mean": round(float(np.nanmean(arr)), 4),
            "std": round(float(np.nanstd(arr)), 4),
            "spearman_with_target": round(sp_r, 5),
            "pearson_with_target": round(pe_r, 5),
            "univariate_roc_auc": round(auc, 5),
            "auc_strength": round(auc_str, 5),
            "best_component": best_comp_name,
            "best_component_auc_strength": round(best_comp_auc_str, 5) if np.isfinite(best_comp_auc_str) else None,
            "auc_strength_gain_vs_best_comp": round(auc_gain, 5) if np.isfinite(auc_gain) else None,
            "max_abs_spearman_vs_comp": round(max_sp_comp, 4),
            "max_abs_pearson_vs_comp": round(max_pe_comp, 4),
            "q5_spread_pp": round(bsum["spread_pp"], 2),
            "q5_monotonicity": bsum["monotonic"],
            "q5_bins_detail": format_bins_compact(bsum["bins"]),
        }
        candidate_rows.append(row)
        candidate_details[cd["id"]] = bsum

    cand_df = pd.DataFrame(candidate_rows)
    cand_df.to_csv(OUT_DIR / "feature_candidates.csv", index=False, encoding="utf-8-sig")
    print(f"[Mission A] Saved feature_candidates.csv ({len(cand_df)} candidates)")

    # -----------------------------------------------------------------------
    # 3. 범주형 × 수치형 교차 가설 정량 점검 (특히 AI, 근무형태/통근, 상사지원×업무부담)
    # -----------------------------------------------------------------------
    df_ana = df.copy()
    df_ana["y"] = y
    df_ana["ai_q"] = pd.qcut(df_ana["perceived_ai_job_risk"], q=4, labels=["Q1(낮음)", "Q2", "Q3", "Q4(높음)"])

    # AI risk x uses_ai_tools_at_work
    ai_tool_ct = (
        df_ana.groupby(["uses_ai_tools_at_work", "ai_q"], observed=True)["y"]
        .agg(["count", "mean"])
        .reset_index()
    )
    ai_tool_spread = {}
    for tool_val in [False, True]:
        sub = ai_tool_ct[ai_tool_ct["uses_ai_tools_at_work"] == tool_val].set_index("ai_q")
        q1_r = float(sub.loc["Q1(낮음)", "mean"])
        q4_r = float(sub.loc["Q4(높음)", "mean"])
        ai_tool_spread[str(tool_val)] = {
            "n_total": int(sub["count"].sum()),
            "overall_rate": round(float(df_ana.loc[df_ana["uses_ai_tools_at_work"] == tool_val, "y"].mean()), 5),
            "q1_rate": round(q1_r, 5),
            "q4_rate": round(q4_r, 5),
            "q4_minus_q1_pp": round((q4_r - q1_r) * 100.0, 2),
        }

    # AI risk x department
    ai_dept_rows = []
    for dept, g in df_ana.groupby("department"):
        q1 = g[g["ai_q"] == "Q1(낮음)"]["y"]
        q4 = g[g["ai_q"] == "Q4(높음)"]["y"]
        ai_dept_rows.append(
            {
                "department": dept,
                "n_total": int(len(g)),
                "mean_ai_risk": round(float(g["perceived_ai_job_risk"].mean()), 3),
                "overall_rate": round(float(g["y"].mean()), 5),
                "n_q1": int(len(q1)),
                "rate_q1": round(float(q1.mean()), 5),
                "n_q4": int(len(q4)),
                "rate_q4": round(float(q4.mean()), 5),
                "q4_minus_q1_pp": round(float((q4.mean() - q1.mean()) * 100.0), 2),
                "small_sample_warn": bool(min(len(q1), len(q4)) < 1000),
            }
        )
    ai_dept_df = pd.DataFrame(ai_dept_rows).sort_values("q4_minus_q1_pp", ascending=False)

    # AI risk x job_role (25개 전체)
    ai_role_rows = []
    for role, g in df_ana.groupby("job_role"):
        q1 = g[g["ai_q"] == "Q1(낮음)"]["y"]
        q4 = g[g["ai_q"] == "Q4(높음)"]["y"]
        ai_role_rows.append(
            {
                "job_role": role,
                "n_total": int(len(g)),
                "mean_ai_risk": round(float(g["perceived_ai_job_risk"].mean()), 3),
                "overall_rate": round(float(g["y"].mean()), 5),
                "n_q1": int(len(q1)),
                "rate_q1": round(float(q1.mean()), 5),
                "n_q4": int(len(q4)),
                "rate_q4": round(float(q4.mean()), 5),
                "q4_minus_q1_pp": round(float((q4.mean() - q1.mean()) * 100.0), 2),
                "small_sample_warn": bool(min(len(q1), len(q4)) < 1000),
            }
        )
    ai_role_df = pd.DataFrame(ai_role_rows).sort_values("q4_minus_q1_pp", ascending=False)

    # Performance vs Hike (고성과자 내부 과소보상 괴리 점검)
    df_ana["perf_grp"] = df_ana["performance_rating"].map({2: "저성과(2)", 3: "보통(3)", 4: "우수(4)", 5: "최우수(5)"})
    df_ana["hike_q"] = pd.qcut(df_ana["salary_hike_pct"], q=4, labels=["Q1(낮음)", "Q2", "Q3", "Q4(높음)"])
    perf_hike_ct = df_ana.groupby(["perf_grp", "hike_q"], observed=True)["y"].agg(["count", "mean"]).reset_index()

    # Promotion stagnation (ysp absolute bins)
    ysp_bins = [-0.01, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 12.0]
    ysp_labels = ["0년", "0~0.5년", "0.5~1년", "1~2년", "2~3년", "3~5년", "5년+"]
    df_ana["ysp_bin"] = pd.cut(df_ana["years_since_promotion"], bins=ysp_bins, labels=ysp_labels)
    ysp_bin_df = df_ana.groupby("ysp_bin", observed=True)["y"].agg(["count", "mean"]).reset_index()

    # Business travel bimodal check (<=12 vs >=13)
    df_ana["travel_grp"] = np.where(df_ana["business_travel_days_per_year"] <= 12, "저빈도(0~12일)", "고빈도(13~38일)")
    travel_grp_df = df_ana.groupby("travel_grp")["y"].agg(["count", "mean"]).reset_index()

    # Stock option & training hours raw check
    stock_df = df_ana.groupby("stock_option_level")["y"].agg(["count", "mean"]).reset_index()
    train_q = pd.qcut(df_ana["training_hours"], q=5, duplicates="drop")
    train_bin_df = df_ana.assign(tb=train_q.astype(str)).groupby("tb", observed=True)["y"].agg(["count", "mean"]).reindex([str(c) for c in train_q.cat.categories]).reset_index()

    # -----------------------------------------------------------------------
    # 4. 원시 수치형 단변량 요약 (비교 기준용)
    # -----------------------------------------------------------------------
    raw_num_cols = [c for c, _, t, _ in COLUMN_TAXONOMY if t.startswith("numeric") or t == "boolean"]
    raw_num_summary = [
        {
            "column": c,
            "spearman": round(raw_stats_cache[c]["spearman"], 5),
            "auc": round(raw_stats_cache[c]["auc"], 5),
            "auc_strength": round(raw_stats_cache[c]["auc_strength"], 5),
        }
        for c in raw_num_cols
    ]
    raw_num_summary_df = pd.DataFrame(raw_num_summary).sort_values("auc_strength", ascending=False)

    # -----------------------------------------------------------------------
    # 5. 도메인 가설 테이블 (domain_hypotheses.csv)
    # -----------------------------------------------------------------------
    # 가설별 실제 관측치 추출 헬퍼
    def get_c(fid: str) -> pd.Series:
        return cand_df.loc[cand_df["후보 ID"] == fid].iloc[0]

    h_rows = [
        {
            "가설 ID": "H01",
            "주제": "직장 이동 경험 / 경력 안정성",
            "관련 컬럼": "num_prior_companies, total_working_years, years_at_company",
            "연결 후보": "F01, F02, F03, F04",
            "사회적 상식 기반 가설": "이전 직장 수가 많거나 연평균 이직 빈도가 높은 직원은 이동 장벽이 낮아 현 직장 퇴사율도 높을 것이다.",
            "실제 데이터에서 확인된 관계": (
                f"F03(job_change_rate) AUC={get_c('F03')['univariate_roc_auc']:.4f}, Spearman={get_c('F03')['spearman_with_target']:+.4f}, 5분위 폭={get_c('F03')['q5_spread_pp']:.2f}%p({get_c('F03')['q5_monotonicity']}). "
                f"F04(avg_years_per_company) AUC={get_c('F04')['univariate_roc_auc']:.4f}, Spearman={get_c('F04')['spearman_with_target']:+.4f}. "
                f"단, F02(tenure_share)는 AUC={get_c('F02')['univariate_roc_auc']:.4f}, Spearman={get_c('F02')['spearman_with_target']:+.4f}이며 "
                f"num_prior_companies==0 행({int(npc_summary_df.loc[npc_summary_df['num_prior_companies']==0, 'count'].iloc[0]):,}건)의 "
                f"{float(npc_summary_df.loc[npc_summary_df['num_prior_companies']==0, 'frac_prior_yr_gt0'].iloc[0])*100:.2f}%에서 twy-yac>0 관찰됨."
            ),
            "반대 증거 및 주의": "num_prior_companies 정의 문서 미확인으로 현 직장 포함 여부를 단정 불가하며, 0임에도 타 경력 연수가 긴 행이 대다수 존재함. 또한 yac>twy 모순 행이 2,065건(0.295%) 관찰됨.",
            "아직 검증되지 않은 추론": "다변량 모델(Tree)에서 근속연수·총경력 단독 대비 이동 빈도 비율(F03/F04)이 CV 로그로스/AUC를 개선하는지 여부와 npc=0의 실제 생성 원인.",
        },
        {
            "가설 ID": "H02",
            "주제": "승진 정체",
            "관련 컬럼": "years_since_promotion, years_at_company, job_level",
            "연결 후보": "F05, F06",
            "사회적 상식 기반 가설": "승진 없이 보낸 절대 기간 또는 근속 대비 비율이 길수록 성장 정체감으로 퇴사율이 높을 것이다.",
            "실제 데이터에서 확인된 관계": (
                f"원시 years_since_promotion AUC={raw_stats_cache['years_since_promotion']['auc']:.4f}, Spearman={raw_stats_cache['years_since_promotion']['spearman']:+.4f}. "
                f"F05(promo_stagnation_ratio) AUC={get_c('F05')['univariate_roc_auc']:.4f}, Spearman={get_c('F05')['spearman_with_target']:+.4f}, 5분위 폭={get_c('F05')['q5_spread_pp']:.2f}%p({get_c('F05')['q5_monotonicity']}). "
                f"F06(promo_gap_per_level) AUC={get_c('F06')['univariate_roc_auc']:.4f}, Spearman={get_c('F06')['spearman_with_target']:+.4f}."
            ),
            "반대 증거 및 주의": "ysp>yac 876건(0.125%), ysp==yac 75,904건(10.848%), yac==0 35,267건(5.040%)으로 신입과 장기 정체자가 ratio=1.0에서 혼재함. 직급이 높을수록 퇴사율이 낮다면 F06 곱셈은 방향이 상쇄될 수 있음.",
            "아직 검증되지 않은 추론": "근속기간 층화(예: yac>=3년 이상) 하에서의 실질 승진 정체 효과와, job_level=5(승진 천장)에서의 별도 거동.",
        },
        {
            "가설 ID": "H03",
            "주제": "직급·부서 대비 상대 보상",
            "관련 컬럼": "monthly_income, job_level, department, salary_hike_pct",
            "연결 후보": "F07, F08, F09, F10",
            "사회적 상식 기반 가설": "같은 직급/부서 동료 대비 보상이 낮으면 형평성 불만으로 퇴사율이 높고, 인상 절대액이 클수록 잔류 유인이 커질 것이다.",
            "실제 데이터에서 확인된 관계": (
                f"원시 monthly_income AUC={raw_stats_cache['monthly_income']['auc']:.4f}, Spearman={raw_stats_cache['monthly_income']['spearman']:+.4f}. "
                f"F07(income_ratio_job_level) AUC={get_c('F07')['univariate_roc_auc']:.4f}(강도 {get_c('F07')['auc_strength']:.4f}, 최고 구성변수 대비 {get_c('F07')['auc_strength_gain_vs_best_comp']:+.4f}), "
                f"F08(income_z_job_level) AUC={get_c('F08')['univariate_roc_auc']:.4f}, "
                f"F09(income_z_dept_level) AUC={get_c('F09')['univariate_roc_auc']:.4f}, "
                f"F10(annual_hike_amt_est) AUC={get_c('F10')['univariate_roc_auc']:.4f}."
            ),
            "반대 증거 및 주의": "F07과 F08은 사실상 동일 순위 정보이므로 중복 사용 주의. 원시 monthly_income 자체가 직급별 단계적으로 분포해 상대화 시 강도가 증가하는지 감소하는지 확인 필수.",
            "아직 검증되지 않은 추론": "Train fold 기준 fit된 직급/부서 상대 보상 지표가 GBDT에 추가되었을 때 실질 CV 성능 개선을 주는지, 혹은 job_role 수준까지 세분화해야 하는지.",
        },
        {
            "가설 ID": "H04",
            "주제": "업무 부담·번아웃·워라밸·몰입도",
            "관련 컬럼": "burnout_score, engagement_score, work_life_balance_score, overtime_hours_per_week",
            "연결 후보": "F11, F12, F13",
            "사회적 상식 기반 가설": "초과근무가 많고 번아웃이 높으며 몰입도·워라밸이 낮을수록 심리적 소진으로 퇴사율이 크게 상승할 것이다.",
            "실제 데이터에서 확인된 관계": (
                f"단일 최강군: burnout_score(Spearman={raw_stats_cache['burnout_score']['spearman']:+.4f}), engagement_score({raw_stats_cache['engagement_score']['spearman']:+.4f}), "
                f"work_life_balance_score({raw_stats_cache['work_life_balance_score']['spearman']:+.4f}), overtime({raw_stats_cache['overtime_hours_per_week']['spearman']:+.4f}). "
                f"F11(burnout-engagement) AUC={get_c('F11')['univariate_roc_auc']:.4f}(강도 변화 {get_c('F11')['auc_strength_gain_vs_best_comp']:+.4f}), 5분위 폭={get_c('F11')['q5_spread_pp']:.2f}%p. "
                f"F12(strain_balance_index) AUC={get_c('F12')['univariate_roc_auc']:.4f}(강도 변화 {get_c('F12')['auc_strength_gain_vs_best_comp']:+.4f}), 5분위 폭={get_c('F12')['q5_spread_pp']:.2f}%p. "
                f"F13(overtime*burnout) AUC={get_c('F13')['univariate_roc_auc']:.4f}(강도 변화 {get_c('F13')['auc_strength_gain_vs_best_comp']:+.4f})."
            ),
            "반대 증거 및 주의": "인접한 심리 설문 지표들이 서로 강하게 연관되어 있으면 합성 지수가 원시 변수 대비 단순 중복일 수 있으며, 인과 방향(퇴사 결심→몰입 저하 vs 몰입 저하→퇴사)은 횡단면 데이터로 구분 불가.",
            "아직 검증되지 않은 추론": "대각선(기울기 있는) 경계선을 선형 결합 Feature(F11/F12)가 축 정렬 분할 트리보다 효율적으로 근사하는지 CV 검증 필요.",
        },
        {
            "가설 ID": "H05",
            "주제": "AI 대체 위험 인식과 직무·도구 활용",
            "관련 컬럼": "perceived_ai_job_risk, uses_ai_tools_at_work, job_role, department",
            "연결 후보": "F14, F15",
            "사회적 상식 기반 가설": "AI 대체 위험 인식이 높을수록 퇴사율이 높고, 특히 AI 도구 미활용자 및 특정 고위험 직무에서 그 관계가 더 강할 것이다.",
            "실제 데이터에서 확인된 관계": (
                f"전체 perceived_ai_job_risk Spearman={raw_stats_cache['perceived_ai_job_risk']['spearman']:+.4f}. "
                f"uses_ai_tools_at_work=False(n={ai_tool_spread['False']['n_total']:,}, 전체 퇴사율 {ai_tool_spread['False']['overall_rate']*100:.2f}%, Q4-Q1={ai_tool_spread['False']['q4_minus_q1_pp']:+.2f}%p) vs "
                f"True(n={ai_tool_spread['True']['n_total']:,}, 전체 퇴사율 {ai_tool_spread['True']['overall_rate']*100:.2f}%, Q4-Q1={ai_tool_spread['True']['q4_minus_q1_pp']:+.2f}%p). "
                f"F14(ai_risk_no_tool_flag) AUC={get_c('F14')['univariate_roc_auc']:.4f}, F15(ai_risk_z_within_role) AUC={get_c('F15')['univariate_roc_auc']:.4f}."
            ),
            "반대 증거 및 주의": "직무별 AI 위험도 상위/하위 퇴사율 격차 범위는 "
                f"{ai_role_df['q4_minus_q1_pp'].min():+.2f}%p({ai_role_df.iloc[-1]['job_role']}) ~ {ai_role_df['q4_minus_q1_pp'].max():+.2f}%p({ai_role_df.iloc[0]['job_role']})로 직무마다 편차 존재. "
                f"소표본 경고(Q1 또는 Q4 < 1,000건) 직무: {int(ai_role_df['small_sample_warn'].sum())}개.",
            "아직 검증되지 않은 추론": "부서·직무별 평균 AI 위험도 자체의 효과 vs 직무 내 개인 편차(F15)의 효과 분리, 그리고 burnout/engagement를 통제한 후의 순수 AI 위험도 신호.",
        },
        {
            "가설 ID": "H06",
            "주제": "통근·출장·근무형태 물리적 부담",
            "관련 컬럼": "commute_minutes, work_mode, business_travel_days_per_year",
            "연결 후보": "F16, F17",
            "사회적 상식 기반 가설": "출근/하이브리드 근무의 장거리 통근과 잦은 출장이 겹치면 물리적 피로가 누적되어 퇴사율이 높을 것이다.",
            "실제 데이터에서 확인된 관계": (
                f"근무형태별 평균 퇴사율: Onsite={float(wm_commute_df.loc[wm_commute_df['work_mode']=='Onsite','attrition_rate'].iloc[0])*100:.2f}%, "
                f"Hybrid={float(wm_commute_df.loc[wm_commute_df['work_mode']=='Hybrid','attrition_rate'].iloc[0])*100:.2f}%, "
                f"Remote={float(wm_commute_df.loc[wm_commute_df['work_mode']=='Remote','attrition_rate'].iloc[0])*100:.2f}%. "
                f"F16(effective_commute_minutes) AUC={get_c('F16')['univariate_roc_auc']:.4f}, F17(mobility_burden_index) AUC={get_c('F17')['univariate_roc_auc']:.4f}. "
                f"출장 이봉 구분: 저빈도(0~12일) {float(travel_grp_df.loc[travel_grp_df['travel_grp']=='저빈도(0~12일)','mean'].iloc[0])*100:.2f}% vs "
                f"고빈도(13~38일) {float(travel_grp_df.loc[travel_grp_df['travel_grp']=='고빈도(13~38일)','mean'].iloc[0])*100:.2f}%."
            ),
            "반대 증거 및 주의": f"Remote인데 commute_minutes>0인 행이 {((df['work_mode']=='Remote') & (df['commute_minutes']>0)).sum():,}건 존재(평균 {float(wm_commute_df.loc[wm_commute_df['work_mode']=='Remote','commute_mean'].iloc[0]):.2f}분). 통근시간 편도/왕복 단위 미확인.",
            "아직 검증되지 않은 추론": "출장일수 이봉 분포(0~12일 vs 13~38일)가 특정 직무(Sales 등)를 대리하는지 여부 및 Hybrid vs Onsite 통근 가중치 차이.",
        },
        {
            "가설 ID": "H07",
            "주제": "성과-보상 괴리 (핵심 인재 이탈)",
            "관련 컬럼": "performance_rating, last_review_score, salary_hike_pct, monthly_income, job_level",
            "연결 후보": "F18, F19",
            "사회적 상식 기반 가설": "평가가 높은데 인상률이나 직급 내 보상이 낮은(과소보상) 직원은 외부 이직 유인이 커서 퇴사율이 높을 것이다.",
            "실제 데이터에서 확인된 관계": (
                f"원시 performance_rating Spearman={raw_stats_cache['performance_rating']['spearman']:+.4f}, last_review_score={raw_stats_cache['last_review_score']['spearman']:+.4f}(고성과자일수록 전반적 퇴사율 낮음). "
                f"F18(perf_vs_hike_gap) AUC={get_c('F18')['univariate_roc_auc']:.4f}, Spearman={get_c('F18')['spearman_with_target']:+.4f}. "
                f"F19(perf_vs_income_z_gap) AUC={get_c('F19')['univariate_roc_auc']:.4f}, Spearman={get_c('F19')['spearman_with_target']:+.4f}."
            ),
            "반대 증거 및 주의": "단순 상관계수는 저성과자 이탈 효과(비자발적/부진 이탈 가능)와 방향이 충돌하여 괴리 가설의 부호가 상식과 반대로 나타날 수 있음. 동일 성과 등급 내부에서의 인상률 분위 비교 필수.",
            "아직 검증되지 않은 추론": "비자발적 퇴사와 자발적 퇴사가 섞인 데이터에서 고성과 과소보상 그룹의 조건부 이탈 위험이 통계적으로 유의한지 여부.",
        },
        {
            "가설 ID": "H08",
            "주제": "상사 지원의 업무부담·번아웃 완충 효과",
            "관련 컬럼": "manager_support_score, burnout_score, overtime_hours_per_week",
            "연결 후보": "F20, F21",
            "사회적 상식 기반 가설": "초과근무나 번아웃이 높아도 상사 지원이 충분하면 퇴사율이 완충되고, 지원이 낮으면 퇴사율이 급증할 것이다.",
            "실제 데이터에서 확인된 관계": (
                f"원시 manager_support_score Spearman={raw_stats_cache['manager_support_score']['spearman']:+.4f}. "
                f"F20(burnout_to_support_ratio) AUC={get_c('F20')['univariate_roc_auc']:.4f}(강도 변화 {get_c('F20')['auc_strength_gain_vs_best_comp']:+.4f}), 5분위 폭={get_c('F20')['q5_spread_pp']:.2f}%p. "
                f"F21(overtime_unbuffered) AUC={get_c('F21')['univariate_roc_auc']:.4f}(강도 변화 {get_c('F21')['auc_strength_gain_vs_best_comp']:+.4f}), 5분위 폭={get_c('F21')['q5_spread_pp']:.2f}%p."
            ),
            "반대 증거 및 주의": "비율 지표는 상사 지원 점수가 매우 낮을 때 극단값이 발생함. 번아웃·지원 점수의 상호작용인지 단순 가법적 효과인지 추가 분해 필요.",
            "아직 검증되지 않은 추론": "로그 변환된 비율(log(burnout/support)) 또는 차이형 지표가 트리 분할에서 더 안정적으로 작동하는지 여부.",
        },
        {
            "가설 ID": "H09",
            "주제": "경력 대비 연령·직급 속도",
            "관련 컬럼": "age, total_working_years, job_level, education_level",
            "연결 후보": "F22, F23",
            "사회적 상식 기반 가설": "경력 연수 대비 직급 상승 속도가 빠르거나 입직 연령이 비정상적으로 이르거나 늦으면 퇴사 성향이 다를 것이다.",
            "실제 데이터에서 확인된 관계": (
                f"F22(level_per_career_year) AUC={get_c('F22')['univariate_roc_auc']:.4f}, Spearman={get_c('F22')['spearman_with_target']:+.4f}, 5분위 폭={get_c('F22')['q5_spread_pp']:.2f}%p. "
                f"F23(implied_career_start_age) AUC={get_c('F23')['univariate_roc_auc']:.4f}, Spearman={get_c('F23')['spearman_with_target']:+.4f}. "
                f"학력별 추정 입직 연령 중앙값: " + ", ".join(f"{r['education_level']}={r['start_age_median']:.1f}세" for _, r in edu_start_age_df.iterrows()) + "."
            ),
            "반대 증거 및 주의": f"High School부터 PhD까지 입직 연령 중앙값이 21.1~21.6세로 거의 동일하고 18세 미만도 {((df['age']-df['total_working_years'])<18).sum():,}건 존재하여 데이터 생성 시 독립/노이즈가 섞였을 가능성이 높음.",
            "아직 검증되지 않은 추론": "추정 입직 연령이 실제 데이터 품질 지표(노이즈 플래그)에 가까운지, 아니면 실질적 행동 신호가 있는지 여부.",
        },
        {
            "가설 ID": "H10",
            "주제": "교육 투자·장기 인센티브 결합",
            "관련 컬럼": "stock_option_level, training_hours",
            "연결 후보": "F24",
            "사회적 상식 기반 가설": "스톡옵션 등급과 교육 시간이 함께 높을수록 조직 정착 및 역량 투자 유인이 커져 퇴사율이 낮을 것이다.",
            "실제 데이터에서 확인된 관계": (
                f"원시 stock_option_level Spearman={raw_stats_cache['stock_option_level']['spearman']:+.4f} "
                f"(level 0: {float(stock_df.loc[stock_df['stock_option_level']==0,'mean'].iloc[0])*100:.2f}% vs level 3: {float(stock_df.loc[stock_df['stock_option_level']==3,'mean'].iloc[0])*100:.2f}%). "
                f"원시 training_hours Spearman={raw_stats_cache['training_hours']['spearman']:+.4f}. "
                f"F24(stock_training_retention_idx) AUC={get_c('F24')['univariate_roc_auc']:.4f}(강도 변화 {get_c('F24')['auc_strength_gain_vs_best_comp']:+.4f})."
            ),
            "반대 증거 및 주의": "training_hours가 신규 입사자/저성과자 의무교육을 포함한다면 단순 상관이 약하거나 비선형일 수 있음.",
            "아직 검증되지 않은 추론": "근속연수 및 직급을 통제한 후에도 교육시간×스톡옵션 결합이 유의한 잔류 신호인지 여부.",
        },
    ]
    hyp_df = pd.DataFrame(h_rows)
    hyp_df.to_csv(OUT_DIR / "domain_hypotheses.csv", index=False, encoding="utf-8-sig")
    print(f"[Mission A] Saved domain_hypotheses.csv ({len(hyp_df)} hypotheses)")

    # -----------------------------------------------------------------------
    # 6. 시각화 5종 저장 (Malgun Gothic, 한국어 라벨)
    # -----------------------------------------------------------------------
    print("[Mission A] Generating 5 diagnostic plots...")

    # Plot 1: 경력/이동성 정합성 및 퇴사율
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    x_npc = npc_summary_df["num_prior_companies"].astype(str)
    ax1 = axes[0]
    bars = ax1.bar(x_npc, npc_summary_df["attrition_rate"] * 100.0, color="#3b6fb6", alpha=0.88)
    ax1.axhline(overall_rate * 100.0, color="#c0392b", linestyle="--", linewidth=1.2, label=f"전체 평균 ({overall_rate*100:.1f}%)")
    for b, (_, r) in zip(bars, npc_summary_df.iterrows()):
        mark = "*" if r["count"] < 500 else ""
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.4,
            f"{r['attrition_rate']*100:.1f}%\n(n={int(r['count']):,}{mark})",
            ha="center", va="bottom", fontsize=7.5,
        )
    ax1.set_title("이전 직장 수별 퇴사율 (* 소표본 n<500)")
    ax1.set_xlabel("num_prior_companies (정의 문서 미확인)")
    ax1.set_ylabel("퇴사율 (%)")
    ax1.set_ylim(0, max(npc_summary_df["attrition_rate"].max() * 100.0 + 7, 30))
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    ax2 = axes[1]
    sel_checks = [
        "years_at_company > total_working_years",
        "years_since_promotion > years_at_company",
        "years_since_promotion == years_at_company",
        "years_at_company == 0",
        "num_prior_companies == 0",
        "age - total_working_years < 18",
        "work_mode == 'Remote' & commute_minutes > 0",
    ]
    chk_df = pd.DataFrame(consistency_rows)
    chk_sub = chk_df[chk_df["check"].isin(sel_checks)].copy()
    short_labels = {
        "years_at_company > total_working_years": "근속 > 총경력",
        "years_since_promotion > years_at_company": "승진경과 > 근속",
        "years_since_promotion == years_at_company": "승진경과 == 근속",
        "years_at_company == 0": "근속 == 0",
        "num_prior_companies == 0": "이전직장 == 0",
        "age - total_working_years < 18": "추정입직 < 18세",
        "work_mode == 'Remote' & commute_minutes > 0": "원격 & 통근>0",
    }
    chk_sub["label"] = chk_sub["check"].map(short_labels)
    chk_sub = chk_sub.sort_values("attrition_rate")
    colors = ["#d9534f" if v > overall_rate * 100 else "#4e9a65" for v in chk_sub["attrition_rate"] * 100]
    bars2 = ax2.barh(chk_sub["label"], chk_sub["attrition_rate"] * 100.0, color=colors, alpha=0.88)
    ax2.axvline(overall_rate * 100.0, color="#333333", linestyle="--", linewidth=1.2, label=f"전체 평균 ({overall_rate*100:.1f}%)")
    for b, (_, r) in zip(bars2, chk_sub.iterrows()):
        ax2.text(
            b.get_width() + 0.3,
            b.get_y() + b.get_height() / 2,
            f"{r['attrition_rate']*100:.1f}% (n={int(r['count']):,})",
            va="center", fontsize=8,
        )
    ax2.set_title("경계/정합성 점검 그룹별 퇴사율")
    ax2.set_xlabel("퇴사율 (%)")
    ax2.set_xlim(0, max(chk_sub["attrition_rate"].max() * 100.0 + 10, 32))
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(axis="x", alpha=0.3)

    fig.suptitle("Mission A [1] 경력·이동성 및 데이터 정합성 점검 (train.csv)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOT_DIR / "01_career_mobility_and_consistency.png")
    plt.close(fig)

    # Plot 2: 승진 정체 구간별 퇴사율 & 근속연수 층화
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ax1 = axes[0]
    bars = ax1.bar(ysp_bin_df["ysp_bin"].astype(str), ysp_bin_df["mean"] * 100.0, color="#2e86ab", alpha=0.9)
    ax1.axhline(overall_rate * 100.0, color="#c0392b", linestyle="--", linewidth=1.2, label=f"전체 평균 ({overall_rate*100:.1f}%)")
    for b, (_, r) in zip(bars, ysp_bin_df.iterrows()):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35, f"{r['mean']*100:.1f}%\n(n={int(r['count']):,})", ha="center", va="bottom", fontsize=7.8)
    ax1.set_title("최근 승진 이후 경과 연수(ysp) 구간별 퇴사율")
    ax1.set_xlabel("years_since_promotion 구간")
    ax1.set_ylabel("퇴사율 (%)")
    ax1.set_ylim(0, ysp_bin_df["mean"].max() * 100.0 + 6)
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    ax2 = axes[1]
    psr = (df["years_since_promotion"] / df["years_at_company"].clip(lower=0.5)).clip(0.0, 1.0)
    df_p2 = df_ana.assign(
        psr_bin=pd.cut(psr, bins=[-0.01, 0.1, 0.25, 0.5, 0.75, 1.01], labels=["0~0.1", "0.1~0.25", "0.25~0.5", "0.5~0.75", "0.75~1.0"]),
        yac_grp=pd.cut(df["years_at_company"], bins=[-0.01, 2.0, 5.0, 8.0, 20.0], labels=["신규(0~2년)", "초기(2~5년)", "중기(5~8년)", "장기(8년+)"]),
    )
    piv_p2 = df_p2.pivot_table(index="yac_grp", columns="psr_bin", values="y", aggfunc="mean", observed=True) * 100.0
    im = ax2.imshow(piv_p2.values, cmap="YlOrRd", aspect="auto")
    ax2.set_xticks(range(len(piv_p2.columns)))
    ax2.set_xticklabels(piv_p2.columns.astype(str))
    ax2.set_yticks(range(len(piv_p2.index)))
    ax2.set_yticklabels(piv_p2.index.astype(str))
    for i in range(piv_p2.shape[0]):
        for j in range(piv_p2.shape[1]):
            val = piv_p2.values[i, j]
            if np.isfinite(val):
                ax2.text(j, i, f"{val:.1f}%", ha="center", va="center", color="black" if val < 25 else "white", fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=ax2, label="퇴사율 (%)")
    ax2.set_title("근속 연수 × 승진 정체 비율(F05) 퇴사율 히트맵")
    ax2.set_xlabel("promo_stagnation_ratio 구간")
    ax2.set_ylabel("현 직장 근속 구간")

    fig.suptitle("Mission A [2] 승진 정체 및 근속 층화별 퇴사율", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOT_DIR / "02_promotion_stagnation.png")
    plt.close(fig)

    # Plot 3: 직급 내 상대 보상 구간별 퇴사율
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    df_p3 = df_ana.assign(inc_ratio=df["monthly_income"] / lvl_med_inc)
    df_p3["inc_r_q"] = pd.qcut(df_p3["inc_ratio"], q=5, labels=["Q1(저보상)", "Q2", "Q3", "Q4", "Q5(고보상)"])
    ax1 = axes[0]
    g_p3 = df_p3.groupby("inc_r_q", observed=True)["y"].agg(["count", "mean"]).reset_index()
    bars = ax1.bar(g_p3["inc_r_q"].astype(str), g_p3["mean"] * 100.0, color="#6c5ce7", alpha=0.88)
    ax1.axhline(overall_rate * 100.0, color="#c0392b", linestyle="--", linewidth=1.2, label=f"전체 평균 ({overall_rate*100:.1f}%)")
    for b, (_, r) in zip(bars, g_p3.iterrows()):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35, f"{r['mean']*100:.1f}%\n(n={int(r['count']):,})", ha="center", va="bottom", fontsize=8)
    ax1.set_title("직급 중앙값 대비 월소득 비율(F07) 5분위 퇴사율")
    ax1.set_xlabel("income_ratio_job_level 분위")
    ax1.set_ylabel("퇴사율 (%)")
    ax1.set_ylim(0, g_p3["mean"].max() * 100.0 + 6)
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    ax2 = axes[1]
    piv_p3 = df_p3.pivot_table(index="job_level", columns="inc_r_q", values="y", aggfunc="mean", observed=True) * 100.0
    im3 = ax2.imshow(piv_p3.values, cmap="YlOrRd", aspect="auto")
    ax2.set_xticks(range(len(piv_p3.columns)))
    ax2.set_xticklabels(piv_p3.columns.astype(str))
    ax2.set_yticks(range(len(piv_p3.index)))
    ax2.set_yticklabels([f"Lv.{lv}" for lv in piv_p3.index])
    for i in range(piv_p3.shape[0]):
        for j in range(piv_p3.shape[1]):
            val = piv_p3.values[i, j]
            ax2.text(j, i, f"{val:.1f}%", ha="center", va="center", color="black" if val < 24 else "white", fontsize=8.5, fontweight="bold")
    fig.colorbar(im3, ax=ax2, label="퇴사율 (%)")
    ax2.set_title("직급 × 상대 보상 분위 퇴사율 히트맵")
    ax2.set_xlabel("income_ratio_job_level 분위")
    ax2.set_ylabel("job_level")

    fig.suptitle("Mission A [3] 직급 내 상대 보상 수준별 퇴사율 (Target 미사용 Train 통계)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOT_DIR / "03_relative_compensation_by_level.png")
    plt.close(fig)

    # Plot 4: 업무부담 / 번아웃 / 몰입도 / 상사지원 히트맵
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    df_p4 = df_ana.assign(
        bo_q=pd.qcut(df["burnout_score"], q=5, labels=["Q1(낮음)", "Q2", "Q3", "Q4", "Q5(높음)"]),
        eng_q=pd.qcut(df["engagement_score"], q=5, labels=["Q1(낮음)", "Q2", "Q3", "Q4", "Q5(높음)"]),
        ot_q=pd.qcut(df["overtime_hours_per_week"], q=5, labels=["Q1(낮음)", "Q2", "Q3", "Q4", "Q5(높음)"]),
        sup_q=pd.qcut(df["manager_support_score"], q=5, labels=["Q1(낮음)", "Q2", "Q3", "Q4", "Q5(높음)"]),
    )
    piv_bo_eng = df_p4.pivot_table(index="bo_q", columns="eng_q", values="y", aggfunc="mean", observed=True) * 100.0
    im4a = axes[0].imshow(piv_bo_eng.values, cmap="YlOrRd", aspect="auto", origin="lower")
    axes[0].set_xticks(range(5))
    axes[0].set_xticklabels(piv_bo_eng.columns.astype(str))
    axes[0].set_yticks(range(5))
    axes[0].set_yticklabels(piv_bo_eng.index.astype(str))
    for i in range(5):
        for j in range(5):
            v = piv_bo_eng.values[i, j]
            axes[0].text(j, i, f"{v:.1f}%", ha="center", va="center", color="white" if v > 38 else "black", fontsize=8.5, fontweight="bold")
    fig.colorbar(im4a, ax=axes[0], label="퇴사율 (%)")
    axes[0].set_title("번아웃 × 업무 몰입도 분위 퇴사율")
    axes[0].set_xlabel("engagement_score 분위")
    axes[0].set_ylabel("burnout_score 분위")

    piv_ot_sup = df_p4.pivot_table(index="ot_q", columns="sup_q", values="y", aggfunc="mean", observed=True) * 100.0
    im4b = axes[1].imshow(piv_ot_sup.values, cmap="YlOrRd", aspect="auto", origin="lower")
    axes[1].set_xticks(range(5))
    axes[1].set_xticklabels(piv_ot_sup.columns.astype(str))
    axes[1].set_yticks(range(5))
    axes[1].set_yticklabels(piv_ot_sup.index.astype(str))
    for i in range(5):
        for j in range(5):
            v = piv_ot_sup.values[i, j]
            axes[1].text(j, i, f"{v:.1f}%", ha="center", va="center", color="white" if v > 30 else "black", fontsize=8.5, fontweight="bold")
    fig.colorbar(im4b, ax=axes[1], label="퇴사율 (%)")
    axes[1].set_title("초과근무 × 상사 지원 분위 퇴사율")
    axes[1].set_xlabel("manager_support_score 분위")
    axes[1].set_ylabel("overtime_hours_per_week 분위")

    fig.suptitle("Mission A [4] 심리 소진·몰입도·초과근무·상사지원 상호작용 히트맵", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOT_DIR / "04_workload_burnout_wlb_support.png")
    plt.close(fig)

    # Plot 5: AI 대체 위험도 × 도구 사용 여부 & 직무별 격차
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.2), gridspec_kw={"width_ratios": [1.0, 1.35]})
    ax1 = axes[0]
    ai_q_labels = ["Q1(낮음)", "Q2", "Q3", "Q4(높음)"]
    x_pos = np.arange(len(ai_q_labels))
    w = 0.36
    f_vals = ai_tool_ct[ai_tool_ct["uses_ai_tools_at_work"] == False].set_index("ai_q").reindex(ai_q_labels)
    t_vals = ai_tool_ct[ai_tool_ct["uses_ai_tools_at_work"] == True].set_index("ai_q").reindex(ai_q_labels)
    b1 = ax1.bar(x_pos - w / 2, f_vals["mean"] * 100.0, width=w, color="#e17055", label="AI 도구 미사용 (False)")
    b2 = ax1.bar(x_pos + w / 2, t_vals["mean"] * 100.0, width=w, color="#0984e3", label="AI 도구 사용 (True)")
    ax1.axhline(overall_rate * 100.0, color="#333333", linestyle="--", linewidth=1.1, label=f"전체 평균 ({overall_rate*100:.1f}%)")
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(ai_q_labels)
    ax1.set_ylabel("퇴사율 (%)")
    ax1.set_xlabel("perceived_ai_job_risk 4분위")
    ax1.set_ylim(0, max(f_vals["mean"].max(), t_vals["mean"].max()) * 100.0 + 5.5)
    ax1.set_title("AI 위험도 × AI 도구 사용 여부별 퇴사율")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.3)

    ax2 = axes[1]
    role_plot = ai_role_df.sort_values("q4_minus_q1_pp", ascending=True)
    c_role = ["#c0392b" if v >= 10 else ("#e67e22" if v >= 5 else "#2980b9") for v in role_plot["q4_minus_q1_pp"]]
    labels_r = [
        f"{r['job_role']} ({'!' if r['small_sample_warn'] else ''}n={r['n_total']:,})"
        for _, r in role_plot.iterrows()
    ]
    bars_r = ax2.barh(labels_r, role_plot["q4_minus_q1_pp"], color=c_role, alpha=0.88)
    ax2.axvline(0, color="#333333", linewidth=0.9)
    for b, v in zip(bars_r, role_plot["q4_minus_q1_pp"]):
        ax2.text(v + (0.2 if v >= 0 else -0.2), b.get_y() + b.get_height() / 2, f"{v:+.1f}%p", va="center", ha="left" if v >= 0 else "right", fontsize=7.2)
    ax2.set_title("직무별 AI 위험도 상위(Q4) - 하위(Q1) 퇴사율 격차 (!: 소표본 주의)")
    ax2.set_xlabel("Q4 - Q1 퇴사율 차이 (%p)")
    ax2.grid(axis="x", alpha=0.3)

    fig.suptitle("Mission A [5] 체감 AI 대체 위험도 × 도구 활용 및 직무별 퇴사율 격차", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOT_DIR / "05_ai_risk_by_role_and_tool.png")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # 7. 보고서 (mission_a_report.md) 및 run_summary.json 생성
    # -----------------------------------------------------------------------
    elapsed = time.perf_counter() - t0
    created_files = [
        "mission_a_domain_discovery/run_mission_a.py",
        "mission_a_domain_discovery/domain_hypotheses.csv",
        "mission_a_domain_discovery/feature_candidates.csv",
        "mission_a_domain_discovery/mission_a_report.md",
        "mission_a_domain_discovery/run_summary.json",
        "mission_a_domain_discovery/plots/01_career_mobility_and_consistency.png",
        "mission_a_domain_discovery/plots/02_promotion_stagnation.png",
        "mission_a_domain_discovery/plots/03_relative_compensation_by_level.png",
        "mission_a_domain_discovery/plots/04_workload_burnout_wlb_support.png",
        "mission_a_domain_discovery/plots/05_ai_risk_by_role_and_tool.png",
    ]

    summary_payload = {
        "mission": "Mission A — Domain Knowledge Feature Discovery",
        "data_used": "train.csv ONLY (test.csv and sample_submission.csv never accessed)",
        "rows": int(n_rows),
        "cols_total": int(df.shape[1]),
        "input_features": 27,
        "target_counts": {"No": int((1 - y).sum()), "Yes": int(y.sum())},
        "overall_attrition_rate": round(overall_rate, 6),
        "total_missing_values": int(total_missing),
        "dept_role_unique_pairs": dept_role_pairs,
        "shared_job_roles_across_depts": shared_roles,
        "num_hypotheses": int(len(hyp_df)),
        "num_feature_candidates": int(len(cand_df)),
        "elapsed_seconds": round(elapsed, 2),
        "consistency_checks": consistency_rows,
        "num_prior_companies_summary": npc_summary_df.to_dict(orient="records"),
        "education_start_age_summary": edu_start_age_df.to_dict(orient="records"),
        "work_mode_commute_summary": wm_commute_df.to_dict(orient="records"),
        "ai_tool_spread": ai_tool_spread,
        "ai_dept_summary": ai_dept_df.to_dict(orient="records"),
        "ai_role_summary": ai_role_df.to_dict(orient="records"),
        "raw_numeric_univariate": raw_num_summary_df.to_dict(orient="records"),
        "perf_hike_summary": perf_hike_ct.to_dict(orient="records"),
        "travel_bimodal_summary": travel_grp_df.to_dict(orient="records"),
        "stock_option_summary": stock_df.to_dict(orient="records"),
        "training_bin_summary": train_bin_df.to_dict(orient="records"),
        "ysp_bin_summary": ysp_bin_df.to_dict(orient="records"),
        "created_files": created_files,
    }
    with open(OUT_DIR / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    # Markdown 보고서 작성
    def md_table(headers: list[str], rows: list[list[str]]) -> str:
        out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        for r in rows:
            out.append("| " + " | ".join(r) + " |")
        return "\n".join(out)

    tax_table = md_table(
        ["컬럼명", "도메인 그룹", "타입", "데이터 기반 추정 역할 (정의 문서 미확인 포함)"],
        [[a, b, c, d] for a, b, c, d in COLUMN_TAXONOMY],
    )

    chk_table = md_table(
        ["점검 조건", "건수", "비율(%)", "퇴사율(%)", "전체 대비(%p)", "비고"],
        [
            [
                r["check"],
                f"{r['count']:,}",
                f"{r['pct_of_train']:.3f}",
                f"{r['attrition_rate']*100:.2f}" if r["attrition_rate"] is not None else "-",
                f"{r['diff_vs_overall_pp']:+.2f}" if r["diff_vs_overall_pp"] is not None else "-",
                r["interpretation_note"],
            ]
            for r in consistency_rows
        ],
    )

    npc_table = md_table(
        ["num_prior_companies", "표본 수", "퇴사율(%)", "prior_years 중앙값", "prior_years 최소~최대", "prior_years>0 비율(%)", "twy 중앙값", "yac 중앙값"],
        [
            [
                str(int(r["num_prior_companies"])),
                f"{int(r['count']):,}",
                f"{r['attrition_rate']*100:.2f}",
                f"{r['prior_yr_median']:.1f}",
                f"{r['prior_yr_min']:.1f} ~ {r['prior_yr_max']:.1f}",
                f"{r['frac_prior_yr_gt0']*100:.2f}",
                f"{r['twy_median']:.1f}",
                f"{r['yac_median']:.1f}",
            ]
            for _, r in npc_summary_df.iterrows()
        ],
    )

    raw_table = md_table(
        ["원시 컬럼", "Spearman(Target)", "단변량 ROC-AUC", "AUC 강도(|AUC-0.5|)"],
        [
            [r["column"], f"{r['spearman']:+.4f}", f"{r['auc']:.4f}", f"{r['auc_strength']:.4f}"]
            for _, r in raw_num_summary_df.iterrows()
        ],
    )

    cand_table = md_table(
        ["ID", "후보 이름", "가설", "AUC", "AUC강도(최고구성 대비)", "Spearman", "5분위 폭(%p)", "단조성", "중복 가능성"],
        [
            [
                r["후보 ID"],
                f"`{r['후보 이름']}`",
                r["도메인 가설"],
                f"{r['univariate_roc_auc']:.4f}",
                f"{r['auc_strength']:.4f} ({r['auc_strength_gain_vs_best_comp']:+.4f})" if r["auc_strength_gain_vs_best_comp"] is not None else f"{r['auc_strength']:.4f}",
                f"{r['spearman_with_target']:+.4f}",
                f"{r['q5_spread_pp']:.2f}",
                r["q5_monotonicity"],
                r["기존 Feature와의 중복 가능성"],
            ]
            for _, r in cand_df.iterrows()
        ],
    )

    ai_dept_table = md_table(
        ["부서", "표본 수", "평균 AI 위험도", "전체 퇴사율(%)", "Q1 퇴사율(n)", "Q4 퇴사율(n)", "Q4-Q1(%p)", "소표본 경고"],
        [
            [
                r["department"],
                f"{int(r['n_total']):,}",
                f"{r['mean_ai_risk']:.2f}",
                f"{r['overall_rate']*100:.2f}",
                f"{r['rate_q1']*100:.2f}% ({int(r['n_q1']):,})",
                f"{r['rate_q4']*100:.2f}% ({int(r['n_q4']):,})",
                f"{r['q4_minus_q1_pp']:+.2f}",
                "예" if r["small_sample_warn"] else "아니오",
            ]
            for _, r in ai_dept_df.iterrows()
        ],
    )

    ai_role_table = md_table(
        ["직무", "표본 수", "평균 AI 위험도", "전체 퇴사율(%)", "Q1 퇴사율(n)", "Q4 퇴사율(n)", "Q4-Q1(%p)", "소표본 경고"],
        [
            [
                r["job_role"],
                f"{int(r['n_total']):,}",
                f"{r['mean_ai_risk']:.2f}",
                f"{r['overall_rate']*100:.2f}",
                f"{r['rate_q1']*100:.2f}% ({int(r['n_q1']):,})",
                f"{r['rate_q4']*100:.2f}% ({int(r['n_q4']):,})",
                f"{r['q4_minus_q1_pp']:+.2f}",
                "예" if r["small_sample_warn"] else "아니오",
            ]
            for _, r in ai_role_df.iterrows()
        ],
    )

    # 고성과자(rating 4,5) 내부 hike_q 비교 텍스트
    ph_lines = []
    for pg in ["저성과(2)", "보통(3)", "우수(4)", "최우수(5)"]:
        sub = perf_hike_ct[perf_hike_ct["perf_grp"] == pg].set_index("hike_q")
        parts = [f"{q}: {sub.loc[q, 'mean']*100:.2f}%(n={int(sub.loc[q, 'count']):,})" for q in ["Q1(낮음)", "Q2", "Q3", "Q4(높음)"] if q in sub.index]
        ph_lines.append(f"- **{pg}**: " + " | ".join(parts))

    hyp_sections = []
    for _, r in hyp_df.iterrows():
        hyp_sections.append(
            f"### {r['가설 ID']}. {r['주제']}\n"
            f"- **관련 컬럼**: `{r['관련 컬럼']}` | **연결 후보**: {r['연결 후보']}\n"
            f"- **[사회적 상식 기반 가설]**: {r['사회적 상식 기반 가설']}\n"
            f"- **[실제 데이터에서 확인된 관계]**: {r['실제 데이터에서 확인된 관계']}\n"
            f"- **[반대 증거 및 주의]**: {r['반대 증거 및 주의']}\n"
            f"- **[아직 검증되지 않은 추론]**: {r['아직 검증되지 않은 추론']}\n"
        )

    # 상위/주목할만한 후보 (채택 확정 아님!)
    top_gain = cand_df.sort_values("auc_strength_gain_vs_best_comp", ascending=False).head(5)
    top_gain_txt = "\n".join(
        f"- `{r['후보 이름']}` ({r['후보 ID']}, {r['도메인 가설']}): AUC={r['univariate_roc_auc']:.4f}, 강도 변화 {r['auc_strength_gain_vs_best_comp']:+.4f} (vs `{r['best_component']}`), 5분위 폭 {r['q5_spread_pp']:.2f}%p, 중복 가능성: {r['기존 Feature와의 중복 가능성']}"
        for _, r in top_gain.iterrows()
    )

    report = f"""# Mission A — 도메인 지식 기반 Feature 후보 발굴 보고서

> **주의 및 원칙**
> - 본 분석은 `train.csv` ({n_rows:,}행 × {df.shape[1]}열, 결측 {total_missing}건, 전체 퇴사율 {overall_rate*100:.4f}%)만 사용했습니다. (`test.csv`, `sample_submission.csv`, Mission B 산출물 일체 미접근)
> - `id`는 식별자이므로 제외했고, Target(`attrition`: `No`→0, `Yes`→1)은 파생 Feature 계산에 전혀 사용하지 않았습니다.
> - `overview.txt.txt` 및 `Dataset-Description.txt.txt`가 워크스페이스에 없으므로, 모든 컬럼 정의는 **“정의 문서 미확인 / 데이터 기반 추정”**임을 명시합니다.
> - 상관관계는 인과관계를 의미하지 않으며, 본 단계는 **후보 발굴 단계**이므로 Feature 최종 채택·우선순위 확정은 수행하지 않습니다.

---

## 1. 전체 27개 입력 컬럼 도메인 분류

{tax_table}

---

## 2. 정의 문서 미확인 사항 및 논리적 정합성 점검

### 2.1 주요 경계·모순·소표본 점검 결과
{chk_table}

### 2.2 `num_prior_companies` vs `prior_years (= total_working_years - years_at_company)` 점검
{npc_table}

> **관찰 요약(데이터 기반 추정)**
> - `num_prior_companies == 0`인 {int(npc_summary_df.loc[npc_summary_df['num_prior_companies']==0, 'count'].iloc[0]):,}건 중 **{float(npc_summary_df.loc[npc_summary_df['num_prior_companies']==0, 'frac_prior_yr_gt0'].iloc[0])*100:.2f}%**가 `total_working_years - years_at_company > 0` (중앙값 {float(npc_summary_df.loc[npc_summary_df['num_prior_companies']==0, 'prior_yr_median'].iloc[0]):.1f}년)입니다. 따라서 `num_prior_companies`가 공식적으로 현 직장 제외 이전 직장 수라고 단정하기 어렵거나, 합성 데이터 생성 과정의 노이즈/비정규 경력 포함 가능성이 있습니다.
> - `num_prior_companies >= 7`은 97건(0.014%)에 불과한 초소표본 구간입니다.
> - `years_at_company > total_working_years`가 {(df['years_at_company'] > df['total_working_years']).sum():,}건, `years_since_promotion > years_at_company`가 {(df['years_since_promotion'] > df['years_at_company']).sum():,}건 관찰되므로 비율 Feature 계산 시 분모 하한 및 클리핑이 필수입니다.
> - `work_mode == 'Remote'`에서도 `commute_minutes > 0`이 {((df['work_mode']=='Remote') & (df['commute_minutes']>0)).sum():,}건(평균 {float(wm_commute_df.loc[wm_commute_df['work_mode']=='Remote','commute_mean'].iloc[0]):.2f}분, 0분은 {float(wm_commute_df.loc[wm_commute_df['work_mode']=='Remote','frac_commute_eq0'].iloc[0])*100:.2f}%)입니다.
> - `department` × `job_role` 조합은 총 {dept_role_pairs}쌍이며, 복수 부서에 공통 존재하는 직무는 `{len(shared_roles)}`개({", ".join(f"{k}({v}개 부서)" for k, v in shared_roles.items()) if shared_roles else "없음"})입니다.

---

## 3. 원시 수치형/불리언 컬럼 단변량 기준선 (참고용)

{raw_table}

---

## 4. 도메인 가설 (총 {len(hyp_df)}개) — 상식 / 관측 / 미검증 구분

{chr(10).join(hyp_sections)}

---

## 5. 파생 Feature 후보 (총 {len(cand_df)}개) 요약

> 그룹 통계 기반 후보(`F07`, `F08`, `F09`, `F15`, `F18`, `F19`)는 **Feature만 사용(Target 미사용)**했으며, 추후 CV 평가 시 반드시 **Train fold 기준 fit → Valid/Test transform**으로 적용해야 합니다.

{cand_table}

### 단변량 AUC 강도가 최고 구성원시변수보다 가장 크게 증가한 후보 Top 5 (후보 관찰일 뿐 채택 확정 아님)
{top_gain_txt}

---

## 6. 세부 교차 점검 (AI 위험도 / 성과-인상률 괴리)

### 6.1 `perceived_ai_job_risk` × `uses_ai_tools_at_work`
- AI 도구 미사용(`False`): n={ai_tool_spread['False']['n_total']:,}, 전체 퇴사율 {ai_tool_spread['False']['overall_rate']*100:.2f}%, Q1={ai_tool_spread['False']['q1_rate']*100:.2f}% → Q4={ai_tool_spread['False']['q4_rate']*100:.2f}% (**격차 {ai_tool_spread['False']['q4_minus_q1_pp']:+.2f}%p**)
- AI 도구 사용(`True`): n={ai_tool_spread['True']['n_total']:,}, 전체 퇴사율 {ai_tool_spread['True']['overall_rate']*100:.2f}%, Q1={ai_tool_spread['True']['q1_rate']*100:.2f}% → Q4={ai_tool_spread['True']['q4_rate']*100:.2f}% (**격차 {ai_tool_spread['True']['q4_minus_q1_pp']:+.2f}%p**)

### 6.2 `perceived_ai_job_risk` × `department`
{ai_dept_table}

### 6.3 `perceived_ai_job_risk` × `job_role` (25개 직무 전체)
{ai_role_table}

### 6.4 성과 등급(`performance_rating`) 내부 급여 인상률(`salary_hike_pct`) 분위별 퇴사율
{chr(10).join(ph_lines)}

---

## 7. 생성된 시각화 파일

1. [01_career_mobility_and_consistency.png](file:///{(PLOT_DIR / '01_career_mobility_and_consistency.png').as_posix()}) — 이전 직장 수별 퇴사율 및 경계/정합성 점검 그룹 퇴사율
2. [02_promotion_stagnation.png](file:///{(PLOT_DIR / '02_promotion_stagnation.png').as_posix()}) — 승진 경과 연수 구간별 퇴사율 및 근속×승진정체비율 히트맵
3. [03_relative_compensation_by_level.png](file:///{(PLOT_DIR / '03_relative_compensation_by_level.png').as_posix()}) — 직급 내 상대 보상 5분위 및 직급×상대보상 히트맵
4. [04_workload_burnout_wlb_support.png](file:///{(PLOT_DIR / '04_workload_burnout_wlb_support.png').as_posix()}) — 번아웃×몰입도 및 초과근무×상사지원 분위 히트맵
5. [05_ai_risk_by_role_and_tool.png](file:///{(PLOT_DIR / '05_ai_risk_by_role_and_tool.png').as_posix()}) — AI 대체 위험도×도구 활용 여부 및 직무별 상위-하위 퇴사율 격차

---

## 8. 다음 단계 검증 권장 사항 (후보 발굴 이후 절차)
- 단변량 AUC/상관 강도가 낮더라도 **다변량 상호작용(특히 트리 모델에서의 대각선 분할 대체)** 효과는 별도 CV 실험으로만 판단할 수 있습니다.
- 그룹 통계 Feature(`F07~F09`, `F15`, `F18`, `F19`)는 누수 방지를 위해 폴드별 fit 파이프라인으로 구현해야 합니다.
- 중복 가능성이 매우 높은 쌍(예: `F07` vs `F08`)은 동일 모델에 중복 투입하기보다 성능 비교 후 선택적으로 실험할 것을 권장합니다.

*실행 소요 시간: {elapsed:.2f}초*
"""
    with open(OUT_DIR / "mission_a_report.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(f"[Mission A] Done in {elapsed:.2f}s. Output saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
