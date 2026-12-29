"""Mission B 보고서 작성기 — run_mission_b.py가 만든 CSV/JSON만 읽어 mission_b_report.md를 쓴다.

- 새로운 통계 계산을 하지 않는다 (표의 모든 숫자는 기존 산출물 값을 그대로 옮긴다).
- run_mission_b.py에는 보고서 작성 단계가 없어서 별도 파일로 분리했다 (원본 스크립트 무수정).
- Mission A 산출물을 읽지 않는다 (A/B 독립성 유지).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and (np.isnan(x))):
        return "-"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    return f"{x:.{nd}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(
            ("-" if (isinstance(v, float) and np.isnan(v)) else str(v)).replace("|", "\\|").replace("\n", " ")
            for v in r) + " |")
    return "\n".join(lines)


def main() -> None:
    S = json.loads((D / "run_summary.json").read_text(encoding="utf-8"))
    univ = pd.read_csv(D / "univariate_target_stats.csv")
    rel = pd.read_csv(D / "feature_relationships.csv")
    nl = pd.read_csv(D / "nonlinear_analysis.csv")
    inter = pd.read_csv(D / "interaction_candidates.csv")
    red = pd.read_csv(D / "redundancy_analysis.csv")
    cc = pd.read_csv(D / "cat_cat_cramers_v_matrix.csv", index_col=0)

    n = S["n_rows"]
    td = S["target_distribution"]
    L: list[str] = []
    L += [
        "# Mission B — 통계적 방법 기반 Feature 후보 발굴 보고서",
        "",
        "> **원칙과 범위**",
        f"> - `train.csv`({n:,}행)만 사용했습니다. `test.csv`·`sample_submission.csv`·Mission A 산출물은 읽지 않았습니다.",
        f"> - 퇴사(Yes) {td['Yes']:,}명 / 잔류(No) {td['No']:,}명, 퇴사율 {td['attrition_rate']:.4%}.",
        "> - `id`는 Feature 후보에서 제외하고 누수 점검에만 사용했습니다.",
        f"> - 다중검정 보정: {S['multiple_testing_correction']}.",
        "> - 표본이 약 70만 행이라 아주 작은 효과도 p값이 0에 가깝게 나옵니다. 그래서 **유의성(q값)보다 효과 크기"
        "(AUC 변화량, Cohen's d, Cramér's V)를 먼저 보고**, 유의하다는 사실을 성능 개선의 근거로 쓰지 않습니다.",
        "> - 상관·연관은 인과관계가 아닙니다. 이 단계는 후보 발굴이며, 후보의 채택과 우선순위 확정은 하지 않습니다.",
        "> - 상호작용·비선형 분석의 AUC 변화량은 **학습 데이터 안에서 잰 값(in-sample)**입니다. 실제 예측 성능 개선 여부는"
        " 교차검증(CV)으로 따로 확인해야 합니다.",
        "> - 이 보고서는 `write_mission_b_report.py`가 기존 산출물 숫자만 옮겨 작성했습니다.",
        "",
        "---",
        "",
        "## 1. 수행한 분석과 사용한 통계량",
        "",
        md_table(pd.DataFrame([
            ["① 개별 Feature ↔ Target (수치형)", "Cohen's d, Welch t, ROC-AUC, Pearson/Spearman, 상호정보량(MI)",
             "퇴사자·잔류자 평균 차이의 크기(d), 그 값 하나만으로 두 집단을 얼마나 잘 가르는지(AUC), 단조·비선형 관련성(MI)"],
            ["① 개별 Feature ↔ Target (범주형)", "카이제곱, Cramér's V, 범주별 퇴사율 차, 5-fold CV AUC",
             "범주에 따라 퇴사율이 얼마나 달라지는지. CV AUC는 범주별 퇴사율을 fold 밖에서 계산해 과대평가를 막은 값"],
            ["② 수치형 ↔ 수치형", "Pearson r, Spearman ρ", "직선 관계(r)와 순위 기준 단조 관계(ρ)의 세기"],
            ["② 범주형 ↔ 범주형", "Cramér's V (카이제곱 기반)", "두 범주 변수가 서로 얼마나 연관되는지 (0=무관, 1=완전 결정)"],
            ["② 수치형 ↔ 범주형", "상관비 η (ANOVA 기반)", "범주에 따라 수치형 평균이 얼마나 갈리는지"],
            ["③ 비선형", "구간별 퇴사율, 선형 vs 이차 vs 구간 로지스틱 모형 비교(LLR G, ΔAUC)",
             "선형 항 하나로 설명되지 않는 굴곡·임계 패턴이 있는지"],
            ["④ 상호작용 (351쌍 전수)", "가법 모형 대비 상호작용 모형의 우도비 G, ΔAUC, 이차항 통제 후 G",
             "한 변수의 효과가 다른 변수 값에 따라 달라지는지. 이차항 통제는 '각자의 곡률'을 상호작용으로 착각하는 경우를 걸러냄"],
            ["⑤ 정보 중복", "VIF, 다른 19개 수치형으로 설명되는 R², 고상관 쌍의 잔차 AUC",
             "한 변수가 다른 변수들로 이미 설명되는지, 겹치는 부분을 빼고도 Target 정보가 남는지"],
        ], columns=["분석", "통계량", "무엇을 측정하는가"])),
        "",
        f"- `id` 누수 점검: {json.dumps(S.get('id_leakage_check', {}), ensure_ascii=False)}",
        "",
        "## 2. 개별 Feature와 Target의 관계 (27개)",
        "",
    ]
    u = univ.copy()
    u["효과 크기"] = np.where(u["dtype_group"] == "numeric",
                          "d=" + u["cohens_d"].map(lambda v: fmt(v, 3)),
                          "V=" + u["cramers_v"].map(lambda v: fmt(v, 3)))
    u["관계 방향/범주 차"] = np.where(u["dtype_group"] == "numeric", u["direction"].astype(str),
                               "퇴사율 " + u["min_cat_rate"].map(lambda v: fmt(v, 3)) + "(" + u["min_cat"].astype(str)
                               + ")~" + u["max_cat_rate"].map(lambda v: fmt(v, 3)) + "(" + u["max_cat"].astype(str) + ")")
    tbl = u[["feature", "dtype_group", "roc_auc_strength", "효과 크기", "mi_full_exact_nats", "strength_label",
             "primary_fdr_q_27", "관계 방향/범주 차"]].copy()
    tbl["roc_auc_strength"] = tbl["roc_auc_strength"].map(lambda v: fmt(v))
    tbl["mi_full_exact_nats"] = tbl["mi_full_exact_nats"].map(lambda v: fmt(v, 5))
    tbl["primary_fdr_q_27"] = tbl["primary_fdr_q_27"].map(lambda v: f"{v:.2e}")
    tbl.columns = ["Feature", "유형", "AUC 강도", "효과 크기", "MI(nats)", "강도 라벨", "FDR q", "방향/범주별 퇴사율"]
    L += [
        "> AUC 강도 = max(AUC, 1−AUC). 0.5면 그 변수 하나로는 구분력이 없다는 뜻입니다.",
        "",
        md_table(tbl),
        "",
        "**해석**: 구분력은 `engagement_score`·`burnout_score`(AUC 강도 약 0.78)가 가장 크고, "
        "그다음이 `manager_support_score`·`work_life_balance_score`·`overtime_hours_per_week`입니다. "
        "인구통계 범주(`gender`·`marital_status`·`education_level`)와 `uses_ai_tools_at_work`는 단독 구분력이 0.50~0.503으로 "
        "사실상 없습니다. 이 순서는 기존 Diagnostic의 Permutation Importance 상위 목록과 대체로 같은 방향입니다(같은 데이터이므로 독립적 확인은 아닙니다).",
        "",
        "## 3. Feature와 Feature 사이의 관계",
        "",
    ]
    nn = rel[rel["relation_type"] == "numeric_vs_numeric"].copy()
    if len(nn):
        nn["abs"] = nn["metric_primary_value"].abs()
        top = nn.sort_values("abs", ascending=False).head(12)
        L += ["### 3.1 수치형 ↔ 수치형 상위 12쌍 (|주 지표| 기준)", "",
              md_table(top[["feature_1", "feature_2", "metric_primary_name", "metric_primary_value",
                            "metric_secondary_name", "metric_secondary_value", "strength_label"]]
                       .round(4)), ""]
    else:
        L += [f"- (relation_type 값: {sorted(rel['relation_type'].unique())})", ""]
    ccl = []
    for i, a in enumerate(cc.index):
        for b in cc.columns[i + 1:]:
            ccl.append((a, b, cc.loc[a, b]))
    ccd = pd.DataFrame(ccl, columns=["feature_1", "feature_2", "cramers_v"]).sort_values("cramers_v", ascending=False)
    L += ["### 3.2 범주형 ↔ 범주형 Cramér's V 상위 6쌍", "", md_table(ccd.head(6).round(4)), "",
          "- `department`와 `job_role`은 직무가 부서 안에 묶여 있는 구조라 연관이 매우 큽니다(상호작용 분석에서도 한쪽이 다른 쪽을 상당 부분 결정함).",
          ""]
    nc = rel[rel["relation_type"] == "numeric_vs_categorical"].copy()
    if len(nc):
        top = nc.sort_values("metric_primary_value", ascending=False).head(8)
        L += ["### 3.3 수치형 ↔ 범주형 상관비 η 상위 8쌍", "",
              md_table(top[["feature_1", "feature_2", "metric_primary_name", "metric_primary_value", "strength_label"]].round(4)), ""]

    L += ["## 4. 비선형 관계", "",
          "> 선형 로지스틱 대비 구간(bin) 모형·이차 모형의 in-sample AUC 변화량입니다. 음수는 구간화가 오히려 정보를 잃었다는 뜻입니다.", "",
          md_table(nl[["feature", "pattern_class", "pearson_r", "spearman_rho", "delta_auc_quad", "delta_auc_bin",
                       "g_bin_vs_lin", "fdr_q_bin_vs_lin", "bin_rate_min", "bin_rate_max"]].round(5)), "",
          "**해석**: 선형 항으로 거의 다 설명되지 않는 패턴은 `years_since_promotion` 하나만 '약한 비단조/굴곡'으로 분류됐고, "
          "그 효과도 ΔAUC 약 0.0025로 작습니다. 나머지는 선형 근사로 충분하다는 결과입니다. 단, 이것은 단변량 로지스틱 기준이며 "
          "다른 변수와 함께 넣었을 때의 비선형성은 측정하지 않았습니다.", ""]

    rank = inter.reset_index(drop=True)

    def pick(a: str, b: str) -> str:
        m = rank[((rank.feature_1 == a) & (rank.feature_2 == b)) | ((rank.feature_1 == b) & (rank.feature_2 == a))]
        if not len(m):
            return "탐색 목록에 없음"
        r = m.iloc[0]
        q = "" if pd.isna(r.quad_ctrl_g_stat) else f", 이차항 통제 후 G={r.quad_ctrl_g_stat:.1f}·ΔAUC={r.quad_ctrl_delta_auc:+.5f}"
        return (f"`{r.candidate_id}` ΔAUC={r.delta_auc:+.5f}, G={r.llr_g_stat:.1f}{q} → **{r.interaction_possibility}** "
                f"(351쌍 중 ΔAUC 순위 {int(m.index[0]) + 1}위)")

    vc = inter["interaction_possibility"].value_counts().rename_axis("상호작용 가능성").reset_index(name="쌍 수")
    cand = inter[inter["interaction_possibility"].astype(str).str.match(r"^(높음|중간)")].copy()
    L += ["## 5. 변수 간 상호작용 후보 (351쌍 전수 탐색)", "",
          f"- 수치형×수치형 190쌍, 수치형×범주형 140쌍, 범주형×범주형 21쌍을 전체 {n:,}행으로 평가했습니다.",
          "- 분류 라벨은 `run_mission_b.py`가 FDR q값·G·ΔAUC·이차항 통제 결과로 정한 것입니다.", "",
          md_table(vc), "",
          f"### 5.1 가능성 '높음'·'중간' 후보 {len(cand)}개", "",
          md_table(cand[["candidate_id", "interaction_type", "feature_1", "feature_2", "delta_auc", "llr_g_stat", "df",
                         "fdr_q_global", "quad_ctrl_g_stat", "quad_ctrl_delta_auc", "interaction_possibility"]]
                   .assign(delta_auc=lambda d: d.delta_auc.map(lambda v: f"{v:+.5f}"),
                           fdr_q_global=lambda d: d.fdr_q_global.map(lambda v: f"{v:.2e}"),
                           quad_ctrl_delta_auc=lambda d: d.quad_ctrl_delta_auc.map(lambda v: "-" if pd.isna(v) else f"{v:+.5f}"))
                   .round(2)), "",
          "**해석**:",
          f"- 가장 큰 in-sample ΔAUC도 {inter['delta_auc'].max():.5f}입니다. 상호작용을 넣어도 AUC가 0.002 미만으로만 오른다는 뜻이라, "
          "개별 상호작용 하나가 성능을 크게 바꿀 근거는 약합니다.",
          *[f"- 지시문 예시 조합 `{a} × {b}`: {pick(a, b)}" for a, b in (
              ("burnout_score", "engagement_score"),
              ("overtime_hours_per_week", "work_life_balance_score"),
              ("job_level", "monthly_income"))],
          "- 위 결과에서 '이차 비선형 혼동 의심'은 통제 전 G가 컸던 이유가 두 변수 각각의 곡률이었고, 이를 통제하면 상호작용 효과가 "
          "거의 남지 않는다는 뜻입니다. 이는 **곱셈형 상호작용**이 약하다는 관찰일 뿐이며, 합·차 같은 가법 결합의 유용성과는 별개입니다"
          "(선형 모형은 가법 결합을 이미 표현합니다).",
          "- 범주형×범주형 상위 쌍 중 '낮음(비유의)'으로 분류된 쌍(예: `education_level × job_role`)은 ΔAUC가 커 보여도 자유도(df)가 커서 "
          "우연히 생길 수 있는 수준으로 판정된 것입니다.", ""]
    top_nn = inter[inter["interaction_type"] == "num_x_num"].sort_values("llr_g_stat", ascending=False).head(8)
    L += ["### 5.2 이차항 통제 전후 비교 (수치형×수치형, G 상위 8쌍)", "",
          "> 통제 전 G가 크다가 통제 후 급감하면, 상호작용이 아니라 각 변수의 곡률이 섞여 보였던 것으로 해석합니다.", "",
          md_table(top_nn[["candidate_id", "feature_1", "feature_2", "llr_g_stat", "quad_ctrl_g_stat", "delta_auc",
                           "quad_ctrl_delta_auc", "pair_association_value", "interaction_possibility"]].round(5)), ""]

    L += ["## 6. 정보 중복", "", f"- 다중공선성 요약: `{json.dumps(S.get('multicollinearity', {}), ensure_ascii=False)}`", ""]
    vif = red[red["record_type"] == "feature_vif_r2"].sort_values("vif", ascending=False)
    pairs = red[red["record_type"] == "high_corr_pair"].copy()
    L += ["### 6.1 수치형 Feature별 VIF와 R² (다른 19개로 설명되는 비율)", "",
          md_table(vif[["feature_1", "vif", "ols_r2", "top_predictors_std_beta", "target_auc_strength_f1",
                        "target_auc_strength_residual", "redundancy_flag"]].round(4)), ""]
    if len(pairs):
        pairs["abs_r"] = pairs["pearson_r"].abs()
        L += ["### 6.2 상관 |r| ≥ 0.30 쌍과 잔차의 Target 정보", "",
              md_table(pairs.sort_values("abs_r", ascending=False)[
                  ["feature_1", "feature_2", "pearson_r", "spearman_rho", "target_auc_strength_f1",
                   "target_auc_strength_residual", "redundancy_flag", "notes"]].round(4)), ""]
    L += ["**해석**: `total_working_years`·`age`·`years_at_company`·`job_level`·`monthly_income` 묶음이 서로 강하게 겹칩니다. "
          "이 묶음을 조합한 파생 Feature는 기존 원본과 같은 정보를 반복할 가능성이 크므로, 채택 전에 중복도를 반드시 확인해야 합니다.", ""]

    # 지시문 §5 산출물 필드 형식의 후보 요약
    summ = cand.copy()
    summ = pd.DataFrame({
        "후보 ID": summ["candidate_id"],
        "관련 Feature": summ["feature_1"] + ", " + summ["feature_2"],
        "측정 방법": summ["measurement_method"],
        "실제 계산 결과": "G=" + summ["llr_g_stat"].round(1).astype(str) + ", ΔAUC=" + summ["delta_auc"].map(lambda v: f"{v:+.5f}"),
        "표본 수": summ["n_samples"].map(lambda v: f"{int(v):,}"),
        "Target과의 관계": summ["target_relationship_summary"],
        "관계의 강도": summ["relationship_strength"],
        "상호작용 가능성": summ["interaction_possibility"],
        "중복 정보 가능성": summ["redundancy_risk"],
        "통계적 한계": summ["statistical_limitations"],
        "추가 검증 필요 여부": summ["needs_further_validation"],
    })
    L += ["## 7. 후보 요약 (지시문 §5 필드 형식)", "",
          "> 전체 351쌍은 `interaction_candidates.csv`, 비선형은 `nonlinear_analysis.csv`, 중복은 `redundancy_analysis.csv`에 같은 필드로 있습니다.", "",
          md_table(summ), ""]

    L += ["## 8. 통계적 한계", "",
          "1. **대표본 유의성 인플레이션**: N≈70만이라 효과가 극히 작아도 q값이 작게 나옵니다. q값은 '우연일 가능성이 낮다'는 뜻이지 '쓸모 있다'는 뜻이 아닙니다.",
          "2. **in-sample 평가**: 상호작용·비선형의 ΔAUC는 같은 데이터로 학습·평가한 값입니다. 과적합분이 섞여 있을 수 있으며 CV로 재확인해야 합니다.",
          "3. **모형 형태 의존**: 상호작용은 로지스틱 모형의 곱셈 항(또는 범주별 기울기)으로만 쟀습니다. 트리 모델이 잡는 임계형·국소 상호작용은 이 방식으로 다 드러나지 않습니다.",
          "4. **다중검정**: 351쌍과 27개 단변량 검정에 Benjamini-Hochberg FDR을 적용했습니다. FDR은 발견 중 거짓 비율을 통제할 뿐, 개별 후보의 진위를 보장하지 않습니다.",
          "5. **소표본 범주·셀**: `gender`의 소수 범주, `job_role`×다른 범주의 일부 셀은 표본이 작습니다. 해당 셀의 극단적 퇴사율은 과신하지 않습니다(n_sparse_cells 컬럼 참고).",
          "6. **표본추출**: 수치형 MI(kNN)는 층화 표본 100,000행(seed=42)으로 계산했고, 이산형 정확 MI는 전체 행으로 따로 보고했습니다. 표본 결과를 전체와 같다고 주장하지 않습니다.",
          "7. **데이터 정의 미확인**: `Dataset-Description.txt.txt`가 워크스페이스에 없어 컬럼 의미는 이름 기준 해석입니다.",
          "8. **합성 데이터 가능성**: Playground 데이터는 원본 데이터를 바탕으로 생성된 것으로 알려져 있어, 관계가 실제 조직 현상을 그대로 반영한다고 볼 수 없습니다(이 점은 대회 일반 성격에 근거한 추정입니다).",
          "",
          "## 9. 생성 파일", ""]
    for o in S.get("outputs", []):
        L.append(f"- `{o}`" + ("" if (D / o).exists() else " (파일 없음)"))
    L += ["- `mission_b_report.md` (이 보고서)", "- `write_mission_b_report.py` (보고서 작성기)",
          "- `run_log_20261220_rerun.txt` (재실행 로그)", "- `_partial_outputs_backup_20261220_2028/` (중단된 첫 실행의 부분 산출물 백업)",
          "", f"- 재실행 소요 시간: {S.get('elapsed_seconds')}초"]
    (D / "mission_b_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"written {D / 'mission_b_report.md'} ({len(L)} lines)")


if __name__ == "__main__":
    main()
